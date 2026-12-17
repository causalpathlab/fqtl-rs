//! JSON-RPC 2.0 messages and the MCP methods: `initialize`, `ping`,
//! `tools/list`, `tools/call`, and the `notifications/cancelled` a client
//! sends to stop waiting on a request.

use super::jobs::Jobs;
use super::tools;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Protocol versions this server speaks; a client asking for another one gets
/// the latest.
const VERSIONS: [&str; 4] = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
pub const LATEST_VERSION: &str = VERSIONS[VERSIONS.len() - 1];

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

const INSTRUCTIONS: &str = "\
fqtl fine-maps QTLs: NATTO (fit-natto, and fit-mtnatto on several traits together) and SuSiE \
(fit-susie on individual-level data, fit-mtsusie on several traits together, fit-susie-rss on summary statistics), with a simulator (sim, with presets) to make test data.

- `commands` lists the subcommands; `commands {command}` gives one command's flags \
(name, help, default, choices).
- `job_start {command, flags}` checks the flags with fqtl's own parser, then starts the command \
as a background job and returns its id. Flags are long names without dashes; a switch \
is `true`. Outputs are never overwritten: choose a new `output` prefix for each run.
- `job_wait` waits (at most 120 s per call) and `job_status` reports a job's state and the \
end of its log (`{output}.log`); `job_cancel` stops it.
- `results {output}` summarizes a finished run: its parameters, credible sets with their top \
variants and PIPs, and the variants with the highest PIPs.

- `batch_submit` fans work out as tasks of a run folder, on Slurm (`executor: slurm`) or \
on this machine (`local`): `shards: N` splits a fit into N tasks and merges them into its \
`output`; `tasks: [{flags}, ...]` runs a grid (e.g. simulations over seeds). Give threads, \
mem_gb and time_mins per task. `batch_status` reports the tasks by state and why failed \
ones failed; `batch_resubmit` reruns the unfinished ones (with more time or memory if \
they ran out); `batch_cancel` stops the run. `results {output}` reads the merged output.

A typical sequence: sim (or your own data) -> impute (missing calls from LD, \
optional) -> pca (ancestry or expression PCs, given to the fits as --covar) and ld-svd (LD \
bases, given to fit-susie-rss as --ld-svd) -> fit-natto / fit-mtnatto / fit-susie / fit-mtsusie / fit-susie-rss -> \
job_wait -> results. After a single-trait and a multi-trait fit of one method on the same data, \
`switch` takes each trait's result in each LD block from one of the two, by whether its \
credible sets are shared with other traits. Jobs end when this server ends; batch runs do not.";

/// An MCP server writing its messages to `out`.
pub struct Server {
    out: Mutex<Box<dyn Write + Send>>,
    pub(super) jobs: Jobs,
    /// Cancel flags of the requests still being answered, by request id.
    pending: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl Server {
    pub fn new(out: Box<dyn Write + Send>) -> Arc<Self> {
        Arc::new(Self {
            out: Mutex::new(out),
            jobs: Jobs::default(),
            pending: Mutex::default(),
        })
    }

    /// Handle one line from the client. Tool calls are answered from their own
    /// threads, so this never blocks for long.
    pub fn handle_line(self: &Arc<Self>, line: &str) {
        let msg: Value = match serde_json::from_str(line) {
            Ok(msg) => msg,
            Err(e) => return self.send(error(Value::Null, PARSE_ERROR, &e.to_string())),
        };
        if !msg.is_object() {
            // batches went out with protocol 2025-06-18; none is answered here
            return self.send(error(
                Value::Null,
                INVALID_REQUEST,
                "a message must be one JSON-RPC object",
            ));
        }
        let params = msg.get("params").cloned().unwrap_or(json!({}));
        let method = msg.get("method").and_then(Value::as_str);
        let Some(id) = msg.get("id").cloned() else {
            // a notification: only a cancellation needs anything done
            if method == Some("notifications/cancelled") {
                self.cancel(&params["requestId"]);
            }
            return;
        };
        let Some(method) = method else {
            // a client's reply to a request; this server sends none
            if msg.get("result").is_none() && msg.get("error").is_none() {
                self.send(error(id, INVALID_REQUEST, "no method"));
            }
            return;
        };
        match method {
            "initialize" => self.send(result(id, initialize(&params))),
            "ping" => self.send(result(id, json!({}))),
            "tools/list" => self.send(result(id, json!({ "tools": tools::list() }))),
            "tools/call" => self.call_tool(id, &params),
            _ => self.send(error(
                id,
                METHOD_NOT_FOUND,
                &format!("no method '{method}'"),
            )),
        }
    }

    /// Answer a tool call from its own thread, so a wait or a large file
    /// never holds up the requests behind it.
    fn call_tool(self: &Arc<Self>, id: Value, params: &Value) {
        let Some(name) = params["name"].as_str().map(str::to_owned) else {
            return self.send(error(id, INVALID_PARAMS, "tools/call needs a tool name"));
        };
        let args = params.get("arguments").cloned().unwrap_or(json!({}));
        let token = params["_meta"]["progressToken"].clone();
        let key = id.to_string();
        let cancelled = Arc::new(AtomicBool::new(false));
        self.pending
            .lock()
            .unwrap()
            .insert(key.clone(), Arc::clone(&cancelled));
        let server = Arc::clone(self);
        std::thread::spawn(move || {
            let progress = |message: &str, elapsed: f64| {
                if !token.is_null() {
                    server.send(json!({
                        "jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": {"progressToken": token, "progress": elapsed, "message": message},
                    }));
                }
            };
            let ctx = tools::Request {
                cancelled: &cancelled,
                progress: &progress,
            };
            let r = tools::call(&server, &name, &args, &ctx);
            server.pending.lock().unwrap().remove(&key);
            // a cancelled request gets no reply
            if !cancelled.load(Ordering::Relaxed) {
                server.send(result(id, tool_result(r)));
            }
        });
    }

    fn cancel(&self, request_id: &Value) {
        if let Some(flag) = self.pending.lock().unwrap().get(&request_id.to_string()) {
            flag.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn send(&self, msg: Value) {
        let mut out = self.out.lock().unwrap();
        // the client is gone if this fails; nothing is left to tell it
        let _ = writeln!(out, "{msg}").and_then(|()| out.flush());
    }
}

fn initialize(params: &Value) -> Value {
    let asked = params["protocolVersion"].as_str().unwrap_or(LATEST_VERSION);
    let version = VERSIONS
        .iter()
        .find(|&&v| v == asked)
        .unwrap_or(&LATEST_VERSION);
    json!({
        "protocolVersion": version,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "fqtl", "version": env!("CARGO_PKG_VERSION")},
        "instructions": INSTRUCTIONS,
    })
}

/// A tool's value as MCP tool content: the JSON as text and, for clients
/// that read it, as structured content; an error as text with `isError`.
fn tool_result(r: anyhow::Result<Value>) -> Value {
    match r {
        Ok(v) => json!({
            "content": [{"type": "text", "text": serde_json::to_string_pretty(&v).unwrap_or_default()}],
            "structuredContent": v,
        }),
        Err(e) => json!({
            "content": [{"type": "text", "text": format!("{e:#}")}],
            "isError": true,
        }),
    }
}

fn result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}
