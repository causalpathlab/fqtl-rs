//! `fqtl mcp` end to end: simulate, fit, wait and read the results through
//! the MCP tools, with stdout carrying nothing but JSON-RPC.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Client {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Client {
    /// `fqtl mcp`, with a client on its stdin and stdout.
    fn spawn() -> (Child, Client) {
        let mut server = Command::new(env!("CARGO_BIN_EXE_fqtl"))
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let client = Client {
            stdin: server.stdin.take().unwrap(),
            stdout: BufReader::new(server.stdout.take().unwrap()),
            next_id: 0,
        };
        (server, client)
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        writeln!(self.stdin, "{msg}").unwrap();
        loop {
            let mut line = String::new();
            assert!(
                self.stdout.read_line(&mut line).unwrap() > 0,
                "server closed stdout"
            );
            let msg: Value = serde_json::from_str(&line)
                .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line}"));
            assert_eq!(msg["jsonrpc"], "2.0", "{msg}");
            if msg["id"] == id {
                return msg;
            }
        }
    }

    /// A tool's structured result; panics on a tool error.
    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        let result = &reply["result"];
        assert!(result.get("isError").is_none(), "{name}: {reply}");
        result["structuredContent"].clone()
    }
}

/// A `run` that is still going seconds later.
fn slow(out: &str) -> Value {
    json!({"command": "sim-geno", "flags": {
        "output": out, "num-individuals": 2000, "num-snps": 200000, "ne": 2000,
        "num-generations": 2000}})
}

/// Whether process `pid` still exists (Linux; CI runs there).
fn alive(pid: &Value) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists()
}

#[test]
fn simulate_fit_and_read_results_over_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    let (mut server, mut client) = Client::spawn();

    let init = client.request(
        "initialize",
        json!({"protocolVersion": "2025-06-18",
        "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "fqtl");
    // a line that is not UTF-8 does not end the server
    client.stdin.write_all(b"\xff\xfe\n").unwrap();
    assert_eq!(client.request("ping", json!({}))["result"], json!({}));
    writeln!(
        client.stdin,
        r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
    )
    .unwrap();

    // a run the caller waits for
    let sim = client.tool(
        "run",
        json!({"command": "sim-natto", "background": false,
        "flags": {"output": p("sim"), "num-individuals": 600, "seed": 3}}),
    );
    assert_eq!(sim["state"], "succeeded", "{sim}");
    assert!(sim["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f == &p("sim.bed")));

    // a background run, then a wait
    let fit = client.tool(
        "run",
        json!({"command": "fit-natto", "flags": {
        "bed-prefix": p("sim"), "pheno": p("sim.pheno.tsv"), "covar": p("sim.covar.tsv"),
        "output": p("natto")}}),
    );
    assert!(
        ["running", "succeeded"].contains(&fit["state"].as_str().unwrap()),
        "{fit}"
    );
    let done = client.tool("job_wait", json!({"job": fit["job"], "timeout_secs": 120}));
    assert_eq!(done["state"], "succeeded", "{done}");
    assert!(std::fs::read_to_string(p("natto.cmd.sh"))
        .unwrap()
        .contains("'fit-natto'"));

    // the same output again is refused
    let again = client.request(
        "tools/call",
        json!({"name": "run", "arguments": {
        "command": "sim-natto", "flags": {"output": p("sim")}}}),
    );
    assert_eq!(again["result"]["isError"], true);

    let results = client.tool("results", json!({"output": p("natto")}));
    assert_eq!(results["parameters"]["command"], "fit-natto");
    assert!(
        results["num_credible_sets"].as_u64().unwrap() > 0,
        "{results}"
    );
    assert!(results["top_variants"][0]["pip"].as_f64().unwrap() > 0.5);

    let jobs = client.tool("job_status", json!({}));
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 2);

    // closing stdin ends the server
    drop(client.stdin);
    let mut rest = String::new();
    while client.stdout.read_line(&mut rest).unwrap() > 0 {}
    assert!(
        rest.trim().is_empty(),
        "stdout after the last reply: {rest}"
    );
    assert!(server.wait().unwrap().success());
}

#[test]
fn a_cancelled_job_is_stopped_and_the_server_ends_running_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    let (mut server, mut client) = Client::spawn();
    client.request("initialize", json!({"protocolVersion": "2025-06-18"}));
    let job = client.tool("run", slow(&p("a")));
    let cancelled = client.tool("job_cancel", json!({"job": job["job"]}));
    assert!(["cancelling", "cancelled"].contains(&cancelled["state"].as_str().unwrap()));
    let done = client.tool("job_wait", json!({"job": job["job"], "timeout_secs": 10}));
    assert_eq!(done["state"], "cancelled", "{done}");

    // a job still running when the server ends is stopped with it
    let job = client.tool("run", slow(&p("b")));
    let pid = &job["pid"];
    assert!(alive(pid));
    drop(client.stdin);
    assert!(server.wait().unwrap().success());
    assert!(!alive(pid), "job {pid} outlived the server");
}

/// However the server dies, its jobs die with it (Linux: the kernel's
/// parent-death signal), even though each is in its own process group.
#[cfg(target_os = "linux")]
#[test]
fn a_killed_server_takes_its_jobs_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("a").to_str().unwrap().to_owned();
    let (mut server, mut client) = Client::spawn();
    client.request("initialize", json!({"protocolVersion": "2025-06-18"}));
    let job = client.tool("run", slow(&out));
    let pid = &job["pid"];
    server.kill().unwrap(); // SIGKILL: no shutdown code runs
    server.wait().unwrap();
    for _ in 0..50 {
        if !alive(pid) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(!alive(pid), "job {pid} outlived a killed server");
}
