//! The tools: `commands`, `run`, `job_status`, `job_wait`, `job_cancel` and
//! `results`. Command and flag names come from clap's definition of fqtl.

use super::jobs::Job;
use super::protocol::Server;
use super::results;
use anyhow::{bail, Context, Result};
use clap::{ArgAction, CommandFactory, FromArgMatches};
use fqtl_rs::io::results::output_files;
use serde_json::{json, Map, Value};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

/// Longest a single wait may block.
const MAX_WAIT: Duration = Duration::from_secs(120);

/// What a call needs from the request that made it: whether the client
/// cancelled it, and where progress goes.
pub struct Request<'a> {
    pub cancelled: &'a AtomicBool,
    pub progress: &'a dyn Fn(&str, f64),
}

pub fn list() -> Vec<Value> {
    let job =
        json!({"type": "integer", "minimum": 1, "description": "Job id, as `run` returned it"});
    let read_only = json!({"readOnlyHint": true});
    vec![
        json!({
            "name": "commands",
            "description": "fqtl's commands, or one command's flags (name, help, default, choices, \
                            whether it is a switch or required).",
            "inputSchema": {"type": "object", "properties": {
                "command": {"type": "string", "description": "A command, e.g. fit-susie; omit for the list"},
            }},
            "annotations": read_only,
        }),
        json!({
            "name": "run",
            "description": "Check a command's flags with fqtl's own parser, then start it as a \
                            background job; returns the job's status. Never overwrites: refuses \
                            if any `{output}.*` file exists. The job logs to `{output}.log`; \
                            `{output}.cmd.sh` replays it.",
            "inputSchema": {"type": "object", "required": ["command", "flags"], "properties": {
                "command": {"type": "string", "description": "A command from `commands`"},
                "flags": {"type": "object", "description": "Long flag names without dashes, e.g. \
                    {\"bed-prefix\": \"data/geno\", \"output\": \"out/fit1\", \"num-components\": 5}; \
                    a switch is true; a list repeats the flag"},
                "background": {"type": "boolean", "default": true, "description": "false: wait for \
                    the job (at most 120 s) before replying"},
            }},
        }),
        json!({
            "name": "job_status",
            "description": "A job's state (running, succeeded, failed, cancelled), elapsed time, \
                            the end of its log and, once it ends, its output files; every job if \
                            none is named.",
            "inputSchema": {"type": "object", "properties": {"job": job}},
            "annotations": read_only,
        }),
        json!({
            "name": "job_wait",
            "description": "Wait for a job to end (at most `timeout_secs`, up to 120), then its status.",
            "inputSchema": {"type": "object", "required": ["job"], "properties": {
                "job": job,
                "timeout_secs": {"type": "number", "minimum": 0, "maximum": 120, "default": 60},
            }},
            "annotations": read_only,
        }),
        json!({
            "name": "job_cancel",
            "description": "Stop a job: SIGTERM to its process group, SIGKILL 3 s later.",
            "inputSchema": {"type": "object", "required": ["job"], "properties": {"job": job}},
            "annotations": {"destructiveHint": true},
        }),
        json!({
            "name": "results",
            "description": "Summary of a finished run: its parameters file, credible sets with their \
                            top variants and PIPs, the variants with the highest PIPs, and its files.",
            "inputSchema": {"type": "object", "required": ["output"], "properties": {
                "output": {"type": "string", "description": "The run's output prefix"},
            }},
            "annotations": read_only,
        }),
    ]
}

pub fn call(server: &Server, name: &str, args: &Value, ctx: &Request) -> Result<Value> {
    let job = || -> Result<Arc<Job>> {
        let id = args["job"].as_u64().context("`job` must be a job id")?;
        server.jobs.get(id)
    };
    let wait = |job: Arc<Job>, timeout| job.wait(timeout, ctx.cancelled, ctx.progress);
    match name {
        "commands" => commands(args["command"].as_str()),
        "run" => {
            let job = start(server, args)?;
            Ok(if args["background"] == false {
                wait(job, MAX_WAIT)
            } else {
                job.status()
            })
        }
        "job_status" => match args.get("job") {
            None | Some(Value::Null) => Ok(json!({
                "jobs": server.jobs.all().iter().map(|j| j.status()).collect::<Vec<_>>()
            })),
            Some(_) => Ok(job()?.status()),
        },
        "job_wait" => Ok(wait(job()?, wait_timeout(&args["timeout_secs"]))),
        "job_cancel" => {
            let job = job()?;
            job.cancel();
            Ok(job.status())
        }
        "results" => results::summarize(
            args["output"]
                .as_str()
                .context("`output` must be a run's output prefix")?,
        ),
        _ => bail!("no tool '{name}'"),
    }
}

/// `timeout_secs` (default 60) as a wait of at most [`MAX_WAIT`]; clamped
/// before it becomes a `Duration`, which cannot hold every number.
pub fn wait_timeout(secs: &Value) -> Duration {
    let secs = secs.as_f64().unwrap_or(60.0);
    Duration::from_secs_f64(secs.clamp(0.0, MAX_WAIT.as_secs_f64()))
}

/// Every runnable command with its about text, or one command's flags.
fn commands(name: Option<&str>) -> Result<Value> {
    let cli = crate::Cli::command();
    let Some(name) = name else {
        let list: Vec<Value> = cli
            .get_subcommands()
            .filter(|c| is_runnable(c))
            .map(|c| json!({"name": c.get_name(), "about": c.get_about().map(|a| a.to_string())}))
            .collect();
        return Ok(json!({ "commands": list }));
    };
    let command = runnable(&cli, name)?;
    let flags: Vec<Value> = command
        .get_arguments()
        .filter(|a| !a.is_hide_set())
        .filter_map(|a| {
            // a positional argument goes by its name, and its values after
            // `--`; a flag by its long name (one without is left out)
            let positional = a.is_positional();
            let flag = if positional {
                a.get_id().as_str()
            } else {
                a.get_long()?
            };
            let switch = matches!(a.get_action(), ArgAction::SetTrue | ArgAction::SetFalse);
            let mut f = json!({
                "flag": flag,
                "help": a.get_help().map(|h| h.to_string()),
                "switch": switch,
                "required": a.is_required_set(),
            });
            if positional {
                f["positional"] = true.into();
            }
            if let Some(heading) = a.get_help_heading() {
                f["heading"] = heading.into();
            }
            if let [default] = a.get_default_values() {
                if !switch {
                    f["default"] = default.to_string_lossy().into();
                }
            }
            let choices: Vec<String> = a
                .get_possible_values()
                .iter()
                .filter(|v| !v.is_hide_set())
                .map(|v| v.get_name().to_owned())
                .collect();
            if !choices.is_empty() && !switch {
                f["choices"] = choices.into();
            }
            let many = a.get_num_args().is_some_and(|n| n.max_values() > 1);
            if many
                || a.get_value_delimiter().is_some()
                || matches!(a.get_action(), ArgAction::Append)
            {
                f["multiple"] = true.into();
            }
            Some(f)
        })
        .collect();
    Ok(json!({
        "command": name,
        "about": command.get_about().map(|a| a.to_string()),
        "flags": flags,
    }))
}

/// A command runs as a job when it writes outputs (`mcp` and `help` do not)
/// and is not hidden.
fn is_runnable(command: &clap::Command) -> bool {
    !command.is_hide_set() && command.get_arguments().any(|a| a.get_id() == "output")
}

fn runnable<'a>(cli: &'a clap::Command, name: &str) -> Result<&'a clap::Command> {
    match cli.find_subcommand(name) {
        Some(c) if is_runnable(c) => Ok(c),
        _ => bail!("no command '{name}'; `commands` lists them"),
    }
}

/// Check the run with clap, refuse to overwrite, then start the job.
fn start(server: &Server, args: &Value) -> Result<Arc<Job>> {
    let command = args["command"]
        .as_str()
        .context("`command` must be a command name")?;
    let mut cli = crate::Cli::command();
    let positionals: Vec<String> = runnable(&cli, command)?
        .get_positionals()
        .map(|a| a.get_id().to_string())
        .collect();
    let positionals: Vec<&str> = positionals.iter().map(String::as_str).collect();
    let argv = match &args["flags"] {
        Value::Object(flags) => flags_to_argv(flags, &positionals)?,
        Value::Null => vec![],
        _ => bail!("`flags` must be an object of flag names to values"),
    };
    let render = |e: clap::Error| anyhow::anyhow!("{}", e.render());
    let matches = cli
        .try_get_matches_from_mut(
            ["fqtl", command]
                .into_iter()
                .map(String::from)
                .chain(argv.iter().cloned()),
        )
        .map_err(render)?;
    let parsed = crate::Cli::from_arg_matches(&matches).map_err(render)?;
    // the command's own idea of its output prefix
    let out = parsed
        .commands
        .output()
        .context("this command writes no outputs")?;
    let existing = output_files(&out)?;
    if !existing.is_empty() {
        bail!(
            "outputs are never overwritten, and {} exist: {}",
            existing.len(),
            existing
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    server.jobs.start(command, &argv, &out)
}

/// Flags as long options: `{"a": 1}` → `--a=1`, `true` → `--a`, `false` and
/// null → nothing, a list → the flag once per item. The values of the
/// `positionals` (by name) come last, after `--`, in that order.
pub fn flags_to_argv(flags: &Map<String, Value>, positionals: &[&str]) -> Result<Vec<String>> {
    let mut argv = Vec::new();
    let mut trailing = Vec::new();
    for (name, value) in flags {
        let name = name.trim_start_matches('-');
        let scalar = |v: &Value| -> Result<String> {
            Ok(match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => bail!("flag '{name}': {v} is not a number, string or switch"),
            })
        };
        let values = match value {
            Value::Bool(_) | Value::Null => vec![],
            Value::Array(items) => items.iter().map(scalar).collect::<Result<_>>()?,
            v => vec![scalar(v)?],
        };
        if positionals.contains(&name) {
            trailing.extend(values);
        } else if *value == Value::Bool(true) {
            argv.push(format!("--{name}"));
        } else {
            argv.extend(values.into_iter().map(|v| format!("--{name}={v}")));
        }
    }
    if !trailing.is_empty() {
        argv.push("--".into());
        argv.extend(trailing);
    }
    Ok(argv)
}
