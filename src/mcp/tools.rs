//! The tools: `commands`, `job_start`, `job_status`, `job_wait`, `job_cancel`,
//! `results`, and the `batch_*` tools for runs fanned out as tasks. Command
//! and flag names come from clap's definition of fqtl.

use super::jobs::Job;
use super::protocol::Server;
use super::results;
use crate::cluster::{self, ResourceParams, ResubmitRequest, RunRef, SubmitRequest};
use anyhow::{bail, Context, Result};
use clap::{ArgAction, CommandFactory, FromArgMatches};
use fqtl_rs::io::results::ensure_no_outputs;
use serde_json::{json, Map, Value};
use std::path::Path;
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
    let resources = json!({
        "threads": {"type": "integer", "minimum": 1, "description": "Cores per task (default 1)"},
        "mem_gb": {"type": "number", "exclusiveMinimum": 0, "description": "Memory per task (default 4)"},
        "time_mins": {"type": "number", "exclusiveMinimum": 0, "description": "A task is stopped \
            after this long (default 60)"},
        "partition": {"type": "string"},
        "account": {"type": "string"},
        "prologue": {"type": "string", "description": "Shell lines run before each Slurm task, \
            e.g. `module load ...`"},
        "max_running": {"type": "integer", "minimum": 1, "description": "Tasks running at once \
            (local default: the cores over `threads`)"},
    });
    let run = json!({"type": "string", "description": "The run's folder, as batch_submit \
        returned it, or its name under `runs_dir`"});
    let runs_dir = json!({"type": "string", "description": "Where run folders are (default \
        fqtl-runs)"});
    let mut submit = json!({
        "command": {"type": "string", "description": "A command from `commands`"},
        "flags": {"type": "object", "description": "The command's flags, as for `job_start`"},
        "shards": {"type": "integer", "minimum": 2, "description": "Split a fit into this many \
            tasks (--shard i/N), then one more that merges them into `output` once they all end"},
        "tasks": {"type": "array", "items": {"type": "object"}, "description": "A grid: one task \
            per object, its flags over `flags` (e.g. its own seed and output)"},
        "executor": {"enum": ["slurm", "local"], "description": "Slurm job arrays, or background \
            processes on this machine"},
        "name": {"type": "string", "description": "The run's folder name (default: the output \
            prefix's file name)"},
        "runs_dir": runs_dir,
    });
    let mut resubmit = json!({"run": run, "runs_dir": runs_dir});
    for (k, v) in resources.as_object().unwrap() {
        submit[k] = v.clone();
        resubmit[k] = v.clone();
    }
    let job = json!({"type": "integer", "minimum": 1, "description": "Job id, as `job_start` returned it"});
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
            "name": "job_start",
            "description": "Check a command's flags with fqtl's own parser, then start it as a \
                            background job; returns the job's status. Never overwrites: refuses \
                            if any `{output}.*` file exists. The job logs to `{output}.log`; \
                            `{output}.cmd.sh` replays it.",
            "inputSchema": {"type": "object", "required": ["command", "flags"], "properties": {
                "command": {"type": "string", "description": "A command from `commands`"},
                "flags": {"type": "object", "description": "Long flag names without dashes, e.g. \
                    {\"bed-prefix\": \"data/geno\", \"output\": \"out/fit1\", \"num-components\": 5}; \
                    a switch is true; a list repeats the flag; null leaves it out"},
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
        json!({
            "name": "batch_submit",
            "description": "Fan a command out as tasks in a run folder, on Slurm (job arrays) or \
                            locally: `shards` splits a fit and merges it; `tasks` runs a grid. \
                            Every task is checked with fqtl's parser first, and no output is \
                            overwritten. The run outlives this server; returns its status.",
            "inputSchema": {"type": "object", "required": ["command", "executor"], "properties": submit},
        }),
        json!({
            "name": "batch_status",
            "description": format!(
                "A run's tasks by state (done, failed, running, pending, ending, lost, \
                 cancelled), the failed and lost ones' exit and log tails (slurm_log_tail: \
                 Slurm's own, which tells of a memory limit), and the merge's state; every \
                 run under fqtl-runs/ if none is named. A Slurm task found gone from the queue \
                 without a visible exit record is ending for {} s (a shared file system can \
                 show it late), then lost.",
                crate::cluster::ENDING_GRACE_SECS
            ),
            "inputSchema": {"type": "object", "properties": {
                "run": run,
                "runs_dir": runs_dir,
            }},
            "annotations": read_only,
        }),
        json!({
            "name": "batch_resubmit",
            "description": "Run again every task of a run that did not finish (earlier attempts \
                            are kept), optionally with more time, memory or threads. Refused while \
                            tasks are queued or running, or if their inputs changed.",
            "inputSchema": {"type": "object", "required": ["run"], "properties": resubmit},
        }),
        json!({
            "name": "batch_cancel",
            "description": "Cancel a run: its own Slurm job arrays (by id), or its local runner.",
            "inputSchema": {"type": "object", "required": ["run"], "properties": {
                "run": run, "runs_dir": runs_dir,
            }},
            "annotations": {"destructiveHint": true},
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
        "job_start" => {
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
        "batch_submit" => {
            let keys = [&SubmitRequest::KEYS[..], &ResourceParams::KEYS[..]].concat();
            cluster::check_keys(args, &keys, "batch_submit")?;
            cluster::submit(serde_json::from_value(args.clone())?)
        }
        "batch_status" => {
            cluster::check_keys(args, &RunRef::KEYS, "batch_status")?;
            let at: RunRef = serde_json::from_value(args.clone())?;
            match at.run {
                Some(_) => cluster::status(&at.find()?),
                None => cluster::list(Path::new(at.runs_dir())),
            }
        }
        "batch_resubmit" => {
            let keys = [&RunRef::KEYS[..], &ResourceParams::KEYS[..]].concat();
            cluster::check_keys(args, &keys, "batch_resubmit")?;
            cluster::resubmit(serde_json::from_value::<ResubmitRequest>(args.clone())?)
        }
        "batch_cancel" => {
            cluster::check_keys(args, &RunRef::KEYS, "batch_cancel")?;
            cluster::cancel(&serde_json::from_value::<RunRef>(args.clone())?.find()?)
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
            let flag = flag_name(a)?;
            let switch = is_switch(a);
            let mut f = json!({
                "flag": flag,
                "help": a.get_help().map(|h| h.to_string()),
                "switch": switch,
                "required": a.is_required_set(),
            });
            if a.is_positional() {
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
    let flags = match &args["flags"] {
        Value::Object(flags) => flags.clone(),
        Value::Null => Map::new(),
        _ => bail!("`flags` must be an object of flag names to values"),
    };
    let (argv, parsed) = check_command(command, &flags)?;
    // the command's own idea of its output prefix
    let out = parsed.output().context("this command writes no outputs")?;
    ensure_no_outputs(&out)?;
    server.jobs.start(command, &argv, &out)
}

/// `fqtl <command>` with `flags`, checked by fqtl's own parser: the argv
/// after the command, and the parsed command.
pub fn check_command(
    command: &str,
    flags: &Map<String, Value>,
) -> Result<(Vec<String>, crate::Commands)> {
    let cli = crate::Cli::command();
    // a command takes fqtl's own flags too (--verbose)
    let known = runnable(&cli, command)?
        .get_arguments()
        .chain(cli.get_arguments());
    let argv = flags_to_argv(&known.collect::<Vec<_>>(), flags)?;
    let parsed = parse_argv(&[[command.to_owned()].as_slice(), &argv].concat())?;
    Ok((argv, parsed))
}

/// A command line (after `fqtl`) parsed by fqtl's own parser.
pub fn parse_argv(argv: &[String]) -> Result<crate::Commands> {
    let render = |e: clap::Error| anyhow::anyhow!("{}", e.render());
    let matches = crate::Cli::command()
        .try_get_matches_from(std::iter::once("fqtl".to_owned()).chain(argv.iter().cloned()))
        .map_err(render)?;
    Ok(crate::Cli::from_arg_matches(&matches)
        .map_err(render)?
        .commands)
}

/// What a call names an argument: a positional one by its id, a flag by its
/// long name (none without).
fn flag_name(arg: &clap::Arg) -> Option<&str> {
    if arg.is_positional() {
        Some(arg.get_id().as_str())
    } else {
        arg.get_long()
    }
}

/// Whether a flag takes no value: given, it is on.
fn is_switch(arg: &clap::Arg) -> bool {
    matches!(arg.get_action(), ArgAction::SetTrue | ArgAction::SetFalse)
}

/// `flags` as long options, of the `known` ones: `{"a": 1}` → `--a=1`, a list
/// → the flag once per item, null → nothing. A switch is given if true; any
/// other flag takes true or false as its value, like `--a=false`. The values
/// of positional arguments come last, after `--`. An unknown name is given
/// whatever its value, so the parser refuses it.
fn flags_to_argv(known: &[&clap::Arg], flags: &Map<String, Value>) -> Result<Vec<String>> {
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
            Value::Null => vec![],
            Value::Array(items) => items.iter().map(scalar).collect::<Result<_>>()?,
            v => vec![scalar(v)?],
        };
        let arg = known.iter().find(|a| flag_name(a) == Some(name));
        match (arg, value) {
            (Some(a), _) if a.is_positional() => trailing.extend(values),
            (None, _) => argv.push(format!("--{name}")),
            (Some(a), Value::Bool(on)) if is_switch(a) => {
                argv.extend(on.then(|| format!("--{name}")));
            }
            _ => argv.extend(values.into_iter().map(|v| format!("--{name}={v}"))),
        }
    }
    if !trailing.is_empty() {
        argv.push("--".into());
        argv.extend(trailing);
    }
    Ok(argv)
}
