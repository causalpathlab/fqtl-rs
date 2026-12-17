//! Cluster runs: an fqtl command fanned out as tasks (the shards of a fit
//! and their merge, or a grid of commands), run as Slurm job arrays or as
//! background processes on this machine.
//!
//! A run lives in its own folder (see [`run`]) and outlives the MCP server
//! that submitted it: everything there is to know about it is on disk, and
//! the queue is asked only about tasks that have not recorded their end.

mod run;
mod slurm;
pub mod task;

use crate::mcp::check_command;
use anyhow::{bail, ensure, Context, Result};
use fqtl_rs::io::results::ensure_no_outputs;
use run::{task_state, Queued, Resources, RunSpec, TaskFiles, TaskSpec, TaskState};
pub use run::{Executor, RunDir, ENDING_GRACE_SECS};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Runs go here, under the server's working directory, unless a call says
/// otherwise.
pub const DEFAULT_RUNS_DIR: &str = "fqtl-runs";
/// Failed tasks whose log tails a status carries.
const FAILED_SHOWN: usize = 5;
const TAIL_LINES: usize = 10;
/// Unfinished tasks a status lists one by one.
const TASKS_SHOWN: usize = 50;
/// Bounds on what a task asks for: a year, and a petabyte.
const MAX_TIME_MINS: f64 = 525_600.0;
const MAX_MEM_GB: f64 = 1e6;

/// Whether `s` is a plain name, for a run's folder and its Slurm jobs:
/// letters, digits, `.`, `_` and `-`, not starting with `.`.
fn is_plain_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// What each task gets, as a call gives it; anything left out comes from
/// `~/.config/fqtl/slurm.json`, then from the defaults.
#[derive(Deserialize, serde::Serialize, Default, Clone, Debug)]
pub struct ResourceParams {
    pub threads: Option<usize>,
    pub mem_gb: Option<f64>,
    pub time_mins: Option<f64>,
    pub partition: Option<String>,
    pub account: Option<String>,
    pub prologue: Option<String>,
    pub max_running: Option<usize>,
}

impl ResourceParams {
    pub const KEYS: [&'static str; 7] = [
        "threads",
        "mem_gb",
        "time_mins",
        "partition",
        "account",
        "prologue",
        "max_running",
    ];

    /// These, with what they leave out taken from `base`.
    fn over(self, base: ResourceParams) -> ResourceParams {
        ResourceParams {
            threads: self.threads.or(base.threads),
            mem_gb: self.mem_gb.or(base.mem_gb),
            time_mins: self.time_mins.or(base.time_mins),
            partition: self.partition.or(base.partition),
            account: self.account.or(base.account),
            prologue: self.prologue.or(base.prologue),
            max_running: self.max_running.or(base.max_running),
        }
    }

    fn resolve(self) -> Result<Resources> {
        let r = Resources {
            threads: self.threads.unwrap_or(1),
            mem_gb: self.mem_gb.unwrap_or(4.0),
            time_mins: self.time_mins.unwrap_or(60.0),
            partition: self.partition,
            account: self.account,
            prologue: self.prologue,
            max_running: self.max_running,
        };
        ensure!(r.threads >= 1, "threads must be at least 1");
        ensure!(r.mem_gb > 0.0, "mem_gb must be positive");
        ensure!(
            r.mem_gb.is_finite() && r.mem_gb <= MAX_MEM_GB,
            "mem_gb must be at most {MAX_MEM_GB}"
        );
        ensure!(r.time_mins > 0.0, "time_mins must be positive");
        ensure!(
            r.time_mins <= MAX_TIME_MINS,
            "time_mins must be at most {MAX_TIME_MINS} (a year)"
        );
        ensure!(r.max_running != Some(0), "max_running must be at least 1");
        Ok(r)
    }
}

/// The user's defaults, from `$XDG_CONFIG_HOME/fqtl/slurm.json` (or
/// `~/.config/...`): any of [`ResourceParams::KEYS`].
fn config_defaults() -> Result<ResourceParams> {
    let dir = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config")));
    let Some(path) = dir.map(|d| d.join("fqtl/slurm.json")) else {
        return Ok(ResourceParams::default());
    };
    if !path.exists() {
        return Ok(ResourceParams::default());
    }
    let value: Value = run::read_json(&path)?;
    check_keys(&value, &ResourceParams::KEYS, &path.to_string_lossy())?;
    serde_json::from_value(value).with_context(|| format!("reading {}", path.display()))
}

/// Refuse keys of `value` that are not in `known`.
pub fn check_keys(value: &Value, known: &[&str], what: &str) -> Result<()> {
    if let Some(map) = value.as_object() {
        let unknown: Vec<&String> = map
            .keys()
            .filter(|k| !known.contains(&k.as_str()))
            .collect();
        ensure!(
            unknown.is_empty(),
            "{what}: unknown keys {unknown:?}; known: {}",
            known.join(", ")
        );
    }
    Ok(())
}

/// A `batch_submit` call.
#[derive(Deserialize)]
pub struct SubmitRequest {
    pub command: String,
    #[serde(default)]
    pub flags: Map<String, Value>,
    pub shards: Option<usize>,
    pub tasks: Option<Vec<Map<String, Value>>>,
    pub executor: Executor,
    pub name: Option<String>,
    pub runs_dir: Option<PathBuf>,
    #[serde(flatten)]
    pub resources: ResourceParams,
}

impl SubmitRequest {
    pub const KEYS: [&'static str; 7] = [
        "command", "flags", "shards", "tasks", "executor", "name", "runs_dir",
    ];
}

/// Make the run folder and submit its tasks; the run's status.
pub fn submit(req: SubmitRequest) -> Result<Value> {
    let resources = req.resources.clone().over(config_defaults()?).resolve()?;
    let (tasks, default_name) = build_tasks(&req)?;
    let mut outputs = HashSet::new();
    for t in &tasks {
        ensure!(
            outputs.insert(std::path::absolute(&t.output)?),
            "two tasks write to the output prefix {}",
            t.output
        );
        ensure_no_outputs(&t.output)?;
    }
    let name = match req.name.or(default_name) {
        Some(n) => n,
        None => bail!("name the run (`name`): it has no single output prefix to name it after"),
    };
    ensure!(
        is_plain_name(&name),
        "a run's name takes letters, digits, '.', '_' and '-' (not first '.'), not {name:?}"
    );
    let cwd = std::env::current_dir().context("finding the working directory")?;
    let runs_dir = std::path::absolute(
        cwd.join(req.runs_dir.as_deref().unwrap_or(DEFAULT_RUNS_DIR.as_ref())),
    )?;
    // Slurm reads '%' in a log's path as a pattern
    ensure!(
        !runs_dir.to_string_lossy().contains('%'),
        "the runs folder {} has a '%' in its path: give another `runs_dir`",
        runs_dir.display()
    );
    std::fs::create_dir_all(&runs_dir)
        .with_context(|| format!("creating {}", runs_dir.display()))?;
    let dir = runs_dir.join(&name);
    std::fs::create_dir(&dir).with_context(|| {
        format!(
            "creating {} (a run of that name exists? name another)",
            dir.display()
        )
    })?;
    let run = RunDir(dir.clone());
    let spec = RunSpec {
        name,
        version: env!("CARGO_PKG_VERSION").into(),
        created: run::now(),
        cwd,
        executor: req.executor,
        resources,
        tasks,
    };
    let all: Vec<usize> = (0..spec.tasks.len()).collect();
    let made = prepare(&run, &spec).and_then(|()| start(&run, &spec, &all));
    if let Err(e) = made {
        // leave no folder to block a retry, unless Slurm has some of the run
        if !e.is::<slurm::AtLarge>() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        return Err(e);
    }
    status(&run)
}

/// The run's tasks from the call, and the name the run would take by default.
fn build_tasks(req: &SubmitRequest) -> Result<(Vec<TaskSpec>, Option<String>)> {
    // `key`: the task's run key, if known (the shards of a fit share one)
    let task = |command: &str, flags: &Map<String, Value>, needs: Vec<usize>, key: Option<&str>| {
        let (argv, parsed) = check_command(command, flags)?;
        let output = parsed
            .output()
            .with_context(|| format!("{command} writes no outputs"))?;
        let run_key = match key {
            Some(k) => k.to_owned(),
            None => parsed.run_key()?,
        };
        Ok::<_, anyhow::Error>(TaskSpec {
            argv: std::iter::once(command.to_owned()).chain(argv).collect(),
            output,
            run_key,
            needs,
        })
    };
    let name_of = |out: &str| {
        Path::new(out)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
    };
    match (req.shards, &req.tasks) {
        (Some(_), Some(_)) => bail!("give `shards` or `tasks`, not both"),
        (Some(n), None) => {
            ensure!(n >= 2, "shards must be 2 or more");
            // the whole run's flags must parse; its output is the merge's
            let whole = task(&req.command, &req.flags, vec![], None)?;
            let mut tasks = Vec::with_capacity(n + 1);
            for i in 1..=n {
                let mut flags = req.flags.clone();
                flags.insert("shard".into(), format!("{i}/{n}").into());
                tasks.push(
                    task(&req.command, &flags, vec![], Some(&whole.run_key))
                        .with_context(|| format!("{} does not take --shard", req.command))?,
                );
            }
            let prefixes: Vec<Value> = tasks.iter().map(|t| t.output.clone().into()).collect();
            let merge = Map::from_iter([
                ("output".to_owned(), whole.output.clone().into()),
                ("shards".to_owned(), prefixes.into()),
            ]);
            tasks.push(task("merge", &merge, (0..n).collect(), None)?);
            Ok((tasks, name_of(&whole.output)))
        }
        (None, Some(grid)) => {
            ensure!(!grid.is_empty(), "`tasks` is empty");
            let tasks = grid
                .iter()
                .enumerate()
                .map(|(i, own)| {
                    let mut flags = req.flags.clone();
                    flags.extend(own.clone());
                    task(&req.command, &flags, vec![], None).with_context(|| format!("task {i}"))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((tasks, None))
        }
        (None, None) => {
            let t = task(&req.command, &req.flags, vec![], None)?;
            let name = name_of(&t.output);
            Ok((vec![t], name))
        }
    }
}

/// Write the run folder: run.json, a copy of this binary (so a rebuild never
/// changes queued tasks), and the folders the tasks write to.
fn prepare(run: &RunDir, spec: &RunSpec) -> Result<()> {
    for d in ["bin", "logs", "tasks"] {
        std::fs::create_dir_all(run.path(d))?;
    }
    let exe = std::env::current_exe().context("finding fqtl's own binary")?;
    std::fs::copy(&exe, run.bin())
        .with_context(|| format!("copying {} into the run", exe.display()))?;
    run.write_spec(spec)?;
    run.event(
        "submit",
        &format!("{} tasks on {:?}", spec.tasks.len(), spec.executor),
    );
    Ok(())
}

/// Submit `tasks` (a subset of the run's) to the run's executor.
fn start(run: &RunDir, spec: &RunSpec, tasks: &[usize]) -> Result<()> {
    match spec.executor {
        Executor::Slurm => {
            let ids = slurm::submit(run, spec, &stages(spec, tasks))?;
            run.event("sbatch", &ids.join(","));
            Ok(())
        }
        Executor::Local => start_local(run),
    }
}

/// `tasks` in the order they can run: a stage holds the tasks whose needs
/// (among `tasks`) are all in earlier stages.
fn stages(spec: &RunSpec, tasks: &[usize]) -> Vec<Vec<usize>> {
    let chosen: HashSet<usize> = tasks.iter().copied().collect();
    let mut stage_of: HashMap<usize, usize> = HashMap::new();
    let mut stages: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    // a task's needs come before it
    for &i in tasks {
        let s = spec.tasks[i]
            .needs
            .iter()
            .filter(|j| chosen.contains(j))
            .map(|j| stage_of[j] + 1)
            .max()
            .unwrap_or(0);
        stage_of.insert(i, s);
        stages.entry(s).or_default().push(i);
    }
    stages.into_values().collect()
}

/// Start the local runner (`fqtl task --local`) in its own process group,
/// apart from the server so it outlives it.
fn start_local(run: &RunDir) -> Result<()> {
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(run.path("logs/local.log"))?;
    let mut child = Command::new(run.bin())
        .arg("task")
        .arg("--run")
        .arg(&run.0)
        .arg("--local")
        .env("RUST_LOG", "info")
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .process_group(0)
        .spawn()
        .context("starting the local runner")?;
    // its pid is how the run finds it (status, cancel): a runner that cannot
    // be found must not run
    if let Err(e) = run::write_json(&run.path("local.json"), &json!({"pid": child.id()})) {
        // SAFETY: kill(2) on the process group of the child just started
        // with process_group(0); touches no memory of ours.
        unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL) };
        let _ = child.wait();
        return Err(e.context("recording the local runner (it was stopped)"));
    }
    run.event("local", &format!("runner pid {}", child.id()));
    // reap it when it ends, while this server lives
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// The local runner's pid, if it is still running.
fn local_runner(run: &RunDir) -> Option<i32> {
    let pid = run::read_json::<Value>(&run.path("local.json")).ok()?["pid"].as_i64()? as i32;
    alive(pid, &run.0).then_some(pid)
}

/// Whether `pid` is a live runner of the run at `dir` (pids are reused).
#[cfg(target_os = "linux")]
fn alive(pid: i32, dir: &Path) -> bool {
    let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
        return false;
    };
    use std::os::unix::ffi::OsStrExt;
    let words: Vec<&[u8]> = cmdline.split(|&b| b == 0).collect();
    // as paths: `a/./b` and `a/b/` name `a/b`
    let names_dir = words
        .iter()
        .any(|w| Path::new(std::ffi::OsStr::from_bytes(w)) == dir);
    names_dir && words.contains(&&b"--local"[..])
        // a zombie keeps its /proc entry but not its state
        && !std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .is_ok_and(|s| s.rsplit(')').next().is_some_and(|r| r.trim_start().starts_with('Z')))
}

#[cfg(not(target_os = "linux"))]
fn alive(pid: i32, _dir: &Path) -> bool {
    // SAFETY: kill(2) with signal 0 only checks that the process exists.
    unsafe { libc::kill(pid, 0) == 0 }
}

/// What a run's own files and its executor say of every task.
struct States {
    states: Vec<TaskState>,
    files: Vec<TaskFiles>,
    /// The executor's details: its job ids, or the local runner's pid.
    executor: Map<String, Value>,
    cancelled: bool,
    /// The Slurm array element of each task.
    elements: HashMap<usize, String>,
}

/// Every task's state.
fn states(run: &RunDir, spec: &RunSpec) -> Result<States> {
    let cancelled = run.path("cancelled.json").exists();
    let mut files: Vec<TaskFiles> = (0..spec.tasks.len()).map(|i| run.task_files(i)).collect();
    let submissions = slurm::submissions(run)?;
    let elements = slurm::elements(&submissions);
    let (queued, executor): (Vec<Queued>, Value) = match spec.executor {
        Executor::Slurm => slurm_queue(run, &elements, &submissions, &mut files, cancelled),
        Executor::Local => {
            let pid = local_runner(run);
            let queued = files
                .iter()
                .map(|f| match (pid, f.started) {
                    _ if f.exit.is_some() => Queued::Gone,
                    (None, _) => Queued::Gone,
                    (Some(_), true) => Queued::Running,
                    (Some(_), false) => Queued::Pending,
                })
                .collect();
            (queued, json!({"local_runner": pid}))
        }
    };
    let states = files
        .iter()
        .zip(&queued)
        .map(|(f, &q)| task_state(f, q, cancelled))
        .collect();
    let Value::Object(executor) = executor else {
        unreachable!("built as an object")
    };
    Ok(States {
        states,
        files,
        executor,
        cancelled,
        elements,
    })
}

/// Where each task stands, in Slurm's queue or gone from it, and the job ids
/// asked about. A task gone without a visible `exit.json` (looked for again,
/// into `files`) is [`Queued::Ending`] for a while from when it was first
/// found so, which the run folder keeps from one status to the next.
fn slurm_queue(
    run: &RunDir,
    elements: &HashMap<usize, String>,
    submissions: &[slurm::Submission],
    files: &mut [TaskFiles],
    cancelled: bool,
) -> (Vec<Queued>, Value) {
    // a task that ended otherwise than finished may be queued to run again,
    // unless the run was cancelled
    let is_open: Vec<bool> = (files.iter())
        .map(|f| f.exit.is_none() || !f.finished() && !cancelled)
        .collect();
    let open: Vec<&slurm::Submission> = (submissions.iter())
        .filter(|s| s.tasks.iter().any(|&i| is_open[i]))
        .collect();
    let ids: Vec<&str> = open.iter().map(|s| s.job_id.as_str()).collect();
    let Some(queue) = slurm::queue(&open) else {
        let unknown = |&open: &bool| if open { Queued::Unknown } else { Queued::Gone };
        return (
            is_open.iter().map(unknown).collect(),
            json!({"slurm_jobs": ids, "queue": "squeue failed"}),
        );
    };
    let (now, before) = (run::now(), run.gone());
    let mut gone = BTreeMap::new();
    let queued = (files.iter_mut().enumerate())
        .map(|(i, files)| {
            if let Some(&queued) = queue.get(&i) {
                return queued;
            }
            // a cancelled run's tasks are cancelled however they ended
            if cancelled {
                return Queued::Gone;
            }
            run.look_for_exit(i, files);
            let Some(element) = elements.get(&i).filter(|_| !files.finished()) else {
                return Queued::Gone;
            };
            let since = match files.exit {
                Some(_) => run::ENDED,
                None => before.get(element).copied().unwrap_or(now),
            };
            gone.insert(element.clone(), since);
            if files.exit.is_none() && now.saturating_sub(since) < ENDING_GRACE_SECS {
                Queued::Ending
            } else {
                Queued::Gone
            }
        })
        .collect();
    if !cancelled && gone != before {
        if let Err(e) = run.write_gone(&gone) {
            log::warn!("recording the tasks gone from the queue: {e:#}");
        }
    }
    (queued, json!({"slurm_jobs": ids}))
}

/// Tasks by state.
fn counts(states: &[TaskState]) -> BTreeMap<&'static str, usize> {
    let mut counts = BTreeMap::new();
    for s in states {
        *counts.entry(s.as_str()).or_default() += 1;
    }
    counts
}

/// A run's state: counts of tasks by state, the unfinished ones, the end of
/// the logs of the failed and lost ones (Slurm's own tells of a memory limit
/// or a failed node), and the merge's state.
pub fn status(run: &RunDir) -> Result<Value> {
    let spec = run.spec()?;
    let s = states(run, &spec)?;
    let describe = |i: usize| {
        let mut t = json!({"task": i, "state": s.states[i].as_str(),
                           "output": spec.tasks[i].output});
        if let Some(exit) = &s.files[i].exit {
            for key in [
                "exit_code",
                "signal",
                "timed_out",
                "stopped",
                "skipped",
                "error",
                "wall_secs",
                "max_rss_mb",
                "node",
            ] {
                if !exit[key].is_null() && exit[key] != false {
                    t[key] = exit[key].clone();
                }
            }
        }
        t
    };
    let unfinished: Vec<Value> = (0..s.states.len())
        .filter(|&i| s.states[i] != TaskState::Done)
        .take(TASKS_SHOWN)
        .map(describe)
        .collect();
    let failed: Vec<Value> = (0..s.states.len())
        .filter(|&i| matches!(s.states[i], TaskState::Failed | TaskState::Lost))
        .take(FAILED_SHOWN)
        .map(|i| {
            let mut t = describe(i);
            t["log_tail"] = tail(&run.task_file(i, "log"), TAIL_LINES).into();
            if let Some(element) = s.elements.get(&i) {
                t["slurm_log_tail"] = tail(&slurm::log_path(run, element), TAIL_LINES).into();
            }
            t
        })
        .collect();
    let mut status = json!({
        "run": run.0,
        "name": spec.name,
        "executor": spec.executor,
        "created": spec.created,
        "num_tasks": spec.tasks.len(),
        "counts": counts(&s.states),
        "finished": s.states.iter().all(|s| *s == TaskState::Done),
        "resources": spec.resources,
        "unfinished": unfinished,
        "failed": failed,
    });
    status.as_object_mut().unwrap().extend(s.executor);
    // the merge is the task that waits on others
    if let Some(m) = spec.tasks.iter().position(|t| !t.needs.is_empty()) {
        status["merge"] = json!({"state": s.states[m].as_str(), "output": spec.tasks[m].output});
    }
    if s.cancelled {
        status["cancelled"] = true.into();
    }
    Ok(status)
}

/// Every run under `runs_dir`, newest first, with its task counts.
pub fn list(runs_dir: &Path) -> Result<Value> {
    let mut runs = Vec::new();
    if runs_dir.exists() {
        for entry in std::fs::read_dir(runs_dir)? {
            let dir = entry?.path();
            if !dir.join("run.json").exists() {
                continue;
            }
            let run = RunDir(dir);
            let summary = run.spec().and_then(|spec| {
                let s = states(&run, &spec)?;
                Ok(json!({
                    "run": run.0, "name": spec.name, "executor": spec.executor,
                    "created": spec.created, "counts": counts(&s.states),
                    "finished": s.states.iter().all(|s| *s == TaskState::Done),
                }))
            });
            runs.push(summary.unwrap_or_else(|e| json!({"run": run.0, "error": format!("{e:#}")})));
        }
    }
    runs.sort_by_key(|r| std::cmp::Reverse(r["created"].as_u64().unwrap_or(0)));
    Ok(json!({"runs_dir": runs_dir, "runs": runs}))
}

/// A run as status, resubmit and cancel name it: its folder, or its name
/// under `runs_dir` (default [`DEFAULT_RUNS_DIR`]).
#[derive(Deserialize, Default)]
pub struct RunRef {
    pub run: Option<String>,
    pub runs_dir: Option<String>,
}

impl RunRef {
    pub const KEYS: [&'static str; 2] = ["run", "runs_dir"];

    pub fn runs_dir(&self) -> &str {
        self.runs_dir.as_deref().unwrap_or(DEFAULT_RUNS_DIR)
    }

    /// The run's folder.
    pub fn find(&self) -> Result<RunDir> {
        let run = self
            .run
            .as_deref()
            .context("`run` must be a run folder or name")?;
        let runs_dir = self.runs_dir();
        let candidates = [PathBuf::from(run), Path::new(runs_dir).join(run)];
        let dir = candidates
            .iter()
            .find(|d| d.join("run.json").exists())
            .with_context(|| format!("no run {run} (a run folder, or a name under {runs_dir}/)"))?;
        Ok(RunDir(std::path::absolute(dir)?))
    }
}

/// A `batch_resubmit` call: the run, and what to change in its resources.
#[derive(Deserialize)]
pub struct ResubmitRequest {
    #[serde(flatten)]
    pub run: RunRef,
    #[serde(flatten)]
    pub resources: ResourceParams,
}

/// Run again every task that did not finish, with the call's resources over
/// the run's (more time or memory after a timeout or an out-of-memory kill).
/// Refused while any task is queued or running, or may be. A task whose
/// inputs changed since the run was submitted refuses to run (see [`task`]).
pub fn resubmit(req: ResubmitRequest) -> Result<Value> {
    let run = req.run.find()?;
    let mut spec = run.spec()?;
    let states = states(&run, &spec)?.states;
    let busy: Vec<usize> = (0..states.len())
        .filter(|&i| {
            matches!(
                states[i],
                TaskState::Pending | TaskState::Running | TaskState::Ending | TaskState::Unknown
            )
        })
        .collect();
    ensure!(
        busy.is_empty(),
        "{} tasks are still queued, running or ending (e.g. task {}, {}): wait, or cancel \
         the run first",
        busy.len(),
        busy[0],
        states[busy[0]].as_str()
    );
    let rerun: Vec<usize> = (0..states.len())
        .filter(|&i| states[i] != TaskState::Done)
        .collect();
    ensure!(!rerun.is_empty(), "every task of the run finished");
    // the run's resources as a call would give them, under this call's
    let current: ResourceParams = serde_json::from_value(serde_json::to_value(&spec.resources)?)?;
    spec.resources = req.resources.over(current).resolve()?;
    run.write_spec(&spec)?;
    for &i in &rerun {
        run.retire_attempt(i)?;
    }
    if run.path("cancelled.json").exists() {
        std::fs::remove_file(run.path("cancelled.json"))?;
    }
    run.event("resubmit", &format!("{} tasks", rerun.len()));
    start(&run, &spec, &rerun)?;
    status(&run)
}

/// Cancel the run: its own Slurm arrays (by id), or the local runner's
/// process group. Tasks record that they were stopped.
pub fn cancel(run: &RunDir) -> Result<Value> {
    let spec = run.spec()?;
    match spec.executor {
        Executor::Slurm => {
            let ids: Vec<String> = slurm::submissions(run)?
                .into_iter()
                .map(|s| s.job_id)
                .collect();
            slurm::scancel(&ids)?;
            run.event("scancel", &ids.join(","));
        }
        Executor::Local => {
            if let Some(pid) = local_runner(run) {
                // SAFETY: kill(2) on the runner's own process group (it was
                // started with process_group(0)); touches no memory of ours.
                unsafe { libc::kill(-pid, libc::SIGTERM) };
                run.event("cancel", &format!("runner pid {pid}"));
            }
        }
    }
    run::write_json(&run.path("cancelled.json"), &json!({"time": run::now()}))?;
    status(run)
}

/// The last `n` lines of a file (from its last 64 KiB): a log's end.
pub fn tail(path: &Path, n: usize) -> Vec<String> {
    let text = read_end(path, 1 << 16).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..]
        .iter()
        .map(|l| l.to_string())
        .collect()
}

/// The last `max` bytes of a file, as text.
fn read_end(path: &Path, max: u64) -> std::io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(max)))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// `s` quoted for sh.
pub fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_with_needs(needs: &[&[usize]]) -> RunSpec {
        RunSpec {
            name: "r".into(),
            version: "0".into(),
            created: 0,
            cwd: "/".into(),
            executor: Executor::Local,
            resources: ResourceParams::default().resolve().unwrap(),
            tasks: needs
                .iter()
                .map(|n| TaskSpec {
                    argv: vec![],
                    output: String::new(),
                    run_key: String::new(),
                    needs: n.to_vec(),
                })
                .collect(),
        }
    }

    #[test]
    fn the_merge_waits_in_a_later_stage_unless_its_shards_are_done() {
        let spec = spec_with_needs(&[&[], &[], &[], &[0, 1, 2]]);
        assert_eq!(stages(&spec, &[0, 1, 2, 3]), vec![vec![0, 1, 2], vec![3]]);
        // only shard 1 and the merge run again: still two stages
        assert_eq!(stages(&spec, &[1, 3]), vec![vec![1], vec![3]]);
        // the shards finished: the merge alone
        assert_eq!(stages(&spec, &[3]), vec![vec![3]]);
    }

    #[test]
    fn resources_come_from_the_call_then_the_config_then_the_defaults() {
        let call = ResourceParams {
            threads: Some(8),
            ..Default::default()
        };
        let config = ResourceParams {
            threads: Some(2),
            partition: Some("p".into()),
            ..Default::default()
        };
        let r = call.over(config).resolve().unwrap();
        assert_eq!(
            (r.threads, r.partition.as_deref(), r.mem_gb),
            (8, Some("p"), 4.0)
        );
        let zero = ResourceParams {
            max_running: Some(0),
            ..Default::default()
        };
        assert!(zero.resolve().is_err());
        assert!(check_keys(
            &json!({"threads": 1, "memory": 2}),
            &ResourceParams::KEYS,
            "x"
        )
        .is_err());
    }

    #[test]
    fn shell_quote_survives_quotes() {
        assert_eq!(shell_quote("a'b c"), r"'a'\''b c'");
    }

    #[test]
    fn odd_run_names_and_unbounded_resources_are_refused() {
        for ok in ["fit", "chr22-susie_v1.2"] {
            assert!(is_plain_name(ok), "{ok}");
        }
        for bad in ["", ".hidden", "my run", "a/b", "a%j", "a\nb"] {
            assert!(!is_plain_name(bad), "{bad:?}");
        }
        let resolve = |r: ResourceParams| r.resolve().map(|_| ()).map_err(|e| e.to_string());
        assert!(resolve(ResourceParams {
            time_mins: Some(1e18),
            ..Default::default()
        })
        .unwrap_err()
        .contains("at most"));
        assert!(resolve(ResourceParams {
            mem_gb: Some(f64::INFINITY),
            ..Default::default()
        })
        .is_err());
    }
}
