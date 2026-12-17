//! `fqtl task` (hidden): the wrapper every task runs in, and the local
//! runner that plays Slurm's part on one machine.
//!
//! The wrapper runs the task's command and always records how it ended in
//! `exit.json`: `finished` if it exited 0 and its `{output}.parameters.json`
//! was written, which a command does last.

use super::run::{now, write_json, RunDir, RunSpec, TaskSpec};
use anyhow::{bail, ensure, Context, Result};
use fqtl_rs::io::results::{output_path, PARAMETERS_FILE};
use fqtl_rs::progress::Progress;
use serde_json::json;
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// How long a task's upstream `exit.json` may take to show up on a slow
/// shared file system.
const UPSTREAM_WAIT: Duration = Duration::from_secs(60);
/// Between SIGTERM and SIGKILL when a task is stopped.
const GRACE: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(200);

#[derive(clap::Args, serde::Serialize)]
pub struct TaskArgs {
    #[arg(long, help = "The run folder")]
    pub run: std::path::PathBuf,
    #[arg(
        long,
        required_unless_present = "local",
        help = "Run this task (0-based) through the wrapper"
    )]
    pub index: Option<usize>,
    #[arg(
        long,
        conflicts_with = "index",
        help = "Run every task not yet ended, on this machine"
    )]
    pub local: bool,
}

pub fn run(args: &TaskArgs) -> Result<()> {
    let run = RunDir(std::path::absolute(&args.run)?);
    match args.index {
        Some(index) => wrap(&run, index),
        None => run_local(&run),
    }
}

/// Set by SIGTERM or SIGINT: Slurm's scancel and time limit, or a local cancel.
static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_stop(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn catch_stop_signals() {
    let handler = on_stop as extern "C" fn(libc::c_int) as *const () as libc::sighandler_t;
    // SAFETY: the handler only stores to an atomic, which is
    // async-signal-safe.
    unsafe {
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }
}

/// Run task `index` of the run and record how it ended.
fn wrap(run: &RunDir, index: usize) -> Result<()> {
    catch_stop_signals();
    let spec = run.spec()?;
    // where the run was submitted: the task's relative paths start there
    std::env::set_current_dir(&spec.cwd)
        .with_context(|| format!("entering the run's folder {}", spec.cwd.display()))?;
    let task = spec
        .tasks
        .get(index)
        .with_context(|| format!("the run has {} tasks, not {}", spec.tasks.len(), index + 1))?;
    let earlier = run.task_files(index);
    if earlier.finished() {
        log::info!("task {index} already finished");
        return Ok(());
    }
    // Slurm runs the task again
    if std::env::var("SLURM_RESTART_COUNT").is_ok_and(|n| n != "0") {
        run.retire_attempt(index)?;
    } else {
        ensure!(
            earlier.exit.is_none(),
            "task {index} already ran (resubmit moves an attempt aside before it runs again)"
        );
    }
    std::fs::create_dir_all(run.task_dir(index))?;
    let node = hostname();
    let slurm_job = std::env::var("SLURM_ARRAY_JOB_ID")
        .or_else(|_| std::env::var("SLURM_JOB_ID"))
        .ok();
    write_json(
        &run.task_file(index, "started.json"),
        &json!({"node": node, "pid": std::process::id(), "time": now(),
                "slurm_job_id": slurm_job,
                "slurm_array_task_id": std::env::var("SLURM_ARRAY_TASK_ID").ok()}),
    )?;
    let started = Instant::now();
    let record = |ended: serde_json::Value| -> Result<()> {
        let mut exit = json!({"node": node, "slurm_job_id": slurm_job, "time": now(),
                              "wall_secs": round1(started.elapsed().as_secs_f64())});
        exit.as_object_mut()
            .unwrap()
            .extend(ended.as_object().cloned().unwrap_or_default());
        write_json(&run.task_file(index, "exit.json"), &exit)
    };

    if let Some(why) = not_runnable(run, task)? {
        record(json!({"exit_code": null, "skipped": why}))?;
        bail!("task {index} not run: {why}");
    }
    let (status, timed_out) = match run_command(run, &spec, task, index, started) {
        Ok(ended) => ended,
        Err(e) => {
            record(json!({"exit_code": null, "error": format!("{e:#}")}))?;
            return Err(e);
        }
    };
    // the command may have ended of the same signal before the wrapper saw it
    let stopped = STOP.load(Ordering::SeqCst) && !timed_out;
    let finished = status.success()
        && std::fs::metadata(output_path(&task.output, PARAMETERS_FILE)).is_ok_and(|m| m.len() > 0);
    let usage = child_usage();
    record(json!({
        "exit_code": status.code(),
        "signal": status.signal(),
        "timed_out": timed_out,
        "stopped": stopped,
        "finished": finished,
        "user_secs": usage.0, "system_secs": usage.1, "max_rss_mb": usage.2,
    }))?;
    ensure!(finished, "task {index} did not finish: {status}");
    Ok(())
}

/// Why the task must not run, if it must not: a task it needs did not
/// finish, or (for a task needing none) its inputs or fqtl's version are no
/// longer what they were when the run was submitted. A task that needs
/// others reads their outputs, which are new.
fn not_runnable(run: &RunDir, task: &TaskSpec) -> Result<Option<String>> {
    if let Some(&j) = task.needs.iter().find(|&&j| !upstream_finished(run, j)) {
        return Ok(Some(format!("task {j} did not finish")));
    }
    if task.needs.is_empty() {
        // this is the run's binary, in the run's folder: what the task would compute
        let key = crate::mcp::parse_argv(&task.argv)?.run_key()?;
        if key != task.run_key {
            return Ok(Some(format!(
                "its inputs changed since the run was submitted (run key {} → {key}): \
                 submit a new run",
                task.run_key
            )));
        }
    }
    Ok(None)
}

/// Run the task's command until it ends, is stopped, or runs out of time:
/// its exit status, and whether it ran out of time.
fn run_command(
    run: &RunDir,
    spec: &RunSpec,
    task: &TaskSpec,
    index: usize,
    started: Instant,
) -> Result<(std::process::ExitStatus, bool)> {
    let log = std::fs::File::create(run.task_file(index, "log"))?;
    let mut command = Command::new(run.bin());
    command
        .args(&task.argv)
        .env("RUST_LOG", "info")
        .env("RAYON_NUM_THREADS", spec.resources.threads.to_string())
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    end_with_parent(&mut command);
    let mut child = command
        .spawn()
        .with_context(|| format!("starting {}", run.bin().display()))?;
    let timeout = Duration::try_from_secs_f64(spec.resources.time_mins.max(0.0) * 60.0)
        .unwrap_or(Duration::MAX);
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok((status, false));
        }
        if STOP.load(Ordering::SeqCst) {
            return Ok((stop(&mut child)?, false));
        }
        if started.elapsed() > timeout {
            return Ok((stop(&mut child)?, true));
        }
        std::thread::sleep(POLL);
    }
}

/// Whether task `j` finished. Its `exit.json` gets a minute to show up on a
/// shared file system, looked for in a fresh listing of its folder.
fn upstream_finished(run: &RunDir, j: usize) -> bool {
    let start = Instant::now();
    loop {
        let mut files = run.task_files(j);
        run.look_for_exit(j, &mut files);
        if files.exit.is_some() {
            return files.finished();
        }
        if start.elapsed() > UPSTREAM_WAIT {
            return false;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// SIGTERM, then SIGKILL after the grace period; the exit status.
fn stop(child: &mut Child) -> Result<std::process::ExitStatus> {
    let pid = child.id() as libc::pid_t;
    // SAFETY: kill(2) on our own child's pid touches no memory of ours.
    unsafe { libc::kill(pid, libc::SIGTERM) };
    let deadline = Instant::now() + GRACE;
    while Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        std::thread::sleep(POLL);
    }
    child.kill()?;
    Ok(child.wait()?)
}

/// The waited-for children's CPU seconds (user, system) and peak memory (MB).
fn child_usage() -> (f64, f64, f64) {
    // SAFETY: getrusage(2) fills the struct we hand it.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_CHILDREN, &mut usage);
        usage
    };
    let secs = |t: libc::timeval| round1(t.tv_sec as f64 + t.tv_usec as f64 / 1e6);
    // ru_maxrss is in KiB on Linux, bytes on macOS
    let kib = if cfg!(target_os = "macos") {
        usage.ru_maxrss as f64 / 1024.0
    } else {
        usage.ru_maxrss as f64
    };
    (
        secs(usage.ru_utime),
        secs(usage.ru_stime),
        round1(kib / 1024.0),
    )
}

/// Seconds to a tenth, as status replies give them.
pub fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: gethostname(2) writes at most buf.len() bytes into buf.
    let ok = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } == 0;
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    if ok {
        String::from_utf8_lossy(&buf[..end]).into_owned()
    } else {
        String::new()
    }
}

/// The command dies with this process, however this process dies: a task
/// with its wrapper, a job with the MCP server.
#[cfg(target_os = "linux")]
pub fn end_with_parent(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    let parent = std::process::id() as libc::pid_t;
    // SAFETY: the hook runs in the forked child before exec and calls only
    // prctl(2) and getppid(2), which are async-signal-safe; it allocates
    // nothing and touches no lock.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // the parent may have died before the prctl took effect
            if libc::getppid() != parent {
                return Err(std::io::Error::other("the parent process ended"));
            }
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
pub fn end_with_parent(_command: &mut Command) {}

/// Run every task of the run that has not ended, each through the wrapper,
/// as many at once as `max_running` allows (default: the cores over each
/// task's threads). A task starts once the tasks it needs have ended.
fn run_local(run: &RunDir) -> Result<()> {
    let spec = run.spec()?;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let max_running = spec
        .resources
        .max_running
        .unwrap_or(cores / spec.resources.threads.max(1))
        .max(1);
    let ended = |i: usize| run.task_file(i, "exit.json").exists();
    let mut todo: Vec<usize> = (0..spec.tasks.len()).filter(|&i| !ended(i)).collect();
    let mut running: Vec<(usize, Child)> = Vec::new();
    log::info!("running {} tasks, {max_running} at a time", todo.len());
    let progress = Progress::new("ran", todo.len(), "tasks");
    while !todo.is_empty() || !running.is_empty() {
        running.retain_mut(|(_, child)| {
            let alive = matches!(child.try_wait(), Ok(None));
            if !alive {
                progress.tick();
            }
            alive
        });
        while running.len() < max_running {
            let Some(pos) = todo
                .iter()
                .position(|&i| spec.tasks[i].needs.iter().all(|&j| ended(j)))
            else {
                break;
            };
            let i = todo.remove(pos);
            let child = Command::new(run.bin())
                .arg("task")
                .arg("--run")
                .arg(&run.0)
                .arg(format!("--index={i}"))
                .stdin(Stdio::null())
                .spawn()
                .with_context(|| format!("starting task {i}"))?;
            running.push((i, child));
        }
        // a wrapper that died before recording its end leaves its
        // dependents waiting for ever
        ensure!(
            !running.is_empty() || todo.is_empty(),
            "tasks {todo:?} wait on tasks that ended without a record"
        );
        std::thread::sleep(POLL);
    }
    Ok(())
}
