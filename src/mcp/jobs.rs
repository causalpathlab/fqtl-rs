//! Background jobs: fqtl's own binary in its own process group, logging to
//! `{out}.log`.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a cancelled job gets between SIGTERM and SIGKILL.
const GRACE: Duration = Duration::from_secs(3);
/// Log lines a status carries.
const TAIL_LINES: usize = 20;

/// The jobs started by this server, by id.
#[derive(Default)]
pub struct Jobs {
    next: AtomicU64,
    spawner: Spawner,
    jobs: Mutex<BTreeMap<u64, Arc<Job>>>,
}

impl Jobs {
    /// Start `fqtl <command> <argv>` writing to the prefix `out`.
    pub fn start(&self, command: &str, argv: &[String], out: &str) -> Result<Arc<Job>> {
        let exe = std::env::current_exe().context("finding fqtl's own binary")?;
        fqtl_rs::io::text::mkdir_parent(out)
            .with_context(|| format!("creating the folder of {out}"))?;
        let id = self.next.fetch_add(1, Ordering::Relaxed) + 1;

        let log = PathBuf::from(format!("{out}.log"));
        let mut created = Vec::new();
        let child = prepare(id, &exe, command, argv, out, &log, &mut created)
            .and_then(|job| {
                self.spawner
                    .spawn(job)
                    .with_context(|| format!("starting {}", exe.display()))
            })
            .inspect_err(|_| {
                // nothing ran: leave no file that would block a retry
                for path in &created {
                    let _ = std::fs::remove_file(path);
                }
            })?;
        log::info!("job {id}: fqtl {command} -> {out}");

        let job = Arc::new(Job {
            id,
            pid: child.id(),
            command: command.to_owned(),
            out: out.to_owned(),
            log,
            started: Instant::now(),
            child: Mutex::new(child),
            finished: Mutex::new(None),
            cancel_requested: AtomicBool::new(false),
        });
        self.jobs.lock().unwrap().insert(id, Arc::clone(&job));
        Ok(job)
    }

    pub fn get(&self, id: u64) -> Result<Arc<Job>> {
        match self.jobs.lock().unwrap().get(&id) {
            Some(job) => Ok(Arc::clone(job)),
            None => bail!("no job {id}"),
        }
    }

    pub fn all(&self) -> Vec<Arc<Job>> {
        self.jobs.lock().unwrap().values().cloned().collect()
    }

    /// Stop every running job: SIGTERM, then SIGKILL after the grace period.
    pub fn shutdown(&self) {
        let running: Vec<Arc<Job>> = self
            .all()
            .into_iter()
            .filter(|j| j.poll().is_none())
            .collect();
        for job in &running {
            job.cancel_requested.store(true, Ordering::Relaxed);
            job.signal(libc::SIGTERM);
        }
        let deadline = Instant::now() + GRACE;
        while Instant::now() < deadline && running.iter().any(|j| j.poll().is_none()) {
            std::thread::sleep(Duration::from_millis(100));
        }
        for job in running.iter().filter(|j| j.poll().is_none()) {
            job.signal(libc::SIGKILL);
            // reap it, so it does not outlive the server as a zombie
            let _ = job.child.lock().unwrap().wait();
        }
    }
}

/// Write `{out}.cmd.sh` and open `{out}.log`, pushing each file it creates
/// to `created`; then the job's command, ready to start.
fn prepare(
    id: u64,
    exe: &Path,
    command: &str,
    argv: &[String],
    out: &str,
    log: &Path,
    created: &mut Vec<PathBuf>,
) -> Result<Command> {
    let replay = PathBuf::from(format!("{out}.cmd.sh"));
    let mut script = new_file(&replay)?;
    created.push(replay.clone());
    let cwd = std::env::current_dir().context("finding the working directory")?;
    let words: Vec<String> = [exe.to_string_lossy().as_ref(), command]
        .into_iter()
        .chain(argv.iter().map(String::as_str))
        .map(shell_quote)
        .collect();
    writeln!(
        script,
        "#!/bin/sh\n# job {id} of fqtl mcp\ncd {} || exit 1\nRUST_LOG=info exec {}",
        shell_quote(&cwd.to_string_lossy()),
        words.join(" ")
    )?;
    std::fs::set_permissions(&replay, std::fs::Permissions::from_mode(0o755))?;

    let log_file = new_file(log)?;
    created.push(log.to_owned());
    let mut child = Command::new(exe);
    child
        .arg(command)
        .args(argv)
        .env("RUST_LOG", "info")
        .stdin(Stdio::null())
        .stdout(log_file.try_clone()?)
        .stderr(log_file)
        .process_group(0);
    end_with_server(&mut child);
    Ok(child)
}

type SpawnRequest = (Command, mpsc::Sender<std::io::Result<Child>>);

/// Starts every job from one thread that lives as long as the server. Linux
/// sends the parent-death signal when the *thread* that started a child
/// ends, and tool calls run on short-lived threads.
struct Spawner(Mutex<mpsc::Sender<SpawnRequest>>);

impl Default for Spawner {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel::<SpawnRequest>();
        std::thread::spawn(move || {
            // ends when the jobs, and with them the sender, are dropped
            for (mut command, reply) in rx {
                let _ = reply.send(command.spawn());
            }
        });
        Self(Mutex::new(tx))
    }
}

impl Spawner {
    fn spawn(&self, command: Command) -> Result<Child> {
        let (tx, rx) = mpsc::channel();
        self.0
            .lock()
            .unwrap()
            .send((command, tx))
            .map_err(|_| anyhow::anyhow!("the job starter has stopped"))?;
        Ok(rx
            .recv()
            .map_err(|_| anyhow::anyhow!("the job starter has stopped"))??)
    }
}

/// Have the kernel send the job SIGTERM when the server dies, however it
/// dies (EOF, a signal, a hang-up, a crash): the job is in its own
/// process group, so nothing else would reach it.
#[cfg(target_os = "linux")]
fn end_with_server(command: &mut Command) {
    let server = std::process::id() as libc::pid_t;
    // SAFETY: the hook runs in the forked child before exec and calls only
    // prctl(2) and getppid(2), which are async-signal-safe; it allocates
    // nothing and touches no lock.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // the server may have died before the prctl took effect
            if libc::getppid() != server {
                return Err(std::io::Error::other("fqtl mcp ended"));
            }
            Ok(())
        });
    }
}

/// Elsewhere a job ends with the server only when the server ends normally.
#[cfg(not(target_os = "linux"))]
fn end_with_server(_command: &mut Command) {}

/// How a job ended, and after how long.
#[derive(Clone, Copy)]
struct Finish {
    code: Option<i32>,
    signal: Option<i32>,
    elapsed: Duration,
}

pub struct Job {
    id: u64,
    pid: u32,
    command: String,
    out: String,
    log: PathBuf,
    started: Instant,
    child: Mutex<Child>,
    finished: Mutex<Option<Finish>>,
    cancel_requested: AtomicBool,
}

impl Job {
    /// How it ended, or `None` while it runs.
    fn poll(&self) -> Option<Finish> {
        let mut finished = self.finished.lock().unwrap();
        if finished.is_none() {
            // an error here means the child is gone; report it as ended
            let status = self.child.lock().unwrap().try_wait();
            if !matches!(status, Ok(None)) {
                let s = status.ok().flatten();
                *finished = Some(Finish {
                    code: s.and_then(|s| s.code()),
                    signal: s.and_then(|s| s.signal()),
                    elapsed: self.started.elapsed(),
                });
            }
        }
        *finished
    }

    /// Send `signal` to the job's process group.
    fn signal(&self, signal: i32) {
        let pid = self.pid as libc::pid_t;
        // SAFETY: kill(2) with a negative pid signals that process group; it
        // touches no memory of ours. The group is the job's own (process_group(0)).
        unsafe {
            libc::kill(-pid, signal);
        }
    }

    /// Ask the job to stop: SIGTERM now, SIGKILL after the grace period if it
    /// is still running.
    pub fn cancel(self: &Arc<Self>) {
        if self.poll().is_some() {
            return;
        }
        self.cancel_requested.store(true, Ordering::Relaxed);
        self.signal(libc::SIGTERM);
        let job = Arc::clone(self);
        std::thread::spawn(move || {
            std::thread::sleep(GRACE);
            if job.poll().is_none() {
                job.signal(libc::SIGKILL);
            }
        });
    }

    /// Wait until the job ends, `timeout` passes or `cancelled` is set,
    /// calling `progress(last log line, seconds elapsed)` every few seconds;
    /// then its status.
    pub fn wait(
        &self,
        timeout: Duration,
        cancelled: &AtomicBool,
        progress: impl Fn(&str, f64),
    ) -> Value {
        let start = Instant::now();
        let mut reported = Instant::now();
        while self.poll().is_none()
            && start.elapsed() < timeout
            && !cancelled.load(Ordering::Relaxed)
        {
            if reported.elapsed() >= Duration::from_secs(5) {
                let tail = log_tail(&self.log, 1);
                progress(
                    tail.last().map_or("", String::as_str),
                    self.started.elapsed().as_secs_f64(),
                );
                reported = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        self.status()
    }

    pub fn status(&self) -> Value {
        let finished = self.poll();
        let cancelled = self.cancel_requested.load(Ordering::Relaxed);
        let state = match finished {
            None if cancelled => "cancelling",
            None => "running",
            Some(f) if f.code == Some(0) => "succeeded",
            Some(_) if cancelled => "cancelled",
            Some(_) => "failed",
        };
        let elapsed = finished.map_or(self.started.elapsed(), |f| f.elapsed);
        let mut status = json!({
            "job": self.id,
            "pid": self.pid,
            "command": self.command,
            "output": self.out,
            "state": state,
            "elapsed_secs": (elapsed.as_secs_f64() * 10.0).round() / 10.0,
            "log": self.log,
            "log_tail": log_tail(&self.log, TAIL_LINES),
        });
        if let Some(f) = finished {
            status["exit_code"] = f.code.into();
            status["signal"] = f.signal.into();
            status["outputs"] = output_files(&self.out).unwrap_or_default().into();
        }
        status
    }
}

/// The files of the run with prefix `out`: `{out}.*`, but not the files of
/// another run whose prefix starts with it (`{out}.v2.*` beside a
/// `{out}.v2.log`, `.cmd.sh` or `.parameters.json`).
pub fn output_files(out: &str) -> Result<Vec<String>> {
    let path = Path::new(out);
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let Some(base) = path.file_name().and_then(|b| b.to_str()) else {
        bail!("output '{out}' names no file");
    };
    if !dir.is_dir() {
        return Ok(vec![]);
    }
    let prefix = format!("{base}.");
    let names: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with(&prefix))
        .collect();
    // longer prefixes of other runs, each with its own `.`
    let others: Vec<String> = names
        .iter()
        .filter_map(|n| RUN_MARKERS.iter().find_map(|m| n.strip_suffix(m)))
        .filter(|p| *p != base)
        .map(|p| format!("{p}."))
        .collect();
    let mut files: Vec<String> = names
        .into_iter()
        .filter(|n| !others.iter().any(|o| n.starts_with(o.as_str())))
        .map(|n| dir.join(n).to_string_lossy().into_owned())
        .collect();
    files.sort();
    Ok(files)
}

/// Files every run started here or by fqtl itself leaves: they mark a prefix
/// as a run's.
const RUN_MARKERS: [&str; 3] = [".parameters.json", ".log", ".cmd.sh"];

/// The last `n` lines of the file at `path` (read from its last 64 KiB).
fn log_tail(path: &Path, n: usize) -> Vec<String> {
    let read = || -> std::io::Result<String> {
        let mut f = std::fs::File::open(path)?;
        let len = f.metadata()?.len();
        f.seek(SeekFrom::Start(len.saturating_sub(1 << 16)))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    };
    let text = read().unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..]
        .iter()
        .map(|l| l.to_string())
        .collect()
}

/// A new file at `path`; an error if it exists.
fn new_file(path: impl AsRef<Path>) -> Result<std::fs::File> {
    let path = path.as_ref();
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))
}

/// `s` quoted for sh.
fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}
