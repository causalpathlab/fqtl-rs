//! A run folder: what its tasks are, and the files that tell what became of
//! each.
//!
//! ```text
//! <run>/run.json             RunSpec: tasks (argv each), resources, executor
//!       bin/fqtl             the binary every task runs (copied at submit)
//!       events.tsv           submit, resubmit and cancel, with times
//!       local.json           the local runner's pid, written by the server that starts it
//!       logs/local.log       the local runner's log
//!       tasks/<i>/started.json, exit.json, log
//!       tasks/.attempts/<i>.<n>/   earlier attempts, moved aside by resubmit
//! ```
//!
//! The wrapper's files decide a task's fate, not the queue: `exit.json` is
//! written however the task's command ends, with `finished: true` only when
//! it exited 0 and finished its outputs.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Where a run's tasks run.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Executor {
    /// Slurm job arrays, submitted with sbatch.
    Slurm,
    /// Background processes on this machine.
    Local,
}

/// What each task gets.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Resources {
    pub threads: usize,
    pub mem_gb: f64,
    /// The task is stopped after this long (Slurm's limit is 5 minutes more,
    /// so the wrapper can still record it).
    pub time_mins: f64,
    pub partition: Option<String>,
    pub account: Option<String>,
    /// Shell lines run before each task, e.g. `module load ...`.
    pub prologue: Option<String>,
    /// Tasks running at once; local default: the cores over `threads`.
    pub max_running: Option<usize>,
}

/// One task: an fqtl command line.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TaskSpec {
    /// The command and its arguments (after `fqtl`).
    pub argv: Vec<String>,
    /// The output prefix it writes.
    pub output: String,
    /// The command's run key when the run was submitted.
    pub run_key: String,
    /// Tasks that must finish first; this one starts once they all ended,
    /// and fails without running if any of them did not finish.
    #[serde(default)]
    pub needs: Vec<usize>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RunSpec {
    pub name: String,
    pub version: String,
    /// Seconds since the epoch.
    pub created: u64,
    /// Every task runs here, so relative paths mean what they meant at submit.
    pub cwd: PathBuf,
    pub executor: Executor,
    pub resources: Resources,
    pub tasks: Vec<TaskSpec>,
}

/// A run folder.
#[derive(Clone, Debug)]
pub struct RunDir(pub PathBuf);

impl RunDir {
    pub fn path(&self, file: &str) -> PathBuf {
        self.0.join(file)
    }

    pub fn spec(&self) -> Result<RunSpec> {
        read_json(&self.path("run.json"))
    }

    pub fn write_spec(&self, spec: &RunSpec) -> Result<()> {
        write_json(&self.path("run.json"), &serde_json::to_value(spec)?)
    }

    pub fn bin(&self) -> PathBuf {
        self.path("bin/fqtl")
    }

    pub fn task_dir(&self, index: usize) -> PathBuf {
        self.0.join("tasks").join(index.to_string())
    }

    pub fn task_file(&self, index: usize, file: &str) -> PathBuf {
        self.task_dir(index).join(file)
    }

    /// Append a line to `events.tsv`: time, event, detail. A record only:
    /// failing to write it fails nothing (with a warning).
    pub fn event(&self, event: &str, detail: &str) {
        let append = || -> std::io::Result<()> {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.path("events.tsv"))?;
            writeln!(f, "{}\t{event}\t{detail}", now())
        };
        if let Err(e) = append() {
            log::warn!("{}: recording {event} {detail}: {e}", self.0.display());
        }
    }

    /// Move task `index`'s files aside, to `tasks/.attempts/<index>.<n>`.
    pub fn retire_attempt(&self, index: usize) -> Result<()> {
        let from = self.task_dir(index);
        if !from.exists() {
            return Ok(());
        }
        let attempts = self.0.join("tasks/.attempts");
        std::fs::create_dir_all(&attempts)?;
        let to = (1..)
            .map(|n| attempts.join(format!("{index}.{n}")))
            .find(|p| !p.exists())
            .expect("a free attempt number");
        std::fs::rename(&from, &to)
            .with_context(|| format!("moving {} to {}", from.display(), to.display()))
    }

    /// What the task's own files say.
    pub fn task_files(&self, index: usize) -> TaskFiles {
        TaskFiles {
            started: self.task_file(index, "started.json").exists(),
            exit: read_json(&self.task_file(index, "exit.json")).ok(),
        }
    }

    /// A task gone from the queue (`files` as [`RunDir::task_files`] read
    /// them): if its `exit.json` was not seen, list its folder and read the
    /// file if the listing has it (a shared file system can answer a lookup
    /// from a stale cache, but lists a folder afresh). Still unseen, the task
    /// is [`Queued::Ending`] while its last write is within [`ENDING_GRACE`],
    /// and [`Queued::Gone`] after.
    pub fn recheck_gone(&self, index: usize, files: &mut TaskFiles) -> Queued {
        if files.exit.is_some() {
            return Queued::Gone;
        }
        let entries: Vec<std::fs::DirEntry> = std::fs::read_dir(self.task_dir(index))
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .collect();
        files.exit = entries
            .iter()
            .find(|e| e.file_name() == "exit.json")
            .and_then(|e| read_json(&e.path()).ok());
        // an mtime ahead of this host's clock counts as just now
        let quiet_for = entries
            .iter()
            .filter_map(|e| e.metadata().ok()?.modified().ok())
            .max()
            .map(|t| t.elapsed().unwrap_or_default());
        match quiet_for {
            Some(q) if files.exit.is_none() && q < ENDING_GRACE => Queued::Ending,
            _ => Queued::Gone,
        }
    }
}

/// A task's own record of itself.
#[derive(Default)]
pub struct TaskFiles {
    /// Its wrapper started.
    pub started: bool,
    /// How it ended, if it did.
    pub exit: Option<Value>,
}

/// How long a Slurm task gone from the queue without a visible `exit.json`
/// is taken to be ending, from its last write, before it is called lost: a
/// shared file system can show a new file to another node a minute late.
pub const ENDING_GRACE: Duration = Duration::from_secs(300);

impl TaskFiles {
    /// It ended, exited 0 and finished its outputs.
    pub fn finished(&self) -> bool {
        self.exit.as_ref().is_some_and(|e| e["finished"] == true)
    }
}

/// What the executor says of a task that has not ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Queued {
    Pending,
    Running,
    /// Neither the queue nor the local runner has it.
    Gone,
    /// Gone from the Slurm queue within [`ENDING_GRACE`] of its last write:
    /// its `exit.json` may not be visible here yet.
    Ending,
    /// The queue could not be asked.
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TaskState {
    Done,
    Failed,
    Running,
    Pending,
    Cancelled,
    /// Gone from the queue moments ago; its end is not visible yet.
    Ending,
    /// Not done, not ended and not queued (and not [`TaskState::Ending`]):
    /// its job vanished (a node failure, or the local runner was killed).
    Lost,
    Unknown,
}

impl TaskState {
    pub fn as_str(self) -> &'static str {
        match self {
            TaskState::Done => "done",
            TaskState::Failed => "failed",
            TaskState::Running => "running",
            TaskState::Ending => "ending",
            TaskState::Pending => "pending",
            TaskState::Cancelled => "cancelled",
            TaskState::Lost => "lost",
            TaskState::Unknown => "unknown",
        }
    }
}

/// A task's state: its own files first (stopped: the wrapper was told to
/// stop it), then the executor's word, then whether the run was cancelled.
pub fn task_state(files: &TaskFiles, queued: Queued, cancelled: bool) -> TaskState {
    match (&files.exit, queued) {
        _ if files.finished() => TaskState::Done,
        (Some(exit), _) if exit["stopped"] == true => TaskState::Cancelled,
        (Some(_), _) => TaskState::Failed,
        (None, Queued::Pending) => TaskState::Pending,
        (None, Queued::Running) => TaskState::Running,
        (None, Queued::Unknown) => TaskState::Unknown,
        (None, Queued::Gone | Queued::Ending) if cancelled => TaskState::Cancelled,
        (None, Queued::Ending) => TaskState::Ending,
        (None, Queued::Gone) => TaskState::Lost,
    }
}

pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

/// Write `value` to `path` whole or not at all: to a temporary file first,
/// renamed into place (a reader on a shared file system never sees half).
pub fn write_json(path: &Path, value: &Value) -> Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, serde_json::to_string(value)? + "\n")
        .with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))
}

/// Seconds since the epoch.
pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tasks_own_files_outrank_the_queue() {
        use serde_json::json;
        use Queued::*;
        use TaskState as S;
        let ended = |exit: Value| TaskFiles {
            started: true,
            exit: Some(exit),
        };
        let none = TaskFiles::default();
        // exit.json decides whatever the queue says
        let done = ended(json!({"exit_code": 0, "finished": true}));
        assert_eq!(task_state(&done, Running, true), S::Done);
        let failed = ended(json!({"exit_code": 0, "finished": false}));
        assert_eq!(task_state(&failed, Running, false), S::Failed);
        // stopped by scancel or a cancel, however the run was cancelled
        let stopped = ended(json!({"exit_code": null, "stopped": true}));
        assert_eq!(task_state(&stopped, Gone, false), S::Cancelled);
        assert_eq!(task_state(&none, Pending, false), S::Pending);
        assert_eq!(task_state(&none, Running, true), S::Running);
        assert_eq!(task_state(&none, Unknown, false), S::Unknown);
        // gone from the queue without a word of its own
        assert_eq!(task_state(&none, Gone, false), S::Lost);
        assert_eq!(task_state(&none, Gone, true), S::Cancelled);
        assert_eq!(task_state(&none, Ending, false), S::Ending);
        assert_eq!(task_state(&none, Ending, true), S::Cancelled);
    }

    #[test]
    fn a_task_gone_from_the_queue_is_ending_while_it_wrote_moments_ago() {
        let dir = tempfile::tempdir().unwrap();
        let run = RunDir(dir.path().to_owned());
        // never wrote a file: gone
        let mut files = TaskFiles::default();
        assert_eq!(run.recheck_gone(0, &mut files), Queued::Gone);
        // wrote its log just now, exit.json not seen: ending
        std::fs::create_dir_all(run.task_dir(0)).unwrap();
        std::fs::write(run.task_file(0, "log"), "x").unwrap();
        assert_eq!(run.recheck_gone(0, &mut files), Queued::Ending);
        // its exit.json is listed: read, and the state comes from it
        write_json(
            &run.task_file(0, "exit.json"),
            &serde_json::json!({"finished": true}),
        )
        .unwrap();
        assert_eq!(run.recheck_gone(0, &mut files), Queued::Gone);
        assert!(files.finished());
    }

    #[test]
    fn resubmit_moves_each_attempt_aside_under_a_new_number() {
        let dir = tempfile::tempdir().unwrap();
        let run = RunDir(dir.path().to_owned());
        for attempt in 1..=2 {
            std::fs::create_dir_all(run.task_dir(3)).unwrap();
            write_json(
                &run.task_file(3, "exit.json"),
                &serde_json::json!({"exit_code": attempt}),
            )
            .unwrap();
            run.retire_attempt(3).unwrap();
            assert!(!run.task_dir(3).exists());
        }
        let moved: Value = read_json(&dir.path().join("tasks/.attempts/3.2/exit.json")).unwrap();
        assert_eq!(moved["exit_code"], 2);
        // nothing to move is fine
        run.retire_attempt(9).unwrap();
    }
}
