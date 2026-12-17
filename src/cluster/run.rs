//! A run folder: what its tasks are, and the files that tell what became of
//! each.
//!
//! ```text
//! <run>/run.json             RunSpec: tasks (argv each), resources, executor
//!       bin/fqtl             the binary every task runs (copied at submit)
//!       events.tsv           submit, resubmit and cancel, with times
//!       gone.json            the unfinished tasks gone from Slurm's queue, since when
//!       local.json           the local runner's pid, written by the server that starts it
//!       logs/local.log       the local runner's log
//!       tasks/<i>/started.json, exit.json, log
//!       tasks/.attempts/<i>.<n>/   earlier attempts, moved aside by resubmit
//! ```
//!
//! The wrapper's files decide a task's fate, not the queue: `exit.json` is
//! written however the task's command ends, with `finished: true` only when
//! it exited 0 and finished its outputs. A task that did not finish runs
//! again if Slurm queues it again.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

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

    /// Look again for the `exit.json` that `files` (as [`RunDir::task_files`]
    /// read them) lacks, in a listing of the task's folder: a shared file
    /// system can answer a lookup from a stale cache, but lists a folder
    /// afresh.
    pub fn look_for_exit(&self, index: usize, files: &mut TaskFiles) {
        if files.exit.is_some() {
            return;
        }
        files.exit = std::fs::read_dir(self.task_dir(index))
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .find(|e| e.file_name() == "exit.json")
            .and_then(|e| read_json(&e.path()).ok());
    }

    /// The array elements (`<job>_<element>`) found gone from the Slurm queue
    /// though their task did not finish: when that was first seen (seconds
    /// since the epoch), or [`ENDED`] if its `exit.json` was.
    pub fn gone(&self) -> BTreeMap<String, u64> {
        read_json(&self.path("gone.json")).unwrap_or_default()
    }

    pub fn write_gone(&self, gone: &BTreeMap<String, u64>) -> Result<()> {
        write_json(&self.path("gone.json"), &serde_json::to_value(gone)?)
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

/// How long a task first found gone from the Slurm queue without a visible
/// `exit.json` is taken to be ending before it is called lost: a shared file
/// system can show a new file to another node a minute late.
pub const ENDING_GRACE_SECS: u64 = 120;
/// The time in [`RunDir::gone`] of an element known to have ended.
pub const ENDED: u64 = 0;

impl TaskFiles {
    /// It ended, exited 0 and finished its outputs.
    pub fn finished(&self) -> bool {
        self.exit.as_ref().is_some_and(|e| e["finished"] == true)
    }
}

/// What the executor says of a task.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Queued {
    Pending,
    Running,
    /// Neither the queue nor the local runner has it.
    Gone,
    /// First found gone from the Slurm queue within [`ENDING_GRACE_SECS`]:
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

/// A task's state: done if it finished; what the queue says while it has the
/// task (one that ended otherwise is there to run again, unless the run was
/// cancelled); else how it ended, if it left a record.
pub fn task_state(files: &TaskFiles, queued: Queued, cancelled: bool) -> TaskState {
    if files.finished() {
        return TaskState::Done;
    }
    match (&files.exit, queued) {
        (Some(exit), _) if cancelled && exit["stopped"] == true => TaskState::Cancelled,
        (Some(_), _) if cancelled => TaskState::Failed,
        (_, Queued::Pending) => TaskState::Pending,
        (_, Queued::Running) => TaskState::Running,
        (_, Queued::Unknown) => TaskState::Unknown,
        (Some(_), _) => TaskState::Failed,
        (None, _) if cancelled => TaskState::Cancelled,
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
    fn a_tasks_state_is_its_own_record_unless_it_runs_again() {
        use serde_json::json;
        use Queued::*;
        use TaskState as S;
        let ended = |exit: Value| TaskFiles {
            started: true,
            exit: Some(exit),
        };
        let none = TaskFiles::default();
        // a finished task is done whatever the queue says
        let done = ended(json!({"exit_code": 0, "finished": true}));
        assert_eq!(task_state(&done, Running, true), S::Done);
        // one that ended otherwise failed, unless it is queued to run again
        // (stopped: told to stop, by the run's cancel or else by Slurm)
        let failed = ended(json!({"exit_code": 1, "finished": false}));
        let stopped = ended(json!({"exit_code": null, "stopped": true}));
        for exit in [&failed, &stopped] {
            assert_eq!(task_state(exit, Pending, false), S::Pending);
            assert_eq!(task_state(exit, Running, false), S::Running);
            assert_eq!(task_state(exit, Gone, false), S::Failed);
            assert_eq!(task_state(exit, Unknown, false), S::Unknown);
        }
        // nothing of a cancelled run runs again
        assert_eq!(task_state(&failed, Running, true), S::Failed);
        assert_eq!(task_state(&stopped, Running, true), S::Cancelled);
        assert_eq!(task_state(&stopped, Gone, true), S::Cancelled);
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
    fn an_exit_record_is_found_in_a_listing() {
        let dir = tempfile::tempdir().unwrap();
        let run = RunDir(dir.path().to_owned());
        let mut files = TaskFiles::default();
        run.look_for_exit(0, &mut files); // no folder
        std::fs::create_dir_all(run.task_dir(0)).unwrap();
        run.look_for_exit(0, &mut files);
        assert!(files.exit.is_none());
        let exit = serde_json::json!({"finished": true});
        write_json(&run.task_file(0, "exit.json"), &exit).unwrap();
        run.look_for_exit(0, &mut files);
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
