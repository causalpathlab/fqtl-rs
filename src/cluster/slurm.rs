//! Slurm: each stage of a run's tasks is one job array (split if it is
//! longer than the cluster allows), and a stage waits for the one before
//! with `afterany`. `sbatch`, `squeue` and `scancel` are found on PATH.

use super::run::{Queued, RunDir, RunSpec};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Slurm's own default for MaxArraySize, used when the cluster's is unknown.
const DEFAULT_MAX_ARRAY_SIZE: usize = 1001;
/// Minutes Slurm gives a task beyond its own timeout, so the wrapper can
/// stop it and record why.
const TIME_MARGIN_MINS: u64 = 5;

/// One sbatch call: a job array whose element `k` runs `tasks[k]`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Submission {
    pub job_id: String,
    pub tasks: Vec<usize>,
}

/// The job arrays of a run, in `slurm.json`.
pub fn submissions(run: &RunDir) -> Result<Vec<Submission>> {
    let path = run.path("slurm.json");
    if !path.exists() {
        return Ok(vec![]);
    }
    super::run::read_json(&path)
}

fn save_submissions(run: &RunDir, all: &[Submission]) -> Result<()> {
    super::run::write_json(&run.path("slurm.json"), &serde_json::to_value(all)?)
}

/// The context of a failed submission's error if some of its arrays could not
/// be cancelled: they may still run.
#[derive(Debug)]
pub struct AtLarge(String);

impl std::fmt::Display for AtLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Submit `stages` (task lists, each waiting for the one before) as job
/// arrays. All or nothing: if any sbatch fails, or an array cannot be
/// recorded, the arrays already submitted are cancelled ([`AtLarge`] if they
/// cannot be).
pub fn submit(run: &RunDir, spec: &RunSpec, stages: &[Vec<usize>]) -> Result<Vec<String>> {
    let mut saved = submissions(run)?;
    let before = saved.len();
    let submitted = submit_stages(run, spec, stages, &mut saved);
    let new: Vec<String> = saved.drain(before..).map(|s| s.job_id).collect();
    let Err(e) = submitted else {
        return Ok(new);
    };
    Err(match scancel(&new) {
        Ok(()) => e.context("submitting to Slurm (the arrays submitted were cancelled)"),
        Err(why) => e.context(AtLarge(format!(
            "submitting to Slurm (its arrays {} were submitted and could not be cancelled: \
             {why:#}; cancel the run {})",
            new.join(", "),
            run.0.display()
        ))),
    })
}

/// Each stage as job arrays after the stage before, appended to `saved` and
/// put on record one by one: the ids are how the run finds its arrays
/// (status, cancel), though this process die before the next.
fn submit_stages(
    run: &RunDir,
    spec: &RunSpec,
    stages: &[Vec<usize>],
    saved: &mut Vec<Submission>,
) -> Result<()> {
    let max_array = max_array_size();
    let mut after: Vec<String> = Vec::new();
    for stage in stages {
        let stage_start = saved.len();
        // a stage past MaxArraySize is several arrays running side by side:
        // they share its throttle
        let num_arrays = stage.len().div_ceil(max_array);
        let max_running = spec.resources.max_running.map(|m| (m / num_arrays).max(1));
        for chunk in stage.chunks(max_array) {
            let number = saved.len() + 1;
            let script = write_script(run, spec, number, chunk)?;
            let options = sbatch_options(run, spec, chunk.len(), max_running, &after);
            let job_id = sbatch(&script, &options)?;
            saved.push(Submission {
                job_id,
                tasks: chunk.to_vec(),
            });
            save_submissions(run, saved)?;
        }
        after = saved[stage_start..]
            .iter()
            .map(|s| s.job_id.clone())
            .collect();
    }
    Ok(())
}

/// Write `slurm/submit-<number>.sbatch` for the array running `tasks`, and
/// the task list it reads its index from.
fn write_script(run: &RunDir, spec: &RunSpec, number: usize, tasks: &[usize]) -> Result<PathBuf> {
    let dir = run.path("slurm");
    std::fs::create_dir_all(&dir)?;
    let list = dir.join(format!("submit-{number}.tasks"));
    let lines: Vec<String> = tasks.iter().map(usize::to_string).collect();
    std::fs::write(&list, lines.join("\n") + "\n")?;
    let script = dir.join(format!("submit-{number}.sbatch"));
    let prologue = spec.resources.prologue.as_deref();
    std::fs::write(&script, render_script(run, prologue, &list))?;
    Ok(script)
}

/// The sbatch options of an array of `count` tasks, waiting on the arrays
/// `after`: given to sbatch as arguments, so no value needs quoting.
fn sbatch_options(
    run: &RunDir,
    spec: &RunSpec,
    count: usize,
    max_running: Option<usize>,
    after: &[String],
) -> Vec<String> {
    let r = &spec.resources;
    let throttle = max_running.map_or(String::new(), |m| format!("%{m}"));
    let mut options = vec![
        "--parsable".to_owned(),
        format!("--job-name=fqtl-{}", spec.name),
        format!("--array=0-{}{throttle}", count - 1),
        format!("--cpus-per-task={}", r.threads),
        format!("--mem={}M", (r.mem_gb * 1024.0).ceil() as u64),
        format!("--time={}", r.time_mins.ceil() as u64 + TIME_MARGIN_MINS),
        format!("--output={}", log_path(run, "%A_%a").display()),
    ];
    for (flag, value) in [("partition", &r.partition), ("account", &r.account)] {
        if let Some(v) = value {
            options.push(format!("--{flag}={v}"));
        }
    }
    if !after.is_empty() {
        options.push(format!("--dependency=afterany:{}", after.join(":")));
    }
    options
}

/// Slurm's own log of an array element, `<job>_<element>`.
pub fn log_path(run: &RunDir, element: &str) -> PathBuf {
    run.path("logs").join(format!("slurm-{element}.out"))
}

/// The array element each task was last submitted as, `<job>_<element>`.
pub fn elements(subs: &[Submission]) -> HashMap<usize, String> {
    let of = |s: &Submission| -> Vec<(usize, String)> {
        (s.tasks.iter().enumerate())
            .map(|(k, &task)| (task, format!("{}_{k}", s.job_id)))
            .collect()
    };
    subs.iter().flat_map(of).collect()
}

/// The sbatch script: element `k` of the array runs the task on line `k + 1`
/// of `list`, through the wrapper, after the prologue.
fn render_script(run: &RunDir, prologue: Option<&str>, list: &Path) -> String {
    let q = |p: &Path| super::shell_quote(&p.to_string_lossy());
    let mut s = "#!/bin/sh\n".to_owned();
    if let Some(prologue) = prologue {
        s += prologue.trim_end();
        s += "\n";
    }
    s += &format!(
        "INDEX=$(sed -n \"$((SLURM_ARRAY_TASK_ID + 1))p\" {list})\n\
         exec {bin} task --run {run} --index \"$INDEX\"\n",
        list = q(list),
        bin = q(&run.bin()),
        run = q(&run.0),
    );
    s
}

fn sbatch(script: &Path, options: &[String]) -> Result<String> {
    let out = Command::new("sbatch")
        .args(options)
        .arg(script)
        .output()
        .context("running sbatch (is Slurm on PATH?)")?;
    ensure!(
        out.status.success(),
        "sbatch {} {}: {}",
        options.join(" "),
        script.display(),
        String::from_utf8_lossy(&out.stderr).trim()
    );
    // `<id>` or `<id>;<cluster>`
    let text = String::from_utf8_lossy(&out.stdout);
    let id = text.trim().split(';').next().unwrap_or_default();
    ensure!(
        !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()),
        "sbatch gave no job id: {text}"
    );
    Ok(id.to_owned())
}

/// The most elements one array can have: MaxArraySize from `scontrol show
/// config` (indices run from 0 to one below it).
fn max_array_size() -> usize {
    let out = Command::new("scontrol").args(["show", "config"]).output();
    let text = out
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    parse_max_array_size(&text).unwrap_or(DEFAULT_MAX_ARRAY_SIZE)
}

fn parse_max_array_size(config: &str) -> Option<usize> {
    config.lines().find_map(|l| {
        let (key, value) = l.split_once('=')?;
        (key.trim() == "MaxArraySize")
            .then(|| value.trim().parse().ok())
            .flatten()
            .filter(|&n: &usize| n > 0)
    })
}

/// Where each queued task of the run's arrays stands, by task index; `None`
/// if squeue failed.
pub fn queue(subs: &[&Submission]) -> Option<HashMap<usize, Queued>> {
    if subs.is_empty() {
        return Some(HashMap::new());
    }
    let ids: Vec<&str> = subs.iter().map(|s| s.job_id.as_str()).collect();
    let out = Command::new("squeue")
        .args(["-h", "-r", "-o", "%i %t", "-j", &ids.join(",")])
        .output()
        .ok()?;
    if !out.status.success() {
        // every array has left the queue (and its ids are forgotten)
        let err = String::from_utf8_lossy(&out.stderr);
        return err.contains("Invalid job id").then(HashMap::new);
    }
    Some(parse_squeue(&String::from_utf8_lossy(&out.stdout), subs))
}

/// `squeue -h -r -o '%i %t'` lines (`<job>_<element> <state>`) as task states.
fn parse_squeue(text: &str, subs: &[&Submission]) -> HashMap<usize, Queued> {
    let by_job: HashMap<&str, &Submission> = subs.iter().map(|&s| (s.job_id.as_str(), s)).collect();
    let mut queued = HashMap::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let (Some(id), Some(state)) = (words.next(), words.next()) else {
            continue;
        };
        let Some((job, element)) = id.split_once('_') else {
            continue;
        };
        let (Some(sub), Ok(element)) = (by_job.get(job), element.parse::<usize>()) else {
            continue;
        };
        if let Some(&task) = sub.tasks.get(element) {
            let q = match state {
                // the others: stopped, to run again
                "PD" | "CF" | "RQ" | "RF" | "RH" | "SE" => Queued::Pending,
                _ => Queued::Running,
            };
            queued.insert(task, q);
        }
    }
    queued
}

/// Cancel the job arrays `ids` (by id, never by name).
pub fn scancel(ids: &[String]) -> Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let out = Command::new("scancel")
        .args(ids)
        .output()
        .context("running scancel")?;
    if !out.status.success() {
        bail!("scancel: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> RunSpec {
        serde_json::from_value(serde_json::json!({
            "name": "a", "version": "0", "created": 0, "cwd": "/", "executor": "slurm",
            "resources": {"threads": 4, "mem_gb": 2.5, "time_mins": 30.5,
                          "partition": "short", "account": null,
                          "prologue": "module load gcc\n", "max_running": 8},
            "tasks": [],
        }))
        .unwrap()
    }

    #[test]
    fn sbatch_is_asked_for_the_resources() {
        let run = RunDir("/runs/my run".into());
        let options = sbatch_options(&run, &spec(), 3, Some(8), &["41".into(), "42".into()]);
        for option in [
            "--parsable",
            "--job-name=fqtl-a",
            "--array=0-2%8",
            "--cpus-per-task=4",
            "--mem=2560M",
            "--time=36",
            "--partition=short",
            "--output=/runs/my run/logs/slurm-%A_%a.out",
            "--dependency=afterany:41:42",
        ] {
            assert!(
                options.iter().any(|o| o == option),
                "no {option} in {options:?}"
            );
        }
        assert!(!options.iter().any(|o| o.starts_with("--account")));
        let first = sbatch_options(&run, &spec(), 1, None, &[]);
        assert!(first.contains(&"--array=0-0".to_owned()), "{first:?}");
        assert!(!first.iter().any(|o| o.starts_with("--dependency")));
    }

    #[test]
    fn the_script_runs_its_task_through_the_wrapper_after_the_prologue() {
        let run = RunDir("/runs/my run".into());
        let s = render_script(
            &run,
            Some("module load gcc\n"),
            "/runs/my run/slurm/submit-1.tasks".as_ref(),
        );
        let lines: Vec<&str> = s.lines().collect();
        assert_eq!(lines[1], "module load gcc", "{s}");
        assert_eq!(
            lines[3], "exec '/runs/my run/bin/fqtl' task --run '/runs/my run' --index \"$INDEX\"",
            "{s}"
        );
    }

    #[test]
    fn squeue_lines_map_array_elements_back_to_tasks() {
        let subs = [
            Submission {
                job_id: "100".into(),
                tasks: vec![0, 2, 5],
            },
            Submission {
                job_id: "101".into(),
                tasks: vec![7],
            },
        ];
        let q = parse_squeue(
            "100_1 R\n100_2 PD\n101_0 RQ\n99_0 R\n100_9 R\ngarbage\n",
            &subs.each_ref(),
        );
        assert_eq!(q.len(), 3);
        assert_eq!(q[&2], Queued::Running);
        assert_eq!(q[&5], Queued::Pending);
        assert_eq!(q[&7], Queued::Pending);
    }

    #[test]
    fn max_array_size_comes_from_the_config() {
        let config = "AccountingStorageType   = x\nMaxArraySize            = 99000\n";
        assert_eq!(parse_max_array_size(config), Some(99000));
        assert_eq!(parse_max_array_size("nothing"), None);
    }
}
