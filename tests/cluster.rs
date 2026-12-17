//! Cluster runs through the MCP tools: on this machine, a sharded fit whose
//! shards fail, is resubmitted and merged, and a task stopped at its time
//! limit; on both executors, a cancelled run; on Slurm, tasks it stops,
//! queues again or loses, and submissions that fail halfway. Slurm is played
//! by stub `sbatch`, `squeue` and `scancel` scripts on PATH, which run
//! nothing.

mod common;

use common::Client;
use serde_json::{json, Value};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

/// Gives each array an id and lists its elements for squeue as pending: none
/// ever runs. The call to give id N fails or hangs, or its id cannot be
/// recorded (a folder is in the way), if a file `at-N` says so.
const SBATCH: &str = r#"#!/bin/sh
state="$STUB_SLURM"
for a in "$@"; do
  case "$a" in
    --array=0-*) last=$(echo "${a#--array=0-}" | cut -d% -f1) ;;
  esac
done
id=$(( $(cat "$state/next" 2>/dev/null || echo 100) + 1 ))
case "$(cat "$state/at-$id" 2>/dev/null)" in
  hang) touch "$state/hanging"; while [ -e "$state/at-$id" ]; do sleep 0.1; done; exit 1 ;;
  fail) echo "refused" >&2; exit 1 ;;
  no-record) for script in "$@"; do :; done; mkdir "${script%/slurm/*}/slurm.json" ;;
esac
echo "$id" > "$state/next"
i=0
while [ "$i" -le "$last" ]; do echo "${id}_$i PD"; i=$((i + 1)); done > "$state/$id.queue"
echo "$id"
"#;

const SQUEUE: &str = r#"#!/bin/sh
if [ -e "$STUB_SLURM/squeue-down" ]; then echo "down" >&2; exit 1; fi
cat "$STUB_SLURM"/*.queue 2>/dev/null
exit 0
"#;

const SCANCEL: &str = r#"#!/bin/sh
if [ -e "$STUB_SLURM/scancel-down" ]; then echo "down" >&2; exit 1; fi
for id in "$@"; do
  echo "$id" >> "$STUB_SLURM/scancel.log"
  rm -f "$STUB_SLURM/$id.queue"
done
exit 0
"#;

/// `sim` flags for a command still going seconds later (a long
/// Wright–Fisher simulation).
fn slow_flags() -> Value {
    json!({"genotypes": "wright-fisher", "num-individuals": 2000, "num-snps": 200000,
           "ne": 2000, "num-generations": 2000})
}

struct Setup {
    dir: tempfile::TempDir,
}

impl Setup {
    /// Simulated genotypes in 4 LD blocks, and stub Slurm commands.
    fn new() -> Self {
        let setup = Setup {
            dir: tempfile::tempdir().unwrap(),
        };
        let p = |f: &str| setup.p(f);
        let sim = common::fqtl()
            .args(["sim", "-o", &p("sim"), "--num-individuals", "400"])
            .args(["--num-snps", "80", "--block-snps", "20", "--seed", "3"])
            .output()
            .unwrap();
        assert!(sim.status.success(), "{sim:?}");
        let bim = std::fs::read_to_string(p("sim.bim")).unwrap();
        let pos: Vec<u64> = bim
            .lines()
            .map(|l| l.split_whitespace().nth(3).unwrap().parse().unwrap())
            .collect();
        let blocks: String = pos
            .chunks(20)
            .map(|c| format!("1\t{}\t{}\n", c[0] - 1, c[c.len() - 1]))
            .collect();
        std::fs::write(p("blocks.bed"), blocks).unwrap();

        std::fs::create_dir_all(p("stub/bin")).unwrap();
        std::fs::create_dir_all(p("stub/state")).unwrap();
        for (name, script) in [("sbatch", SBATCH), ("squeue", SQUEUE), ("scancel", SCANCEL)] {
            let path = p(&format!("stub/bin/{name}"));
            std::fs::write(&path, script).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        setup
    }

    fn p(&self, f: &str) -> String {
        self.dir.path().join(f).to_str().unwrap().to_owned()
    }

    /// `fqtl mcp` in the data folder, with the stub Slurm first on PATH and
    /// no user config.
    fn server(&self) -> (std::process::Child, Client) {
        self.server_in(self.dir.path())
    }

    /// [`Setup::server`], working in `cwd`.
    fn server_in(&self, cwd: &Path) -> (std::process::Child, Client) {
        let mut command = common::fqtl();
        let path = format!(
            "{}:{}",
            self.p("stub/bin"),
            std::env::var("PATH").unwrap_or_default()
        );
        command
            .current_dir(cwd)
            .env("PATH", path)
            .env("STUB_SLURM", self.p("stub/state"))
            .env("XDG_CONFIG_HOME", self.p("config"));
        let (server, mut client) = Client::spawn(command);
        client.request("initialize", json!({"protocolVersion": "2025-06-18"}));
        (server, client)
    }

    /// A fit's flags, its paths relative to the data folder (the server's).
    fn fit_flags(&self, output: &str) -> Value {
        json!({"bed-prefix": "sim", "ld-blocks": "blocks.bed",
               "chromosome": "1", "pheno": "sim.pheno.tsv.gz",
               "covar": "sim.covar.tsv.gz", "output": output})
    }

    /// Submit a fit to the stub Slurm: one task, or that of each shard and
    /// their merge.
    fn slurm_fit(&self, name: &str, shards: Option<usize>) -> Value {
        json!({"command": "fit-susie", "flags": self.fit_flags(&format!("{name}/fit")),
               "shards": shards, "executor": "slurm", "name": name})
    }

    /// The file `name` of the stub Slurm's state: written, or removed.
    fn stub(&self, name: &str, text: Option<&str>) {
        let path = self.p(&format!("stub/state/{name}"));
        match text {
            Some(text) => std::fs::write(path, text).unwrap(),
            None => std::fs::remove_file(path).unwrap(),
        }
    }

    /// Every id given to scancel so far.
    fn cancelled(&self) -> Vec<String> {
        let log = std::fs::read_to_string(self.p("stub/state/scancel.log")).unwrap_or_default();
        log.lines().map(str::to_owned).collect()
    }
}

/// The state of task 0 of `run`.
fn state(client: &mut Client, run: &Value) -> Value {
    let status = client.tool("batch_status", json!({"run": run}));
    if status["finished"] == true {
        return json!({"state": "done"});
    }
    (status["failed"].as_array().unwrap().iter())
        .chain(status["unfinished"].as_array().unwrap())
        .find(|t| t["task"] == 0)
        .unwrap()
        .clone()
}

/// The run's status once no task is pending or running (at most 2 minutes).
fn settle(client: &mut Client, run: &Value) -> Value {
    let start = Instant::now();
    loop {
        let status = client.tool("batch_status", json!({"run": run}));
        let counts = &status["counts"];
        if ["pending", "running", "unknown"]
            .iter()
            .all(|s| counts.get(*s).is_none())
        {
            return status;
        }
        assert!(start.elapsed() < Duration::from_secs(120), "{status}");
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The shards fail (their folder is read-only), so the merge does not run;
/// resubmitted, by a server working elsewhere, the shards run again, read
/// their relative paths from where the run was submitted, and the merge
/// joins them.
fn shards_fail_then_resubmit_and_merge(setup: &Setup) {
    let p = |f: &str| setup.p(f);
    let (server, mut client) = setup.server();
    let out = "out/fit";
    std::fs::create_dir_all(p("out")).unwrap();
    std::fs::set_permissions(p("out"), std::fs::Permissions::from_mode(0o555)).unwrap();

    let submitted = client.tool(
        "batch_submit",
        json!({"command": "fit-susie", "flags": setup.fit_flags(out), "shards": 2,
               "executor": "local", "name": "fit", "time_mins": 5}),
    );
    assert_eq!(submitted["num_tasks"], 3, "{submitted}");
    let run = submitted["run"].clone();
    let status = settle(&mut client, &run);
    assert_eq!(status["counts"]["failed"], 3, "{status}");
    assert_eq!(status["merge"]["state"], "failed", "{status}");
    let failed = status["failed"].as_array().unwrap();
    assert_eq!(failed[0]["exit_code"], 1, "{status}");
    assert!(
        failed[0]["log_tail"]
            .to_string()
            .contains("parameters.json"),
        "{status}"
    );
    assert_eq!(failed[2]["skipped"], "task 0 did not finish", "{status}");

    // a fix that changes no input, then the unfinished tasks again, from a
    // server in another folder
    std::fs::set_permissions(p("out"), std::fs::Permissions::from_mode(0o755)).unwrap();
    client.close(server);
    let (server, mut client) = setup.server_in(Path::new(&p("stub")));
    client.tool("batch_resubmit", json!({"run": run, "mem_gb": 2}));
    let status = settle(&mut client, &run);
    assert_eq!(status["finished"], true, "{status}");
    assert_eq!(status["resources"]["mem_gb"], 2.0);
    let results = client.tool("results", json!({"output": p(out)}));
    assert_eq!(results["parameters"]["shards"], 2, "{results}");
    let run_dir = Path::new(run.as_str().unwrap());
    assert!(run_dir.join("tasks/.attempts/0.1/exit.json").exists());

    // nothing left to run; and no run overwrites another's outputs
    let e = client.tool_error("batch_resubmit", json!({"run": run}));
    assert!(e.contains("every task"), "{e}");
    client.close(server);
    let (server, mut client) = setup.server();
    let e = client.tool_error(
        "batch_submit",
        json!({"command": "fit-susie", "flags": setup.fit_flags(out), "shards": 2,
               "executor": "local", "name": "again"}),
    );
    assert!(e.contains("never overwritten"), "{e}");
    client.close(server);
}

/// A grid task over its time is stopped and recorded as timed out.
fn a_task_over_time_is_stopped(setup: &Setup) {
    let p = |f: &str| setup.p(f);
    let (server, mut client) = setup.server();
    let submitted = client.tool(
        "batch_submit",
        json!({"command": "sim", "executor": "local", "name": "slow",
               "flags": slow_flags(),
               "tasks": [{"output": p("slow/a")}],
               "time_mins": 0.02}),
    );
    let status = settle(&mut client, &submitted["run"]);
    assert_eq!(status["counts"]["failed"], 1, "{status}");
    assert_eq!(status["failed"][0]["timed_out"], true, "{status}");
    client.close(server);
}

#[test]
fn local_runs_fail_resubmit_merge_and_time_out() {
    // a read-only folder stops nobody running as root
    // SAFETY: geteuid(2) only reads the process's user id.
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("skipped: running as root");
        return;
    }
    let setup = Setup::new();
    shards_fail_then_resubmit_and_merge(&setup);
    a_task_over_time_is_stopped(&setup);
}

/// A cancel stops a local run's tasks; on Slurm it cancels the run's own
/// arrays and no one else's.
#[test]
fn cancel_stops_the_run_and_nothing_else() {
    let setup = Setup::new();
    let p = |f: &str| setup.p(f);
    let (server, mut client) = setup.server();
    let slow = |name: &str, executor: &str| {
        json!({"command": "sim", "executor": executor, "name": name,
               "flags": slow_flags(),
               "tasks": [{"output": p(&format!("{name}/a"))}, {"output": p(&format!("{name}/b"))}],
               "max_running": 1})
    };

    let run = client.tool("batch_submit", slow("cancel-local", "local"))["run"].clone();
    let start = Instant::now();
    while client.tool("batch_status", json!({"run": run}))["counts"]["running"] != 1 {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(100));
    }
    client.tool("batch_cancel", json!({"run": run}));
    let status = settle(&mut client, &run);
    // the running task was stopped, the waiting one never started
    assert_eq!(status["counts"]["cancelled"], 2, "{status}");
    assert_eq!(status["cancelled"], true);

    let a = client.tool("batch_submit", slow("cancel-a", "slurm"))["run"].clone();
    let b = client.tool("batch_submit", slow("cancel-b", "slurm"))["run"].clone();
    let ids = |run: &Value| -> Vec<String> {
        let path = Path::new(run.as_str().unwrap()).join("slurm.json");
        let subs: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        subs.as_array()
            .unwrap()
            .iter()
            .map(|s| s["job_id"].as_str().unwrap().to_owned())
            .collect()
    };
    client.tool("batch_cancel", json!({"run": b}));
    let cancelled = std::fs::read_to_string(p("stub/state/scancel.log")).unwrap();
    assert_eq!(cancelled.lines().collect::<Vec<_>>(), ids(&b));
    assert!(ids(&a).iter().all(|id| !cancelled.contains(id.as_str())));
    client.tool("batch_cancel", json!({"run": a}));

    let listed = client.tool("batch_status", json!({}));
    assert_eq!(listed["runs"].as_array().unwrap().len(), 3, "{listed}");
    client.close(server);
}

/// A task Slurm stopped has failed, with Slurm's reason, unless Slurm has
/// queued it again: then it runs again.
#[test]
fn a_task_slurm_stopped_failed_unless_it_runs_again() {
    let setup = Setup::new();
    let (server, mut client) = setup.server();
    let run = client.tool("batch_submit", setup.slurm_fit("a", None))["run"].clone();
    let dir = Path::new(run.as_str().unwrap()).to_owned();
    // as the wrapper records a SIGTERM from outside
    std::fs::create_dir_all(dir.join("tasks/0")).unwrap();
    std::fs::write(dir.join("tasks/0/started.json"), "{}").unwrap();
    let exit = json!({"exit_code": null, "signal": 15, "stopped": true, "finished": false});
    std::fs::write(dir.join("tasks/0/exit.json"), exit.to_string()).unwrap();

    // still queued: it will run again
    assert_eq!(state(&mut client, &run)["state"], "pending");
    // no longer: it failed, and Slurm's log says why
    setup.stub("101.queue", None);
    std::fs::write(
        dir.join("logs/slurm-101_0.out"),
        "slurmstepd: error: Exceeded job memory limit\n",
    )
    .unwrap();
    let failed = state(&mut client, &run);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(
        failed["slurm_log_tail"].to_string().contains("memory"),
        "{failed}"
    );

    // so too a task that ended by itself: some clusters queue those again
    std::fs::write(dir.join("tasks/0/exit.json"), r#"{"exit_code": 1}"#).unwrap();
    assert_eq!(state(&mut client, &run)["state"], "failed");
    setup.stub("101.queue", Some("101_0 PD\n"));
    assert_eq!(state(&mut client, &run)["state"], "pending");
    let e = client.tool_error("batch_resubmit", json!({"run": run}));
    assert!(e.contains("pending"), "{e}");
    // without the queue's word, it may be running
    setup.stub("squeue-down", Some(""));
    assert_eq!(state(&mut client, &run)["state"], "unknown");
    let e = client.tool_error("batch_resubmit", json!({"run": run}));
    assert!(e.contains("unknown"), "{e}");
    setup.stub("squeue-down", None);
    setup.stub("101.queue", None);
    assert_eq!(state(&mut client, &run)["state"], "failed");

    // the wrapper, started again
    let wrap = |restarts: Option<&str>| {
        let mut wrapper = std::process::Command::new(dir.join("bin/fqtl"));
        wrapper.args(["task", "--index=0", "--run"]).arg(&dir);
        if let Some(n) = restarts {
            wrapper.env("SLURM_RESTART_COUNT", n);
        }
        wrapper.output().unwrap()
    };
    let twice = wrap(None);
    assert!(!twice.status.success());
    assert!(String::from_utf8_lossy(&twice.stderr).contains("already ran"));
    let again = wrap(Some("1"));
    assert!(again.status.success(), "{again:?}");
    assert_eq!(state(&mut client, &run)["state"], "done");
    assert!(dir.join("tasks/.attempts/0.1/exit.json").exists());
    // and once finished it is left alone
    assert!(wrap(Some("2")).status.success());
    assert!(!dir.join("tasks/.attempts/0.2").exists());
    client.close(server);
}

/// A task gone from the queue may have an end this machine cannot see yet:
/// it is lost only some time after it was first found gone, however long ago
/// it last wrote.
#[test]
fn a_task_gone_from_slurm_is_ending_and_then_lost() {
    let setup = Setup::new();
    let (server, mut client) = setup.server();
    let run = client.tool("batch_submit", setup.slurm_fit("a", None))["run"].clone();
    let dir = Path::new(run.as_str().unwrap()).to_owned();
    let gone = dir.join("gone.json");
    let long_gone = || std::fs::write(&gone, r#"{"101_0": 1}"#).unwrap();
    std::fs::create_dir_all(dir.join("tasks/0")).unwrap();
    let log = std::fs::File::create(dir.join("tasks/0/log")).unwrap();
    log.set_modified(std::time::SystemTime::now() - Duration::from_secs(3600))
        .unwrap();
    assert_eq!(state(&mut client, &run)["state"], "pending");
    setup.stub("101.queue", None);
    assert_eq!(state(&mut client, &run)["state"], "ending");
    let e = client.tool_error("batch_resubmit", json!({"run": run}));
    assert!(e.contains("ending"), "{e}");
    long_gone();
    assert_eq!(state(&mut client, &run)["state"], "lost");

    // seen again, it is not gone, and when it is the time starts afresh
    setup.stub("101.queue", Some("101_0 R\n"));
    assert_eq!(state(&mut client, &run)["state"], "running");
    setup.stub("101.queue", None);
    assert_eq!(state(&mut client, &run)["state"], "ending");

    // a resubmission Slurm refuses leaves the run to resubmit again
    long_gone();
    setup.stub("at-102", Some("fail"));
    let e = client.tool_error("batch_resubmit", json!({"run": run}));
    assert!(e.contains("refused"), "{e}");
    assert_eq!(state(&mut client, &run)["state"], "lost");
    setup.stub("at-102", None);
    client.tool("batch_resubmit", json!({"run": run}));
    assert_eq!(state(&mut client, &run)["state"], "pending");
    setup.stub("102.queue", None);
    assert_eq!(state(&mut client, &run)["state"], "ending");

    // its record shows up: that is what counts
    std::fs::create_dir_all(dir.join("tasks/0")).unwrap();
    std::fs::write(dir.join("tasks/0/exit.json"), r#"{"finished": true}"#).unwrap();
    assert_eq!(state(&mut client, &run)["state"], "done");
    client.close(server);
}

/// Every array Slurm took can be cancelled, though the submission failed, or
/// the server died, before the next one.
#[test]
fn no_array_is_left_without_a_record() {
    let setup = Setup::new();
    let (mut server, mut client) = setup.server();
    setup.stub("at-102", Some("hang"));
    let call = json!({"name": "batch_submit", "arguments": setup.slurm_fit("a", Some(2))});
    let call = json!({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": call});
    writeln!(client.stdin, "{call}").unwrap();
    let start = Instant::now();
    while !Path::new(&setup.p("stub/state/hanging")).exists() {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(50));
    }
    server.kill().unwrap();
    server.wait().unwrap();
    setup.stub("at-102", None);
    let (server, mut client) = setup.server();
    client.tool("batch_cancel", json!({"run": "a"}));
    assert_eq!(setup.cancelled(), ["101"]);

    // the merge's array is refused, and scancel fails too
    setup.stub("at-103", Some("fail"));
    setup.stub("scancel-down", Some(""));
    let e = client.tool_error("batch_submit", setup.slurm_fit("b", Some(2)));
    assert!(e.contains("refused") && e.contains("102"), "{e}");
    setup.stub("scancel-down", None);
    client.tool("batch_cancel", json!({"run": "b"}));
    assert_eq!(setup.cancelled(), ["101", "102"]);

    // scancel works: nothing is left, not even the run's folder
    setup.stub("at-103", None);
    setup.stub("at-104", Some("fail"));
    let e = client.tool_error("batch_submit", setup.slurm_fit("c", Some(2)));
    assert!(e.contains("refused"), "{e}");
    assert_eq!(setup.cancelled(), ["101", "102", "103"]);
    assert!(!Path::new(&setup.p("fqtl-runs/c")).exists());

    // shards that Slurm took, and cancelled for want of their merge, may
    // still be stopping
    setup.stub("at-104", None);
    let run = client.tool("batch_submit", setup.slurm_fit("d", Some(2)))["run"].clone();
    setup.stub("104.queue", None);
    setup.stub("105.queue", None);
    let gone = Path::new(run.as_str().unwrap()).join("gone.json");
    std::fs::write(gone, r#"{"104_0": 1, "104_1": 1, "105_0": 1}"#).unwrap();
    assert_eq!(state(&mut client, &run)["state"], "lost");
    setup.stub("at-107", Some("fail"));
    client.tool_error("batch_resubmit", json!({"run": run}));
    assert_eq!(setup.cancelled().last().unwrap(), "106");
    assert_eq!(state(&mut client, &run)["state"], "ending");
    client.close(server);
}

/// An array that could be neither recorded nor cancelled keeps the folder it
/// runs from.
#[test]
fn a_run_with_an_array_at_large_keeps_its_folder() {
    let setup = Setup::new();
    let (server, mut client) = setup.server();
    setup.stub("at-101", Some("no-record"));
    setup.stub("scancel-down", Some(""));
    let e = client.tool_error("batch_submit", setup.slurm_fit("a", None));
    assert!(e.contains("101"), "{e}");
    assert!(Path::new(&setup.p("fqtl-runs/a/bin/fqtl")).exists());
    client.close(server);
}

/// However the server dies, its jobs die with it (Linux: the kernel's
/// parent-death signal), even though each is in its own process group.
#[cfg(target_os = "linux")]
#[test]
fn a_killed_server_takes_its_jobs_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("a").to_str().unwrap().to_owned();
    let (mut server, mut client) = Client::spawn(common::fqtl());
    client.request("initialize", json!({"protocolVersion": "2025-06-18"}));
    let mut flags = slow_flags();
    flags["output"] = out.into();
    let job = client.tool("job_start", json!({"command": "sim", "flags": flags}));
    let pid = &job["pid"];
    let alive = || Path::new(&format!("/proc/{pid}")).exists();
    server.kill().unwrap(); // SIGKILL: no shutdown code runs
    server.wait().unwrap();
    for _ in 0..50 {
        if !alive() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(!alive(), "job {pid} outlived a killed server");
}
