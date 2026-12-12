//! Cluster runs through the MCP tools, on both executors: a sharded fit
//! whose shards fail, is resubmitted and merged; a task stopped at its time
//! limit; a cancelled run. Slurm is played by stub `sbatch`, `squeue` and
//! `scancel` scripts on PATH that run each array in the background.

mod common;

use common::Client;
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

/// Runs each array's elements one after another in the background, once the
/// arrays it depends on have ended; lists them for squeue as they go, and
/// its options in sbatch.log. Each element runs in its own process group,
/// which a cancel signals, as Slurm signals every process of a job; so does
/// the end of the test, so that no element outlives it.
const SBATCH: &str = r#"#!/bin/sh
state="$STUB_SLURM"
dep=""
for a in "$@"; do
  case "$a" in
    --dependency=afterany:*) dep="${a#--dependency=afterany:}" ;;
    --array=0-*) last=$(echo "${a#--array=0-}" | cut -d% -f1) ;;
    --*) ;;
    *) script="$a" ;;
  esac
done
echo "$*" >> "$state/sbatch.log"
id=$(( $(cat "$state/next" 2>/dev/null || echo 100) + 1 ))
echo "$id" > "$state/next"
i=0
: > "$state/$id.queue"
while [ "$i" -le "$last" ]; do echo "${id}_$i PD" >> "$state/$id.queue"; i=$((i + 1)); done
(
  for d in $(echo "$dep" | tr ':' ' '); do
    while [ ! -e "$state/$d.end" ]; do sleep 0.1; done
  done
  i=0
  while [ "$i" -le "$last" ] && [ -d "$state" ] && [ ! -e "$state/$id.cancel" ]; do
    sed -i "s/^${id}_$i PD\$/${id}_$i R/" "$state/$id.queue"
    SLURM_ARRAY_JOB_ID=$id SLURM_ARRAY_TASK_ID=$i setsid sh "$script" &
    pid=$!
    # a cancel, or the end of the test, signals the element until it has
    # ended, however early it came: before setsid there is only the pid
    (
      while kill -0 "$pid" 2>/dev/null; do
        if [ -e "$state/$id.cancel" ] || [ ! -d "$state" ]; then
          { kill -- "-$pid" || kill "$pid"; } 2>/dev/null
        fi
        sleep 0.1
      done
    ) &
    wait "$pid"
    sed -i "/^${id}_$i /d" "$state/$id.queue"
    i=$((i + 1))
  done
  rm -f "$state/$id.queue"
  touch "$state/$id.end"
) > /dev/null 2>&1 &
echo "$id"
"#;

const SQUEUE: &str = "#!/bin/sh\ncat \"$STUB_SLURM\"/*.queue 2>/dev/null\nexit 0\n";

const SCANCEL: &str = r#"#!/bin/sh
for id in "$@"; do
  echo "$id" >> "$STUB_SLURM/scancel.log"
  touch "$STUB_SLURM/$id.cancel"
done
exit 0
"#;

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
            .args(["sim-natto", "-o", &p("sim"), "--num-individuals", "400"])
            .args(["--num-snps", "80", "--block-size", "20", "--seed", "3"])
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
               "chromosome": "1", "pheno": "sim.pheno.tsv",
               "covar": "sim.covar.tsv", "output": output})
    }
}

/// The run's status once no task is pending or running (at most 2 minutes).
fn settle(client: &mut Client, run: &Value) -> Value {
    let start = Instant::now();
    loop {
        let status = client.tool("cluster_status", json!({"run": run}));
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
fn shards_fail_then_resubmit_and_merge(setup: &Setup, executor: &str) {
    let p = |f: &str| setup.p(f);
    let (server, mut client) = setup.server();
    let out = format!("{executor}/fit");
    std::fs::create_dir_all(p(executor)).unwrap();
    std::fs::set_permissions(p(executor), std::fs::Permissions::from_mode(0o555)).unwrap();

    let submitted = client.tool(
        "cluster_submit",
        json!({"command": "fit-susie", "flags": setup.fit_flags(&out), "shards": 2,
               "executor": executor, "name": format!("{executor}-fit"), "time_mins": 5}),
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
    std::fs::set_permissions(p(executor), std::fs::Permissions::from_mode(0o755)).unwrap();
    client.close(server);
    let (server, mut client) = setup.server_in(Path::new(&p("stub")));
    client.tool("cluster_resubmit", json!({"run": run, "mem_gb": 2}));
    let status = settle(&mut client, &run);
    assert_eq!(status["finished"], true, "{status}");
    assert_eq!(status["resources"]["mem_gb"], 2.0);
    let results = client.tool("results", json!({"output": p(&out)}));
    assert_eq!(results["parameters"]["shards"], 2, "{results}");
    let run_dir = Path::new(run.as_str().unwrap());
    assert!(run_dir.join("tasks/.attempts/0.1/exit.json").exists());

    // nothing left to run; and no run overwrites another's outputs
    let e = client.tool_error("cluster_resubmit", json!({"run": run}));
    assert!(e.contains("every task"), "{e}");
    client.close(server);
    let (server, mut client) = setup.server();
    let e = client.tool_error(
        "cluster_submit",
        json!({"command": "fit-susie", "flags": setup.fit_flags(&out), "shards": 2,
               "executor": executor, "name": "again"}),
    );
    assert!(e.contains("never overwritten"), "{e}");
    client.close(server);
}

/// A grid task over its time is stopped and recorded as timed out.
fn a_task_over_time_is_stopped(setup: &Setup, executor: &str) {
    let p = |f: &str| setup.p(f);
    let (server, mut client) = setup.server();
    let submitted = client.tool(
        "cluster_submit",
        json!({"command": "sim-geno", "executor": executor, "name": format!("{executor}-slow"),
               "flags": common::slow_flags(),
               "tasks": [{"output": p(&format!("{executor}-slow/a"))}],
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
    shards_fail_then_resubmit_and_merge(&setup, "local");
    a_task_over_time_is_stopped(&setup, "local");
}

#[test]
fn slurm_runs_fail_resubmit_merge_and_time_out() {
    // SAFETY: geteuid(2) only reads the process's user id.
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("skipped: running as root");
        return;
    }
    let setup = Setup::new();
    shards_fail_then_resubmit_and_merge(&setup, "slurm");
    a_task_over_time_is_stopped(&setup, "slurm");
    // sbatch is asked for what the run said
    let asked = std::fs::read_to_string(setup.p("stub/state/sbatch.log")).unwrap();
    let first = asked.lines().next().unwrap();
    for option in ["--job-name=fqtl-slurm-fit", "--array=0-1", "--time=10"] {
        assert!(
            first.split(' ').any(|o| o == option),
            "no {option} in {first}"
        );
    }
}

/// A cancel stops a local run's tasks; on Slurm it cancels the run's own
/// arrays and no one else's.
#[test]
fn cancel_stops_the_run_and_nothing_else() {
    let setup = Setup::new();
    let p = |f: &str| setup.p(f);
    let (server, mut client) = setup.server();
    let slow = |name: &str, executor: &str| {
        json!({"command": "sim-geno", "executor": executor, "name": name,
               "flags": common::slow_flags(),
               "tasks": [{"output": p(&format!("{name}/a"))}, {"output": p(&format!("{name}/b"))}],
               "max_running": 1})
    };

    let run = client.tool("cluster_submit", slow("cancel-local", "local"))["run"].clone();
    let start = Instant::now();
    while client.tool("cluster_status", json!({"run": run}))["counts"]["running"] != 1 {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(100));
    }
    client.tool("cluster_cancel", json!({"run": run}));
    let status = settle(&mut client, &run);
    // the running task was stopped, the waiting one never started
    assert_eq!(status["counts"]["cancelled"], 2, "{status}");
    assert_eq!(status["cancelled"], true);

    let a = client.tool("cluster_submit", slow("cancel-a", "slurm"))["run"].clone();
    let b = client.tool("cluster_submit", slow("cancel-b", "slurm"))["run"].clone();
    let ids = |run: &Value| -> Vec<String> {
        let path = Path::new(run.as_str().unwrap()).join("slurm.json");
        let subs: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        subs.as_array()
            .unwrap()
            .iter()
            .map(|s| s["job_id"].as_str().unwrap().to_owned())
            .collect()
    };
    client.tool("cluster_cancel", json!({"run": b}));
    let cancelled = std::fs::read_to_string(p("stub/state/scancel.log")).unwrap();
    assert_eq!(cancelled.lines().collect::<Vec<_>>(), ids(&b));
    assert!(ids(&a).iter().all(|id| !cancelled.contains(id.as_str())));
    client.tool("cluster_cancel", json!({"run": a}));

    let listed = client.tool("cluster_status", json!({}));
    assert_eq!(listed["runs"].as_array().unwrap().len(), 3, "{listed}");
    client.close(server);
}
