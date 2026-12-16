//! `fqtl mcp` end to end: simulate, fit, wait and read the results through
//! the MCP tools, with stdout carrying nothing but JSON-RPC.

mod common;

use common::Client;
use serde_json::{json, Value};
use std::io::{BufRead, Write};

/// A `job_start` that is still going seconds later.
fn slow(out: &str) -> Value {
    let mut flags = common::slow_flags();
    flags["output"] = out.into();
    json!({"command": "sim", "flags": flags})
}

/// Whether process `pid` still exists (Linux; CI runs there).
fn alive(pid: &Value) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists()
}

#[test]
fn simulate_fit_and_read_results_over_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    let (mut server, mut client) = Client::spawn(common::fqtl());

    let init = client.request(
        "initialize",
        json!({"protocolVersion": "2025-06-18",
        "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "fqtl");
    // a line that is not UTF-8 does not end the server
    client.stdin.write_all(b"\xff\xfe\n").unwrap();
    assert_eq!(client.request("ping", json!({}))["result"], json!({}));
    writeln!(
        client.stdin,
        r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
    )
    .unwrap();

    // a run the caller waits for
    let sim = client.tool(
        "job_start",
        json!({"command": "sim", "background": false,
        "flags": {"output": p("sim"), "num-individuals": 600, "seed": 3}}),
    );
    assert_eq!(sim["state"], "succeeded", "{sim}");
    assert!(sim["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f == &p("sim.bed")));

    // a background run, then a wait
    let fit = client.tool(
        "job_start",
        json!({"command": "fit-natto", "flags": {
        "bed-prefix": p("sim"), "pheno": p("sim.pheno.tsv.gz"), "covar": p("sim.covar.tsv.gz"),
        // the protocol, not NATTO, is under test: forward rounds only
        "backfit-sweeps": 0, "output": p("natto")}}),
    );
    assert!(
        ["running", "succeeded"].contains(&fit["state"].as_str().unwrap()),
        "{fit}"
    );
    // a wait returns after at most 120 s: wait again while it runs (a slow
    // debug build on CI)
    let mut done = client.tool("job_wait", json!({"job": fit["job"], "timeout_secs": 120}));
    for _ in 0..5 {
        if done["state"] != "running" {
            break;
        }
        done = client.tool("job_wait", json!({"job": fit["job"], "timeout_secs": 120}));
    }
    assert_eq!(done["state"], "succeeded", "{done}");
    assert!(std::fs::read_to_string(p("natto.cmd.sh"))
        .unwrap()
        .contains("'fit-natto'"));

    // the same output again is refused
    let again = client.tool_error(
        "job_start",
        json!({"command": "sim", "flags": {"output": p("sim")}}),
    );
    assert!(again.contains("never overwritten"), "{again}");

    let results = client.tool("results", json!({"output": p("natto")}));
    assert_eq!(results["parameters"]["command"], "fit-natto");
    assert!(
        results["num_credible_sets"].as_u64().unwrap() > 0,
        "{results}"
    );
    assert!(results["top_variants"][0]["pip"].as_f64().unwrap() > 0.5);

    let jobs = client.tool("job_status", json!({}));
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 2);

    // closing stdin ends the server
    drop(client.stdin);
    let mut rest = String::new();
    while client.stdout.read_line(&mut rest).unwrap() > 0 {}
    assert!(
        rest.trim().is_empty(),
        "stdout after the last reply: {rest}"
    );
    assert!(server.wait().unwrap().success());
}

#[test]
fn a_cancelled_job_is_stopped_and_the_server_ends_running_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    let (server, mut client) = Client::spawn(common::fqtl());
    client.request("initialize", json!({"protocolVersion": "2025-06-18"}));
    let job = client.tool("job_start", slow(&p("a")));
    let cancelled = client.tool("job_cancel", json!({"job": job["job"]}));
    assert!(["cancelling", "cancelled"].contains(&cancelled["state"].as_str().unwrap()));
    let done = client.tool("job_wait", json!({"job": job["job"], "timeout_secs": 10}));
    assert_eq!(done["state"], "cancelled", "{done}");

    // a job still running when the server ends is stopped with it
    let job = client.tool("job_start", slow(&p("b")));
    let pid = &job["pid"];
    assert!(alive(pid));
    client.close(server);
    assert!(!alive(pid), "job {pid} outlived the server");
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
    let job = client.tool("job_start", slow(&out));
    let pid = &job["pid"];
    server.kill().unwrap(); // SIGKILL: no shutdown code runs
    server.wait().unwrap();
    for _ in 0..50 {
        if !alive(pid) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(!alive(pid), "job {pid} outlived a killed server");
}
