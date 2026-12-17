use super::*;
use fqtl_rs::io::parquet::ColumnType;
use fqtl_rs::io::results::{credible_sets_schema, results_schema};
use serde_json::{json, Value};
use std::io::Write;
use std::sync::{Arc, Mutex};

/// A writer the test can read back: every line the server sends.
#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Sink {
    fn messages(&self) -> Vec<Value> {
        String::from_utf8(self.0.lock().unwrap().clone())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

fn new_server() -> (Arc<Server>, Sink) {
    let sink = Sink::default();
    (Server::new(Box::new(sink.clone())), sink)
}

/// The one reply to a request sent alone.
fn reply(request: Value) -> Value {
    let (server, sink) = new_server();
    server.handle_line(&request.to_string());
    // slow tools reply from their own thread
    let start = std::time::Instant::now();
    while sink.messages().is_empty() && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let mut got = sink.messages();
    assert_eq!(got.len(), 1, "{got:?}");
    let reply = got.remove(0);
    assert_eq!(reply["jsonrpc"], "2.0");
    assert_eq!(reply["id"], request["id"]);
    reply
}

fn call(name: &str, arguments: Value) -> Value {
    reply(json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                 "params": {"name": name, "arguments": arguments}}))["result"]
        .clone()
}

#[test]
fn initialize_names_the_server_its_tools_and_how_to_use_them() {
    let got = reply(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "0"}}}));
    let r = &got["result"];
    assert_eq!(r["protocolVersion"], "2025-06-18");
    assert_eq!(r["serverInfo"]["name"], "fqtl");
    assert_eq!(r["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));
    assert!(r["capabilities"]["tools"].is_object());
    assert!(r["instructions"].as_str().unwrap().contains("results"));
    // a version this server does not know gets its latest
    let got = reply(json!({"jsonrpc": "2.0", "id": 2, "method": "initialize",
        "params": {"protocolVersion": "1999-01-01"}}));
    assert_eq!(got["result"]["protocolVersion"], protocol::LATEST_VERSION);
}

#[test]
fn notifications_get_no_reply_and_errors_get_json_rpc_codes() {
    let (server, sink) = new_server();
    server.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
    assert!(sink.messages().is_empty());

    let got = reply(json!({"jsonrpc": "2.0", "id": "a", "method": "no/such"}));
    assert_eq!(got["error"]["code"], -32601);
    assert_eq!(
        reply(json!({"jsonrpc": "2.0", "id": 3, "method": "ping"}))["result"],
        json!({})
    );

    let (server, sink) = new_server();
    server.handle_line("{not json");
    let got = sink.messages();
    assert_eq!(got[0]["error"]["code"], -32700);
    assert_eq!(got[0]["id"], Value::Null);
}

#[test]
fn tools_are_listed_with_input_schemas() {
    let got = reply(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    let tools = got["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "commands",
            "job_start",
            "job_status",
            "job_wait",
            "job_cancel",
            "results",
            "batch_submit",
            "batch_status",
            "batch_resubmit",
            "batch_cancel"
        ]
    );
    for t in tools {
        assert_eq!(t["inputSchema"]["type"], "object", "{t}");
        assert!(!t["description"].as_str().unwrap().is_empty());
    }
}

#[test]
fn commands_come_from_the_command_line_definition() {
    let all = call("commands", json!({}));
    let names: Vec<&str> = all["structuredContent"]["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    for command in ["fit-susie", "sim", "switch"] {
        assert!(names.contains(&command), "{command}");
    }
    assert!(!names.contains(&"mcp"));

    let one = call("commands", json!({"command": "fit-susie-rss"}));
    let flags = one["structuredContent"]["flags"].as_array().unwrap();
    let flag = |name: &str| flags.iter().find(|f| f["flag"] == name).unwrap().clone();
    assert_eq!(flag("num-components")["default"], "10");
    assert_eq!(flag("sumstat")["required"], true);
    assert_eq!(flag("ldsc-intercept")["switch"], true);
    assert_eq!(flag("algorithm")["choices"], json!(["ibss", "mcmc"]));
    assert!(flag("shard").get("positional").is_none());

    for command in ["fit-natto", "fit-mtnatto"] {
        let natto = call("commands", json!({"command": command}));
        let flags = natto["structuredContent"]["flags"].as_array().unwrap();
        let pip = flags.iter().find(|f| f["flag"] == "pip").unwrap();
        assert_eq!(pip["choices"], json!(["asymptotic-normality", "nested"]));
        assert_eq!(pip["default"], "asymptotic-normality");
    }

    let merge = call("commands", json!({"command": "merge"}));
    let shards = merge["structuredContent"]["flags"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["flag"] == "shards")
        .unwrap()
        .clone();
    assert_eq!(shards["positional"], true);
    assert_eq!(shards["multiple"], true);
    assert_eq!(shards["required"], true);

    let bad = call("commands", json!({"command": "no-such"}));
    assert_eq!(bad["isError"], true);
}

/// The argv of a `command`'s `flags`, or the error.
fn argv(command: &str, flags: Value) -> Result<Vec<String>, String> {
    tools::check_command(command, flags.as_object().unwrap())
        .map(|(argv, _)| argv)
        .map_err(|e| e.to_string())
}

#[test]
fn flags_become_long_options() {
    let flags = json!({
        "bed-prefix": "b", "chromosome": 22, "pheno": "p", "covar": ["x", "y"],
        "--prior-var": 0.5, "tol": null, "verbose": false, "output": "o"});
    assert_eq!(
        argv("fit-susie", flags).unwrap(),
        [
            "--bed-prefix=b",
            "--chromosome=22",
            "--pheno=p",
            "--covar=x",
            "--covar=y",
            "--prior-var=0.5",
            "--output=o",
        ]
    );
    let e = argv("sim", json!({"output": "o", "h2": {"b": 1}})).unwrap_err();
    assert!(e.contains("h2"), "{e}");
}

/// A switch is there or not; a flag that takes true or false is given its
/// value, for false may not be its default.
#[test]
fn false_is_a_value_where_the_flag_takes_one() {
    let sim = |mediation: bool| {
        let flags = json!({"preset": "mediation", "mediation": mediation,
                           "induce-collider-bias": mediation, "output": "o"});
        argv("sim", flags).unwrap()
    };
    assert_eq!(
        sim(true),
        [
            "--preset=mediation",
            "--mediation=true",
            "--induce-collider-bias",
            "--output=o"
        ]
    );
    assert_eq!(
        sim(false),
        ["--preset=mediation", "--mediation=false", "--output=o"]
    );
}

#[test]
fn an_unknown_flag_is_refused_whatever_its_value() {
    for value in [json!(1), json!(true), json!(false), json!(null), json!([])] {
        let e = argv("sim", json!({"output": "o", "no-such": value})).unwrap_err();
        assert!(e.contains("no-such"), "{value}: {e}");
    }
}

#[test]
fn positional_values_come_last_after_a_separator() {
    let flags = json!({"shards": ["a", "-b"], "output": "o"});
    assert_eq!(
        argv("merge", flags).unwrap(),
        ["--output=o", "--", "a", "-b"]
    );
}

#[test]
fn a_run_is_checked_before_anything_starts() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("sim").to_str().unwrap().to_owned();

    // clap's own message
    let got = call(
        "job_start",
        json!({"command": "sim", "flags": {"output": out, "num-individuals": 0}}),
    );
    assert_eq!(got["isError"], true);
    let text = got["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("--num-individuals"), "{text}");

    for command in ["mcp", "no-such"] {
        let got = call(
            "job_start",
            json!({"command": command, "flags": {"output": out}}),
        );
        assert_eq!(got["isError"], true, "{command}");
    }

    // outputs are never overwritten
    std::fs::write(format!("{out}.bed"), "").unwrap();
    let got = call(
        "job_start",
        json!({"command": "sim", "flags": {"output": out}}),
    );
    assert_eq!(got["isError"], true);
    assert!(got["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("sim.bed"));
}

/// A table of `schema` (the writer's own) from tab-separated text with a
/// header: the columns the text lacks are 0, "" or null; `cs` may be `.`
/// for null. One row group per block.
fn table(path: String, schema: &[(&str, ColumnType)], text: &str) {
    use fqtl_rs::io::parquet::{write_table_by_block, ColumnData};
    let mut lines = text.lines();
    let names: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split('\t').collect()).collect();
    let data: Vec<ColumnData> = schema
        .iter()
        .map(|&(name, ty)| {
            let k = names.iter().position(|&n| n == name);
            let cells = rows.iter().map(|r| k.map_or("", |k| r[k]));
            let num = |c: &str| if c.is_empty() { "0" } else { c }.to_owned();
            match ty {
                ColumnType::Str => ColumnData::Str(cells.map(Into::into).collect()),
                ColumnType::F32 => {
                    ColumnData::F32(cells.map(|c| num(c).parse().unwrap()).collect())
                }
                ColumnType::I32 => {
                    ColumnData::I32(cells.map(|c| num(c).parse().unwrap()).collect())
                }
                ColumnType::I64 => {
                    ColumnData::I64(cells.map(|c| num(c).parse().unwrap()).collect())
                }
                ColumnType::OptI32 => ColumnData::OptI32(
                    cells
                        .map(|c| (!c.is_empty() && c != ".").then(|| c.parse().unwrap()))
                        .collect(),
                ),
            }
        })
        .collect();
    let columns: Vec<_> = schema
        .iter()
        .zip(&data)
        .map(|(&(n, _), d)| (n, d.as_column()))
        .collect();
    write_table_by_block(&path, &columns, &["snp_id"]).unwrap();
}

#[test]
fn results_summarize_credible_sets_and_top_variants() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("fit").to_str().unwrap().to_owned();
    std::fs::write(
        format!("{out}.parameters.json"),
        json!({"command": "fit-susie", "version": "0", "args": {}, "num_blocks": 1}).to_string(),
    )
    .unwrap();
    table(
        format!("{out}.results.parquet"),
        &results_schema(&["trait"], &[]),
        "chr\tpos\tsnp_id\ttrait\tblock\tpip\tcs\tposterior_mean\tposterior_se\tz_marginal\n\
         1\t100\trs1\ty\t0\t0.900000\t1\t0.5\t0.1\t6.0\n\
         1\t200\trs2\ty\t0\t0.080000\t1\t0.0\t0.1\t5.0\n\
         1\t300\trs3\ty\t0\t0.010000\t.\t0.0\t0.1\t0.2\n",
    );
    table(
        format!("{out}.credible_sets.parquet"),
        &credible_sets_schema(&["trait"]),
        "trait\tblock\tcs\tsnp_id\talpha\tcum_alpha\n\
         y\t0\t1\trs1\t0.900000\t0.900000\n\
         y\t0\t1\trs2\t0.080000\t0.980000\n",
    );

    let got = call("results", json!({"output": out}));
    assert!(got.get("isError").is_none(), "{got}");
    let r = &got["structuredContent"];
    assert_eq!(r["parameters"]["command"], "fit-susie");
    assert_eq!(r["num_credible_sets"], 1);
    let set = &r["credible_sets"][0];
    assert_eq!(
        (set["trait"].clone(), set["cs"].clone(), set["size"].clone()),
        (json!("y"), json!(1), json!(2))
    );
    assert_eq!(set["top"][0]["snp_id"], "rs1");
    assert_eq!(set["top"][0]["pip"], 0.9);
    assert_eq!(r["top_variants"][0]["snp_id"], "rs1");
    assert_eq!(r["top_variants"].as_array().unwrap().len(), 3);

    let missing = call("results", json!({"output": format!("{out}-none")}));
    assert_eq!(missing["isError"], true);
}

#[test]
fn a_wait_is_clamped_whatever_the_client_asks() {
    assert_eq!(
        tools::wait_timeout(&json!(1e20)),
        std::time::Duration::from_secs(120)
    );
    assert_eq!(tools::wait_timeout(&json!(-5)), std::time::Duration::ZERO);
    assert_eq!(
        tools::wait_timeout(&Value::Null),
        std::time::Duration::from_secs(60)
    );
}

#[test]
fn a_batch_is_an_invalid_request() {
    let (server, sink) = new_server();
    server.handle_line(r#"[{"jsonrpc":"2.0","id":1,"method":"ping"}]"#);
    assert_eq!(sink.messages()[0]["error"]["code"], -32600);
}

#[test]
fn a_run_owns_its_files_but_not_a_longer_runs() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    for f in [
        "fit.v2.log",
        "fit.v2.results.parquet",
        "fit.results.parquet",
        "fitx.log",
    ] {
        std::fs::write(p(f), "").unwrap();
    }
    assert_eq!(
        fqtl_rs::io::results::output_files(&p("fit")).unwrap(),
        [p("fit.results.parquet")]
    );
    assert_eq!(
        fqtl_rs::io::results::output_files(&p("fit.v2")).unwrap(),
        [p("fit.v2.log"), p("fit.v2.results.parquet")]
    );
    assert!(fqtl_rs::io::results::output_files(&p("new"))
        .unwrap()
        .is_empty());
}

#[test]
fn results_keep_the_highest_pips_over_many_rows_and_skip_nan() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("fit").to_str().unwrap().to_owned();
    std::fs::write(format!("{out}.parameters.json"), "{}").unwrap();
    // pips in a scrambled order, so the top list fills, drops and refills
    let mut rows = String::from("pos\tsnp_id\ttrait\tpip\n");
    for k in 0..200 {
        let pip = ((k * 37) % 200) as f64 / 200.0;
        rows += &format!("{}\trs{k}\ty\t{pip}\n", k + 1);
    }
    rows += "501\trsnan\ty\tNaN\n";
    table(
        format!("{out}.results.parquet"),
        &results_schema(&["trait"], &[]),
        &rows,
    );
    table(
        format!("{out}.credible_sets.parquet"),
        &credible_sets_schema(&["trait"]),
        "trait\tblock\tcs\tsnp_id\talpha\tcum_alpha\n\
         y\t0\t1\trs1\t0.6\t0.6\n\
         y\t0\t1\trs2\t0.38\t0.98\n\
         y\t0\t2\trs2\t0.97\t0.97\n",
    );

    let r = call("results", json!({"output": out}))["structuredContent"].clone();
    let pips: Vec<f64> = r["top_variants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["pip"].as_f64().unwrap())
        .collect();
    let expected: Vec<f64> = (180..200).rev().map(|k| k as f64 / 200.0).collect();
    assert_eq!(pips, expected);
    assert_eq!(r["num_credible_sets"], 2);
    let sets = r["credible_sets"].as_array().unwrap();
    assert_eq!(sets[0]["coverage"], 0.98);
    // rs2 is in both sets and has its PIP in each
    let rs2_pip = 74.0 / 200.0;
    assert_eq!(sets[0]["top"][1]["pip"], rs2_pip);
    assert_eq!(sets[1]["top"][0]["pip"], rs2_pip);
}

/// Variants go by name in the credible sets: the same name in another block
/// is another variant, and one twice in a block could be either.
#[test]
fn results_tell_variants_of_one_name_apart() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("fit").to_str().unwrap().to_owned();
    std::fs::write(format!("{out}.parameters.json"), "{}").unwrap();
    table(
        format!("{out}.results.parquet"),
        &results_schema(&["trait"], &[]),
        "chr\tpos\tsnp_id\ttrait\tblock\tpip\tcs\n\
         1\t100\trs1\ty\t0\t0.9\t1\n\
         1\t200\t.\ty\t0\t0.3\t1\n\
         1\t300\t.\ty\t0\t0.2\t.\n\
         2\t100\trs1\ty\t1\t0.1\t.\n",
    );
    table(
        format!("{out}.credible_sets.parquet"),
        &credible_sets_schema(&["trait"]),
        "trait\tblock\tcs\tsnp_id\talpha\tcum_alpha\n\
         y\t0\t1\trs1\t0.8\t0.8\n\
         y\t0\t1\t.\t0.2\t1.0\n",
    );
    let r = call("results", json!({"output": out}))["structuredContent"].clone();
    let top = &r["credible_sets"][0]["top"];
    let at = |v: &Value| (v["chr"].clone(), v["pos"].clone(), v["pip"].clone());
    assert_eq!(at(&top[0]), (json!("1"), json!(100), json!(0.9)));
    assert_eq!(at(&top[1]), (json!(null), json!(null), json!(null)));
    let first = &r["top_variants"][0];
    assert_eq!(at(first), (json!("1"), json!(100), json!(0.9)));
    assert_eq!(first["block"], 0);
    assert_eq!(r["top_variants"][3]["block"], 1);
}
