//! An MCP client for the integration tests: `fqtl mcp` on a pipe.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// The fqtl binary under test.
pub fn fqtl() -> Command {
    Command::new(env!("CARGO_BIN_EXE_fqtl"))
}

/// `sim` flags for a command still going seconds later (a long
/// Wright–Fisher simulation).
pub fn slow_flags() -> Value {
    json!({"genotypes": "wright-fisher", "num-individuals": 2000, "num-snps": 200000,
           "ne": 2000, "num-generations": 2000})
}

pub struct Client {
    pub stdin: ChildStdin,
    pub stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Client {
    /// `fqtl mcp` run by `server` (the binary, with its folder and
    /// environment set), with a client on its stdin and stdout.
    pub fn spawn(mut server: Command) -> (Child, Client) {
        let mut server = server
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let client = Client {
            stdin: server.stdin.take().unwrap(),
            stdout: BufReader::new(server.stdout.take().unwrap()),
            next_id: 0,
        };
        (server, client)
    }

    pub fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        writeln!(self.stdin, "{msg}").unwrap();
        loop {
            let mut line = String::new();
            assert!(
                self.stdout.read_line(&mut line).unwrap() > 0,
                "server closed stdout"
            );
            let msg: Value = serde_json::from_str(&line)
                .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line}"));
            assert_eq!(msg["jsonrpc"], "2.0", "{msg}");
            if msg["id"] == id {
                return msg;
            }
        }
    }

    /// A tool's structured result; panics on a tool error.
    pub fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        let result = &reply["result"];
        assert!(result.get("isError").is_none(), "{name}: {reply}");
        result["structuredContent"].clone()
    }

    /// A tool's error message; panics if the call succeeds.
    pub fn tool_error(&mut self, name: &str, arguments: Value) -> String {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(reply["result"]["isError"], true, "{name}: {reply}");
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_owned()
    }

    /// End the server by closing its stdin; it must exit cleanly.
    pub fn close(self, mut server: Child) {
        drop(self.stdin);
        assert!(server.wait().unwrap().success());
    }
}
