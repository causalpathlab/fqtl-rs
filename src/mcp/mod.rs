//! `fqtl mcp`: fqtl's commands as Model Context Protocol tools, served on
//! stdio (line-delimited JSON-RPC 2.0).
//!
//! - The command line is the single source of truth: tool schemas and help
//!   come from clap's definition, and a run's flags are checked with clap's
//!   own parser before anything starts.
//! - A run re-runs fqtl's own binary (`current_exe`) as a background job in its
//!   own process group; its log goes to `{out}.log`, and `{out}.cmd.sh`
//!   replays it. Outputs are never overwritten.
//! - Jobs live in memory and end with the server.
//! - stdout carries the protocol only; every log goes to stderr.

mod jobs;
mod protocol;
mod results;
mod tools;

#[cfg(test)]
mod tests;

pub use protocol::Server;
pub use tools::{check_command, parse_argv};

use anyhow::Result;
use std::io::BufRead;
use std::sync::Arc;

/// Serve on stdin/stdout until stdin closes, then end the running jobs.
pub fn serve() -> Result<()> {
    log::info!("fqtl mcp: serving on stdio");
    let server = Server::new(Box::new(std::io::stdout()));
    // jobs end on every way out of here, an error or a panic included (and,
    // on Linux, the kernel ends them if this process is killed)
    let _shutdown = Shutdown(Arc::clone(&server));
    for line in std::io::stdin().lock().split(b'\n') {
        // a line that is not UTF-8 is read with replacement characters (and,
        // if that leaves no JSON, gets a parse error), not the end of the server
        let line = String::from_utf8_lossy(&line?).into_owned();
        if !line.trim().is_empty() {
            server.handle_line(&line);
        }
    }
    Ok(())
}

struct Shutdown(Arc<Server>);

impl Drop for Shutdown {
    fn drop(&mut self) {
        // the jobs live only as long as the server
        self.0.jobs.shutdown();
    }
}
