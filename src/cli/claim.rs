//! A run's claim on its output prefix, so no run overwrites another's
//! outputs and a stopped run's prefix can be run again.

use anyhow::{bail, ensure, Context, Result};
use fqtl_rs::io::results::{output_path, PARAMETERS_FILE};
use fqtl_rs::io::text::mkdir_parent;
use log::warn;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

/// A run's hold on its output prefix: `{out}.parameters.json`, empty and
/// locked while the run lives. A run that stops without writing it (killed,
/// out of time or memory) leaves the file empty and unlocked, and the next run
/// on the prefix takes its place.
pub struct OutputClaim {
    path: String,
    _file: File,
}

impl OutputClaim {
    /// Give the prefix back after a failed run: remove the file if it is still
    /// empty.
    pub fn release(self) {
        if std::fs::metadata(&self.path).is_ok_and(|m| m.len() == 0) {
            if let Err(e) = std::fs::remove_file(&self.path) {
                warn!("removing {}: {e}", self.path);
            }
        }
    }
}

/// Claim the prefix `out` for a run: create `{out}.parameters.json` (and its
/// directory), empty until the run finishes and writes it, and lock it while
/// the run lives. Fails if a finished run wrote the file (outputs are never
/// overwritten) or a live run holds it; an empty file no run holds is taken
/// over.
pub fn claim_output(out: &str) -> Result<OutputClaim> {
    mkdir_parent(out)?;
    let path = output_path(out, PARAMETERS_FILE);
    let existed = Path::new(&path).exists();
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("opening {path}"))?;
    ensure!(
        file.metadata()?.len() == 0,
        "{path} exists: a run already wrote to the output prefix {out}. Outputs are \
         never overwritten: choose another --output, or remove that run's files"
    );
    match try_lock(&file) {
        Ok(true) if existed => {
            warn!("{path}: the last run on {out} did not finish; this one takes its place")
        }
        Ok(true) => {}
        Ok(false) => bail!("a run on the output prefix {out} is still going ({path})"),
        Err(e) if existed => bail!(
            "{path} is empty: a run on {out} is going or was stopped, and this file \
             system cannot lock files to tell which ({e}). Remove {path} to run again"
        ),
        // the claim stands on the file alone; a stopped run's needs removing
        Err(e) => warn!("{path}: cannot lock ({e})"),
    }
    Ok(OutputClaim { path, _file: file })
}

/// Lock `file` for this process without waiting: `true` if locked, `false`
/// if another holds it. The lock goes when the file closes, which the OS does
/// for a process however it ends.
fn try_lock(file: &File) -> std::io::Result<bool> {
    // SAFETY: flock on a descriptor `file` owns and keeps open
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(true);
    }
    let e = std::io::Error::last_os_error();
    if e.kind() == std::io::ErrorKind::WouldBlock {
        Ok(false)
    } else {
        Err(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fqtl_rs::io::results::write_parameters;
    use serde_json::json;

    #[test]
    fn a_prefix_is_claimed_once_and_given_back_only_unwritten() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("sub/run").to_str().unwrap().to_owned();
        let claim = claim_output(&out).unwrap();
        let err = claim_output(&out).err().unwrap().to_string();
        assert!(err.contains("still going"), "{err}");
        claim.release();
        let claim = claim_output(&out).unwrap();
        write_parameters(&out, "fit-x", "k", json!({}), json!({})).unwrap();
        claim.release();
        let err = claim_output(&out).err().unwrap().to_string();
        assert!(err.contains("never overwritten"), "{err}");
    }

    #[test]
    fn a_run_that_stopped_without_finishing_leaves_its_prefix_to_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("run").to_str().unwrap().to_owned();
        // killed: the file stays, empty, and its lock goes with the process
        drop(claim_output(&out).unwrap());
        assert!(Path::new(&output_path(&out, PARAMETERS_FILE)).exists());
        claim_output(&out).unwrap();
    }
}
