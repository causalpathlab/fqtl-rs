//! Running the `fqtl` command.

use std::ffi::OsStr;
use std::fmt::Debug;
use std::process::{Command, Output};

fn fqtl<S: AsRef<OsStr>>(args: &[S]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(args)
        .output()
        .expect("run fqtl")
}

/// A run that must succeed.
pub fn ok<S: AsRef<OsStr> + Debug>(args: &[S]) {
    let out = fqtl(args);
    assert!(
        out.status.success(),
        "fqtl {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The error of a run that must fail.
pub fn fails<S: AsRef<OsStr> + Debug>(args: &[S]) -> String {
    let out = fqtl(args);
    assert!(!out.status.success(), "fqtl {args:?} should fail");
    String::from_utf8_lossy(&out.stderr).into_owned()
}
