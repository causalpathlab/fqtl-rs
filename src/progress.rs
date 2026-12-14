//! Progress of a long loop as plain log lines, `fitted 37/120 blocks, 4m12s
//! elapsed, ETA 9m30s`: one at every 5% done and at least once a minute
//! while items finish. Plain lines rather than a redrawn bar, because under
//! Slurm and the MCP server stderr is a file, and a job's status is the last
//! line of its log. They show without `--verbose` too: the quiet log filter
//! lets [`TARGET`] through at info.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The log target of every progress line.
pub const TARGET: &str = "fqtl_rs::progress";

/// How many reports a loop gets at most from its share done, 1 every 5%.
const STEPS: usize = 20;
/// The longest wait between reports while items keep finishing.
const EVERY: Duration = Duration::from_secs(60);

/// Counts finished items of a loop, from any thread, and logs its progress.
pub struct Progress {
    verb: &'static str,
    unit: &'static str,
    total: usize,
    start: Instant,
    state: Mutex<State>,
}

struct State {
    done: usize,
    last_report: Instant,
}

impl Progress {
    /// `verb` and `unit` make the line: `{verb} {done}/{total} {unit}, ...`.
    pub fn new(verb: &'static str, total: usize, unit: &'static str) -> Self {
        let start = Instant::now();
        Self {
            verb,
            unit,
            total,
            start,
            state: Mutex::new(State {
                done: 0,
                last_report: start,
            }),
        }
    }

    /// One more item finished: logs the progress when it is time to.
    /// The line is logged under the lock, so lines from parallel threads come
    /// out in order and the last is the latest count.
    pub fn tick(&self) {
        let mut state = self.lock();
        if let Some(line) = self.advance(&mut state, Instant::now()) {
            log::info!(target: TARGET, "{line}");
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Count one more item done at time `now`, returning the line to log, if
    /// it is time to.
    fn advance(&self, state: &mut State, now: Instant) -> Option<String> {
        state.done += 1;
        let done = state.done;
        let step = |k: usize| k * STEPS / self.total.max(1);
        let due = done >= self.total
            || step(done) > step(done - 1)
            || now.duration_since(state.last_report) >= EVERY;
        if !due {
            return None;
        }
        state.last_report = now;
        Some(self.line_at(done, now))
    }

    /// The progress line once `done` items have finished, at time `now`.
    fn line_at(&self, done: usize, now: Instant) -> String {
        let (verb, unit, total) = (self.verb, self.unit, self.total);
        let elapsed = now.duration_since(self.start);
        let took = format_duration(elapsed);
        if done >= total {
            return format!("{verb} {done}/{total} {unit} in {took}");
        }
        let left = format_duration(eta(elapsed, done, total));
        format!("{verb} {done}/{total} {unit}, {took} elapsed, ETA {left}")
    }
}

/// Time left if the `total - done` items to go take as long on average as
/// the `done` (at least 1, at most `total`) that took `elapsed`.
fn eta(elapsed: Duration, done: usize, total: usize) -> Duration {
    elapsed.mul_f64((total - done) as f64 / done as f64)
}

/// `9s`, `4m12s`, `1h02m`: to the second under an hour, to the minute over.
fn format_duration(d: Duration) -> String {
    let s = d.as_secs();
    match (s / 3600, s / 60 % 60, s % 60) {
        (0, 0, sec) => format!("{sec}s"),
        (0, min, sec) => format!("{min}m{sec:02}s"),
        (h, min, _) => format!("{h}h{min:02}m"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: fn(u64) -> Duration = Duration::from_secs;

    #[test]
    fn progress_shows_without_verbose() {
        let filter = crate::io::text::QUIET_LOG_FILTER;
        assert!(filter.split(',').any(|d| d == format!("{TARGET}=info")));
    }

    #[test]
    fn eta_is_the_average_time_of_the_done_times_those_to_go() {
        assert_eq!(eta(S(60), 3, 12), S(180));
        assert_eq!(eta(S(60), 12, 12), S(0));
        assert_eq!(eta(S(10), 1, 4), S(30));
    }

    #[test]
    fn durations_read_to_the_second_under_an_hour() {
        assert_eq!(format_duration(S(0)), "0s");
        assert_eq!(format_duration(S(9)), "9s");
        assert_eq!(format_duration(S(252)), "4m12s");
        assert_eq!(format_duration(S(3599)), "59m59s");
        assert_eq!(format_duration(S(3720)), "1h02m");
        assert_eq!(format_duration(Duration::from_millis(9_900)), "9s");
    }

    #[test]
    fn the_line_has_the_count_the_time_and_the_eta() {
        let p = Progress::new("fitted", 120, "blocks");
        let t = p.start;
        assert_eq!(
            p.line_at(37, t + S(252)),
            "fitted 37/120 blocks, 4m12s elapsed, ETA 9m25s"
        );
        assert_eq!(
            p.line_at(120, t + S(3720)),
            "fitted 120/120 blocks in 1h02m"
        );
    }

    /// Ticks at `secs` after the start, returning those that reported.
    fn reported(p: &Progress, secs: &[u64]) -> Vec<usize> {
        let t = p.start;
        (1..)
            .zip(secs)
            .filter(|&(_, &s)| p.advance(&mut p.lock(), t + S(s)).is_some())
            .map(|(done, _)| done)
            .collect()
    }

    #[test]
    fn reports_at_every_twentieth_and_the_last() {
        let p = Progress::new("fitted", 100, "blocks");
        let secs: Vec<u64> = (1..=100).collect();
        let expected: Vec<usize> = (1..=20).map(|k| 5 * k).collect();
        assert_eq!(reported(&p, &secs), expected);
    }

    #[test]
    fn reports_every_item_when_there_are_few() {
        let p = Progress::new("fitted", 3, "blocks");
        assert_eq!(reported(&p, &[1, 2, 3]), [1, 2, 3]);
    }

    #[test]
    fn reports_after_a_minute_without_one() {
        // 1000 items: a step is 50; item 7 comes 61s after the start
        let p = Progress::new("fitted", 1000, "blocks");
        assert_eq!(reported(&p, &[1, 2, 3, 4, 5, 6, 61, 62]), [7]);
    }
}
