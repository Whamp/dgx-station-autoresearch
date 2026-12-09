//! Opt-in `DS_PROFILE_ENGRAM=1` timing for the GGUF Engram worker.
//!
//! Each gathered segment and Engram table prints one stderr line with its start time
//! after job submission, a separate single-threaded hashing time, the gather wall time,
//! and the process page-fault deltas. A major fault reads a page from `NVMe`; a minor
//! fault maps a page that is already in the Linux page cache.

use std::ops::Range;
use std::time::{Duration, Instant};

use ds_config::ds41;
use ds_engram::EngramHasher;

/// Timing and fault counters for one segment of one Engram table.
pub(super) struct EngramProbe {
    hash: Duration,
    started: Instant,
    faults: (i64, i64),
}

impl EngramProbe {
    /// Time hashing alone, then mark the start of the gather that repeats it.
    pub(super) fn start(
        hasher: &EngramHasher,
        layer: usize,
        tokens: &[u32],
        histories: &[[i64; 3]],
    ) -> Self {
        let hashing = Instant::now();
        let mut rows = [0; ds41::ENGRAM_HASH_COLS];
        for (history, &token) in histories.iter().zip(tokens) {
            hasher.hash_single(layer, history, token, &mut rows);
            std::hint::black_box(&rows);
        }
        let hash = hashing.elapsed();
        Self {
            hash,
            started: Instant::now(),
            faults: page_faults(),
        }
    }

    #[expect(
        clippy::print_stderr,
        reason = "opt-in DS_PROFILE_ENGRAM report that scripts parse from stderr"
    )]
    pub(super) fn report(self, epoch: u32, submitted: Instant, rows: &Range<usize>, layer: usize) {
        let gather = self.started.elapsed();
        let (major, minor) = page_faults();
        eprintln!(
            "DS_PROFILE_ENGRAM epoch={epoch} seg={} rows={} layer={layer} start_ms={:.3} \
             hash_ms={:.3} gather_ms={:.3} majflt={} minflt={}",
            rows.start,
            rows.len(),
            self.started.saturating_duration_since(submitted).as_secs_f64() * 1e3,
            self.hash.as_secs_f64() * 1e3,
            gather.as_secs_f64() * 1e3,
            major - self.faults.0,
            minor - self.faults.1,
        );
    }
}

/// Print how long the runner blocked waiting for the worker to finish a job.
#[expect(
    clippy::print_stderr,
    reason = "opt-in DS_PROFILE_ENGRAM report that scripts parse from stderr"
)]
pub(super) fn report_finish_wait(waited: Duration) {
    eprintln!(
        "DS_PROFILE_ENGRAM_FINISH wait_ms={:.3}",
        waited.as_secs_f64() * 1e3
    );
}

/// Process-wide `(major, minor)` page-fault counts.
fn page_faults() -> (i64, i64) {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is a writable, zero-initialized `rusage` that the call fills in.
    let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if status != 0 {
        return (0, 0);
    }
    // SAFETY: `getrusage` returned success, so it initialized `usage`; the zeroed
    // start is also a valid `rusage`.
    let usage = unsafe { usage.assume_init() };
    (usage.ru_majflt, usage.ru_minflt)
}
