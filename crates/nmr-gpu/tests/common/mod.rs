//! Cross-thread and cross-process GPU serialization helper for `nmr-gpu` integration tests.
//!
//! Ensures concurrent `cargo test` worker threads and parallel integration-test binaries do not
//! contend on the hardware WebGPU queue (preventing spurious wall-clock inflation on sub-5s
//! throughput gates and 60s device-poll timeouts).

use std::fs::{File, OpenOptions};
use std::sync::{Mutex, MutexGuard};

static IN_PROCESS_GPU_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard holding both the in-process mutex and an exclusive cross-process OS advisory lock.
pub struct GpuTestGuard {
    // Drop `_file` (releasing the OS lock) before `_thread_guard` so lock acquisition and
    // release follow strict LIFO ordering across threads and processes.
    _file: File,
    _thread_guard: MutexGuard<'static, ()>,
}

/// Acquire exclusive access to the shared hardware WebGPU adapter for the duration of a test.
pub fn acquire_gpu_test_lock() -> GpuTestGuard {
    let thread_guard = IN_PROCESS_GPU_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let lock_path = std::env::temp_dir().join("ferric_nmr_gpu_integration_test.lock");
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap_or_else(|e| {
            panic!(
                "failed to open GPU test lock file {}: {e}",
                lock_path.display()
            )
        });
    file.lock().unwrap_or_else(|e| {
        panic!(
            "failed to acquire exclusive GPU test lock on {}: {e}",
            lock_path.display()
        )
    });
    GpuTestGuard {
        _file: file,
        _thread_guard: thread_guard,
    }
}
