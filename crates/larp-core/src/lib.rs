//! Shared plumbing for every larp crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod config;
pub mod logging;
pub mod pad;
pub mod policy;
pub mod switch;

/// Write LLVM instrumentation before the title bypasses CRT atexit.
#[inline]
pub fn flush_pgo_profile() {
    #[cfg(vodka_pgo_training)]
    {
        unsafe extern "C" {
            fn __llvm_profile_set_filename(filename: *const std::ffi::c_char);
            fn __llvm_profile_dump() -> std::ffi::c_int;
        }
        // Only the training executable links the LLVM profile runtime.
        // dump marks the profile written, so a later atexit will not duplicate it.
        static DUMPED: std::sync::Once = std::sync::Once::new();
        DUMPED.call_once(|| {
            // Some Windows shutdown paths skip runtime initialization/atexit.
            // Set the explicit destination through LLVM's runtime API (which copies it).
            if let Some(path) = std::env::var("LLVM_PROFILE_FILE").ok()
                .and_then(|path| std::ffi::CString::new(path).ok())
            {
                // SAFETY: the string is NUL-terminated and LLVM copies the pattern.
                unsafe { __llvm_profile_set_filename(path.as_ptr()) };
            }
            // SAFETY: LLVM's profiling runtime owns its process-wide counters.
            let status = unsafe { __llvm_profile_dump() };
            if status != 0 {
                tracing::warn!(status, "PGO training: profile write failed");
            } else {
                tracing::info!("PGO training: profile written");
            }
        });
    }
}

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};

/// Temporary test directory. Never remove a pre-existing folder.
#[cfg(test)]
struct Scratch(std::path::PathBuf);

#[cfg(test)]
impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("larp-core-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

#[cfg(test)]
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
