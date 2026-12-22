//! Frame-job context pool expansion from @notgoodatstocks (#4882),
//! originally Vilocity 85e8db98 (GPL-3.0-or-later). Only the startup
//! call for this pool changes. All other pool sizes use the original lookup.

use std::sync::atomic::{AtomicUsize, Ordering};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const CALL: usize = 0x5ad_a160;
const ORIGINAL: [u8; 5] = [0xe8, 0xdb, 0x4d, 0x5f, 0xff];
const POOL_SIZE: usize = 0x50c_ef40;
static LOOKUP: AtomicUsize = AtomicUsize::new(0);

fn expanded(count: u32) -> u32 {
    // About 38.5 KB each. Limit growth to 4096 contexts without ever shrinking the pool.
    count.saturating_mul(4).min(4096).max(count)
}

extern "system" fn batch_count(table: usize, buckets: u32, pool: u32, default: u32) -> u32 {
    // SAFETY: install publishes the original target with this ABI before redirecting the call.
    let lookup: extern "system" fn(usize, u32, u32, u32) -> u32 =
        unsafe { std::mem::transmute(LOOKUP.load(Ordering::Acquire)) };
    let original = lookup(table, buckets, pool, default);
    let contexts = expanded(original);
    tracing::info!(original, contexts, "frame batch pool size");
    contexts
}

/// # Safety
/// The image for `hash` must be mapped at `base` and title execution must not have started.
pub(super) unsafe fn install(hash: &str, base: usize) {
    // Each guard checks its own site. Either one can operate independently.
    if larp_loader::enable_frame_batch_take(hash, base) {
        tracing::info!("frame batch take recovery enabled");
    } else {
        tracing::warn!("frame batch take recovery unavailable for this title image");
    }
    if hash != BUILD {
        return;
    }
    LOOKUP.store(base + POOL_SIZE, Ordering::Release);
    // SAFETY: the mapped build and original call bytes identify the lookup.
    // The hook takes its four arguments and returns the same count type.
    if let Err(error) =
        unsafe { larp_loader::call_site(base + CALL, &ORIGINAL, batch_count as *const () as usize) }
    {
        tracing::warn!(%error, "frame batch pool expansion unavailable");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_call_targets_the_pool_size_lookup() {
        assert_eq!(ORIGINAL[0], 0xe8);
        let displacement = i32::from_le_bytes(ORIGINAL[1..].try_into().unwrap());
        assert_eq!(
            (CALL + 5).wrapping_add_signed(displacement as isize),
            POOL_SIZE
        );
    }

    #[test]
    fn forwards_the_lookup_arguments_and_expands_three_to_twelve() {
        extern "system" fn lookup(table: usize, buckets: u32, pool: u32, default: u32) -> u32 {
            if (table, buckets, pool, default) == (0x1_2345_6789, 16, 73, 1) {
                3
            } else {
                0
            }
        }
        LOOKUP.store(lookup as *const () as usize, Ordering::Release);
        assert_eq!(batch_count(0x1_2345_6789, 16, 73, 1), 12);
    }

    #[test]
    fn limits_growth_without_shrinking_or_wrapping() {
        for (count, expected) in [
            (0, 0),
            (1, 4),
            (1024, 4096),
            (1025, 4096),
            (5000, 5000),
            (u32::MAX, u32::MAX),
        ] {
            assert_eq!(expanded(count), expected);
        }
    }
}
