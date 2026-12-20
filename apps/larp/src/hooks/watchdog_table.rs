//! #4766: a lookup with no match and no empty byte can scan forever.
//! After the last distinct group, take the existing not-found branch.
//! This bounds the lookup only. It cannot restore missing entries.

struct Probe {
    rva: usize,
    original: [u8; 12],
    wrap: &'static [u8],
}

// After vpsignb / vpmovmskb / test, a nonzero mask already means stop.
// Otherwise the next index wraps if ((index + 1) ^ hash) & mask == 0.
// Convert that equality to a nonzero mask for the original JNE.
const FIRST: Probe = Probe {
    rva: 0x1c648,
    original: [
        0xc4, 0xe2, 0x79, 0x08, 0xc0, 0xc5, 0x79, 0xd7, 0xc0, 0x45, 0x85, 0xc0,
    ],
    wrap: &[
        0x44, 0x8d, 0x49, 0x01, // lea r9d,[rcx+1]
        0x41, 0x31, 0xe9, // xor r9d,ebp
        0x41, 0x85, 0xd1, // test r9d,edx
        0x41, 0x0f, 0x94, 0xc0, // setz r8b (r8d was zero)
        0x45, 0x85, 0xc0, // test r8d,r8d
    ],
};

const SECOND: Probe = Probe {
    rva: 0x73ef,
    original: [
        0xc4, 0xe2, 0x71, 0x08, 0xc9, 0xc5, 0x79, 0xd7, 0xd9, 0x45, 0x85, 0xdb,
    ],
    wrap: &[
        0x89, 0xd6, // mov esi,edx
        0xc1, 0xee, 0x07, // shr esi,7
        0x45, 0x8d, 0x5a, 0x01, // lea r11d,[r10+1]
        0x41, 0x31, 0xf3, // xor r11d,esi
        0x45, 0x85, 0xc3, // test r11d,r8d
        0x41, 0x0f, 0x94, 0xc3, // setz r11b
        0x45, 0x0f, 0xb6, 0xdb, // movzx r11d,r11b
        0x45, 0x85, 0xdb, // test r11d,r11d
    ],
};

impl Probe {
    fn stub(&self) -> Vec<u8> {
        let mut code = self.original.to_vec();
        code.extend([0x75, self.wrap.len() as u8]); // jne ret
        code.extend(self.wrap);
        code.push(0xc3);
        code
    }
}

pub(super) fn install(hash: &str, base: usize) {
    if !std::env::var("LARP_TITLE_WATCHDOG").is_ok_and(|v| v.trim() == "table-probe") {
        return;
    }
    if !super::WATCHDOG_BUILD.eq_ignore_ascii_case(hash) {
        tracing::warn!("hook: table probe unavailable for this build");
        return;
    }
    // Check both sites before changing either. call_stub also checks each
    // instruction sequence again when it writes the call.
    for probe in [&FIRST, &SECOND] {
        // SAFETY: the known image is mapped and title threads have not started.
        let code = unsafe {
            std::slice::from_raw_parts((base + probe.rva) as *const u8, probe.original.len())
        };
        if code != probe.original {
            tracing::warn!(rva = probe.rva, "hook: unexpected table probe instructions");
            return;
        }
    }
    for probe in [&FIRST, &SECOND] {
        // SAFETY: whole instructions with no interior targets. Only the
        // empty mask and scratch registers change before the existing JNE.
        if let Err(error) =
            unsafe { larp_loader::call_stub(base + probe.rva, &probe.original, &probe.stub()) }
        {
            tracing::warn!(rva = probe.rva, %error, "hook: table probe guard not installed at this site");
        } else {
            tracing::info!(rva = probe.rva, "hook: bounded table probe enabled");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrapped(index: u32, mask: u32, hash: u32) -> bool {
        index.wrapping_add(1) & mask == hash & mask
    }

    #[test]
    fn displaced_instructions_end_at_the_original_branch() {
        assert_eq!(FIRST.rva + FIRST.original.len(), 0x1c654);
        assert_eq!(SECOND.rva + SECOND.original.len(), 0x73fb);
        assert_eq!(
            &FIRST.stub()[..12],
            b"\xc4\xe2\x79\x08\xc0\xc5\x79\xd7\xc0\x45\x85\xc0"
        );
        assert_eq!(
            &SECOND.stub()[..12],
            b"\xc4\xe2\x71\x08\xc9\xc5\x79\xd7\xd9\x45\x85\xdb"
        );
    }

    #[test]
    fn wrap_is_relative_to_the_first_group() {
        for mask in [0, 1, 3, 15, 255] {
            for hash in [0, 1, 0x254, u32::MAX] {
                for step in 0..=mask {
                    assert_eq!(
                        wrapped(hash.wrapping_add(step) & mask, mask, hash),
                        step == mask
                    );
                }
            }
        }
        assert!(wrapped(u32::MAX, u32::MAX, 0));
    }

    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    unsafe extern "system" fn probe_group(
        entry: *const u8,
        controls: *const u8,
        index: u32,
        mask: u32,
        hash: u32,
        second: u32,
    ) -> u8 {
        // Set up the two register layouts, then consume the returned flags
        // exactly as the title's JNE would. Preserve Win64 nonvolatiles.
        std::arch::naked_asm!(
            "mov rax, rcx",
            "vmovdqu xmm0, [rdx]",
            "vmovdqa xmm1, xmm0",
            "mov ecx, r8d",
            "mov r10d, r8d",
            "mov r8d, r9d",
            "mov edx, r9d",
            "cmp dword ptr [rsp + 48], 0",
            "je 2f",
            "mov edx, [rsp + 40]",
            "2:",
            "push rbp",
            "push rsi",
            "mov ebp, [rsp + 56]",
            "sub rsp, 40",
            "call rax",
            "setne al",
            "add rsp, 40",
            "pop rsi",
            "pop rbp",
            "ret",
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn native_probes_keep_valid_results_and_bound_zero_tables() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *const u8, bytes: usize, how: u32, protect: u32) -> *mut u8;
            fn VirtualFree(at: *mut u8, bytes: usize, how: u32) -> i32;
        }
        for (second, site) in [(false, &FIRST), (true, &SECOND)] {
            // SAFETY: a private executable test page containing the three
            // original instructions followed by a flag-preserving return.
            let page = unsafe {
                let p = VirtualAlloc(std::ptr::null(), 4096, 0x3000, 0x40);
                assert!(!p.is_null());
                std::ptr::copy_nonoverlapping(site.original.as_ptr(), p, site.original.len());
                p.add(site.original.len()).write(0xc3);
                p
            };
            let scan = |table: &[[u8; 16]], hash: u32| {
                let mask = table.len() as u32 - 1;
                let start = if second { hash >> 7 } else { hash };
                // One extra iteration detects the original unbounded loop
                // without ever hanging the test process.
                for step in 0..=mask + 1 {
                    let index = start.wrapping_add(step) & mask;
                    let group = &table[index as usize];
                    if group.contains(&42) {
                        return Some((true, step));
                    }
                    // SAFETY: the page and control bytes live through this call.
                    let stop = unsafe {
                        probe_group(page, group.as_ptr(), index, mask, hash, second.into())
                    };
                    if stop != 0 {
                        return Some((false, step));
                    }
                }
                None
            };
            let mut valid = [[0xfe; 16]; 8];
            valid[1][4] = 42;
            valid[2][8] = 0x80;
            let zero = [[0; 16]; 8];
            let hash = 0x305; // starts at 5 or 6, crosses group zero before the hit
            let hit = scan(&valid, hash);
            assert_eq!(hit, Some((true, if second { 3 } else { 4 })));
            valid[1][4] = 0;
            let miss = scan(&valid, hash);
            assert_eq!(miss, Some((false, if second { 4 } else { 5 })));
            assert_eq!(scan(&zero, hash), None);
            // SAFETY: no other thread uses the page, whose bytes match the site.
            unsafe { larp_loader::call_stub(page as usize, &site.original, &site.stub()).unwrap() };
            assert_eq!(scan(&valid, hash), miss);
            valid[1][4] = 42;
            assert_eq!(scan(&valid, hash), hit);
            for groups in [1, 2, 4, 8] {
                for hash in [0, 1, 0x305, 0xfeff_ffff] {
                    assert_eq!(
                        scan(&zero[..groups], hash),
                        Some((false, groups as u32 - 1))
                    );
                }
            }
            // SAFETY: the last call has returned and no code points into this page.
            assert_ne!(unsafe { VirtualFree(page, 0, 0x8000) }, 0);
        }
    }
}
