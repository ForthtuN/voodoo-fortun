# Custom Vodka ports
- Rohan #4573: https://github.com/larpcity/larp/pull/4573 — LARP_COMMITTED_RT_PLACED_TEST=1.
- Recording priority #6004: https://github.com/larpcity/larp/pull/6004 — enabled with LARP_OPT_RECORD_PRIORITY=1.
- Heap V3.4.1: https://github.com/ForthtuN/larp/commit/12a24535251b401ab62cfa182b2a156a067d37fd — opt-in, profile scripts/heap-v341.psd1.
- Pipeline/FG diagnostics: `LARP_STALL_DIAGNOSTICS=1`; GPU wait reason breakdown in hitch logs.
- [Vodka v0.7.1](https://github.com/skuza-oss/vodka/releases/tag/v0.7.1): keep upstream `LARP_RECORD_PRIORITY=0` when using #6004.
- Adapt post-hitch diagnostics to v0.7.1's fallible host initialization.
- [Vodka v0.7.5](https://github.com/skuza-oss/vodka/releases/tag/v0.7.5): retain custom Heap, Rohan, #6004, Scratch VRAM and stall diagnostics.
- Keep the Reflex 2 Frame Warp runtime available through Get Runtimes; Frame Warp itself remains off by default.
- Port launcher-only [PR #2598](https://github.com/skuza-oss/vodka/pull/2598): RTX 40/50 native DLSS FG 2× skips MFG-Unlocker without changing saved 3×/4× preference.
- Resolve `nvngx_latewarp.dll` independently from `nvngx_dlss.dll` so the optional Frame Warp runtime works with split runtime folders.
- Align the 16/18-thread texture-reader regression test with upstream [#2600](https://github.com/skuza-oss/vodka/pull/2600), and the 74-column F10 status text with [#2613](https://github.com/skuza-oss/vodka/pull/2613).
- Keep translator priority at Demand (default) so background work yields to title threads; keep Early and Largest First off for the tested FIFO baseline.
- Enable v0.7.4 audio worker priority (retained in 0.7.5); retain 8 subrender workers on this 16-thread CPU.
- [Vodka v0.7.7](https://github.com/skuza-oss/vodka/releases/tag/v0.7.7): integrate copy-slab reservations, scratch trim accounting and FG fence safety.
- [Rust PGO](https://doc.rust-lang.org/rustc/profile-guided-optimization.html): instrumented training, exact-source profile validation, optimized runtime packaging.

- [Vodka 0.9.0 RC1](https://github.com/skuza-oss/vodka/releases/tag/v0.9.0-rc.1): port Heap, RT, recording priority and verified PGO.

- [Vodka 0.9.0 RC2](https://github.com/skuza-oss/vodka/releases/tag/v0.9.0-rc.2): apply upstream buffer rollback to Heap V3.4.1.
