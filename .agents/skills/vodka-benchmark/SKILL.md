---
name: vodka-benchmark
description: "Run or assess a controlled VODKA performance comparison with frame-time and cache evidence."
---

# Compare builds

Use the visual regression procedure in [performance](../../../docs/development/performance.md) with every benchmark. Capture separate runs, calibrate using unchanged controls and inspect the actual output. Report scene coverage, unexpected differences and paths to private evidence. Follow docs/visual-regression.md. Use the intended checkout's scripts/virage/run-vodka-virage.ps1 with -Profile and scripts/virage/compare-virage-runs.py with the artifact-bound review. This applies to unattended runs too. Keep the external suite for tracks and zone data and the pinned recorder for VIrage. Re-collect pre-v1 baselines missing profileLock or gameExit. Reject legacy runs without v1 seals. For release collection use scripts/verify-release-gate.ps1 -Mode Full -CollectPlan and resume with -Resume as described in docs/visual-regression.md. Require shader_misses=0, high-resolution keyframes, 16x16 local differences and direct MP4 inspection for indoor shadows, city day and night, fast-drive and rain. Never promote a change on frame times alone.

Apply the local performance delegation preferences when present. Parallelize analysis of independent bottlenecks on completed captures. Keep all timed runs with one owner and defer heavy analysis until those runs finish.

Read [performance](../../../docs/development/performance.md). Respect a paused investigation. For an analysis-only request use existing captures. When new runs are authorized, give one owner exclusive access to the test machine. Suspend competing builds, scans and samplers you own.

Record exact build IDs and settings. Use the same isolated scenario, input timeline, camera, adapter, driver, limiter and frame generation state. Keep separate caches per build and establish equally warm starts. Verify the scene and input state before scoring. Alternate the order and retain failed attempts with reasons.

Export raw frame intervals and monotonic markers outside Git. Use the same scoring window in both builds. Record medians across repeats, tails, worst gaps and duration-normalized hitch counts. Separate base frames from displayed frames. Cross-check any outlier with logs or a trace before naming its cause. Change one variable for the next discriminating run.

Read [automatic frame pacing](../../../docs/visual-regression.md#automatic-frame-pacing). Report each pass's baseline and candidate median and p95 absolute frame-time changes, jumps over 10 ms, total pairs and jump percentage. Include the separate 10 to 30 second section for `city-cpu-night`. Inspect the comparator's `PACING` checks and `observed.pacing_review_flags` even on PASS or higher FPS. Recollect incomplete or unavailable evidence. Keep worsening flags advisory until repeated matched controls establish hard budgets.

Return the run matrix, formula, exclusions, variability and any regression, even if the mean improved. Never generalize a synthetic speedup to gameplay.

## Hot-path regression guard

Tag any change touching `crates/larp-gpu/src/draw.rs`, `host.rs`, `barriers.rs`, `list/`, `list/thin.rs`, `rt.rs`, `descriptor/`, or `pager.rs` as a hot-path branch:

- **Dedicated speed-only review:** Assign one independent reviewer with this exact sole job: "For every barrier, copy, lock, allocation, map or flush this diff adds or reroutes: name the loop it sits in (per frame, list, pass, draw or miss), estimate how many times it fires per frame in a city scene, and say whether it splits a render pass or forces a GPU sync. If you cannot bound it to O(1) per frame or list, flag it as a blocker until it is measured. Do not review correctness."
- **Isolation and re-smoke:** Every hot-path branch or review-driven polish edit touching hot files gets its own commit (never bundle hot-file tweaks into a multi-file chore commit) and resets the measurement. Run a 2-minute `city-cpu-night` smoke check against `scripts/virage/baseline.v1.json` before the next hot-path merge.
- **Two-tier abort gate (smoke and PGO training):**
  - **Hard stop (abort immediately):** >15% FPS drop, doubled hitches or `thin_wait_ms`, or inline `card_copies` above `scripts/virage/baseline.v1.json` caps vs the standing baseline (smoke) or same-commit non-PGO smoke (PGO training).
  - **Investigate (5-15% FPS drop):** Rerun once to rule out noise, then bisect before continuing or training PGO.
