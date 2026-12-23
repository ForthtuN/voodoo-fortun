# FortuN 0.9.1 review delta

- Base: [official Vodka 0.9.1](https://git.gtahub.st/skuza/vodka/releases/tag/v0.9.1), pinned in `manifest.json`.
- Added source: `added/` preserves paths relative to the upstream checkout.
- Integration: `patches/` contains one unified diff per modified upstream file.
- Includes Heap V3.4.1, [placed RT #4573](https://github.com/larpcity/larp/pull/4573), [recording priority #6004](https://github.com/larpcity/larp/pull/6004), diagnostics, memory and PGO support.
- Review only: reconstruct from the pinned upstream, apply the patches, and overlay the added files in authorized GitHub Actions; no game files, binaries, profiling data, or upstream history included here.
- Local-only notes excluded; the CI-only error message was de-identified.
- Pre-merge: review the complete delta. Post-merge: manually dispatch public Windows Actions to test, build and verify that merged revision.
- Deployment reuses only the hash-pinned profile; collecting, approving, and adopting newly trained profiles is outside this workflow.
- New training requires independently attested LLVM profile_binary_id metadata from its producer; missing identity blocks collection and merging.
- Draft access: protect the fortun-pgo environment for main; only the initial retrieval step receives any optional FORTUN_DRAFT_READ_TOKEN.
- If needed, use an expiring Contents:read credential from a push-authorized actor, limited to this repository. Never publish the profile.