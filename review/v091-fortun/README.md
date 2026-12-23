# FortuN 0.9.1 review delta

- Base: [official Vodka 0.9.1](https://git.gtahub.st/skuza/vodka/releases/tag/v0.9.1), pinned in `manifest.json`.
- Added source: `added/` preserves paths relative to the upstream checkout.
- Integration: `patches/` contains one unified diff per modified upstream file.
- Includes Heap V3.4.1, [placed RT #4573](https://github.com/larpcity/larp/pull/4573), [recording priority #6004](https://github.com/larpcity/larp/pull/6004), diagnostics, memory and PGO support.
- Review only: reconstruct from the pinned upstream, apply the patches, and overlay the added files in authorized GitHub Actions; no game files, binaries, profiling data, or upstream history included here.
- Local-only notes excluded; the CI-only error message was de-identified. Source and integration have not been built or tested for this PR.