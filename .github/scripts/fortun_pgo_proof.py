"""Fail closed unless this release compilation consumed profile data on a hot GPU function."""
import hashlib
import json
import os
from pathlib import Path
import re

temp = Path(os.environ["RUNNER_TEMP"])
proof = temp / "fortun-proof"
def fail(s):
    raise SystemExit(s)

profile_hash = "e08b2945b1f9a3e6724a1ff9ca2c9b651078a5210a250c0b5e25bed8d70aae12"
for crate in ("larp_gpu", "vodka"):
    if (temp / ("fortun-" + crate + "-profile-use")).read_bytes() != b"checked\n":
        fail("No verified release rustc invocation: " + crate)
with open(os.environ["FORTUN_PROFILE"], "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != profile_hash:
        fail("Pinned profile changed")

# Exact profile symbols only. Rank by the profile's actual internal block
# counts, not a guessed hot function name or a nonzero global summary.
hot = {}
for line in (temp / "fortun-hot.txt").read_text(encoding="utf-8-sig").splitlines():
    m = re.fullmatch(r"\s+(.+), max count = ([0-9]+)\s*", line)
    if m and int(m[2]) > 0 and "larp_gpu" in m[1]:
        hot[m[1]] = int(m[2])
if not hot:
    fail("Pinned profile has no recognizable GPU symbols in its top 2048 functions")

entries, counts = {}, {}
with (temp / "fortun-linked-runtime.ll").open(encoding="utf-8", errors="replace") as ir:
    for line in ir:
        if line.startswith("define "):
            name = re.search(r'@(?:"([^"]+)"|([a-zA-Z0-9_.$-]+))\(', line)
            if name and (sym := name[1] or name[2]) in hot:
                prof = re.search(r"!prof !(\d+)\b", line)
                if prof:
                    entries[sym] = prof[1]
        elif line.startswith("!") and '!"function_entry_count"' in line:
            m = re.match(r'^!(\d+) = !\{!"function_entry_count", i64 (\d+)(?:,|\})', line)
            if m:
                counts[m[1]] = int(m[2])
matches = sorted((sym for sym, n in entries.items() if counts.get(n, 0) > 0),
                 key=hot.get, reverse=True)
# Internal-block maxima and function-entry counts measure different things.
# Never infer a speedup or coverage for every function from these witnesses.
known_bad = re.compile(r"(?:\bhash mismatch\b|\bcounter mismatch\b|\bcount mismatch\b|"
                       r"\bcontrol flow change detected\b|\bcount[s]? discarded\b|"
                       r"profile data (?:may be |is )?(?:out of date|stale|incompatible)|"
                       r"not an IR level instrumentation profile|unsupported (?:instrumentation )?profile (?:format|version))", re.I)
warnings = []
with (temp / "fortun-build.log").open(encoding="utf-8-sig", errors="replace") as log:
    for line in log:
        if m := known_bad.search(line):
            warnings.append(m[0].lower())
report = dict(profile_sha256=profile_hash, release_rustc_checked=["larp_gpu", "vodka"],
              material_profile_diagnostics=len(warnings), diagnostics=sorted(set(warnings)),
              hot_gpu_matches=len(matches), witnesses=[
                dict(symbol_sha256=hashlib.sha256(s.encode()).hexdigest(), crate="larp_gpu",
                     in_profile_top_2048=True, linked_real_entry_count_positive=True)
                for s in matches[:5]])
(proof / "pgo.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))  # Only aggregate diagnostics and hashed witness identities.
if warnings or not matches:
    fail("PGO gate failed: material mismatch or no positively matched hot GPU function; do not install")
