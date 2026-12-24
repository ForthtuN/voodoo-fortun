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

profile_hash = (temp / "fortun-merged.sha256").read_text(encoding="ascii").strip()
if not re.fullmatch(r"[a-f0-9]{64}", profile_hash):
    fail("Missing attested merged profile digest")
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

# LLVM's PGO identity can differ from the final linkage name. For LTO, LLVM
# consults !PGOFuncName when present. Never infer identity by demangling.
def ir_string(s):
    return re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m[1], 16)), s)

defs, names, counts = [], {}, {}
linked_definitions = 0
with (temp / "fortun-linked-runtime.ll").open(encoding="utf-8", errors="replace") as ir:
    for line in ir:
        if line.startswith("define "):
            linked_definitions += 1
            name = re.search(r'@(?:"([^"]+)"|([a-zA-Z0-9_.$-]+))\(', line)
            if not name:
                continue
            raw = name[1] or name[2]
            sym = ir_string(raw)
            pgo = re.search(r" !PGOFuncName !(\d+)\b", line)
            if pgo or sym in hot or raw in hot:
                prof = re.search(r" !prof !(\d+)\b", line)
                defs.append((raw, sym, pgo[1] if pgo else None, prof[1] if prof else None))
        elif line.startswith("!"):
            m = re.match(r'^!(\d+) = !\{!"function_entry_count", i64 (\d+)(?:,|\})', line)
            if m:
                counts[m[1]] = int(m[2])  # synthetic_function_entry_count is deliberately excluded
            else:
                m = re.fullmatch(r'!(\d+) = !\{!"([^"]+)"\}\s*', line)
                if m and (sym := ir_string(m[2])) in hot:
                    names[m[1]] = sym

linkage_hits, metadata_hits, hot_linkage, gate_matches = set(), set(), set(), set()
entry = {}
for raw, sym, pgo, prof in defs:
    # Preserve the existing raw-linkage gate; new diagnostic paths cannot unlock installation.
    if raw in hot and counts.get(prof, -1) > 0:
        gate_matches.add(raw)
    if sym in hot:
        linkage_hits.add(sym)
    identity = names.get(pgo) if pgo is not None else sym
    if identity not in hot:
        continue
    if pgo is not None:
        metadata_hits.add(identity)
    hot_linkage.add(sym)
    entry[identity] = max(entry.get(identity, -1), counts.get(prof, -1))
matches = sorted((sym for sym, count in entry.items() if count > 0), key=hot.get, reverse=True)
stages = dict(linked_definitions=linked_definitions, definitions_with_pgo_name=sum(p is not None for _, _, p, _ in defs),
              positive_real_metadata_nodes=sum(n > 0 for n in counts.values()),
              profile_hot_gpu=len(hot), exact_linkage=len(linkage_hits), exact_pgo_metadata=len(metadata_hits),
              no_exact_identity=len(hot) - len(entry), exact_without_real_entry=sum(n < 0 for n in entry.values()),
              exact_real_zero=sum(n == 0 for n in entry.values()), exact_real_positive=len(matches))
# Internal-block maxima and function-entry counts measure different things.
# Never infer a speedup or coverage for every function from these witnesses.
known_bad = re.compile(r"(?:\bhash mismatch\b|\bcounter mismatch\b|\bcount mismatch\b|"
                       r"\bcontrol flow change detected\b|\bcount[s]? discarded\b|"
                       r"profile data (?:may be |is )?(?:out of date|stale|incompatible)|"
                       r"not an IR level instrumentation profile|unsupported (?:instrumentation )?profile (?:format|version))", re.I)
warnings, mismatches = [], {}
unparsed = 0
# LLVM 22 PGOUseFunc prints "<symbol> Hash = N up to N count discarded".
# Never display the original diagnostic, private paths, or symbol text.
mismatch_detail = re.compile(r"(?:\((?:hash|counter) mismatch\)|change detected)\s+(\S+)\s+Hash = (\d+) up to (\d+) count discarded\b", re.I)
with (temp / "fortun-build.log").open(encoding="utf-8-sig", errors="replace") as log:
    for line in log:
        if m := known_bad.search(line):
            warnings.append(m[0].lower())
            if not (detail := mismatch_detail.search(line)):
                unparsed += 1
                continue
            sym, cfg, bound = detail.groups()
            signature = hashlib.sha256((sym + "\0" + cfg).encode()).hexdigest()
            category = ("exact_hot_gpu" if sym in hot or sym in hot_linkage else
                        "gpu_name_marker" if "larp_gpu" in sym else "unattributed")
            mismatches[signature] = (category, max(int(bound), mismatches.get(signature, ("", 0))[1]))
ordered = sorted(mismatches, key=lambda k: (mismatches[k][0] != "exact_hot_gpu", -mismatches[k][1], k))
report = dict(raw_sha256="e8123dec56d023e06fbec42d9b25cab090a17269c251fce6fac8c212c0380b68", training_binary_id="9b92d844aa0a2b4d4c4c44205044422e", profile_sha256=profile_hash, release_rustc_checked=["larp_gpu", "vodka"],
              material_profile_diagnostics=len(warnings), diagnostics=sorted(set(warnings)),
              hot_gpu_match_stages=stages, distinct_mismatch_signatures=len(mismatches),
              unparsed_warning_lines=unparsed,
              mismatch_categories={c: sum(v[0] == c for v in mismatches.values())
                                   for c in ("exact_hot_gpu", "gpu_name_marker", "unattributed")},
              mismatch_examples=[dict(identity_sha256=k, category=mismatches[k][0],
                                      discarded_upper_bound_nonzero=mismatches[k][1] > 0) for k in ordered[:8]],
              hot_gpu_matches=len(matches), gate_exact_linkage_positive=len(gate_matches), witnesses=[
                dict(symbol_sha256=hashlib.sha256(s.encode()).hexdigest(), crate="larp_gpu",
                     in_profile_top_2048=True, linked_real_entry_count_positive=True)
                for s in matches[:5]])
(proof / "pgo.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))  # Only aggregate diagnostics and hashed witness identities.
if warnings or not gate_matches or not matches:
    fail("PGO gate failed: material mismatch or no positively matched hot GPU function; do not install")
