"""Report hashed exact warning identities and bounded counts, never private diagnostics."""
import hashlib,json,os,re,sys
from pathlib import Path
root=Path(os.environ["RUNNER_TEMP"])/"fortun-probe-logs"
expected={"1f16454a4419905648ea53fdcdb71e19d0d95f938154833003cd842c1b5e89a7","51524a202b23286e87a21c3888c1a71c4eb61f1811e18e1780ed03d53251b318","db307b004b505e044ce61ca07854a97123936a08130ea7dee6b6c6966135ee6d","e7bfc398826dc0ea86077aa7266c393083cfae6cb81bdc03be367dd3888d693c"}
known=re.compile(r"hash mismatch|counter mismatch|count mismatch|control flow change detected|counts? discarded|inconsistent number of counts|stale profile|incompatible profile",re.I)
detail=re.compile(r"(?:\((?:hash|counter) mismatch\)|change detected)\s+(\S+)\s+Hash = (\d+) up to (\d+) count discarded\b",re.I)
rows=[];unknown=0
for f in root.glob("*.log"):
    crate=f.stem.rsplit("-",1)[0]
    for line in f.read_text(encoding="utf-8",errors="replace").splitlines():
        if not known.search(line):continue
        # rustc emits JSON diagnostics; inspect only top-level message, not duplicate rendered strings.
        try:
            item=json.loads(line)
            line=item.get("message","") if isinstance(item,dict) else line
        except ValueError:pass
        if not known.search(line):continue
        m=detail.search(line)
        if not m:unknown+=1;continue
        symbol,cfg,bound=m.groups()
        sig=hashlib.sha256((symbol+"\0"+cfg).encode()).hexdigest()
        rows.append(dict(crate=crate,signature=sig,original=sig in expected,discarded_upper_bound=int(bound),contains_training_flush="flush_pgo_profile" in symbol,contains_larp_gpu="larp_gpu" in symbol,contains_vodka="vodka" in symbol))
seen={x["signature"] for x in rows}
done={x:(root/(x+".done")).is_file() for x in ("larp_gpu","vodka")}
print(json.dumps(dict(cargo_exit=int(sys.argv[1]),compiler_completed=done,original_signatures_reproduced=len(seen&expected),unparsed=unknown,rows=rows[:30])))
if unknown or len(rows)>30 or not all(done.values()) or seen!=expected:sys.exit(1)
