"""Reconstruct in a fresh Actions temp directory; treat manifests/patches as data."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess as sp

UPSTREAM = "https://git.gtahub.st/skuza/vodka"
BASE = "330ec3044bb28214297d22537148ecd81efd78fd"
BUNDLE = "review/v092-fortun/"
REDACTED = "scripts/build-fortun-v091-ci.ps1"
EXCEPTION = ("151c10e671924a0e96481f8210a1faf6ec7837fc", "8ad3a02f5dd534469b3fe0e234f2c756bea07c4e")
review = Path(os.environ["GITHUB_WORKSPACE"])
candidate = Path(os.environ["RUNNER_TEMP"]) / "fortun-source"
proof = Path(os.environ["RUNNER_TEMP"]) / "fortun-proof"

def require(ok, why):
    if not ok:
        raise SystemExit(why)

def git(repo, *args, data=None):
    return sp.run(["git", "-C", str(repo), *args], input=data, stdout=sp.PIPE, check=True).stdout

def oid(repo, *args):
    return git(repo, *args).decode("ascii").strip()

def checked_path(p):
    require(isinstance(p, str) and len(p) < 225, "invalid manifest path")
    for c in p.split("/"):
        require(re.fullmatch(r"[a-zA-Z0-9._-]+", c) and c not in (".", "..") and
                not c.endswith(".") and c.lower() != ".git" and
                not re.fullmatch(r"(?:con|nul|prn|aux|com[0-9]|lpt[0-9])(?:\..*)?", c, re.I),
                "unsafe manifest path")
    return p

def valid_id(s):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{40}", s)

def blob_id(b):
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()

def from_review(p):
    row = git(review, "ls-tree", "-z", sha, "--", p)
    head, sep, path = row.partition(b"\t")
    require(sep and path == p.encode() + b"\0" and head.startswith(b"100644 blob "), "not one reviewed regular file: " + p)
    return git(review, "cat-file", "blob", head.split()[2].decode())

require(os.getenv("GITHUB_ACTIONS") == "true" and os.name == "nt" and
        os.getenv("GITHUB_REPOSITORY", "").lower() == "forthtun/voodoo-fortun", "GitHub Windows runner only")
sha = os.environ["GITHUB_SHA"]
require(valid_id(sha) and oid(review, "rev-parse", "HEAD") == sha, "wrong review checkout")
raw = from_review(BUNDLE + "manifest.json")
manifest = json.loads(raw)
require(manifest["upstream"] == UPSTREAM and manifest["base_commit"] == BASE, "unapproved base")
# The private candidate commit is informational. CI cannot authenticate that
# object and deliberately does not include its declared ID in the attestation.
require(valid_id(manifest["local_candidate_commit"]), "malformed declared candidate reference")
rows = manifest["changes"]
require(isinstance(rows, list) and 0 < len(rows) <= 500, "invalid change count")
candidate.mkdir()
proof.mkdir()
git(candidate, "init", "-q", "--initial-branch=reviewed")
git(candidate, "config", "core.autocrlf", "false")
git(candidate, "-c", "http.followRedirects=false", "fetch", "--quiet", "--depth=1", "--no-tags",
    "--no-recurse-submodules", "https://git.gtahub.st/github/git.gtahub.st--archived--vodka.git", BASE)
require(oid(candidate, "rev-parse", "FETCH_HEAD") == BASE, "unexpected upstream commit")
git(candidate, "read-tree", BASE)
seen = set()
expected = {}
claimed = set()
for item in rows:
    p, kind = checked_path(item["path"]), item["status"]
    require(kind in ("A", "M") and p.lower() not in seen, "duplicate, rename or unsupported change")
    seen.add(p.lower())
    candidate_blob, review_blob = item["candidate_blob"], item["review_blob"]
    require(valid_id(candidate_blob) and valid_id(review_blob), "invalid blob identity")
    added = kind == "A"
    bundle_file = ("added/" + p) if added else ("patches/" + p + ".patch")
    claimed.add(BUNDLE + bundle_file)
    b = from_review(BUNDLE + bundle_file)
    require(blob_id(b) == review_blob, "review blob mismatch: " + p)
    entry = git(candidate, "ls-files", "-s", "-z", "--", p)
    if added:
        require(not entry, "addition shadows existing path: " + p)
        result = git(candidate, "hash-object", "-w", "--stdin", data=b).decode().strip()
        git(candidate, "update-index", "--add", "--cacheinfo", "100644", result, p)
    else:
        require(entry.startswith(b"100644 ") and entry.endswith(b"\t" + p.encode() + b"\0"), "modification target not a regular file")
        stats = git(candidate, "apply", "--cached", "--numstat", "-z", "-", data=b)
        require(re.fullmatch(rb"[0-9]+\t[0-9]+\t" + re.escape(p.encode()) + rb"\x00", stats), "patch changes more than its named path")
        git(candidate, "apply", "--cached", "--whitespace=nowarn", "-", data=b)
        result = oid(candidate, "rev-parse", ":" + p)
    target = candidate_blob
    if p == REDACTED:
        require(added and (candidate_blob, review_blob) == EXCEPTION, "unrecognized redaction")
        target = review_blob
    require(result == target, "reconstructed content mismatch: " + p)
    expected[p] = (kind, target)

listed = git(review, "ls-tree", "-r", "-z", "--name-only", sha, "--", BUNDLE + "added", BUNDLE + "patches")
require(set(listed.decode("ascii").split("\0")) == claimed | {""}, "unlisted or missing review files")

# Recheck the entire index delta. An added/deleted side file, mode change,
# path alias, extra patch destination or undocumented edit cannot be built.
delta = git(candidate, "diff", "--cached", "--no-renames", "--name-status", "-z", BASE).split(b"\0")
require(delta.pop() == b"" and len(delta) == 2 * len(expected), "unexpected final index delta")
for status, name in zip(delta[::2], delta[1::2]):
    p = name.decode("ascii")
    require(p in expected and status.decode() == expected[p][0], "unexpected final path")
    require(git(candidate, "ls-files", "-s", "-z", "--", p) ==
            ("100644 " + expected[p][1] + " 0\t" + p + "\0").encode(), "unexpected final file type or content")
tree = oid(candidate, "write-tree")
commit = oid(candidate, "-c", "user.name=FortuN CI", "-c", "user.email=ci@localhost",
             "commit-tree", tree, "-p", BASE, "-m", "Materialized reviewed delta " + sha)
git(candidate, "update-ref", "refs/heads/reviewed", commit)
git(candidate, "checkout-index", "--all")
require(not git(candidate, "status", "--porcelain"), "unclean materialized source")
(proof / "source.json").write_text(json.dumps(dict(review_commit=sha, manifest_sha256=hashlib.sha256(raw).hexdigest(),
    upstream=UPSTREAM, fetch_upstream="https://git.gtahub.st/github/git.gtahub.st--archived--vodka.git", base_commit=BASE, attestation_scope="reconstructed reviewed tree; not the private candidate commit",
    built_tree=tree, built_commit=commit, reviewed_paths=len(rows)), indent=2))
