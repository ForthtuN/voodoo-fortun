"""Portable offline gates. The optional media cases exercise actual H.264 encoding."""
import copy
import csv
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/evidence"))
import make_fixture as f
from make_fixture import cmp, proof, review, telemetry

probe = importlib.import_module("visual-probe")
try:
    probe.load_media()
    from PIL import Image
    MEDIA = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
except ImportError:
    MEDIA = False
CASES = {x["id"]: x for x in proof.read(Path(f.__file__).with_name("cases.json"))}


class OfflineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=f.scratch())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        lock = f.synthetic()
        lock.start()
        self.addCleanup(lock.stop)

    def pair(self, track="vodka-rain-gate"):
        return [f.run(self.root / role, i, role, track=track) for i, role in enumerate(("A", "B"), 1)]

    def expect(self, case, report):
        x = CASES[case]
        self.assertEqual((report["verdict"], report["exitCode"], len(report["payload"]["headlineDeltas"])),
                         (x["verdict"], x["exitCode"], x["headlineDeltas"]), report["checks"][-2:])
        self.assertIn(x["reason"], [c["id"] for c in report["checks"]])

    def test_artifact_resolves_equivalent_root_spelling(self):
        # Simulate Windows short-name expansion even on volumes without 8.3 names.
        root = self.root / "private"
        lane = root / "6"
        lane.mkdir(parents=True)
        evidence = lane / "evidence.json"
        evidence.write_bytes(b"{}")
        alias = lane / ".."
        self.assertEqual(cmp.artifact(alias, evidence.resolve(), "A"),
                         proof.reference(root, "6/evidence.json", "A"))

    def test_artifact_rejects_file_outside_resolved_root(self):
        lane = self.root / "private/6"
        lane.mkdir(parents=True)
        outside = self.root / "evidence.json"
        outside.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            cmp.artifact(lane / "..", outside, "A")

    def test_artifact_still_checks_the_original_root_for_links(self):
        root = self.root / "private"
        root.mkdir()
        evidence = root / "evidence.json"
        evidence.write_bytes(b"{}")
        alias = self.root / "linked"
        try:
            alias.symlink_to(root, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"directory links unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "link or reparse point"):
            cmp.artifact(alias, evidence.resolve(), "A")

    def test_self(self):
        a, b = self.pair()
        for path in (a, a.parent / "A/../A"):
            self.expect("SELF", cmp.compare(a, path))
        c = self.root / "copy"
        shutil.copytree(a, c)
        doc = proof.read(c / "evidence.json")
        doc["id"] = f.uid(999)
        doc["payload"].update(role="A2", runId="renamed")
        for name, key in (("run.json", "id"), ("launch.json", "runId")):
            obj = proof.read(c / name)
            obj[key] = "renamed"
            proof.atomic(c / name, obj)
        f.rehash(c, doc)
        self.expect("SELF", cmp.compare(a, c))
        self.expect("VISUAL", cmp.compare(a, f.run(self.root / "A2", 5, "A2")))
        self.expect("VISUAL", cmp.compare(a, b))

    def test_partial(self):
        paths = self.pair("vodka-gate")
        originals = [proof.read(x / "run.json") for x in paths]

        def replace(root, raw):
            proof.atomic(root / "run.json", raw)
            (root / "scenario.jsonl").write_bytes(b"".join(proof.canonical(e) + b"\n"
                                                for e in raw["scenario"]["events"]))
            f.rehash(root)
        for path, original in zip(paths, originals):
            for mode in ("finish", "duration", "p99"):
                raw = copy.deepcopy(original)
                leg = raw["passes"][2]
                if mode == "finish":
                    raw["scenario"]["events"].remove(leg["events"].pop())
                elif mode == "duration":
                    leg["capture_end_qpc_ns"] -= 43 * 10**9
                else:
                    leg["summary"]["frametime_p99_ms"] = 1
                replace(path, raw)
                result = cmp.compare(*paths)
                self.expect("PARTIAL", result)
                self.assertEqual([x["route"] for x in result["diagnostics"] if x["diagnosticOnly"]],
                                 ["jason-house", "vice-city-downtown-1"])
                self.assertNotIn("delta", result["payload"]["legs"][2])
                self.assertNotIn("fast-drive", str(result["diagnostics"]))
                replace(path, original)
        for path, raw in zip(paths, originals):
            raw["passes"].pop()
            replace(path, raw)
        self.expect("PARTIAL", cmp.compare(*paths))

    def test_telemetry(self):
        paths = self.pair()
        for path in paths:
            log = path / "victory.log"
            original = log.read_bytes()
            rows = telemetry.records(path, [proof.reference(path, log.name, "victory")])
            for key in telemetry.ZERO + telemetry.MEASURE + ["settingsSha256"]:
                with self.subTest(side=path.name, key=key):
                    data = copy.deepcopy(rows)
                    data[4].pop(key)
                    f.write_rows(path, data)
                    f.rehash(path)
                    self.expect("TELEMETRY", cmp.compare(*paths))
            for i in (0, 1, 2, 7, -2, -1):
                data = rows.copy()
                data.pop(i)
                f.write_rows(path, data)
                f.rehash(path)
                self.expect("TELEMETRY", cmp.compare(*paths))
            for bad in (b'NaN', b'true', b'-1', b'0,"dropped_count":1'):
                log.write_bytes(original.replace(b'"dropped_count":0', b'"dropped_count":' + bad, 1))
                f.rehash(path)
                self.expect("TELEMETRY", cmp.compare(*paths))
            log.write_bytes(original)
            f.rehash(path)
            doc = proof.read(path / "evidence.json")
            for key in doc["payload"]["settings"]:
                data = copy.deepcopy(doc)
                data["payload"]["settings"].pop(key)
                proof.atomic(path / "evidence.json", data)
                self.expect("TELEMETRY", cmp.compare(*paths))
            proof.atomic(path / "evidence.json", doc)
            raw = proof.read(path / "run.json")
            raw["launch"]["port_log"] = "absent.log"
            proof.atomic(path / "run.json", raw)
            f.rehash(path)
            self.expect("TELEMETRY", cmp.compare(*paths))
            raw["launch"].pop("port_log")
            proof.atomic(path / "run.json", raw)
            f.rehash(path)

    def test_asymmetric_settings(self):
        # Each run matches its own seal, but the pair uses different settings.
        a = f.run(self.root / "A", 1, "A")
        with patch.object(f, "settings", return_value=dict(f.settings(), rr=True)):
            b = f.run(self.root / "B", 2, "B")
        self.expect("ASYMMETRIC", cmp.compare(a, b))

    def test_one_sided_telemetry_and_lock_drift(self):
        paths = self.pair()
        for path in paths:
            log = path / "victory.log"
            original = log.read_bytes()
            for key in telemetry.ZERO:
                field = ('"' + key + '":0').encode()
                log.write_bytes(b"rounded 0 without a host pipeline\n" + original.replace(field, field[:-1] + b"1", 1))
                f.rehash(path)
                self.expect("TELEMETRY", cmp.compare(*paths))
            for text in ("shader replacement refused", "shader replacement interface refused",
                         "2 replacements refused", "send as prepared order_violations=1", "DXGI_ERROR_DEVICE_REMOVED"):
                log.write_bytes(original + text.encode())
                f.rehash(path)
                self.expect("TELEMETRY", cmp.compare(*paths))
            log.write_bytes(original + b"card memory summary dropped=1 refused=1\n")
            f.rehash(path)
            self.expect("VISUAL", cmp.compare(*paths))
            raw = proof.read(path / "run.json")
            raw["launch"]["args"].append("--trace")
            proof.atomic(path / "run.json", raw)
            f.rehash(path)
            self.expect("TELEMETRY", cmp.compare(*paths))
            raw["launch"]["args"] = []
            proof.atomic(path / "run.json", raw)
            f.rehash(path)
            doc = proof.read(path / "evidence.json")
            p = doc["payload"]
            prev = p["settingsSha256"]
            p["settings"]["rr"] = True
            p["settingsSha256"] = proof.digest(p["settings"])
            proof.atomic(path / "effective.json", p["settings"])
            log.write_bytes(original.replace(prev.encode(), p["settingsSha256"].encode()).replace(b'"rr":false', b'"rr":true'))
            f.rehash(path, doc)
            self.expect("TELEMETRY", cmp.compare(*paths))
            p["settings"]["rr"] = False
            p["settingsSha256"] = prev
            proof.atomic(path / "effective.json", p["settings"])
            log.write_bytes(original)
            f.rehash(path, doc)

    def write_intervals(self, path, ms):
        """Replace the rain fixture's flight while keeping its seal and QPC summaries consistent."""
        raw = proof.read(path / "run.json")
        entry, = raw["passes"]
        tick = start = entry["capture_start_qpc_ns"] // 1000
        intervals = [x * 1000 for x in ms]
        phases = {k: [] for k in cmp.PHASES}
        last = None
        with (path / "presents.csv").open("w", newline="") as a, (path / "frames.csv").open("w", newline="") as b:
            presents, frames = csv.writer(a), csv.writer(b)
            presents.writerow("qpc_ticks qpc_hz swap_chain sync_interval flags".split())
            frames.writerow(cmp.FRAME_FIELDS.split())
            for interval in [0] + intervals:
                tick += interval
                phase = cmp.PHASES[(tick - start) * 4 // (45 * f.HZ)]
                presents.writerow([tick, f.HZ, "chain", 0, 0])
                frames.writerow([(tick - start) / f.HZ, tick, f.HZ, "chain",
                                 interval // 1000 if interval else "", 1, phase])
                if last == phase:
                    phases[phase].append(interval)
                last = phase
        raw["summary"] = f.summary(intervals)
        entry["summary"] = dict(raw["summary"], phases={k: f.summary(v) for k, v in phases.items()})
        proof.atomic(path / "run.json", raw)
        f.rehash(path)

    def test_pacing_order_and_faster_candidate(self):
        a, b = self.pair()
        alternating = [20, 60] * 560 + [20, 140]
        self.write_intervals(a, sorted(alternating))
        self.write_intervals(b, alternating)
        approval = self.root / "review.json"
        proof.atomic(approval, {})
        for faster in (False, True):
            if faster:
                self.write_intervals(b, [10, 10] + alternating[1:])
            with patch.object(review, "validate", return_value="pass"):
                result = cmp.compare(a, b, approval)
            self.assertEqual(result["verdict"], "PASS", result["reasons"])
            leg, = result["payload"]["headlineDeltas"]
            for key in ("p50", "p95", "p99", "count50", "count100"):
                self.assertEqual(leg["baseline"][key], leg["candidate"][key])
            self.assertEqual((leg["baseline"]["count50"], leg["baseline"]["count100"]), (561, 1))
            if faster:
                self.assertGreater(leg["candidate"]["fps"], leg["baseline"]["fps"])
            else:
                self.assertEqual(leg["baseline"]["fps"], leg["candidate"]["fps"])
            obs, = [x["observed"] for x in result["checks"] if x["id"] == "PACING"]
            self.assertFalse(obs["diagnosticOnly"])
            self.assertCountEqual(obs["pacing_review_flags"], ["median_abs_delta_ms", "p95_abs_delta_ms", "jump_percent"])
            for key in ("median_abs_delta_ms", "p95_abs_delta_ms"):
                self.assertEqual((obs["baseline"][key], obs["candidate"][key]), (0, 40))
            self.assertLess(obs["baseline"]["jump_percent"], 1)
            self.assertGreater(obs["candidate"]["jump_percent"], 99)
            self.assertEqual(obs["baseline"]["pairs"], len(alternating) - 1)

        # Unsealed diagnostics must still appear by default, without qualifying as release evidence.
        for path in (a, b):
            (path / "evidence.json").unlink()
        cli = subprocess.run([sys.executable, "-I", "-B", cmp.__file__, a, b], capture_output=True)
        self.assertEqual(cli.returncode, 2)
        self.assertIn(b"REVIEW:", cli.stderr)
        self.assertIn(b"baseline median 0.00 ms", cli.stderr)
        self.assertIn(b"candidate median 40.00 ms", cli.stderr)
        doc = proof.loads(cli.stdout)
        self.assertFalse(doc["payload"]["headlineDeltas"])
        observed, = [x["observed"] for x in doc["checks"] if x["id"] == "PACING"]
        self.assertEqual(observed, dict(obs, diagnosticOnly=True))

    def test_pacing_boundaries(self):
        entry = dict(index=1, name="route", status="complete")
        def row(ms, key="A", number="1", phase="flight"):
            return ["", "", "", key, str(ms), number, phase]
        for gap in (row(30, "B"), row(30, number="2"), row(30, phase="warmup"), row(30, phase="setup"),
                    row(""), [], row("bad"), row("NaN"), row("inf"), row(-1), row(0), row(30, "")):
            with self.subTest(gap=gap):
                frames = [row(10), row(11), gap, row(40), row(41)]
                for chain in ("A", None):
                    data = cmp.pacing_pass(entry, frames, None, chain)["flight"]
                    self.assertEqual((data["pairs"], data["p95_abs_delta_ms"], data["jumps_gt_10_ms"]), (2, 1, 0))
        for frames in ([], [row(10)], [row(10), row(""), row(40)], [row(10), row(40, "B")]):
            data = cmp.pacing_pass(entry, frames, None, None)["flight"]
            self.assertEqual(data["status"], "unavailable")
            self.assertNotIn("jump_percent", data)
        data = cmp.pacing_pass(entry, [row("9.1"), row("19.1"), row("29.1001")], None, None)["flight"]
        self.assertEqual((data["pairs"], data["jumps_gt_10_ms"]), (2, 1))
        self.assertAlmostEqual(data["p95_abs_delta_ms"], 10.000095)

    def test_pacing_flight_clock_and_deleted_row(self):
        entry = dict(index=2, name="city-cpu-night", status="complete", capture_start_qpc_ns=80_000_000_000)
        def row(offset, interval):
            return [str(70 + offset / 1000), str(80000 + offset), "1000", "A", str(interval), "2", "flight"]
        frames = [row(9990, 50), row(10000, 10), row(10025, 25), row(29990, 40), row(30000, 10)]
        def collect():
            return cmp.pacing_pass(entry, frames, 10_000_000_000, "A")
        data = collect()
        # No pair across the deleted middle rows or either edge of [10, 30).
        self.assertEqual((data["flight"]["status"], data["flight"]["pairs"]), ("incomplete", 3))
        self.assertEqual((data["10-30s"]["pairs"], data["10-30s"]["median_abs_delta_ms"]), (1, 15))
        for frame in frames:
            frame[1:3] = ["", ""]
        self.assertEqual(collect(), data)
        for frame in frames:
            frame[0] = ""
        self.assertEqual(collect()["10-30s"]["status"], "unavailable")

    def test_pacing_truncated_and_contaminated_passes(self):
        def recording(name, status, intervals, run_status="complete"):
            path = self.root / name
            path.mkdir()
            start = 1_000_000_000
            entry = dict(index=1, name="city-cpu-night", status=status, summary=dict(samples=len(intervals)),
                         capture_start_qpc_ns=start, capture_end_qpc_ns=start + (sum(intervals) + 1) * 1_000_000)
            proof.atomic(path / "run.json", dict(status=run_status, passes=[entry], summary=dict(swap_chain="A")))
            with (path / "frames.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(cmp.FRAME_FIELDS.split())
                tick = start // 1_000_000
                for ms in intervals:
                    tick += ms
                    writer.writerow(["", tick, 1000, "A", ms, 1, "flight"])
            return path

        baseline = recording("baseline", "complete", [20] * 1600)
        # A crash at 20 s leaves a matching summary and enough alternating pairs to trigger every flag.
        for status, run_status, repeats in (("failed", "failed", 500), ("cancelled", "cancelled", 800),
                                            ("contaminated", "complete", 800), ("complete", "contaminated", 800)):
            with self.subTest(status=status, run_status=run_status):
                candidate = recording(status, status, [10, 30] * repeats, run_status)
                result = cmp.compare(baseline, candidate)
                checks = [c for c in result["checks"] if c["id"] == "PACING"]
                self.assertEqual([c["observed"]["window"] for c in checks], ["flight", "10-30s"])
                for check in checks:
                    obs = check["observed"]
                    self.assertEqual(obs["baseline"]["status"], "available")
                    self.assertEqual(obs["candidate"]["status"], "incomplete")
                    self.assertEqual(obs["candidate"]["jump_percent"], 100)
                    self.assertEqual(check["status"], "unverified")
                    self.assertFalse(obs["pacing_review_flags"])

    def test_pacing_heavy_window_requires_both_edges(self):
        entry = dict(index=1, name="city-cpu-night", status="complete", capture_start_qpc_ns=1_000_000_000)
        for first, last, expected in ((10250, 29750, "available"), (10251, 29750, "incomplete"),
                                      (10250, 29749, "incomplete")):
            with self.subTest(first=first, last=last):
                ticks = [first, *range(10500, 29750, 250), last]
                frames = [["", str(t + 1000), "1000", "A", str(t - prev), "1", "flight"]
                          for prev, t in zip([10000] + ticks, ticks)]
                data = cmp.pacing_pass(entry, frames, None, "A")
                self.assertEqual(data["flight"]["status"], "available")
                self.assertEqual(data["10-30s"]["status"], expected)

    def test_missing_pacing_cli(self):
        a, b = self.pair("vodka-gate")
        out = self.root / "comparison.json"
        for content in (None, b"invalid", b"\xff"):
            path = b / "frames.csv"
            if content is None:
                path.unlink()
            else:
                path.write_bytes(content)
            cli = subprocess.run([sys.executable, "-B", cmp.__file__, a, b, "--json-out", out], capture_output=True)
            self.assertEqual((cli.returncode, cli.stdout), (2, b""))
            self.assertEqual(cli.stderr.count(b"candidate unavailable"), 3)
            report = proof.read(out)
            observed = [c["observed"] for c in report["checks"] if c["id"] == "PACING"]
            self.assertEqual([x["route"] for x in observed], ["jason-house", "vice-city-downtown-1", "fast-drive"])
            for item in observed:
                self.assertEqual(item["baseline"]["status"], "available")
                self.assertEqual(item["candidate"]["status"], "unavailable")
                self.assertNotIn("pairs", item["candidate"])
                self.assertFalse(item["pacing_review_flags"])

    def test_city_missing_clocks_and_both_files_missing(self):
        paths = self.pair()
        for path in paths:
            raw = proof.read(path / "run.json")
            raw["passes"][0].update(name="city-cpu-night", summary={"samples": 3})
            proof.atomic(path / "run.json", raw)
            (path / "frames.csv").write_text("swap_chain,frametime_ms,pass,phase\n"
                                             "chain,10,1,flight\nchain,25,1,flight\nchain,10,1,quarter\n")
        for missing in (False, True):
            if missing:
                for path in paths:
                    (path / "frames.csv").unlink()
            cli = subprocess.run([sys.executable, "-B", cmp.__file__, *paths], capture_output=True)
            self.assertEqual(cli.returncode, 2)
            flight, heavy = [x["observed"] for x in proof.loads(cli.stdout)["checks"] if x["id"] == "PACING"]
            self.assertIn(b"city-cpu-night/10-30s", cli.stderr)
            self.assertEqual(cli.stderr.count(b"unavailable"), 4 if missing else 2)
            for side in ("baseline", "candidate"):
                self.assertEqual(heavy[side]["status"], "unavailable")
                self.assertNotIn("jump_percent", heavy[side])
                if missing:
                    self.assertEqual(flight[side]["status"], "unavailable")
                else:
                    self.assertEqual(flight[side]["pairs"], 2)

    def test_hitch(self):
        a, b = [f.run(self.root / role, n, role, track="vodka-gate", hitches=count)
                for role, n, count in (("A", 1, 18), ("B", 2, 193))]
        result = cmp.compare(a, b)
        self.expect("HITCH", result)
        leg = result["payload"]["headlineDeltas"][-1]
        self.assertEqual(leg["delta"]["fpsDrop"], 0)
        self.assertEqual([leg[k]["count50"] for k in ("baseline", "candidate")], [18, 193])
        values = cmp.metrics([49999, 50000, 99999, 100000], 1000000, 60)
        self.assertEqual((values["h50"], values["h100"], values["p50"]), (3, 1, 50))
        self.assertEqual(cmp.metrics(range(1, 1001), 1000, 60)["p999"], 999)
        policy = proof.read(cmp.POLICY)["routes"]["fast-drive"]
        fields = ("p95", "p99", "p999", "fps", "rtPeak", "rtMedian", "bindPeak", "bindMedian")
        base = dict.fromkeys(fields, 100) | dict(descriptor=85, count50=0, count100=0)
        for limit in (50, 100):
            key = f"h{limit}"
            threshold = int(policy[key] * policy["seconds"] / 60)
            for count in (threshold, threshold + 1):
                candidate = base | {f"count{limit}": count}
                self.assertEqual(cmp.delta(base, candidate, policy)[key] > policy[key], count > threshold)
        for key in fields + ("descriptor",):
            k = "fpsDrop" if key == "fps" else key
            sign = -1 if key == "fps" else 1
            candidate = base.copy()
            if key != "descriptor":
                candidate[key] += sign * policy[k]
            self.assertEqual(cmp.delta(base, candidate, policy)[k], policy[k])
            candidate[key] += sign * 0.001
            changes = cmp.delta(base, candidate, policy)
            self.assertEqual([name for name in changes if changes[name] > policy[name]], [k])

    def compare_house_stalls(self, count):
        a = f.run(self.root / "A", 1, track="vodka-gate", house_stalls=1, extra_us=10000)
        b = f.run(self.root / "B", 2, "B", track="vodka-gate", house_stalls=count)
        approval = self.root / "review.json"
        proof.atomic(approval, {})
        with patch.object(review, "validate", return_value="pass"):
            result = cmp.compare(a, b, approval)
        leg = result["payload"]["headlineDeltas"][0]
        for side, n, seconds in (("baseline", 1, 46.010), ("candidate", count, 46.000)):
            self.assertEqual(leg[side]["count100"], n)
            self.assertEqual(leg[side]["seconds"], seconds)
            self.assertEqual(leg[side]["h100"], 60 * n / seconds)
        self.assertEqual(leg["delta"]["h100"], 60 * (count - 1) / 46)
        return result

    def test_equal_stalls_unequal_windows(self):
        self.assertEqual(self.compare_house_stalls(1)["verdict"], "PASS")

    def test_extra_stall_unequal_windows(self):
        result = self.compare_house_stalls(2)
        self.assertEqual(result["verdict"], "REGRESSION")
        self.assertEqual(result["reasons"], ["jason-house/h100"])

    def test_layout(self):
        a, b = self.pair()
        report = cmp.compare(a, b, root=a)
        self.assertEqual(report["verdict"], "INVALID")
        self.assertEqual(report["reasons"], ["candidate/LAYOUT"])

    def test_adapter_memory(self):
        for mb in (6144, 8031):
            with self.subTest(vramMB=mb), patch.object(f, "settings", return_value=f.settings() | {"vramMB": mb}):
                path = f.run(self.root / str(mb), 1)
                if mb == 6144:
                    with self.assertRaisesRegex(ValueError, "vramMB"):
                        cmp.Run(path)
                else:
                    self.assertFalse(cmp.Run(path).errors)

    def test_preflight_and_required_markers(self):
        path = f.run(self.root / "A", 1)
        run = cmp.Run(path)
        self.assertFalse(run.errors)
        entry = run.raw["passes"][0]
        expected = cmp.LOCK["tracks"][run.track]["passes"][0]
        events = [run.events[0], *entry["events"]]
        self.assertEqual(len(cmp.windows(entry | {"events": events}, expected, events, run.hz)), 4)
        for i in range(len(events) - 5, len(events)):
            reordered = events.copy()
            j = i + 1 if i + 1 < len(events) else i - 1
            reordered[i], reordered[j] = reordered[j], reordered[i]
            for bad in (events[:i] + events[i + 1:], reordered):
                with self.subTest(marker=events[i]["name"]), self.assertRaisesRegex(ValueError, "flight/checkpoint"):
                    cmp.windows(entry | {"events": bad}, expected, bad, run.hz)

    def test_post_window_close(self):
        adapter = importlib.import_module("record-session")
        root = f.run(self.root / "A", 1)
        p = proof.read(root / "evidence.json")["payload"]
        game = SimpleNamespace(pid=p["pid"], poll=lambda: None, wait=lambda timeout: 0)
        proof.atomic(self.root / "process.json", dict(pid=game.pid, fileTime=123))
        with patch.object(adapter.subprocess, "run") as close:
            adapter.finish(game, root, p["telemetry"]["endQpcNs"])
            self.assertEqual(proof.read(root / "game-exit.json")["exitCode"], 0)
            with patch.object(adapter.time, "monotonic", side_effect=[0, 9]), self.assertRaisesRegex(ValueError, "final sample"):
                adapter.finish(game, root, p["telemetry"]["endQpcNs"] + 10**9)
            game.poll = lambda: 1
            with self.assertRaisesRegex(ValueError, "exited before"):
                adapter.finish(game, root, 0)
            close.assert_called_once()

    def test_equal_wrong_profile_and_legacy(self):
        paths = self.pair()
        for path in paths:
            for name in ("collection.json", "launch.json"):
                data = proof.read(path / name)
                lock = data["profileLock"]
                lock["settings"]["driver"] = "wrong"
                del lock["sha256"]
                lock["sha256"] = proof.digest(lock)
                proof.atomic(path / name, data)
            f.rehash(path)
        self.assertEqual(cmp.compare(*paths)["exitCode"], 2)
        for path in paths:
            (path / "evidence.json").unlink()
        self.assertEqual(cmp.compare(*paths)["exitCode"], 2)

    def test_collection_binding(self):
        parent = self.root / f.uid(1)
        with patch.object(f, "settings", return_value=dict(f.profile()["settings"], weather="rain")):
            root = f.run(parent / "recording-1", 1)
        path = root / "collection.json"
        fixture = proof.read(root / "evidence.json")["payload"]
        args = SimpleNamespace(parent=parent, visual=False, role="A", track=fixture["track"]["name"])
        for name in ("stdout.log", "stderr.log"):
            (root / name).rename(parent / name)
        for name in ("collection.json", "evidence.json", "launch.json", "effective.json"):
            (root / name).unlink()
        fixture["profileLock"] = f.profile()
        probe.seal(args, fixture, root, fixture["startedUtc"], fixture,
                   dict(complete=True, gameExit=0, recorderExit=0, probeExit=None))
        self.assertFalse(cmp.Run(root).errors)
        status = proof.read(path)
        doc = proof.read(root / "evidence.json")
        proof.atomic(path, status | {"recorderExit": 1})
        with self.assertRaisesRegex(ValueError, "artifact changed collection"):
            cmp.Run(root)
        for field, value in (("complete", False), ("gameExit", 1), ("recorderExit", 1), ("probeExit", 0)):
            proof.atomic(path, status | {field: value})
            f.rehash(root)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "collection|recorder|probe|game exit"):
                cmp.Run(root)
        doc["artifacts"] = [r for r in doc["artifacts"] if r["role"] != "collection"]
        proof.atomic(root / "evidence.json", doc)
        with self.assertRaisesRegex(ValueError, "undeclared"):
            cmp.Run(root)
        path.unlink()
        self.assertFalse(cmp.Run(root).errors)

    def test_descriptor_and_corrupt_csv(self):
        paths = self.pair()
        for path in paths:
            log = path / "victory.log"
            original = log.read_bytes()
            log.write_bytes(original.replace(b'"used":60', b'"used":88').replace(b"VODKA_EVIDENCE", b"\x1b[3mVODKA_EVIDENCE\x1b[0m"))
            f.rehash(path)
            self.assertEqual(cmp.compare(*paths)["exitCode"], 2 if path.name == "A" else 1)
            log.write_bytes(original)
            f.rehash(path)
            for name in ("frames.csv", "presents.csv"):
                file = path / name
                original_csv = file.read_bytes()
                for malformed in (original_csv + b"bad\n", original_csv.split(b"\n", 2)[0] + b"\n"):
                    file.write_bytes(malformed)
                    f.rehash(path)
                    if name == "frames.csv" and malformed.count(b"\n") == 1:
                        self.expect("PARTIAL", cmp.compare(*paths))
                    else:
                        self.expect("TELEMETRY", cmp.compare(*paths))
                file.write_bytes(original_csv)
                f.rehash(path)

    def test_cli_invalid_and_write_failure(self):
        path = self.root / "legacy"
        path.mkdir()
        args = [sys.executable, "-I", "-B", cmp.__file__, str(path), str(path)]
        result = subprocess.run(args, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.expect("SELF", proof.loads(result.stdout))
        failed = subprocess.run([*args, "--json-out", str(self.root)], capture_output=True)
        self.assertEqual((failed.returncode, failed.stdout), (2, b""))

    def test_mock_probe_schedule(self):
        run = self.root / "recording"
        run.mkdir()
        clock = [1_000_000_000]
        events = run / "scenario.jsonl"
        events.write_bytes(b'{"event":"pass","name":"1"}\n{"event":"phase","name":"flight","qpc_ticks":1,"qpc_hz":1}\n')
        def advance(delay):
            clock[0] += max(1, round(delay * 1e9))
            if clock[0] >= 1_500_000_000:
                with events.open("ab") as stream:
                    stream.write(b'{"event":"finish","name":"flyover"}\n{"event":"finish","name":"session"}\n')
        args = SimpleNamespace(run_dir=self.root, track="vodka-rain-gate", timeout=2, clip_seconds=5,
                               clip_fps=10, clip_scale=None)
        process = dict(pid=1, processStartUtc="2025-01-01T00:00:00Z")
        with (patch.object(probe, "watch_run", return_value=(run, process)),
              patch.object(review, "offsets", return_value=([0.1, 0.2], [])),
              patch.object(probe, "find_game_window", return_value=11),
              patch.object(probe, "capture_window", return_value=object()),
              patch.object(probe, "save_png", side_effect=lambda frame, path, meta: meta),
              patch.object(probe, "qpc_ns", side_effect=lambda: clock[0]),
              patch.object(probe.time, "sleep", side_effect=advance)):
            self.assertEqual(probe.run_probe(args), 0)
        manifest = proof.read(run / "visuals/manifest.json")
        self.assertEqual([x["qpc_ns"] for x in manifest["captures"]], [1_100_000_000, 1_200_000_000])

    def test_capture_in_scoring(self):
        a, b = self.pair()
        (a / "visuals").mkdir()
        self.expect("TELEMETRY", cmp.compare(a, b))
        self.assertEqual(review.offsets(172), ([8, 20, 35, 65, 100, 155], [12, 32, 65, 100, 155]))
        with self.assertRaises(ValueError):
            probe.parse_offsets("8,8")


def frame(bright=False):
    image = Image.new("RGB", (128, 96), (32, 32, 32))
    image.paste((64, 64, 64), (0, 0, 16, 16))
    if bright:
        image.paste((224, 224, 224), (32, 32, 48, 48))
    return image


@unittest.skipUnless(MEDIA, "media job requires Pillow, NumPy and FFmpeg")
class MediaTests(unittest.TestCase):
    setUp = OfflineTests.setUp

    def test_clip_round_trip_and_two_frame_reversion(self):
        ffmpeg = probe.find_ffmpeg(None)
        path = self.root / probe.file_name(1, 12, True)
        self.assertEqual(path.name, "p01_clip_t012s.mp4")
        clip = probe.Clip(path, ffmpeg, 10, (128, 96))
        for i in range(10):
            clip.add(frame(i in (3, 4)), 12 + i / 10)
        stats = clip.finish()
        self.assertEqual(stats["frames"], 10)
        self.assertEqual(stats["flicker_spike_frames"], 1)
        self.assertEqual(stats["spikes"], [{"frame": 3, "reverted_at": 5, "x": 32, "y": 32}])
        self.assertEqual(stats["max_temporal_blk16"], 192)
        decoded = subprocess.check_output([ffmpeg, "-v", "error", "-xerror", "-i", str(path),
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        self.assertEqual(len(decoded), 10 * 128 * 96 * 3)
        samples = [decoded[(i * 128 * 96 + 40 * 128 + 40) * 3] for i in range(10)]
        self.assertEqual([i for i, value in enumerate(samples) if value > 128], [3, 4])

    def test_no_global_cut_or_persistent_jump(self):
        for sequence in ([frame(), Image.new("RGB", frame().size, "white"), frame()],
                         [frame()] + [frame(True)] * 4 + [frame()]):
            detector = probe.TemporalStats()
            for image in sequence:
                detector.add(image)
            self.assertEqual(detector.summary()["flicker_spike_frames"], 0)

    def test_blank_and_edge(self):
        with self.assertRaises(ValueError):
            probe.save_png(Image.new("RGB", (18, 18)), self.root / "bad.png", {})
        detector = probe.TemporalStats()
        for n in range(4):
            image = Image.new("RGB", (129, 97))
            if n == 1:
                image.putpixel((128, 96), (255, 255, 255))
            detector.add(image)
        self.assertEqual(detector.summary()["spikes"][0]["x"], 128)

    def test_review(self):
        paths = [f.run(self.root / str(i), i, role, "visual" if i > 2 else "scored")
                 for i, role in enumerate(("A", "B", "A", "A2", "B"), 1)]
        path = self.root / "review.json"
        doc = review.collect(paths, path, cmp)
        proof.atomic(path, doc)
        def compare(code):
            result = cmp.compare(*paths[:2], path)
            self.assertEqual(result["exitCode"], code, result["checks"][-2:])
            return result
        # Collection already decoded every original clip. Avoid repeating the decoder
        # for tests that change only the detached decision and metadata.
        with patch.object(review, "decode"):
            compare(3)
            p = doc["payload"]
            p.update(reviewedUtc=proof.now(), decision="approved", findings=["rain at 12 s checked"])
            proof.atomic(path, doc)
            compare(3)
            p["reviewer"] = "fixture"
            proof.atomic(path, doc)
            result = compare(0)
            cmp.revalidate(result, self.root)
            newer = f.run(self.root / "newer", 9, "B")
            self.assertEqual(cmp.compare(paths[0], newer, path)["exitCode"], 3)
            p["decision"] = "defect"
            proof.atomic(path, doc)
            compare(1)
            forged = copy.deepcopy(doc)
            forged["payload"]["subjects"][0]["runId"] = "forged"
            proof.atomic(path, forged)
            compare(2)
            proof.atomic(path, doc)
            clip = next((paths[3] / "visuals").glob("*.mp4"))
            data = clip.read_bytes()
            clip.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            compare(2)
            clip.write_bytes(data)
            run = cmp.Run(paths[3], "visual")
            manifest = run.root / "visuals/manifest.json"
            original = proof.read(manifest)
            for kind in ("clock", "missing", "blank"):
                modified = copy.deepcopy(original)
                first = modified["captures"][0]
                if kind == "clock":
                    first["qpc_ns"] += 1_000_000_000
                elif kind == "missing":
                    modified["captures"].pop(0)
                else:
                    png = manifest.parent / first["file"]
                    Image.new("RGB", (1280, 720)).save(png)
                    first.update(sha256=proof.sha(png), bytes=png.stat().st_size)
                proof.atomic(manifest, modified)
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    review.media(run)
            control = cmp.Run(paths[2], "visual")
            with self.assertRaises(ValueError):
                review.inspect([cmp.Run(paths[0]), cmp.Run(paths[1]), control, control,
                                cmp.Run(paths[4], "visual")], cmp)
        clip.write_bytes(b"not a movie")
        with self.assertRaises(subprocess.CalledProcessError):
            review.decode(clip, (1280, 720), 50, 10)
        status = paths[4] / "collection.json"
        proof.atomic(status, proof.read(status) | {"probeExit": 1})
        f.rehash(paths[4])
        with self.assertRaisesRegex(ValueError, "probe failure"):
            cmp.Run(paths[4], "visual")
        shutil.rmtree(paths[1])
        self.assertEqual(cmp.compare(paths[0], newer, path)["exitCode"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
