import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from plumbedge.analysis import analyze, format_report, load_samples
from plumbedge.cli import main
from plumbedge.generator import generate_rows, generate_vision_rows, write_jsonl
from plumbedge.latency import percentile
from plumbedge.profiles import get_profile


def by_kind(report):
    return {f.kind: f for f in report.findings if f.process == "vision_sim"}


def frame(i, total=20.0, late=0.1, cpu=None, stages=None, deadline=33.3, dropped=0):
    return {
        "type": "frame", "ts": i / 30.0, "pid": 1, "name": "app", "frame": i,
        "dropped": dropped, "late_ms": late,
        "stages": stages or {"infer": total - late}, "total_ms": total,
        "cpu_ms": total - late if cpu is None else cpu, "deadline_ms": deadline,
    }


class VisionScenarioTests(unittest.TestCase):
    def test_healthy_has_no_findings(self):
        rep = analyze(generate_vision_rows("healthy"))
        self.assertEqual(rep.findings, [])

    def test_contention_diagnosed(self):
        k = by_kind(analyze(generate_vision_rows("contention")))
        self.assertIn("deadline_miss", k)
        self.assertIn("cpu_contention", k)
        self.assertIn("waiting for the CPU", k["deadline_miss"].detail)
        self.assertNotIn("latency_creep", k)  # a step is not a creep

    def test_slow_infer_blames_infer_stage(self):
        f = by_kind(analyze(generate_vision_rows("slow-infer")))["deadline_miss"]
        self.assertEqual(f.severity, "critical")
        self.assertIn("slow infer stage", f.detail)
        self.assertIn("INT8", f.recommendation)
        self.assertNotIn("cpu_contention", by_kind(analyze(generate_vision_rows("slow-infer"))))

    def test_leak_links_memory_and_latency(self):
        k = by_kind(analyze(generate_vision_rows("leak")))
        self.assertIn("leak", k)
        creep = k["latency_creep"]
        self.assertEqual(creep.evidence["grew_stage"], "infer")
        self.assertIn("leaking memory", creep.detail)
        self.assertIn("Fix the memory leak first", creep.recommendation)

    def test_deterministic(self):
        a = analyze(generate_vision_rows("contention", seed=3)).to_dict()
        b = analyze(generate_vision_rows("contention", seed=3)).to_dict()
        self.assertEqual(a, b)

    def test_unknown_scenario(self):
        with self.assertRaises(ValueError):
            generate_vision_rows("nope")


class FrameRuleTests(unittest.TestCase):
    def test_too_few_frames(self):
        rep = analyze([frame(i, total=80) for i in range(10)])
        self.assertEqual(rep.findings, [])
        self.assertTrue(rep.summary["latency"][0]["too_few"])
        self.assertIn("too few", format_report(rep))

    def test_late_start_without_contention(self):
        # late by 6 ms, every frame still on time and no waiting: only late_start
        rows = [frame(i, total=26.0, late=6.0 if i % 2 else 0.1) for i in range(100)]
        rep = analyze(rows)
        self.assertEqual([f.kind for f in rep.findings], ["late_start"])

    def test_tight_budget_info(self):
        rows = [frame(i, total=31.0) for i in range(100)]
        f = analyze(rows).findings
        self.assertEqual([x.kind for x in f], ["tight_budget"])
        self.assertEqual(f[0].severity, "info")

    def test_without_cpu_clock_still_attributes_stage(self):
        rows = []
        for i in range(100):
            r = frame(i, total=40.0, stages={"capture": 1.0, "infer": 38.9})
            r["cpu_ms"] = None
            rows.append(r)
        rep = analyze(rows)
        self.assertIn("slow infer stage", rep.findings[0].detail)
        self.assertIsNone(rep.summary["latency"][0]["waiting_pct"])
        self.assertNotIn("cpu_contention", {f.kind for f in rep.findings})

    def test_step_change_is_not_creep(self):
        rows = [frame(i, total=20.0 if i < 600 else 28.0) for i in range(1200)]
        self.assertNotIn("latency_creep", {f.kind for f in analyze(rows).findings})

    def test_steady_climb_is_creep_with_forecast(self):
        rows = [frame(i, total=15.0 + 10.0 * i / 1800) for i in range(1800)]  # 60 s
        rows = [dict(r, stages={"infer": r["total_ms"] - 0.1}, cpu_ms=r["total_ms"] - 0.1) for r in rows]
        f = [x for x in analyze(rows).findings if x.kind == "latency_creep"]
        self.assertEqual(len(f), 1)
        self.assertIn("reaches the 33.3 ms budget", f[0].detail)

    def test_memory_rows_unaffected_by_frames(self):
        base = analyze(generate_rows()).to_dict()["findings"]
        mixed = analyze(generate_rows() + generate_vision_rows("healthy")).to_dict()["findings"]
        self.assertEqual(base, mixed)

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(percentile([], 95), 0.0)

    def test_unknown_profile(self):
        with self.assertRaises(ValueError):
            get_profile("nope")


class LoaderAndCliTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def test_loader_accepts_frames_and_skips_bad(self):
        p = self.path("m.jsonl")
        good = json.dumps(frame(0))
        with open(p, "w") as f:
            f.write(good + "\n")
            f.write('{"type":"frame","ts":1}\n')  # missing fields
            f.write('{"type":"frame","ts":1,"pid":1,"name":"a","total_ms":1,"deadline_ms":2,"stages":5}\n')
            f.write("not json\n")
        rows, bad = load_samples(p)
        self.assertEqual((len(rows), bad), (1, 3))

    def test_cli_two_files_and_json(self):
        mem, lat = self.path("mem.jsonl"), self.path("lat.jsonl")
        with open(mem, "w") as f:
            write_jsonl(generate_rows(), f)
        with open(lat, "w") as f:
            write_jsonl(generate_vision_rows("slow-infer"), f)
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["analyze", mem, lat, "--json", "--fail-on", "critical"])
        self.assertEqual(code, 1)
        data = json.loads(out.getvalue())
        self.assertEqual(data["summary"]["frames"], 1800)
        self.assertIn("deadline_miss", {f["kind"] for f in data["findings"]})

    def test_cli_model_flag_with_mixed_rows(self):
        p = self.path("both.jsonl")
        with open(p, "w") as f:
            write_jsonl(generate_rows(), f)
            write_jsonl(generate_vision_rows("healthy", duration_s=10), f)
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["analyze", p, "--no-color", "--model", "llama-3.2-1b"])
        self.assertEqual(code, 0)
        self.assertIn("Latency", out.getvalue())

    def test_cli_generate_scenario(self):
        p = self.path("g.jsonl")
        self.assertEqual(main(["generate", "--scenario", "vision-contention", "--duration", "20", "--out", p]), 0)
        rows, bad = load_samples(p)
        self.assertEqual(bad, 0)
        self.assertEqual(rows[0]["type"], "frame")


if __name__ == "__main__":
    unittest.main()
