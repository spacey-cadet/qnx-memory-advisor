import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from plumbedge.analysis import analyze, format_report, load_samples
from plumbedge.cli import main
from plumbedge.generator import generate_llm_rows, generate_rows, generate_vision_rows, write_jsonl


def kinds(report, name="llm_sim"):
    return {f.kind for f in report.findings if f.process == name}


def req(i, ttft=500.0, tps=12.0, prompt=200, kv=None, ts=None):
    return {"type": "request", "ts": float(i * 5 if ts is None else ts), "pid": 1, "name": "m",
            "req": i, "prompt_tokens": prompt, "output_tokens": 48, "ttft_ms": ttft,
            "decode_ms": 47 / tps * 1000, "total_ms": ttft + 47 / tps * 1000, "tps": tps,
            "kv_kb": kv}


class LlmScenarioTests(unittest.TestCase):
    def test_healthy_clean_even_with_resets(self):
        self.assertEqual(analyze(generate_llm_rows("healthy")).findings, [])

    def test_slow_prefill(self):
        rep = analyze(generate_llm_rows("slow-prefill"))
        f = next(x for x in rep.findings if x.kind == "slow_ttft")
        self.assertEqual(f.severity, "critical")
        self.assertIn("cannot meet the budget", f.detail)
        self.assertEqual(kinds(rep), {"slow_ttft"})

    def test_kv_growth_links_everything(self):
        rep = analyze(generate_llm_rows("kv-growth"))
        k = kinds(rep)
        for expected in ("kv_growth", "tps_degradation", "inference_growth"):
            self.assertIn(expected, k)
        deg = next(x for x in rep.findings if x.kind == "tps_degradation")
        self.assertTrue(deg.evidence["kv_growth"])
        self.assertIn("Fix the KV cache growth first", deg.recommendation)
        self.assertIn("exhaustion_forecast", kinds(rep, "system"))

    def test_slowdown_without_cache_growth(self):
        rep = analyze(generate_llm_rows("slowdown"))
        self.assertIn("tps_degradation", kinds(rep))
        self.assertNotIn("kv_growth", kinds(rep))
        deg = next(x for x in rep.findings if x.kind == "tps_degradation")
        self.assertIn("thermal", deg.recommendation)

    def test_unknown_scenario(self):
        with self.assertRaises(ValueError):
            generate_llm_rows("nope")


class LlmRuleTests(unittest.TestCase):
    def test_too_few_requests(self):
        rep = analyze([req(i, ttft=9000) for i in range(5)])
        self.assertEqual(rep.findings, [])
        self.assertIn("too few", format_report(rep))

    def test_low_tps_severity(self):
        rep = analyze([req(i, tps=3.0) for i in range(30)])
        f = next(x for x in rep.findings if x.kind == "low_tps")
        self.assertEqual(f.severity, "critical")  # under half of the minimum

    def test_kv_step_not_growth_and_reset_not_growth(self):
        step = [req(i, kv=100_000 if i < 15 else 400_000) for i in range(30)]
        self.assertNotIn("kv_growth", kinds(analyze(step), "m"))
        saw = [req(i, kv=(i % 10 + 1) * 50_000) for i in range(40)]
        self.assertNotIn("kv_growth", kinds(analyze(saw), "m"))

    def test_steady_kv_growth_found(self):
        rows = [req(i, kv=50_000 + i * 10_000) for i in range(40)]
        self.assertIn("kv_growth", kinds(analyze(rows), "m"))

    def test_without_kv_or_tps_fields(self):
        rows = [dict(req(i), tps=None, kv_kb=None) for i in range(30)]
        rep = analyze(rows)
        self.assertEqual(rep.findings, [])

    def test_memory_rows_unchanged_by_requests(self):
        base = analyze(generate_rows()).to_dict()["findings"]
        mixed = analyze(generate_rows() + generate_llm_rows("healthy")
                        + generate_vision_rows("healthy")).to_dict()["findings"]
        self.assertEqual(base, mixed)


class LlmCliTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def test_loader_skips_bad_requests(self):
        p = os.path.join(self.d.name, "r.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps(req(0)) + "\n")
            f.write('{"type":"request","ts":1,"pid":1,"name":"a"}\n')
        rows, bad = load_samples(p)
        self.assertEqual((len(rows), bad), (1, 1))

    def test_budget_overrides(self):
        p = os.path.join(self.d.name, "h.jsonl")
        with open(p, "w") as f:
            write_jsonl(generate_llm_rows("healthy"), f)
        out = io.StringIO()
        with redirect_stdout(out):
            main(["analyze", p, "--no-color", "--ttft-budget-ms", "300", "--min-tps", "20"])
        text = out.getvalue()
        self.assertIn("First token takes up to", text)
        self.assertIn("Slow generation", text)
        # the override must not leak into other runs in this process
        self.assertEqual(analyze(generate_llm_rows("healthy")).findings, [])

    def test_generate_llm_scenario_and_wrong_profile(self):
        p = os.path.join(self.d.name, "g.jsonl")
        self.assertEqual(main(["generate", "--scenario", "llm-kv-growth", "--duration", "60", "--out", p]), 0)
        rows, bad = load_samples(p)
        self.assertEqual(bad, 0)
        with self.assertRaises(ValueError):
            analyze(rows, profile="vision")


if __name__ == "__main__":
    unittest.main()
