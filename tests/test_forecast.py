import io
import random
import unittest
from contextlib import redirect_stdout

from plumbedge.analysis import analyze, explain_forecast
from plumbedge.cli import main


def rows_free(series, interval=2.0, total=1_000_000):
    return [
        {"ts": i * interval, "pid": 7, "name": "app", "rss_kb": 5000, "sys_total_kb": total,
         "sys_free_kb": int(f)}
        for i, f in enumerate(series)
    ]


def late_leak(n=300, start=150, rate=1024.0, seed=1):
    """Flat free memory, then a leak (rate KB per sample) from sample `start`."""
    rng = random.Random(seed)
    return [600_000 - max(0, i - start) * rate + rng.gauss(0, 300) for i in range(n)]


class ForecastTests(unittest.TestCase):
    def kinds(self, rows):
        return {f.kind for f in analyze(rows).findings}

    def test_steady_leak_forecast(self):
        self.assertIn("exhaustion_forecast", self.kinds(rows_free(late_leak(start=0))))

    def test_leak_that_started_late_is_found(self):
        # leak only in the last 30%: the old 70% window misses it
        rows = rows_free(late_leak(n=300, start=200))
        f = [x for x in analyze(rows).findings if x.kind == "exhaustion_forecast"]
        self.assertEqual(len(f), 1)
        self.assertLess(f[0].evidence["window_frac"], 0.7)

    def test_flat_memory_no_forecast(self):
        self.assertNotIn("exhaustion_forecast", self.kinds(rows_free([600_000] * 200)))

    def test_leak_stopped_before_the_end_no_forecast(self):
        series = [600_000 - i * 1024 for i in range(100)] + [500_000] * 100
        self.assertNotIn("exhaustion_forecast", self.kinds(rows_free(series)))

    def test_explain_says_why(self):
        text = explain_forecast(rows_free([600_000] * 200))
        self.assertIn("no forecast", text)
        self.assertIn("last 70%", text)

    def test_explain_without_system_fields(self):
        self.assertIn("No rows have both", explain_forecast([{"ts": 0, "pid": 1, "name": "a", "rss_kb": 1}]))

    def test_explain_positive(self):
        self.assertIn("a forecast is produced", explain_forecast(rows_free(late_leak(start=0))))

    def test_cli_flag(self):
        import json, os, tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            with open(p, "w") as f:
                for r in rows_free(late_leak()):
                    f.write(json.dumps(r) + "\n")
            out = io.StringIO()
            with redirect_stdout(out):
                main(["analyze", p, "--no-color", "--explain-forecast"])
            self.assertIn("Exhaustion forecast check", out.getvalue())


if __name__ == "__main__":
    unittest.main()
