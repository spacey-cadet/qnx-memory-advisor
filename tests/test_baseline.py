import unittest

from plumbedge.analysis import analyze
from plumbedge.baseline import build_baseline
from plumbedge.generator import generate_rows


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.rows = generate_rows()
        self.baseline = build_baseline(self.rows)

    def anomaly_kinds(self, rows):
        return {finding.kind for finding in analyze(rows, baseline=self.baseline).findings
                if finding.kind in {"new_process", "missing_process", "memory_deviation"}}

    def test_same_data_has_no_anomalies(self):
        self.assertEqual(self.anomaly_kinds(self.rows), set())

    def test_missing_process_is_reported(self):
        rows = [row for row in self.rows if row["name"] != "sensor_daemon"]
        findings = analyze(rows, baseline=self.baseline).findings
        self.assertTrue(any(f.kind == "missing_process" and f.process == "sensor_daemon"
                            for f in findings))

    def test_memory_deviation_is_reported(self):
        rows = [dict(row) for row in self.rows]
        for row in rows:
            if row["name"] == "sensor_daemon":
                row["rss_kb"] *= 4
        findings = analyze(rows, baseline=self.baseline).findings
        self.assertTrue(any(f.kind == "memory_deviation" and f.process == "sensor_daemon"
                            for f in findings))


if __name__ == "__main__":
    unittest.main()
