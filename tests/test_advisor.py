import unittest

from memadvisor.analysis import analyze
from memadvisor.generator import generate_rows
from memadvisor.modelfit import BOARDS, MODELS, VISION_MODELS, advise, advise_vision, estimate_vision


def kinds(report, process):
    return {f.kind for f in report.findings if f.process == process}


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analyze(generate_rows())

    def test_healthy_processes_not_flagged(self):
        for name in ("sensor_daemon", "can_gateway"):
            self.assertEqual(kinds(self.report, name), set(), name)

    def test_leak_detected(self):
        self.assertIn("leak", kinds(self.report, "log_buffer_svc"))

    def test_inference_growth_detected(self):
        self.assertIn("inference_growth", kinds(self.report, "infer_engine"))

    def test_oversized_stack_detected(self):
        self.assertIn("oversized_stack", kinds(self.report, "ui_service"))

    def test_spikes_detected(self):
        self.assertIn("spikes", kinds(self.report, "camera_proc"))

    def test_fragmentation_detected(self):
        self.assertIn("fragmentation", kinds(self.report, "map_service"))

    def test_exhaustion_forecast(self):
        self.assertIn("exhaustion_forecast", kinds(self.report, "system"))

    def test_leaker_without_limit_flagged(self):
        self.assertIn("no_memory_limit", kinds(self.report, "log_buffer_svc"))

    def test_deterministic(self):
        a = analyze(generate_rows(seed=7)).to_dict()
        b = analyze(generate_rows(seed=7)).to_dict()
        self.assertEqual(a, b)

    def test_exited_processes_marked_and_hidden(self):
        rows = generate_rows()
        last = max(r["ts"] for r in rows)
        # make sensor_daemon stop 10 minutes early
        rows = [r for r in rows if not (r["name"] == "sensor_daemon" and r["ts"] > last - 600)]
        rep = analyze(rows)
        entry = next(p for p in rep.summary["process_table"] if p["name"] == "sensor_daemon")
        self.assertFalse(entry["active"])
        from memadvisor.analysis import format_report
        text = format_report(rep)
        self.assertNotIn("sensor_daemon", text.split("Findings:")[0])
        self.assertIn("exited during the run", text)

    def test_no_limit_info_is_one_short_line(self):
        rep = analyze(generate_rows())
        info = [f for f in rep.findings if f.kind == "no_memory_limit" and f.severity == "info"]
        for f in info:
            self.assertEqual(f.process, "system")
            self.assertLess(len(f.detail), 300)

    def test_too_few_samples_no_crash(self):
        rows = generate_rows(duration_s=20)
        analyze(rows)


class ModelFitTests(unittest.TestCase):
    def test_small_model_fits_big_ram(self):
        a = advise(MODELS["llama-3.2-1b"], ram_mb=8192)
        self.assertEqual(a["recommendation"]["quant"], "F16")

    def test_big_model_needs_smaller_quant(self):
        a = advise(MODELS["llama-3.1-8b"], ram_mb=8192)
        self.assertNotEqual(a["recommendation"]["quant"], "F16")

    def test_nothing_fits(self):
        a = advise(MODELS["llama-3.1-8b"], ram_mb=1024)
        self.assertIsNone(a["recommendation"])
        self.assertIsNotNone(a["smaller_model"])


class BoardAndVisionTests(unittest.TestCase):
    def test_board_profiles(self):
        self.assertEqual(BOARDS["pi5-4gb"].ram_mb, 4096)
        self.assertTrue(BOARDS["orin-nano-8gb"].unified_accel)
        self.assertFalse(BOARDS["pi5-8gb"].unified_accel)

    def test_mobilenet_fits_small_board(self):
        a = advise_vision(VISION_MODELS["mobilenet-v1"], BOARDS["pi5-1gb"].ram_mb)
        self.assertEqual(a["recommendation"]["precision"], "FP32")

    def test_big_batch_forces_lower_precision(self):
        a = advise_vision(VISION_MODELS["yolov8n"], ram_mb=1024, batch=16)
        rec = a["recommendation"]
        self.assertTrue(rec is None or rec["precision"] != "FP32")

    def test_vision_nothing_fits(self):
        a = advise_vision(VISION_MODELS["resnet50"], ram_mb=420)
        self.assertIsNone(a["recommendation"])
        self.assertEqual(a["max_batch_int8"], 0)

    def test_int8_smaller_than_fp32(self):
        m = VISION_MODELS["resnet50"]
        self.assertLess(estimate_vision(m, 1, 1)["total_mb"], estimate_vision(m, 4, 1)["total_mb"])


if __name__ == "__main__":
    unittest.main()
