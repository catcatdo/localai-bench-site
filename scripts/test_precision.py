"""Regression tests for the five-repeat protocol. No model or system settings are touched."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bench
from backends import conditions
from backends.common import Busy
from backends.prompt import evidence, text
from export import key


class PrecisionTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "model": {"id": "fixture"}, "device": {"id": "local", "gpu_cores": 1},
            "backend": {"name": "fixture"}, "quant": {"name": "test"},
            "measurement": {"gpu_memory_profile": "default", "wired_limit_mb": 0},
            "test": {"prompt_tokens": 512, "gen_tokens": 128, "context_size": 640, "batch": 1,
                     "repeats": bench.REPEATS}, "results": {"gen_tps": None}, "notes": "",
        }
        self.backend = Mock()
        for attr in ("preflight", "thermal", "persist"):
            mocked = patch.object(bench, attr)
            setattr(self, attr, mocked.start())
            self.addCleanup(mocked.stop)
        sleep = patch.object(bench.time, "sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        self.preflight.return_value = {"wired_limit_mb": 0, "services": {
            "comfyui": "offline", "comfyui_launch_agent": "unloaded", "comfyui_listeners": 0, "comfyui_processes": 0}}
        self.thermal.return_value = ""

    def sample(self, speed):
        return dict(prompt_tokens=512, gen_tokens=128, prompt_tps=20, gen_tps=speed,
                    **evidence(text(400), 400))

    def run_workload(self):
        bench.measure(self.backend, self.record, {}, False)

    def test_range_excludes_warmup_and_retains_outlier(self):
        self.backend.sample.side_effect = [self.sample(n) for n in [999, 92, 99, 100, 101, 115]]
        self.run_workload()
        results = self.record["results"]
        self.assertEqual(self.record["status"], "ok")
        self.assertEqual((results["gen_tps"], results["gen_tps_min"], results["gen_tps_max"],
                          results["gen_tps_variation_pct"]), (100, 92, 115, 15))
        self.assertEqual(self.preflight.call_count, 12)
        self.assertEqual(self.record["measurement"]["comfyui_during"], "offline")
        self.assertEqual(self.record["postflight"], self.preflight.return_value)
        self.assertEqual([c.args for c in self.sleep.call_args_list], [(30,)] * 6)

    def test_contamination_discards_trial(self):
        self.backend.sample.return_value = self.sample(100)
        self.preflight.side_effect = [{"wired_limit_mb": 0}, Busy("ComfyUI started")]
        with self.assertRaises(Busy):
            self.run_workload()
        self.persist.assert_not_called()

    def test_prompt_change_invalidates_series(self):
        changed = self.sample(100)
        changed.update(evidence(text(401), 401))
        self.backend.sample.side_effect = [self.sample(100), changed]
        self.run_workload()
        self.assertEqual(self.record["status"], "error")
        self.assertIsNone(self.record["results"]["gen_tps"])
        self.assertIn("Prompt bytes differ", self.record["notes"])

    def test_allocation_failure_has_no_invented_speed(self):
        self.backend.sample.side_effect = RuntimeError("out of memory while allocating model")
        self.run_workload()
        self.assertEqual(self.record["status"], "oom")
        self.assertIsNone(self.record["results"]["gen_tps"])
        self.assertEqual(self.record["measurement"]["comfyui_during"], "offline")
        self.assertEqual(self.record["last_sample_preflight"], self.preflight.return_value)
        self.assertEqual(self.record["postflight"], self.preflight.return_value)

    def test_profiles_have_separate_export_keys(self):
        default = key(self.record)
        self.record["measurement"].update(gpu_memory_profile="wired-57344", wired_limit_mb=57344)
        self.assertNotEqual(default, key(self.record))


class ConditionsTest(unittest.TestCase):
    def setUp(self):
        methods = {
            "check_power": {"power_source": "AC", "low_power_mode": 0},
            "checkpoint": {"comfyui": "offline", "ollama": "online, no loaded models"},
            "stopped_evidence": {"comfyui_launch_agent": "unloaded", "comfyui_listeners": 0, "comfyui_processes": 0},
            "request": {"models": []},
            "recommended_working_set": 10,
            "cpu_window": (12.0, set()),
        }
        for attr, value in methods.items():
            item = patch.object(conditions, attr, return_value=value)
            setattr(self, attr, item.start())
            self.addCleanup(item.stop)
        read = patch.object(conditions.subprocess, "check_output", return_value="0")
        self.read = read.start()
        self.addCleanup(read.stop)

    def test_short_cpu_burst_is_rechecked(self):
        self.cpu_window.side_effect = [(75.0, {7}), (8.0, set())]
        state = conditions.preflight("default")
        self.assertEqual(state["background_cpu_pct"], 8.0)
        self.assertEqual(state["metal_recommended_working_set_bytes"], 10)

    def test_persisting_competing_process_defers(self):
        self.cpu_window.side_effect = [(10.0, {7}), (9.0, {7})]
        with self.assertRaises(Busy):
            conditions.preflight("default")

    def test_wrong_profile_and_running_comfyui_defer(self):
        with self.assertRaises(Busy):
            conditions.preflight("wired-57344")
        self.checkpoint.return_value["comfyui"] = "online, queue empty"
        with self.assertRaises(Busy):
            conditions.preflight("default")

    def test_offline_endpoint_with_live_process_defers(self):
        self.stopped_evidence.side_effect = Busy("The original ComfyUI process is still running")
        with self.assertRaises(Busy):
            conditions.preflight("default")


if __name__ == "__main__":
    unittest.main()
