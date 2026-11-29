"""Resume tests for the five-repeat campaign. Never load a model."""
from datetime import datetime, timedelta, timezone
from subprocess import CompletedProcess
from unittest import TestCase, main
from unittest.mock import call, patch

from phase2 import CAMPAIGN, PROMPTS, plan, run_regular


def remaining(slug, rows):
    quant = "MXFP4" if slug == "gpt-oss-120b" else "Q4_K_M"
    variant = {"slug": slug, "backend": "ollama", "quant": quant, "sha256": "pinned"}
    model = {"slug": slug, "params_b": 8 if slug == "llama-3-1-8b" else 32, "max_context": 32768}
    return {profile: prompts for _, profile, prompts in plan([variant], [model], rows)}


def observed(slug, campaign, profile="default", limit=0, status="ok"):
    quant = "MXFP4" if slug == "gpt-oss-120b" else "Q4_K_M"
    return {"device": {"id": "m4-max-64gb"}, "model": {"id": slug},
            "backend": {"name": "ollama"}, "quant": {"name": quant},
            "test": {"prompt_tokens": 512, "context_size": 640, "gen_tokens": 128,
                     "batch": 1, "repeats": 5 if campaign == CAMPAIGN else 3},
            "artifact_revision": "pinned", "protocol": 5 if campaign == CAMPAIGN else 2,
            "campaign": campaign, "status": status,
            "measurement": {"gpu_memory_profile": profile, "wired_limit_mb": limit}}


class ResumeTests(TestCase):
    def test_new_measurements_only_fill_missing_primary_inputs(self):
        slug = "qwen3-32b"
        self.assertEqual(remaining(slug, [observed(slug, "phase2")]), {"default": [4096, 16384]})

    def test_smaller_models_require_five_new_samples(self):
        slug = "llama-3-1-8b"
        self.assertEqual(remaining(slug, [observed(slug, "phase2")]), {"default": list(PROMPTS)})
        self.assertEqual(remaining(slug, [observed(slug, CAMPAIGN)]), {"default": [4096, 16384]})

    def test_120b_requires_each_confirmed_profile(self):
        slug = "gpt-oss-120b"
        rows = [observed(slug, "phase2"), observed(slug, CAMPAIGN, status="oom"),
                observed(slug, CAMPAIGN, "wired-57344", 0),
                observed(slug, CAMPAIGN, "wired-57344", 57344, status="error")]
        self.assertEqual(remaining(slug, rows), {"default": [4096, 16384], "wired-57344": list(PROMPTS)})
        rows.append(observed(slug, CAMPAIGN, "wired-57344", 57344))
        self.assertEqual(remaining(slug, rows)["wired-57344"], [4096, 16384])

    def test_120b_profiles_from_different_runtime_versions_need_a_matched_rerun(self):
        slug = "gpt-oss-120b"
        default = observed(slug, CAMPAIGN)
        raised = observed(slug, CAMPAIGN, "wired-57344", 57344)
        default.update(timestamp="2026-01-01")
        raised.update(timestamp="2026-01-02")
        default["backend"]["version"], raised["backend"]["version"] = "1", "2"
        work = remaining(slug, [default, raised])
        self.assertEqual(work["default"], list(PROMPTS))
        self.assertEqual(work["wired-57344"], [4096, 16384])

    def test_wrong_artifact_or_context_stays_pending(self):
        slug = "qwen3-32b"
        old = observed(slug, CAMPAIGN)
        old["artifact_revision"] = "previous"
        other = observed(slug, CAMPAIGN)
        other["test"]["context_size"] = 8192
        self.assertEqual(remaining(slug, [old, other]), {"default": list(PROMPTS)})


class QuietWindowRetryTests(TestCase):
    def test_repeated_deferral_resumes_same_worker_after_each_exit(self):
        command = ["bench.py", "--resume", "--cleanup", "--prompts", "512,4096"]
        exits = [CompletedProcess(command, result) for result in (75, 75, 0)]
        with patch("phase2.subprocess.run", side_effect=exits) as run, patch("phase2.time.sleep") as sleep:
            self.assertEqual(run_regular(command, None), 0)
        self.assertEqual(run.call_args_list, [call(command)] * 3)
        self.assertEqual(sleep.call_args_list, [call(60)] * 2)

    def test_backoff_ends_at_cutoff_and_does_not_start_another_child(self):
        start = datetime(2026, 10, 3, 6, 59, 45, tzinfo=timezone.utc)
        cutoff = start + timedelta(seconds=15)
        with patch("phase2.datetime") as clock, patch("phase2.time.sleep") as sleep, \
                patch("phase2.subprocess.run", return_value=CompletedProcess([], 75)) as run:
            clock.now.return_value.astimezone.side_effect = [start, start + timedelta(seconds=3), cutoff]
            self.assertEqual(run_regular(["bench.py"], cutoff), 75)
        sleep.assert_called_once_with(12)
        run.assert_called_once()

    def test_hard_failures_and_interrupts_do_not_retry(self):
        with patch("phase2.subprocess.run", return_value=CompletedProcess([], 1)), patch("phase2.time.sleep") as sleep:
            self.assertEqual(run_regular(["bench.py"], None), 1)
            sleep.assert_not_called()
        with patch("phase2.subprocess.run", return_value=CompletedProcess([], 75)) as run, \
                patch("phase2.time.sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            run_regular(["bench.py"], None)
        run.assert_called_once()


if __name__ == "__main__":
    main()
