"""Exercise the GPU guard's state transitions with a user-owned stand-in for sysctl."""
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import run_120b as runner


class PairedProfiles(unittest.TestCase):
    def test_resend_checks_space_then_authorizes_before_waiting_for_gpu(self):
        variant = {"slug": "gpt-oss-120b", "backend": "ollama", "quant": "MXFP4"}
        args = Mock(variant=["ollama/MXFP4"], authorize=True, resend_approval=True, wait_lock=True)
        steps = []
        guard = Mock(original=0)
        guard.ensure_ready.side_effect = lambda: steps.append("authorized")
        with tempfile.TemporaryDirectory() as temp, (Path(temp) / "gpu.lock").open("a") as lock:
            def space(candidate, *, record):
                self.assertEqual(candidate, variant)
                self.assertFalse(record)
                steps.append("space checked")

            def flock(target, mode):
                self.assertIn(target, (lock, lock.fileno()))
                self.assertEqual(mode, runner.fcntl.LOCK_EX)
                steps.append("waiting for GPU")

            with patch.object(runner, "pending", return_value=[(variant, "wired-57344", [512])]) as pending, \
                    patch.object(runner, "check_staging_space", side_effect=space), patch.object(runner, "event"), \
                    patch.object(runner.fcntl, "flock", side_effect=flock):
                runner.authorize_then_wait(args, lock, guard)
                pending.assert_called_once_with(args.variant)
        self.assertEqual(steps, ["space checked", "authorized", "waiting for GPU"])

    def test_resend_without_pending_elevated_work_never_requests_approval(self):
        variant = {"slug": "gpt-oss-120b", "backend": "ollama", "quant": "MXFP4"}
        args = Mock(variant=["ollama/MXFP4"])
        guard = Mock(original=0)
        with patch.object(runner, "pending", return_value=[(variant, "default", [512])]), \
                patch.object(runner, "check_staging_space") as space, patch.object(runner, "event"), \
                patch.object(runner.fcntl, "flock") as flock:
            with self.assertRaises(runner.Deferred):
                runner.authorize_then_wait(args, Mock(), guard)
            space.assert_not_called()
            guard.ensure_ready.assert_not_called()
            flock.assert_not_called()

    def test_resend_with_insufficient_space_never_requests_approval_or_waits(self):
        variant = {"slug": "gpt-oss-120b", "backend": "ollama", "quant": "MXFP4"}
        args = Mock(variant=["ollama/MXFP4"], authorize=True, resend_approval=True, wait_lock=True)
        guard = Mock(original=0)
        with tempfile.TemporaryDirectory() as temp, (Path(temp) / "gpu.lock").open("a") as lock, \
                patch.object(runner, "pending", return_value=[(variant, "wired-57344", [512])]), \
                patch.object(runner, "check_staging_space", side_effect=runner.InsufficientStagingSpace("Disk full")), \
                patch.object(runner, "event"), patch.object(runner.fcntl, "flock") as flock:
            with self.assertRaises(runner.InsufficientStagingSpace):
                runner.authorize_then_wait(args, lock, guard)
            guard.ensure_ready.assert_not_called()
            flock.assert_not_called()

    def test_idle_guard_preserves_another_actors_limit_when_it_exits(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            state, checked, flag, utility = [folder / f for f in ("state", "checked", "raised", "sysctl")]
            state.write_text("0\n")
            utility.write_text("#!/bin/sh\nstate=" + shlex.quote(str(state)) + "\nchecked=" + shlex.quote(str(checked)) +
                '\nif [ "$1" = "-n" ]; then cat "$state"; touch "$checked"; else echo "${1#*=}" > "$state"; fi\n')
            utility.chmod(0o700)
            script = runner.GUARD.replace("/usr/sbin/sysctl", shlex.quote(str(utility)))
            with subprocess.Popen(["/bin/cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as sentinel:
                proc = subprocess.Popen(["/bin/sh", "-c", script, "test", str(os.getpid()), str(sentinel.pid), str(flag), "0"])
                try:
                    deadline = time.monotonic() + 5
                    while not checked.exists() and proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertTrue(checked.exists())
                    self.assertIsNone(proc.poll())
                    state.write_text("57344\n")
                    sentinel.stdin.close()
                    sentinel.wait(timeout=5)
                    self.assertEqual(proc.wait(timeout=5), 0)
                    self.assertEqual(state.read_text().strip(), "57344")
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=5)

    def test_unavailable_disk_has_a_distinct_exit_and_does_not_request_authorization(self):
        variant = {"backend":"ollama","quant":"MXFP4"}
        target = [(variant, "wired-57344", [512])]
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "LimitGuard") as guard, \
                patch.object(runner,"pending",return_value=target), patch.object(runner,"event"), \
                patch.object(runner,"check_staging_space",side_effect=runner.InsufficientStagingSpace("Space unavailable")):
            args = Mock(authorize=True, stop_at_hour=None, publish=False, variant=["ollama/MXFP4"])
            self.assertEqual(runner.run(args, Mock(), temp), runner.STAGING_SPACE_DEFERRED)
            guard.return_value.ensure_ready.assert_not_called()

    def test_retry_capacity_includes_only_prequalified_blocks_on_the_volume(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner.shutil,"disk_usage") as space:
            for free, cached, receipt, eligible in [(70,0,False,True), (69,0,False,False),
                                                   (33,38,False,False), (33,38,True,True), (33,36,True,False)]:
                with self.subTest(free=free,cached=cached,receipt=receipt), patch.object(
                    runner,"staging_allocation",return_value=(Path(temp),None,1,cached*10**9,receipt)):
                    space.return_value = Mock(free=free*10**9)
                    self.assertEqual(runner.can_stage_now({}), eligible)

    def test_denied_elevated_only_skips_stage_and_still_runs_default(self):
        ollama = {"backend": "ollama", "quant": "MXFP4", "sha256": "ollama-pin"}
        mlx = {"backend": "mlx", "quant": "MXFP4-Q4", "revision": "mlx-pin"}
        cpp = {"backend": "llamacpp", "quant": "MXFP4", "revision": "cpp-pin"}
        work = [(ollama, "wired-57344", [512]), (cpp, "wired-57344", [512]),
                (mlx, "default", [512]), (mlx, "wired-57344", [512])]
        guard = Mock(original=0)
        guard.ensure_ready.side_effect = runner.Deferred("Administrator authorization unavailable")
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "CACHE", Path(temp)), \
             patch.object(runner, "LimitGuard", return_value=guard), patch.object(runner, "event"), \
             patch.object(runner, "wired_limit", return_value=0), patch.object(runner, "pending", return_value=work), \
             patch.object(runner, "check_staging_space"), \
             patch.object(runner.importlib, "import_module", return_value=Mock()), \
             patch.object(runner, "stage") as stage, patch.object(runner, "timed_profile", return_value=0) as timed:
            args = Mock(authorize=False, stop_at_hour=None, publish=False, variant=None)
            self.assertEqual(runner.run(args, Mock(), temp), 75)
            self.assertEqual(stage.call_count, 1)
            self.assertEqual(stage.call_args.args[0], mlx)
            self.assertEqual(timed.call_count, 1)
            self.assertEqual(timed.call_args.args[1], "default")
            guard.ensure_ready.assert_called_once_with()

    def test_prequalified_mlx_transfer_frees_space_then_ollama_gets_both_profiles_in_order(self):
        ollama = {"backend":"ollama", "quant":"MXFP4", "sha256":"ollama-pin"}
        mlx = {"backend":"mlx", "quant":"MXFP4-Q4", "revision":"mlx-pin"}
        work = [(ollama,"wired-57344",[512]), (ollama,"default",[512]), (mlx,"default",[512])]
        first_check = [True]
        def storage(variant, *, record=True):
            if variant == ollama and first_check:
                first_check.pop()
                raise runner.InsufficientStagingSpace("Current free disk is below 70 GB")
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "CACHE", Path(temp)), \
                patch.object(runner,"LimitGuard"), patch.object(runner,"event"), \
                patch.object(runner,"pending",side_effect=[work, []]), \
                patch.object(runner,"staging_allocation", return_value=(0,0,0,42,True)), \
                patch.object(runner,"check_staging_space",side_effect=storage), \
                patch.object(runner.importlib,"import_module",return_value=Mock()), \
                patch.object(runner,"stage") as stage, patch.object(runner,"timed_profile",return_value=0) as timed:
            args = Mock(authorize=True, stop_at_hour=None, publish=False, variant=["ollama/MXFP4"])
            self.assertEqual(runner.run(args, Mock(), temp), 0)
            self.assertEqual([c.args[0]["backend"] for c in stage.call_args_list], ["mlx","ollama"])
            self.assertEqual([c.args[1] for c in timed.call_args_list], ["default","wired-57344","default"])
            self.assertIn("--require-comfyui-evidence", timed.call_args_list[-1].args[0])

    def test_denial_is_remembered_by_guard(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "wired_limit", return_value=0), \
             patch.object(runner, "event"):
            guard = runner.LimitGuard(temp, True)
            with patch.object(guard, "start", side_effect=runner.Deferred("Cancelled")) as start:
                for _ in range(2):
                    with self.assertRaisesRegex(runner.Deferred, "Cancelled"):
                        guard.ensure_ready()
                start.assert_called_once_with()

    def test_readiness_handshake_holds_stock_limit_until_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            state, utility = folder / "state", folder / "sysctl"
            state.write_text("0\n")
            utility.write_text("#!/bin/sh\nstate=" + shlex.quote(str(state)) +
                '\nif [ "$1" = "-n" ]; then cat "$state"; else echo "${1#*=}" > "$state"; fi\n')
            utility.chmod(0o700)
            with patch.object(runner, "wired_limit", side_effect=lambda: int(state.read_text())), \
                 patch.object(runner, "event"):
                guard = runner.LimitGuard(temp, False)
                # Simulate a successful privilege broker without sudo or real sysctl writes.
                def start():
                    guard.previous_handler = signal.signal(signal.SIGUSR1, guard.notice)
                    guard.sentinel = subprocess.Popen(["/bin/cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
                    standin = runner.GUARD.replace("/usr/sbin/sysctl", shlex.quote(str(utility)))
                    standin = standin.replace("previous=$original", 'previous=$original\n/bin/kill -USR1 "$owner"')
                    guard.proc = subprocess.Popen(["/bin/sh", "-c", standin, "test", str(os.getpid()),
                        str(guard.sentinel.pid), str(guard.flag), "0"])
                try:
                    with patch.object(guard, "start", side_effect=start) as launch:
                        guard.ensure_ready()
                        self.assertEqual(state.read_text().strip(), "0")
                        self.assertFalse(guard.flag.exists())
                        with guard.profile("wired-57344"):
                            self.assertEqual(state.read_text().strip(), "57344")
                        self.assertEqual(state.read_text().strip(), "0")
                        launch.assert_called_once_with()
                finally:
                    guard.close()

    def test_insufficient_physical_space_never_starts_download(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "CACHE", Path(folder)), \
             patch.object(runner, "OLLAMA_STORE", Path(folder)), \
             patch.object(runner.shutil, "disk_usage", return_value=Mock(free=42_000_000_000)), \
             patch.object(runner, "event"):
            backend = Mock()
            with self.assertRaises(runner.Deferred):
                runner.stage({"backend": "ollama", "quant": "MXFP4", "sha256": "fixed", "expected_bytes": 65_000_000_000}, backend)
            backend.prepare.assert_not_called()

    def test_guard_restores_after_loss_of_owner_or_end_of_window(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            state, flag, utility = (folder / s for s in ("state", "raised", "sysctl"))
            state.write_text("0\n")
            utility.write_text("#!/bin/sh\n" + "state=" + shlex.quote(str(state)) +
                               '\nif [ "$1" = "-n" ]; then cat "$state"; else echo "${1#*=}" > "$state"; fi\n')
            utility.chmod(0o700)
            owner = subprocess.Popen(["/bin/sleep", "60"])
            guard = subprocess.Popen(["/bin/sh", "-c", runner.GUARD.replace("/usr/sbin/sysctl", shlex.quote(str(utility))),
                                      "test", str(owner.pid), str(os.getpid()), str(flag), "0"])
            def wait_value(value):
                deadline = time.monotonic() + 5
                while state.read_text().strip() != value and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertEqual(state.read_text().strip(), value)
            try:
                flag.touch()
                wait_value("57344")
                flag.unlink()
                wait_value("0")
                flag.touch()
                wait_value("57344")
                owner.kill()
                owner.wait()
                guard.wait(timeout=5)
                wait_value("0")
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.wait()
                if guard.poll() is None:
                    guard.terminate()
                    guard.wait()


if __name__ == "__main__":
    unittest.main()
