"""Exercise the GPU guard's state transitions with a user-owned stand-in for sysctl."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import run_120b as runner


class PairedProfiles(unittest.TestCase):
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
