"""Exercise pause/recovery decisions with no real service mutations."""
from contextlib import ExitStack
import os
import plistlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import quiet_services as q


class QuietServiceTests(unittest.TestCase):
    def setUp(self):
        self.mocks = ExitStack()
        self.addCleanup(self.mocks.close)
        self.root = Path(self.mocks.enter_context(tempfile.TemporaryDirectory()))
        for key, val in {"CACHE": self.root, "LOCK": self.root/"lock", "MARKER": self.root/"marker",
                         "PLIST": self.root/"agent.plist"}.items():
            self.mocks.enter_context(patch.object(q, key, val))
        q.PLIST.write_bytes(plistlib.dumps({"Label": q.LABEL, "ProgramArguments": [str(Path.home() / "ComfyUI/main.py")]}))
        self.loaded, self.manual, self.disabled = True, False, False
        self.work = []
        self.actions = []
        self.tags = []
        self.mocks.enter_context(patch.object(q, "launch", self.launch))
        self.mocks.enter_context(patch.object(q, "listener", lambda: {42} if self.loaded else ({43} if self.manual else set())))
        self.processes = self.mocks.enter_context(patch.object(q, "server_pids", return_value=set()))
        self.mocks.enter_context(patch.object(q.psutil, "Process", return_value=Mock(children=Mock(return_value=[]))))
        self.mocks.enter_context(patch.object(q, "api", self.api))
        self.mocks.enter_context(patch.object(q, "start_watcher", lambda token: os.open(os.devnull, os.O_WRONLY)))

    def launch(self, cmd, *args):
        if cmd == "print":
            return subprocess.CompletedProcess([], 0 if self.loaded else 113, "pid = 42", "")
        if cmd == "print-disabled":
            return subprocess.CompletedProcess([], 0, f'"{q.LABEL}" => disabled' if self.disabled else "", "")
        self.actions.append(cmd)
        self.loaded = cmd == "bootstrap"
        return subprocess.CompletedProcess([], 0, "", "")

    def api(self, url, data=None):
        if url.endswith("/queue"):
            return {"queue_running": self.work, "queue_pending": []} if self.loaded or self.manual else None
        if url.endswith("/api/ps"):
            return {"models": [{"name": t} for t in self.tags]}
        self.assertEqual(data["keep_alive"], 0)
        self.tags.remove(data["model"])
        return {"done": True}

    def test_stops_idle_owner_and_restores_even_after_termination(self):
        self.tags[:] = ["private-chat:latest", "other:7b"]
        with self.assertRaises(SystemExit):
            with q.quiet_services() as state:
                self.assertTrue(q.MARKER.exists())
                self.assertEqual(self.tags, [])
                self.assertEqual(state["ollama_unloaded"], ["private-chat:latest", "other:7b"])
                with q.quiet_services():
                    self.assertFalse(self.loaded)
                raise SystemExit(75)
        self.assertEqual(self.actions, ["bootout","bootstrap"])
        self.assertFalse(q.MARKER.exists())

    def test_running_job_is_left_alone(self):
        self.work.append("queued-work")
        with self.assertRaises(q.Busy), q.quiet_services():
            self.fail("A queued workflow must not enter measurement")
        self.assertEqual(self.actions, [])

    def test_work_arriving_during_pause_preparation_is_preserved(self):
        original = q.save_marker
        def enqueue(*args):
            original(*args)
            self.work.append("just-submitted")
        with patch.object(q, "save_marker", enqueue), self.assertRaises(q.Busy), q.quiet_services():
            self.fail("The new work must stay queued")
        self.assertEqual(self.actions, [])
        self.assertEqual(self.work, ["just-submitted"])

    def test_originally_stopped_or_unmanaged(self):
        self.loaded = False
        with q.quiet_services() as state:
            self.assertEqual(state["comfyui_before"], "already stopped")
        self.manual = True
        with self.assertRaises(q.Busy), q.quiet_services():
            self.fail("Manual process must not be stopped")
        self.assertEqual(self.actions, [])

    def test_process_without_socket_defers_without_touching_unmanaged_service(self):
        self.loaded = False
        self.processes.return_value = {123}
        with self.assertRaises(q.Busy), q.quiet_services():
            self.fail("The server is alive despite its closed socket")
        self.assertEqual(self.actions, [])

    def test_new_unmanaged_process_without_listener_is_preserved_on_restore(self):
        with q.quiet_services():
            self.processes.return_value = {123}
        self.assertEqual(self.actions, ["bootout"])

    def test_orphan_recovery_and_old_watcher_token(self):
        q.save_marker("owner", q.plist_digest(), 42)
        self.loaded = False
        q.restore("previous-owner")
        self.assertTrue(q.MARKER.exists())
        q.recover_quiet_services()
        q.recover_quiet_services()
        self.assertEqual(self.actions, ["bootstrap"])

    def test_manual_restart_or_disable_is_preserved(self):
        with q.quiet_services():
            self.manual = True
        self.assertEqual(self.actions, ["bootout"])
        self.loaded, self.manual = True, False
        with q.quiet_services():
            self.disabled = True
        self.assertEqual(self.actions, ["bootout","bootout"])

    def test_failed_restore_retains_the_marker(self):
        q.save_marker("owner", q.plist_digest(), 42)
        self.loaded = False
        real = self.launch
        with patch.object(q, "launch", lambda cmd, *args:
                          subprocess.CompletedProcess([], 5, "", "failure") if cmd == "bootstrap" else real(cmd,*args)):
            with self.assertRaises(q.Busy):
                q.recover_quiet_services()
        self.assertTrue(q.MARKER.exists())
        q.recover_quiet_services()
        self.assertFalse(q.MARKER.exists())


class ComfyProcessTest(unittest.TestCase):
    def test_identifies_python_entrypoint_with_relative_or_absolute_paths(self):
        proc = Mock(info={"name": "Python"}, cwd=Mock(return_value="/tmp/ComfyUI"))
        for args, expected in [
            (["python", "-s", "main.py", "--port", "8188"], True),
            (["python", "/Users/example/ComfyUI/main.py", "--port", "8189"], True),
            (["python", "-m", "comfyui.main"], True),
            (["python", "-c", "/Users/example/ComfyUI/main.py"], False),
            (["python", "bench.py", "/Users/example/ComfyUI/main.py"], False),
            (["python", "/tmp/else/main.py"], False),
        ]:
            with self.subTest(args=args):
                proc.cmdline.return_value = args
                self.assertEqual(q.is_comfyui_server(proc), expected)

    def test_keeps_tracking_known_children_after_parent_exit(self):
        child = Mock(pid=123, is_running=Mock(return_value=True))
        parent = Mock(pid=124, is_running=Mock(return_value=False))
        with patch.object(q, "_managed_tree", (parent, child)), patch.object(q.psutil, "process_iter", return_value=[]):
            self.assertEqual(q.server_pids(), {123})


if __name__ == "__main__":
    unittest.main()
