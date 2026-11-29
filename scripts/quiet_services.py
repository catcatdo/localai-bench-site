"""Pause the managed, idle ComfyUI job for inference; unload the normal Ollama's models."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import uuid

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backends.common import Busy, request

CACHE = ROOT / ".cache"
MARKER = CACHE / "comfy-pause.json"
LOCK = CACHE / "comfy-pause.lock"
LABEL = "com.kowaii.comfyui"
DOMAIN = f"gui/{os.getuid()}"
TARGET = f"{DOMAIN}/{LABEL}"
PLIST = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
_active = None
_owner = None
_managed_tree = ()


def api(url, payload=None):
    try:
        return request(url, payload, timeout=15)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return None
        raise Busy(f"Unable to verify local service at {url}: {exc}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise Busy(f"Local service request failed at {url}: {exc}") from exc


def queue():
    result = api("http://127.0.0.1:8188/queue")
    if result is not None and not all(isinstance(result.get(k), list) for k in ("queue_running", "queue_pending")):
        raise Busy("ComfyUI returned an unrecognized queue response")
    return result


def ollama_models():
    result = api("http://127.0.0.1:11434/api/ps")
    if result is None:
        return []
    return [model["name"] for model in result["models"]]


def unload_other_models():
    tags = ollama_models()
    for tag in tags:
        logging.info("Unloading %s from the normal Ollama with keep_alive=0", tag)
        api("http://127.0.0.1:11434/api/generate", {"model": tag, "keep_alive": 0, "stream": False})
    for _ in range(30):
        remaining = ollama_models()
        if not remaining:
            return tags
        if set(remaining) - set(tags):
            raise Busy("Another Ollama workload started during preparation")
        time.sleep(1)
    raise Busy("The normal Ollama still has a loaded model after the unload requests")


def launch(*args):
    return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True, timeout=35)


def job():
    result = launch("print", TARGET)
    if result.returncode == 0:
        return result.stdout
    if result.returncode == 113 or "Could not find service" in result.stderr:
        return None
    raise Busy(f"Unable to inspect {TARGET}: {result.stderr.strip()}")


def listener():
    proc = subprocess.run(["/usr/sbin/lsof", "-nP", "-t", "-iTCP:8188", "-sTCP:LISTEN"],
                          capture_output=True, text=True, timeout=10)
    if proc.returncode == 1 and not proc.stdout and not proc.stderr:
        return set()
    if proc.returncode != 0:
        raise Busy(f"Unable to identify the ComfyUI listener: {proc.stderr.strip()}")
    return {int(p) for p in proc.stdout.split()}


def is_comfyui_server(proc):
    """Identify the server even while it is starting, or after its socket closes."""
    name = proc.info["name"].casefold()
    if name == "comfyui":
        return True
    if not name.startswith("python"):
        return False
    args = proc.cmdline()[1:]
    for index, arg in enumerate(args):
        if arg == "-c":
            return False
        if arg == "-m":
            module = args[index + 1] if index + 1 < len(args) else ""
            return module in {"comfyui", "comfyui.main"} or (
                module == "main" and Path(proc.cwd()).name.casefold() == "comfyui")
        if arg.endswith(".py"):
            path = Path(arg)
            if path.name != "main.py":
                return False
            if not path.is_absolute():
                path = Path(proc.cwd()) / path
            return path.resolve().parent.name.casefold() == "comfyui"
    return False


def server_pids():
    """Check the user's ComfyUI instances and children of the managed server."""
    try:
        pids = {p.pid for p in _managed_tree if p.is_running()}
        for proc in psutil.process_iter(["name", "uids"]):
            try:
                name, uids = proc.info["name"], proc.info["uids"]
                if not name or not name.casefold().startswith(("python", "comfyui")):
                    continue
                if uids is None:
                    raise Busy("Cannot verify the owner of a possible ComfyUI process")
                if uids.real == os.getuid() and is_comfyui_server(proc):
                    pids.add(proc.pid)
            except psutil.NoSuchProcess:
                continue
        return pids
    except psutil.Error as exc:
        raise Busy("Cannot verify the ComfyUI process table") from exc


def stopped_evidence():
    if job() is not None or listener() or server_pids():
        raise Busy("ComfyUI is still registered, listening, or running")
    return {"comfyui_launch_agent": "unloaded", "comfyui_listeners": 0, "comfyui_processes": 0}


def plist_digest():
    contents = PLIST.read_bytes()
    config = plistlib.loads(contents)
    args = config.get("ProgramArguments", [])
    if config.get("Label") != LABEL or str(Path.home() / "ComfyUI/main.py") not in args:
        raise Busy("The launch agent no longer identifies the expected ComfyUI service")
    return sha256(contents).hexdigest()


def save_marker(token, digest, pid):
    with tempfile.NamedTemporaryFile("w", dir=CACHE, delete=False) as f:
        json.dump({"token": token, "plist_sha256": digest, "original_pid": pid}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, MARKER)


def restore(token=None):
    if not MARKER.exists():
        return
    state = json.loads(MARKER.read_text())
    if token is not None and state["token"] != token:
        return
    # A manual restart, changed plist or explicit disable takes precedence.
    if job() is None:
        occupied = listener() | server_pids()
        if state["original_pid"] in occupied:
            for _ in range(30):
                time.sleep(1)
                occupied = listener() | server_pids()
                if state["original_pid"] not in occupied:
                    break
            else:
                raise Busy("The original ComfyUI process is still shutting down; retaining its recovery record")
        disabled = launch("print-disabled", DOMAIN)
        if disabled.returncode:
            raise Busy(f"Unable to verify the launchd override: {disabled.stderr.strip()}")
        if (occupied or not PLIST.exists() or sha256(PLIST.read_bytes()).hexdigest() != state["plist_sha256"]
                or re.search(r'"' + re.escape(LABEL) + r'"\s*=>\s*(?:disabled|true)', disabled.stdout)):
            logging.warning("ComfyUI configuration or owner changed during the benchmark; preserving operator state.")
        else:
            result = launch("bootstrap", DOMAIN, str(PLIST))
            if result.returncode and job() is None:
                raise Busy(f"ComfyUI restore needs retry: {result.stderr.strip()}")
            logging.info("Restored launch agent %s", TARGET)
    if job() is not None:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            try:
                if queue() is not None:
                    break
            except (Busy, OSError, RuntimeError):
                pass
            time.sleep(1)
        else:
            raise Busy("ComfyUI launchd job was restored but its queue endpoint is not ready")
    MARKER.unlink(missing_ok=True)


@contextmanager
def service_lock(blocking=False):
    CACHE.mkdir(exist_ok=True)
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise Busy("A benchmark already owns the ComfyUI pause") from exc
        yield


def recover_quiet_services():
    """Recover a previous interrupted pause before preparing another artifact."""
    if MARKER.exists() and _active is None:
        with service_lock():
            restore()


def start_watcher(token):
    # This process owns no GPU or sudo descriptors. Parent death closes the pipe even on SIGKILL.
    read_end, write_end = os.pipe()
    try:
        with (ROOT / "results/quiet-recovery.log").open("a") as log:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--watch", token],
                             stdin=read_end, stdout=log, stderr=log, close_fds=True, start_new_session=True)
    except BaseException:
        os.close(write_end)
        raise
    finally:
        os.close(read_end)
    return write_end


@contextmanager
def quiet_services():
    global _active, _owner, _managed_tree
    identity = (os.getpid(), threading.get_ident())
    if _active is not None:
        if _owner != identity:
            raise Busy("Another thread or process owns the ComfyUI pause")
        if queue() is not None or ollama_models():
            raise Busy("A service became active inside a measurement window")
        stopped_evidence()
        yield _active
        return
    with service_lock():
        restore()
        token, pipe = uuid.uuid4().hex, None
        try:
            registered = job()
            listeners = listener()
            if registered is None and listeners:
                raise Busy("Port 8188 has an unmanaged listener; the benchmark left it running")
            if registered is not None:
                pid = re.search(r"^\s*pid = (\d+)\s*$", registered, re.M)
                if not pid or listeners != {int(pid[1])}:
                    raise Busy("ComfyUI is starting or port 8188 belongs to a different process")
                digest = plist_digest()
                state = queue()
                if state is None or state["queue_pending"] or state["queue_running"]:
                    raise Busy("ComfyUI has work queued or its queue could not be verified")
                pipe = start_watcher(token)
                save_marker(token, digest, int(pid[1]))
                # Check again after the journal is durable, immediately before bootout.
                state = queue()
                if state is None or state["queue_pending"] or state["queue_running"]:
                    raise Busy("ComfyUI queue changed during pause preparation")
                try:
                    server = psutil.Process(int(pid[1]))
                    _managed_tree = (server, *server.children(recursive=True))
                except psutil.Error as exc:
                    raise Busy("Cannot identify the managed ComfyUI process tree") from exc
                result = launch("bootout", TARGET)
                if result.returncode:
                    raise Busy(f"ComfyUI pause failed: {result.stderr.strip()}")
                for _ in range(30):
                    if not listener() and not server_pids():
                        break
                    time.sleep(1)
                else:
                    raise Busy("ComfyUI did not fully exit after its launch agent was stopped")
                logging.info("Paused idle launch agent %s for this artifact", TARGET)
            stopped_evidence()
            _active = {"comfyui_before": "running, queue empty" if registered is not None else "already stopped",
                       "ollama_unloaded": unload_other_models()}
            _owner = identity
            yield _active
        finally:
            _active, _owner, _managed_tree = None, None, ()
            try:
                restore(token)
            finally:
                if pipe is not None:
                    os.close(pipe)


def watch(token):
    sys.stdin.buffer.read()
    for delay in (0, 5, 15, 30):
        time.sleep(delay)
        try:
            with service_lock(blocking=True):
                restore(token)
            return 0
        except Exception:
            logging.exception("Interrupted ComfyUI pause recovery")
    return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", help=argparse.SUPPRESS)
    parser.add_argument("--recover", action="store_true", help="Recover an orphaned benchmark pause")
    args = parser.parse_args()
    if args.watch:
        raise SystemExit(watch(args.watch))
    recover_quiet_services()
