"""Local benchmark primitives. Decimal GB is used for every reported byte count."""
import hashlib
import json
import os
import re
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
OLLAMA_URL = "http://127.0.0.1:11541"
OLLAMA_STORE = CACHE / "ollama"


def request(url, data=None, timeout=1800):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}") from exc


def checkpoint():
    """Read the production services without changing their state."""
    observations = {}
    for name, url, fields in [
        ("comfyui", "http://127.0.0.1:8188/queue", ("queue_running", "queue_pending")),
        ("ollama", "http://127.0.0.1:11434/api/ps", ("models",)),
    ]:
        try:
            state = request(url, timeout=5)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ConnectionRefusedError):
                observations[name] = "offline"
                continue
            raise
        if any(state[key] for key in fields):
            raise Busy(f"GPU in use or work queued at {url}")
        observations[name] = "online, queue empty" if name == "comfyui" else "online, no loaded models"
    return observations


class Busy(Exception):
    pass


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest_weights(files, base):
    entries = [{"file": str(p.relative_to(base)), "sha256": sha(p), "bytes": p.stat().st_size}
               for p in sorted(files)]
    if not entries:
        raise ValueError("No weight files")
    digest = entries[0]["sha256"] if len(entries) == 1 else hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"sha256": digest, "bytes": sum(x["bytes"] for x in entries), "weights": entries}


def thermal():
    result = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True)
    return (result.stdout + result.stderr).strip()


class Monitor:
    """Sample process RSS while a native backend is active."""
    def __init__(self, pid, children_only=False):
        self.pid, self.children_only = pid, children_only
        self.peak = 0
        self.stop = threading.Event()

    def _run(self):
        try:
            parent = psutil.Process(self.pid)
            while not self.stop.is_set():
                targets = parent.children(recursive=True) if self.children_only else [parent]
                total = 0
                for proc in targets:
                    try:
                        total += proc.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                self.peak = max(self.peak, total)
                self.stop.wait(0.05)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def native(cmd):
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        with Monitor(child.pid) as monitor:
            try:
                out, err = child.communicate(timeout=3600)
            except BaseException:
                child.kill()
                child.wait()
                raise
    if child.returncode:
        raise RuntimeError(f"Backend exited {child.returncode}: {err[-3000:]}")
    return json.loads(out), monitor.peak / 1e9 or None


def hardware():
    raw = json.loads(subprocess.check_output(["system_profiler", "SPHardwareDataType",
                                               "SPDisplaysDataType", "-json"]))
    hw = raw["SPHardwareDataType"][0]
    gpu = next(d for d in raw["SPDisplaysDataType"] if "sppci_cores" in d)
    chip = hw["chip_type"].removeprefix("Apple ")
    mem = int(hw["physical_memory"].split()[0])
    return {"id": f"{chip.lower().replace(' ', '-')}-{mem}gb", "chip": chip,
            "cpu_cores": int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"])),
            "gpu_cores": int(gpu["sppci_cores"]), "memory_gb": mem,
            "os": "macOS " + subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
            "machine": hw["machine_name"], "hardware_identifier": hw["machine_model"]}


def oom_error(message):
    return bool(re.search(r'out of (?:device |gpu |system |host )?memory|cannot allocate memory|not enough memory|'
                          r'failed to allocate (?:[\w-]+ ){0,3}(?:buffer|memory)|'
                          r'failed to allocate [\d,.]+\s*(?:[kmgt]i?b|bytes)\b|insufficient (?:system )?memory|'
                          r'requires more system memory|kIOGPUCommandBufferCallbackErrorOutOfMemory|'
                          r'Metal::malloc.*allocation|std::bad_alloc', message, re.I))
