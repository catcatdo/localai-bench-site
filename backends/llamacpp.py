"""Native llama.cpp text completion with fixed inputs and native timing counters."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from .common import Monitor, oom_error
from .huggingface import prepare, cleanup
from .prompt import evidence, fixed_prompt


def version():
    result = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=True)
    return next(x.removeprefix("version: ") for x in (result.stdout + result.stderr).splitlines()
                if x.startswith("version:"))


class LocalConnection(http.client.HTTPConnection):
    """The socket lives in a mode-0700 directory and never opens a TCP listener."""
    def __init__(self, endpoint, timeout):
        super().__init__("localhost", timeout=timeout)
        self.endpoint = str(endpoint)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.endpoint)


def call(endpoint, path, data=None, timeout=1800):
    connection = LocalConnection(endpoint, timeout)
    try:
        connection.request("GET" if data is None else "POST", path,
                           None if data is None else json.dumps(data),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        body = response.read()
        if path == "/health" and response.status == 503:
            return None
        if response.status != 200:
            raise RuntimeError(f"llama-server HTTP {response.status}: {body[:1500].decode(errors='replace')}")
        return json.loads(body)
    finally:
        connection.close()


def sample(artifact, test):
    with tempfile.TemporaryDirectory(prefix="localai-", dir="/tmp") as folder, tempfile.TemporaryFile() as log:
        endpoint = Path(folder) / "server.sock"
        start = time.monotonic()
        server = subprocess.Popen(["llama-server", "-m", artifact["path"], "--host", str(endpoint),
            "-ngl", "99", "--fit", "off", "-np", "1", "-c", str(test["context_size"]),
            "--no-warmup", "--no-context-shift", "--no-webui"], stdout=log, stderr=subprocess.STDOUT)
        try:
            with Monitor(server.pid) as monitor:
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"llama-server exited {server.returncode}")
                    try:
                        ready = call(endpoint, "/health", timeout=5)
                    except (ConnectionRefusedError, FileNotFoundError):
                        ready = None
                    if ready and ready.get("status") == "ok":
                        break
                    if time.monotonic() - start > 1800:
                        raise TimeoutError("llama-server model load timed out")
                    time.sleep(.1)
                load_time = time.monotonic() - start
                target = test["prompt_tokens"]
                def tokens(passage):
                    opts = {"content": passage, "add_special": True}
                    ids = call(endpoint, "/tokenize", opts)["tokens"]
                    if len(ids) != target:
                        plain = call(endpoint, "/tokenize", {**opts, "add_special": False})["tokens"]
                        if len(plain) == target:
                            return plain
                    return ids

                passage, count = fixed_prompt(target, lambda s: len(tokens(s)), test.get("prompt_word_count"))
                result = call(endpoint, "/completion", {
                    "prompt": tokens(passage), "n_predict": test["gen_tokens"], "temperature": 0,
                    "seed": 42, "repeat_penalty": 1.0, "ignore_eos": True, "cache_prompt": False,
                    "stream": False})
                timings = result["timings"]
                if result.get("truncated") or timings.get("cache_n", 0):
                    raise ValueError("Unexpected prompt truncation or cached input in private llama-server")
            return {"prompt_tokens": timings["prompt_n"], "gen_tokens": timings["predicted_n"],
                    "prompt_tps": timings["prompt_per_second"], "gen_tps": timings["predicted_per_second"],
                    "ttft_ms": None, "load_time_s": load_time, "peak_memory_gb": monitor.peak / 1e9 or None,
                    **evidence(passage, count), "native": timings}
        except Exception as exc:
            log.seek(0)
            lines = log.read().decode(errors="replace").splitlines()
            diagnostics = [line for line in lines if oom_error(line)]
            raise RuntimeError(f"{exc}\n" + "\n".join((diagnostics or lines[-12:])[:12])) from exc
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
