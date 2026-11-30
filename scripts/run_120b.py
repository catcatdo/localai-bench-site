"""Stage one 120B artifact on real disk, measure both GPU profiles, then remove it."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from phase2 import CAMPAIGN, ROOT, SPECIAL, STAGING_SPACE_DEFERRED, requires_quiet_evidence, selected_work

sys.path.insert(0, str(ROOT))
from backends.common import CACHE, OLLAMA_STORE

REQUIRED_FREE = 70_000_000_000
KEY = "iogpu.wired_limit_mb"
RAISED = 57344
APPROVAL_TIMEOUT = 12 * 60


class Deferred(RuntimeError):
    pass


class InsufficientStagingSpace(Deferred):
    pass


def event(message, **fields):
    record = {"utc": datetime.now(timezone.utc).isoformat(), "event": message, **fields}
    with (ROOT / "results/120b-conditions.log").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(message, fields, flush=True)


def wired_limit():
    return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", KEY], text=True))


# This fixed, root-owned-command-only guard never runs the model or project scripts as
# root. Its only write is to this one sysctl. The unprivileged owner controls an
# existence flag in its private temporary directory. EOF from a killed owner also
# terminates the pipe sentinel, including when the owner died during authentication.
GUARD = """
set -eu
owner=$1; sentinel=$2; flag=$3; original=$4
key=iogpu.wired_limit_mb
alive() { /bin/kill -0 "$owner" 2>/dev/null && /bin/kill -0 "$sentinel" 2>/dev/null; }
alive || exit 1
[ "$original" = 0 ] && [ "$(/usr/sbin/sysctl -n "$key")" = "$original" ] || exit 1
previous=$original
restore() { if [ "$previous" != "$original" ]; then /usr/sbin/sysctl "$key=$original" >/dev/null; fi; }
trap restore EXIT
trap 'exit 1' INT HUP TERM
if [ "${5:-}" = notify ]; then
    [ "$(/usr/bin/id -u)" = 0 ] && [ ! -f "$flag" ] && alive || exit 1
    [ "$(LC_ALL=C TZ=UTC0 /bin/ps -p "$owner" -o lstart=)" = "$6" ] || exit 1
    parent=$(/bin/ps -p "$sentinel" -o ppid=)
    [ "$((parent))" = "$owner" ] || exit 1
    /bin/kill -USR1 "$owner"
fi
while alive; do
    desired=$original
    if [ -f "$flag" ]; then desired=57344; fi
    if [ "$desired" != "$previous" ]; then
        if [ "$desired" = 57344 ]; then previous=$desired; fi
        /usr/sbin/sysctl "$key=$desired" >/dev/null
        previous=$desired
    fi
    /bin/sleep 0.5
done
"""
AUTH = """
on run argv
  with timeout of 604800 seconds
    do shell script (item 1 of argv) with administrator privileges with prompt "Local AI Bench: temporarily test the 56 GiB GPU wired limit and restore the original setting."
  end timeout
end run
"""


class LimitGuard:
    def __init__(self, directory, interactive):
        self.flag = Path(directory) / "raised"
        self.interactive = interactive
        self.proc = self.sentinel = None
        self.ready = False
        self.denied = None
        self.previous_handler = None
        self.original = wired_limit()
        if self.original != 0:
            raise Deferred(f"Stock comparison requires automatic mode (0); current sysctl is {self.original}.")

    def notice(self, signum, frame):
        self.ready = True

    def ensure_ready(self):
        if self.denied is not None:
            raise Deferred(self.denied)
        if self.flag.exists() or wired_limit() != self.original:
            raise Deferred("Cannot authorize a new measurement outside the original GPU memory profile.")
        if self.ready and self.proc is not None and self.proc.poll() is None:
            return
        try:
            if self.proc is not None:
                raise Deferred("The previously authorized GPU limit guard has exited.")
            self.start()
            deadline = time.monotonic() + (APPROVAL_TIMEOUT if self.interactive else 10)
            while not self.ready:
                if self.proc.poll() is not None:
                    raise Deferred("The GPU limit guard exited before confirming administrator authorization.")
                if time.monotonic() >= deadline:
                    raise Deferred("Timed out waiting for administrator authorization for the GPU limit guard.")
                time.sleep(.25)
            if self.proc.poll() is not None or self.flag.exists() or wired_limit() != self.original:
                raise Deferred("The guard could not confirm readiness with the GPU limit at its original value.")
            event("administrator authorization ready", wired_limit_mb=self.original)
        except (Deferred, OSError, subprocess.SubprocessError) as exc:
            self.denied = str(exc)
            self.stop_helper()
            event("administrator authorization unavailable", reason=self.denied)
            raise Deferred(self.denied) from exc

    def start(self):
        owner = str(os.getpid())
        started = subprocess.check_output(["/bin/ps", "-p", owner, "-o", "lstart="], text=True,
                                          env={**os.environ, "LC_ALL": "C", "TZ": "UTC0"}).rstrip("\n")
        self.previous_handler = signal.signal(signal.SIGUSR1, self.notice)
        self.sentinel = subprocess.Popen(["/bin/cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        command = ["/bin/sh", "-c", GUARD, "localai-bench-limit", owner,
                   str(self.sentinel.pid), str(self.flag), str(self.original), "notify", started]
        self.proc = subprocess.Popen(["/usr/bin/sudo", "-n", *command], stderr=subprocess.DEVNULL)
        try:
            self.proc.wait(timeout=0.6)
        except subprocess.TimeoutExpired:
            return
        if not self.interactive:
            raise Deferred("The raised profile needs macOS administrator authorization.")
        event("macOS administrator approval requested", wait_seconds=APPROVAL_TIMEOUT,
              wired_limit_mb=self.original)
        self.proc = subprocess.Popen(["/usr/bin/osascript", "-e", AUTH, shlex.join(command)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def wait_for(self, expected, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if wired_limit() == expected:
                return
            if (self.proc is not None and self.proc.poll() is not None) or time.monotonic() >= deadline:
                raise Deferred(f"Could not verify {KEY}={expected}; check macOS authorization.")
            time.sleep(0.25)

    @contextmanager
    def profile(self, name):
        if name == "default":
            self.wait_for(self.original, 3)
            yield
            return
        self.ensure_ready()
        try:
            self.flag.touch()
            self.wait_for(RAISED, 100)
            event("raised profile verified", wired_limit_mb=RAISED)
            yield
        finally:
            self.flag.unlink(missing_ok=True)
            self.wait_for(self.original, 12)
            event("original setting verified", wired_limit_mb=self.original)

    def stop_helper(self):
        if self.sentinel:
            self.sentinel.stdin.close()
            self.sentinel.wait(timeout=5)
            self.sentinel = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # A pending authorization can return late; the guard checks both
                # PIDs before it can change anything.
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # Its pipe sentinel has exited. The privileged script verifies
                    # both process identities before sending a readiness signal.
                    pass
            self.proc = None
        if self.previous_handler is not None:
            signal.signal(signal.SIGUSR1, self.previous_handler)
            self.previous_handler = None
        self.ready = False

    def close(self):
        self.flag.unlink(missing_ok=True)
        try:
            self.stop_helper()
        finally:
            self.wait_for(self.original, 12)


def staging_allocation(variant):
    location = OLLAMA_STORE if variant["backend"] == "ollama" else CACHE / "weights"
    size = variant.get("expected_bytes") or variant["download_bytes"]
    revision = variant.get("sha256") or variant["revision"]
    receipt = CACHE / f"120b-staging-{variant['backend']}-{revision}.json"
    if variant["backend"] == "ollama":
        files = (location / "blobs").glob("sha256-" + revision + "*")
    else:
        files = (location / variant["repo"] / revision / variant["quant"]).rglob("*")
    cached = 0
    for path in files:
        if path.is_file() and (path.name.endswith((".gguf", ".safetensors", ".incomplete", "-partial"))
                               or path.name == "sha256-" + revision):
            info = path.stat()
            cached += min(info.st_size, info.st_blocks * 512)
    cached = min(size, cached)
    volume = (location if location.is_dir() else CACHE).stat().st_dev
    previous = json.loads(receipt.read_text()) if receipt.is_file() else {}
    already_started = previous.get("volume") == volume and previous.get("free_bytes", 0) >= REQUIRED_FREE and cached > 0
    return location, receipt, volume, cached, already_started


def check_staging_space(variant, *, record=True):
    location, receipt, volume, cached, already_started = staging_allocation(variant)
    location.mkdir(parents=True, exist_ok=True)
    # APFS can expose the released blocks shortly after the preceding artifact was removed.
    cleanup = CACHE / "120b-recent-cleanup"
    can_reclaim = cleanup.exists() and time.time() - cleanup.stat().st_mtime < 120
    timeout = time.monotonic() + (120 if can_reclaim else 0)
    while True:
        free = shutil.disk_usage(location).free
        if free >= REQUIRED_FREE or (already_started and free + cached >= REQUIRED_FREE):
            break
        if time.monotonic() >= timeout:
            raise InsufficientStagingSpace(f"Physical storage has {free / 1e9:.2f} GB available; 70 GB is required before a 120B download.")
        time.sleep(10)
    if record:
        event("checked physical disk before staging", engine=variant["backend"], quant=variant["quant"],
              free_bytes=free, required_free_bytes=REQUIRED_FREE, existing_pinned_bytes=cached)
        if free >= REQUIRED_FREE:
            receipt.write_text(json.dumps({"volume": volume, "free_bytes": free}))


def can_stage_now(variant):
    """Read physical blocks on the staging volume without waiting or opening a download."""
    location, _, _, cached, already_started = staging_allocation(variant)
    free = shutil.disk_usage(location if location.is_dir() else CACHE).free
    return free >= REQUIRED_FREE or (already_started and free + cached >= REQUIRED_FREE)


def stage(variant, backend):
    check_staging_space(variant)
    if variant["backend"] == "ollama":
        backend.verify_private_daemon()
    artifact = backend.prepare(variant)
    if variant.get("sha256") and artifact["sha256"] != variant["sha256"]:
        backend.cleanup(variant, artifact)
        raise ValueError("120B weight digest differs from its pinned catalog entry")
    return artifact


def pending(variants=None):
    rows = json.loads((ROOT / "data/attempts.json").read_text())
    return [(v, profile, prompts) for v, profile, prompts in selected_work(rows)
            if v["slug"] == SPECIAL and (not variants or f"{v['backend']}/{v['quant']}" in variants)]


def timed_profile(command, profile, guard, lock, end):
    while end is None or datetime.now().astimezone() < end:
        with guard.profile(profile):
            child = subprocess.Popen(command, cwd=ROOT, pass_fds=(lock.fileno(),))
            try:
                status = child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        if status != 75:
            return status
        if end and datetime.now().astimezone() >= end:
            break
        event("waiting for a clean measurement window; weights retained", profile=profile)
        time.sleep(30)
    return 75


def authorize_then_wait(args, lock, guard):
    variant = next((v for v, profile, _ in pending(args.variant) if profile == "wired-57344"), None)
    if variant is None:
        raise Deferred("No elevated measurement is pending for the selected artifacts.")
    check_staging_space(variant, record=False)
    guard.ensure_ready()
    fcntl.flock(lock, fcntl.LOCK_EX)


def run(args, lock, directory, *, resend=False):
    guard = LimitGuard(directory, args.authorize or resend)
    schedule = []
    end = None
    if args.stop_at_hour is not None:
        now = datetime.now().astimezone()
        end = now.replace(hour=args.stop_at_hour, minute=0, second=0, microsecond=0)
        if end <= now:
            end += timedelta(days=1)
        schedule = ["--stop-at-hour", str(args.stop_at_hour)]
    try:
        if resend:
            authorize_then_wait(args, lock, guard)
        grouped = {}
        authorization_pending = False
        for variant, profile, prompts in pending():
            key = (variant["backend"], variant["quant"])
            _, profiles = grouped.setdefault(key, (variant, {}))
            profiles[profile] = prompts
        requested = args.variant
        queue = [k for k in grouped if not requested or "/".join(k) in requested]
        skipped_space = []
        checked = set()
        while queue:
            key = queue.pop(0)
            variant, profiles = grouped[key]
            checked.add(key)
            if authorization_pending and "default" not in profiles:
                continue
            if end and datetime.now().astimezone() >= end:
                return 75
            try:
                if next(iter(profiles)) == "wired-57344" and not authorization_pending:
                    # Avoid an administrator prompt when the transfer cannot start.
                    # stage() rechecks physical space after the prompt.
                    check_staging_space(variant, record=False)
                    try:
                        guard.ensure_ready()
                    except Deferred as exc:
                        if wired_limit() != guard.original:
                            raise
                        event("elevated measurement deferred before download", engine=key[0], quant=key[1], reason=str(exc))
                        authorization_pending = True
                        if "default" not in profiles:
                            continue
                backend = importlib.import_module("backends." + variant["backend"])
                artifact = stage(variant, backend)
            except InsufficientStagingSpace as exc:
                event("artifact waiting for disk", engine=key[0], quant=key[1], reason=str(exc))
                skipped_space.append(key)
                # A verifier receipt and allocated blocks identify a download that can
                # finish on this volume and release space for the higher priority group.
                resumable = [other for other, (v, _) in grouped.items()
                             if other not in checked and staging_allocation(v)[-1]]
                queue = resumable + [other for other in queue if other not in resumable]
                continue
            selection = Path(directory) / "variant.json"
            try:
                selection.write_text(json.dumps({"models": [variant]}))
                for profile, prompts in profiles.items():
                    if authorization_pending and profile == "wired-57344":
                        continue
                    if end and datetime.now().astimezone() >= end:
                        return 75
                    command = [sys.executable, "bench.py", "--models", str(selection), "--campaign", CAMPAIGN,
                               "--gpu-lock-fd", str(lock.fileno()), "--gpu-memory-profile", profile, "--resume",
                               "--prompts", ",".join(map(str, prompts)), "--context-policy", "shared", *schedule]
                    if requires_quiet_evidence(SPECIAL, variant["backend"], profile):
                        command.append("--require-comfyui-evidence")
                    try:
                        status = timed_profile(command, profile, guard, lock, end)
                    except Deferred as exc:
                        if profile != "wired-57344" or wired_limit() != guard.original:
                            raise
                        event("elevated measurement deferred", reason=str(exc))
                        authorization_pending = True
                        continue
                    if args.publish:
                        subprocess.run([ROOT / "scripts/publish-results.sh"], cwd=ROOT, check=True)
                    if status == 75:
                        return 75
            finally:
                backend.cleanup(variant, artifact)
                revision = variant.get("sha256") or variant["revision"]
                (CACHE / f"120b-staging-{variant['backend']}-{revision}.json").unlink(missing_ok=True)
                (CACHE / "120b-recent-cleanup").touch()
                event("private weights removed", engine=variant["backend"], quant=variant["quant"])
            if skipped_space:
                queue = skipped_space + queue
                skipped_space = []
        remaining = {(v["backend"], v["quant"]) for v, _, _ in pending(requested)}
        if not remaining:
            return 0
        if not authorization_pending and remaining.issubset(skipped_space):
            return STAGING_SPACE_DEFERRED
        return 75
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--authorize", action="store_true", help="Show the native macOS administrator dialog if sudo needs it")
    parser.add_argument("--resend-approval", action="store_true",
                        help="Request approval now, then wait for the GPU without changing its current limit")
    parser.add_argument("--wait-lock", action="store_true", help="Queue behind the current benchmark before testing 120B")
    parser.add_argument("--variant", action="append", choices=("ollama/MXFP4", "llamacpp/MXFP4", "mlx/MXFP4-Q4", "mlx/MXFP4-Q8"),
                        help="Run this backend/encoding group. Can be repeated; a space-blocked transfer can finish an already staged 120B artifact first.")
    parser.add_argument("--stop-at-hour", type=int, choices=range(24))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(75))
    with (ROOT / "results/.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=CACHE) as directory:
        try:
            if args.resend_approval:
                with (CACHE / "120b-resend.lock").open("a") as request_lock:
                    fcntl.flock(request_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return run(args, lock, directory, resend=True)
            fcntl.flock(lock, fcntl.LOCK_EX if args.wait_lock else fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args, lock, directory)
        except (BlockingIOError, Deferred) as exc:
            event("120B deferred", reason=str(exc))
            return 75


if __name__ == "__main__":
    raise SystemExit(main())
