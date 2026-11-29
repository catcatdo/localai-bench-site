#!/bin/sh
# Publish only measured data to the configured production repository.
set -eu
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
if [ "${1:-}" != "--journal-locked" ]; then
    exec .venv/bin/python -c '
import fcntl
import subprocess
with open("results/.journal.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    raise SystemExit(subprocess.call(["./scripts/publish-results.sh", "--journal-locked"]))
'
fi
[ "$(git branch --show-current)" = main ]
[ "$(git remote get-url origin)" = https://github.com/catcatdo/localai-bench-site.git ]
git_remote() {
    git -c credential.helper= -c 'credential.https://github.com.helper=!gh auth git-credential' "$@"
}
git_remote fetch -q origin main
# Recover a failed push of a data-only publication before adding the next batch.
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    git merge-base --is-ancestor origin/main HEAD &&
        [ "$(git log -1 --format=%s)" = "Publish verified Mac Studio benchmark results" ] &&
        [ "$(git rev-list --count origin/main..HEAD)" = 1 ] &&
        git_remote push origin main || {
            echo "Source revisions differ; data retained locally." >&2
            exit 1
        }
fi
.venv/bin/python scripts/validate.py
if git diff --quiet -- data/benchmarks.json data/attempts.json results/results.jsonl && [ -z "$(git ls-files -o --exclude-standard -- results/raw/ data/attempts.json)" ]; then
    exit 0
fi
npm --prefix site run build
git add -- data/benchmarks.json data/attempts.json results/results.jsonl results/raw/
if ! git diff --cached --quiet -- data/benchmarks.json data/attempts.json results/results.jsonl results/raw/; then
    git commit --only -m 'Publish verified Mac Studio benchmark results' -- data/benchmarks.json data/attempts.json results/results.jsonl results/raw/
    git_remote push origin main
    if [ -f deliverables/update_report.py ]; then
        .venv/bin/python deliverables/update_report.py --wait-current >>results/public-report.log 2>&1 &
    fi
fi
