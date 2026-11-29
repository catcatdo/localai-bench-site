#!/bin/sh
# Publish only measured data to the configured production repository.
set -eu
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
[ "$(git branch --show-current)" = main ]
[ "$(git remote get-url origin)" = https://github.com/catcatdo/localai-bench-site.git ]
git_remote() {
    git -c credential.helper= -c 'credential.https://github.com.helper=!gh auth git-credential' "$@"
}
git_remote fetch -q origin main
# Leave unpublished source edits and diverging histories for their owner.
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || {
    echo "Local and remote source revisions differ; data retained locally." >&2
    exit 1
}
.venv/bin/python scripts/validate.py
npm --prefix site run build
git add -- data/benchmarks.json results/results.jsonl results/raw/
if ! git diff --cached --quiet -- data/benchmarks.json results/results.jsonl results/raw/; then
    git commit --only -m 'Publish verified Mac Studio benchmark results' -- data/benchmarks.json results/results.jsonl results/raw/
    git_remote push origin main
fi
