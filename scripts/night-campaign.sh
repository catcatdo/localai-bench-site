#!/bin/sh
# Run the pinned catalog during the local night. launchd handles the next window.
set -eu
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
stamp=$(shasum -a 256 models.yaml | cut -c1-16)
finished=".cache/campaign-$stamp.finished"
remaining=$(.venv/bin/python scripts/phase2.py --list-pending)
[ ! -e "$finished" ] || [ -n "$remaining" ] || exit 0
private_pid=""
if ! curl --silent --fail --max-time 3 http://127.0.0.1:11541/api/version >/dev/null; then
    ./scripts/serve-ollama.sh >>results/private-daemon.log 2>&1 &
    private_pid=$!
    trap '[ -z "$private_pid" ] || kill "$private_pid" 2>/dev/null || true' EXIT
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        curl --silent --fail --max-time 3 http://127.0.0.1:11541/api/version >/dev/null && break
        sleep 1
    done
fi
status=0
if [ -n "$remaining" ]; then
    /usr/bin/caffeinate -i .venv/bin/python scripts/phase2.py --stop-at-hour 7 "$@" || status=$?
    [ "$status" -ne 75 ] || exit 0
    [ "$status" -eq 0 ] || exit "$status"
fi
/usr/bin/caffeinate -i .venv/bin/python bench.py --models models.yaml --backends llamacpp,mlx,ollama --resume --cleanup --stop-at-hour 7 || status=$?
.venv/bin/python export.py
.venv/bin/python scripts/validate.py
if [ "${1:-}" = "--publish" ]; then
    ./scripts/publish-results.sh
fi
if [ "$status" -eq 0 ]; then
    date -u >"$finished"
fi
[ "$status" -eq 0 ] || [ "$status" -eq 75 ]
