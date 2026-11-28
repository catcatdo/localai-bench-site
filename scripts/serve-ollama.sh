#!/bin/sh
set -eu
base=$(cd "$(dirname "$0")/.." && pwd -P)
export OLLAMA_MODELS="$base/.cache/ollama"
export OLLAMA_HOST=127.0.0.1:11541
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NO_CLOUD=1
exec ollama serve
