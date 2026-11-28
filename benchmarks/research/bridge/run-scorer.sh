#!/usr/bin/env bash
set -eu
root="$PWD/benchmark-runs/models/runtime"
noble="$root/noble/usr/lib/x86_64-linux-gnu"
export THECLA_BACKEND_DIR="$root/cuda/llama-b12816"
cuda="$root/cuda/cudart-llama-b12816-bin-ubuntu-cuda-12.8-x64"
exec "$noble/ld-linux-x86-64.so.2" --library-path "$THECLA_BACKEND_DIR:$noble:$cuda:/usr/lib/wsl/lib" \
    "$PWD/benchmark-runs/bridge-runtime/score" "$@"
