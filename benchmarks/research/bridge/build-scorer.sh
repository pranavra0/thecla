#!/usr/bin/env bash
# Build against the existing pinned binary installation. Run from repository root.
set -eu
root="$PWD/benchmark-runs/models/runtime"
lib="$root/cuda/llama-b12816"
out="$PWD/benchmark-runs/bridge-runtime"
mkdir -p "$out/include"
for file in include/llama.h ggml/include/{ggml,ggml-cpu,ggml-backend,ggml-alloc,ggml-opt,gguf}.h; do
    curl -fsSL "https://raw.githubusercontent.com/ggml-org/llama.cpp/b12816/$file" -o "$out/include/${file##*/}"
done
g++ -std=c++17 -O2 -I"$out/include" benchmarks/research/bridge/suffix_score.cpp \
    -L"$lib" -Wl,--allow-shlib-undefined -lllama -lggml -o "$out/score"
