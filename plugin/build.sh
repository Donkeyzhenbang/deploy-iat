#!/bin/bash
# Build fused attention TRT plugin for Jetson Orin Nano
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Cleaning ==="
rm -rf build
mkdir -p build
cd build

echo "=== CMake ==="
cmake .. -DCMAKE_BUILD_TYPE=Release

echo "=== Build ==="
make -j$(nproc)

echo "=== Result ==="
ls -lh libfused_attn_plugin.so

echo ""
echo "Plugin built. To use with trtexec:"
echo "  trtexec --plugins=./build/libfused_attn_plugin.so ..."
echo ""
echo "Or export LD_PRELOAD:"
echo "  export LD_PRELOAD=$(pwd)/libfused_attn_plugin.so"
