#!/bin/bash
# Called via hw2/mac_guard.py, from repository root. Requires Xcode, CMake, Ninja.
set -euo pipefail
base="$PWD/.local/air5"
mkdir -p "$base"
src="$base/llama.cpp-b13083"
if [[ ! -f "$base/source.tgz" ]]; then
    curl -fsSL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13083 -o "$base/source.tgz"
fi
echo "0237a508dc6e11d0ddd9f50c8b0cf188c550ed3ce0e923ccb4dbea4fef8d0952  $base/source.tgz" | shasum -a256 -c -
if [[ ! -e "$src/CMakeLists.txt" ]]; then tar xzf "$base/source.tgz" -C "$base"; fi
sdk="$(xcrun --sdk iphonesimulator --show-sdk-path)"
target=arm64-apple-ios18.0-simulator
metal="${METAL:-OFF}"
if [[ "$metal" = ON ]]; then
    arch=""
    threads=4
else
    arch=armv8.6-a+fp16+dotprod+i8mm
    threads=8
fi
build="$base/build-$metal"
readers=(hw3/ios/Reader.swift)
if [[ "${INK_PAD:-0}" = 1 ]]; then
    [[ "$metal" = OFF && "${STROKE_REPLAY:-0}" = 0 ]]
    readers+=(-D INK_PAD hw3/inkpad/InkCanvas.swift hw3/inkpad/InkPad.swift)
    base="$base/ink"
elif [[ "${STROKE_REPLAY:-0}" = 1 ]]; then
    [[ "$metal" = OFF ]]
    readers+=(-D STROKE_REPLAY hw3/incremental/StrokeReader.swift)
    base="$base/replay"
fi
app="$base/LineReader.app"
mkdir -p "$app"
cmake -S "$src" -G Ninja -B "$build" -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT="$sdk" \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
    -DGGML_METAL_TARGET_OS=ios -DGGML_METAL="$metal" -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF \
    -DGGML_BLAS="$metal" -DGGML_CPU_ARM_ARCH="$arch" \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF -DLLAMA_SUBPROCESS=OFF
cmake --build "$build" --target mtmd -j 4
xcrun --sdk iphonesimulator clang++ -DREADER_THREADS="$threads" -std=c++17 -isysroot "$sdk" -target "$target" -O2 \
    -I"$src/include" -I"$src/ggml/include" -I"$src/tools/mtmd" \
    -c hw3/ios/Engine.cpp -o "$base/Engine.o"
shopt -s nullglob
libs=("$build"/{ggml/src,ggml/src/ggml-*,src,tools/mtmd,vendor/hash}/lib*.a)
xcrun --sdk iphonesimulator swiftc -sdk "$sdk" -target "$target" -swift-version 5 -O -parse-as-library \
    -import-objc-header hw3/ios/Engine.h "${readers[@]}" "$base/Engine.o" \
    "${libs[@]}" -lc++ -framework Accelerate -framework MetalKit -framework Metal \
    -o "$app/LineReader"
if [[ "${INK_PAD:-0}" = 1 ]]; then
    .venv/bin/python hw3/inkpad/resources.py "$app"
else
    cp hw3/ios/Info.plist "$app/"
fi
codesign --force --sign - "$app"
