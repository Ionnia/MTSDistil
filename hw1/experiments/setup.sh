#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."

build=b13083
revision=bb307c036e8a1ed7b663bbd0c35b41c4c9294cfd
weights_url="https://huggingface.co/ggml-org/Qwen2-VL-2B-Instruct-GGUF/resolve/$revision"

fetch() {
    local url="$1" dest="$2" digest="$3"
    if [ ! -f "$dest" ]; then
        curl -fLsS --retry 4 --connect-timeout 20 -C - -o "$dest.part" "$url"
        echo "$digest  $dest.part" | shasum -a 256 -c -
        mv "$dest.part" "$dest"
    else
        echo "$digest  $dest" | shasum -a 256 -c -
    fi
}

mkdir -p .local/models data/lines/{text,formula,mixed}
fetch "https://github.com/ggml-org/llama.cpp/releases/download/$build/llama-$build-bin-macos-arm64.tar.gz" .local/runtime.tar.gz b80b74810e85e8164d528191fe5e9f0ea1dc2763e4dedd7baed7887219254f09
tar -xzf .local/runtime.tar.gz -C .local
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python 'pillow==12.2.0'

while read -r digest name; do
    fetch "$weights_url/$name?download=true" ".local/models/$name" "$digest"
done <<'WEIGHTS'
5745685d2e607a82a0696c1118e56a2a1ae0901da450fd9cd4f161c6b62867d7 Qwen2-VL-2B-Instruct-Q4_K_M.gguf
b69ad8c2836088623c7ae03edf2bcd6ab7e567b7cafcf045e4d8d550127e4456 Qwen2-VL-2B-Instruct-Q8_0.gguf
ec8b6dc5fd686f12b7d74850561f74b779db67424e477403fc043b98a0f40752 Qwen2-VL-2B-Instruct-f16.gguf
a0ad91f00a7a80dcf84d719a61b00ee2e07b71794f4ee2dfa81a254621a8c418 mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf
ecb20cabcdd8dbc277de06bd6eb980aeb2adfaaba9f199a434e328d205675d03 mmproj-Qwen2-VL-2B-Instruct-f16.gguf
WEIGHTS
