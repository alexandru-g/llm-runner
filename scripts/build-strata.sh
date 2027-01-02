#!/usr/bin/env bash
# Build the original Strata (github.com/Niko1221/Strata) for this PC's NVIDIA card and make it an install
# llmctl can run: its engine for Qwen4, its image reader, its server and a Python for it.
#
#   scripts/build-strata.sh [SRC] [DIR]
#
# SRC: a checkout of it, a fork's too (default: fetches the release below into DIR/src).
# DIR: where installs go, one folder per version (default: llmctl's strata folder).
# ARCH=89 JOBS=8 BUILD=DIR/build scripts/build-strata.sh    # the card's sm_NN, compile jobs, the build folder
#
# Needs: git, uv, cmake, ninja, gcc and the CUDA toolkit (13.x). It compiles for 10 minutes or more and
# needs about 3 GB of RAM per job. Afterwards: llmctl strata add original DIR/<version>.
set -euo pipefail
TAG=v0.2.49
REPO=https://github.com/Niko1221/Strata.git

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dir=${2:-${STRATA_HOME:-$HOME/.local/share/llm-runner/strata}}
mkdir -p "$dir"; dir=$(cd "$dir" && pwd)
src=${1:-}
if [ -z "$src" ]; then
  src=$dir/src
  [ -d "$src/.git" ] || git clone -q --depth 1 --branch "$TAG" "$REPO" "$src"
fi
src=$(cd "$src" && pwd)
[ -f "$src/terminal/serve/server.py" ] && [ -d "$src/engine" ] || { echo "$src isn't a checkout of Strata" >&2; exit 1; }
build=${BUILD:-$dir/build}
arch=${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
jobs=${JOBS:-8}
uv=$(command -v uv) || { echo "uv is missing (https://docs.astral.sh/uv)" >&2; exit 1; }
rev=$(git -C "$src" rev-parse --short=9 HEAD 2>/dev/null || true)
[ -z "$rev" ] || git -C "$src" diff --quiet HEAD 2>/dev/null || rev=$rev-dirty

# A conda shell exports its own compiler flags and paths, and CMake would link against its libraries.
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CUDAFLAGS DEBUG_CFLAGS DEBUG_CXXFLAGS CMAKE_ARGS CMAKE_PREFIX_PATH \
      CONDA_PREFIX CONDA_BUILD_SYSROOT LD_LIBRARY_PATH LIBRARY_PATH CPATH
cuda=${CUDA_HOME:-}
if [ -z "$cuda" ]; then for c in /opt/cuda /usr/local/cuda; do [ -x "$c/bin/nvcc" ] && cuda=$c && break; done; fi
[ -x "$cuda/bin/nvcc" ] || { echo "no CUDA toolkit (set CUDA_HOME)" >&2; exit 1; }
export PATH=$cuda/bin:/usr/local/bin:/usr/bin:/bin CC=/usr/bin/gcc CXX=/usr/bin/g++ NVCC_CCBIN=/usr/bin/g++ CUDA_VISIBLE_DEVICES=
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
        '-DCMAKE_INSTALL_RPATH=$ORIGIN' "-DCMAKE_CUDA_ARCHITECTURES=$arch-real;$arch-virtual")
echo "==> Strata from $src for sm_$arch, CUDA in $cuda, $jobs jobs"
cd "$src"
cmake -S engine -B "$build/engine" "${common[@]}" -DCMAKE_SKIP_BUILD_RPATH=OFF -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=OFF \
  -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_WINDOW_MAX_T=128 -DSTRATA_GEOMETRY=q4_lite
nice -n 19 cmake --build "$build/engine" --target strata -j "$jobs"
cmake -S terminal/tools/vision -B "$build/vision" "${common[@]}" -DSTRATA_VISION_CUDA=ON
nice -n 19 cmake --build "$build/vision" --target strata-vision -j "$jobs"

engine=$(find "$build/engine" -type f -name strata -perm -u+x | head -1)
vision=$(find "$build/vision" -type f -name strata-vision -perm -u+x | head -1)
version=$(sed -nE 's/^Version ([0-9.]+), engine ([0-9.]+)\..*/\1 \2/p' AGENTS.md | head -1)
read -r release engine_version <<<"${version:-unknown unknown}"
out=$dir/v$release${rev:+-$rev}
tmp=$out.new; rm -rf "$tmp"; mkdir -p "$tmp"
install -m 755 "$engine" "$tmp/strata"
install -m 755 "$vision" "$tmp/strata-vision"
cp -r terminal "$tmp/terminal"; rm -rf "$tmp/terminal/tests" "$tmp/terminal/bench"
cp LICENSE "$tmp/"
install -D -m 644 "$here/../src/llm_runner/strata_original_server.py" "$tmp/server/strata_server.py"
"$uv" venv -q --python 3.12 --relocatable "$tmp/python"
"$uv" pip install -q --python "$tmp/python/bin/python3" -r terminal/requirements.txt
cat > "$tmp/build-info.json" <<EOF
{"flavor": "original", "version": "$release", "build_id": "v$release${rev:+-$rev}", "engine_version": "$engine_version",
 "source": "$(git -C "$src" remote get-url origin 2>/dev/null | sed 's#//[^/@]*@#//#')", "cuda_archs": "$arch"}
EOF
rm -rf "$out.old"; [ ! -e "$out" ] || mv "$out" "$out.old"
mv "$tmp" "$out"; rm -rf "$out.old"
echo "==> $out"
echo "Name it:            llmctl strata add original $out"
echo "Make it the default: llmctl strata default original"
