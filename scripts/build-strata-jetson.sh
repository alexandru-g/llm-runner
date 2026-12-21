#!/usr/bin/env bash
# Build Strata's engine on an NVIDIA Jetson (Orin, JetPack 6: CUDA 12.x) and make it llmctl's strata.
#
# JetBrains' linux-arm64 release is built with CUDA 13.5, which JetPack 6's driver can't load, and has no
# sm_87 code. This builds the engine from the release's tag the way their release build does
# (tools/junie/build_linux_cuda.py: Qwen4's q4_lite geometry, Hy4-Flash and Inkling engines off), with
# this Jetson's CUDA toolkit, for its GPU and its CPU (Armv8.2 + dot product + FP16; an Orin has no i8mm).
# Then it takes the release's own Python and server (checked against engines.json's SHA-256), puts the
# engine built here beside them and runs `llmctl config strata-bin`.
#
#   scripts/build-strata-jetson.sh [DIR]      # DIR: where to build and keep it (default ~/strata)
#   JOBS=4 ARCH=87 scripts/build-strata-jetson.sh
#
# Needs: git, python3 (venv), the CUDA toolkit in /usr/local/cuda, a compiler; cmake and ninja come from
# PyPI into DIR/buildenv. Takes about 15 minutes on an AGX Orin (8 jobs).
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
R=${1:-$HOME/strata}
jobs=${JOBS:-8}
arch=${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)}
arch=${arch:-87}
cpu=${CPU_ARCH:-armv8.2-a+dotprod+fp16}

read -r tag build asset sha < <(python3 - "$here/src/llm_runner/engines.json" <<'EOF'
import json, sys
pin = json.load(open(sys.argv[1]))["strata"]
a = next(a for a in pin["assets"]["linux-arm64"] if a["name"].startswith("strata-"))
print(pin["tag"], pin["build"], a["name"], a["sha256"])
EOF
)
repo=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['strata']['repo'])" "$here/src/llm_runner/engines.json")
echo "==> Strata $tag ($repo) for sm_$arch, CPU $cpu, in $R"
mkdir -p "$R"; cd "$R"
export PATH=/usr/local/cuda/bin:$PATH

if [ ! -d "src-$tag/.git" ]; then
  git init -q "src-$tag"
  git -C "src-$tag" remote add origin "https://github.com/$repo.git"
  git -C "src-$tag" fetch -q --depth 1 origin tag "$tag"
  git -C "src-$tag" checkout -q "$tag"
fi
[ -x buildenv/bin/cmake ] && [ -x buildenv/bin/ninja ] || { python3 -m venv buildenv && buildenv/bin/pip install -q cmake ninja; }
export PATH=$R/buildenv/bin:$PATH
flags=(-DCMAKE_BUILD_TYPE=Release "-DCMAKE_C_FLAGS=-march=$cpu" "-DCMAKE_CXX_FLAGS=-march=$cpu"
       -DSTRATA_PORTABLE=OFF "-DCMAKE_CUDA_ARCHITECTURES=${arch}-real;${arch}-virtual")
cd "src-$tag"
cmake -G Ninja -S engine -B "../build-$tag" "${flags[@]}" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN'
. tools/packaging/engine_targets.sh
cmake --build "../build-$tag" --target $(engine_targets cmake "../build-$tag") -j "$jobs"
cmake -G Ninja -S terminal/tools/vision -B "../build-vision-$tag" "${flags[@]}" -DSTRATA_VISION_CUDA=ON
cmake --build "../build-vision-$tag" --target strata-vision -j "$jobs"
cd "$R"
[ "$("build-$tag/strata" --geometry | head -1)" = q4_lite ] || { echo "the engine isn't built for q4_lite" >&2; exit 1; }

mkdir -p dl
[ -f "dl/$asset" ] || curl -fsSL -o "dl/$asset" "https://github.com/$repo/releases/download/$tag/$asset"
echo "$sha  dl/$asset" | sha256sum -c -
rt="$R/runtime/$tag-sm$arch"
rm -rf "$rt.new"; mkdir -p "$rt.new"
tar -xzf "dl/$asset" -C "$rt.new"
rm -f "$rt.new"/strata-inkling "$rt.new"/libcudart.so.* "$rt.new"/libcublas*.so.*      # CUDA 13 builds: can't run here
cp "build-$tag/strata" "build-vision-$tag/bin/strata-vision" "$rt.new/"
python3 - "$rt.new/build-info.json" "$build-sm$arch" "$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')" <<'EOF'
import json, sys
p, bid, cuda = sys.argv[1:]
d = json.load(open(p))
d.update(build_id=bid, source=f"scripts/build-strata-jetson.sh: CUDA {cuda}, this Jetson's GPU and CPU")
json.dump(d, open(p, "w"), indent=2)
EOF
rm -rf "$rt"; mv "$rt.new" "$rt"
"$rt/strata" --version
llmctl config strata-bin "$rt/server/strata_server.py"
echo "==> done: llmctl setup shows it; llmctl run MODEL --backend strata"
