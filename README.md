# llm-runner

Background runner for local model servers.

CLI (`llmctl`) to download, list, start, stop, and tail models served via
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` (GGUF
files) or [vLLM](https://docs.vllm.ai) / [SGLang](https://docs.sglang.io)
(Hugging Face safetensors checkpoints). Works with any GGUF or HF checkpoint (Gemma, Llama, Qwen,
Mistral, etc.) and arbitrary local files/dirs via `--ft`. Embedding models
(e.g. bge-m3) are supported too via `--embeddings`, image generation with
diffusers pipelines (FLUX.1) on [vLLM-Omni](https://github.com/vllm-project/vllm-omni),
computer-vision models (ONNX graphs, e.g. RF-DETR fine-tunes) on ONNX
Runtime or [Triton](https://github.com/triton-inference-server/server), and
`.litertlm` models on Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)
(TensorRT-RTX on an RTX GPU). Qwen4-35B-A3B and Inkling-2-Mini GGUFs can also
run on [Strata](https://github.com/Niko1221/Strata), the original or
[JetBrains' fork](https://github.com/JetBrains-Hardware/Strata), much faster at
long context.

The backend is picked from the model format: a `.gguf` runs on
`llama-server`, a checkpoint directory (`config.json` + `*.safetensors`) runs
on `vllm serve` (or `sglang serve` with `--backend sglang`), a `.litertlm`
on LiteRT-LM; `--backend strata` asks for Strata. All of them expose
the same OpenAI-compatible `/v1` API, so clients don't care which one is behind
a port.

## Install

Two separate installs are required: the Python CLI **and** the native
`llama-server` binary on the host. The CLI install does **not** install llama.cpp.

### 1. Python CLI (`llmctl`)

The bundled `install.sh` puts `llmctl` on your `PATH` so it works from any
directory. It prefers `uv tool install`, then falls back to `pipx`, then to a
plain venv + symlink in `~/.local/bin`.

```bash
cd llm-runner
./install.sh
```

After installing, make sure `~/.local/bin` (or whatever the script reports) is
on your `PATH`. Then:

```bash
llmctl --help
```

`install.sh` also installs `systemone-proxy` and `ocr-proxy` (the decision and
OCR endpoints, from `packages/model-proxy`), and the `llmctl-client`
Claude Code skill with the client guides into
`${CLAUDE_CONFIG_DIR:-~/.claude}/skills/llmctl-client/`, so agents on the
machine know how to call the gateway. Each install overwrites those files;
edit them in `skills/` and `docs/`. A machine that only calls the gateway gets
just the skill with `./install.sh --skill-only`.

To upgrade after pulling changes: re-run `./install.sh`. It restarts a running
gateway on the new code (`llmctl gateway restart`); models keep running, and
decision and OCR endpoints keep their old code until `llmctl restart`. To
uninstall: `uv tool uninstall llm-runner model-proxy` (or `pipx uninstall …`).

**Offline host?** Each release ships a wheelhouse: the `llmctl` wheel plus
every dependency, per platform. Copy it over and install without an index:

```bash
sha256sum -c --ignore-missing sha256sums.txt
tar xf llm-runner-1.0.0-wheelhouse-py312-x86_64.tar.gz
cd llm-runner-1.0.0-wheelhouse-py312-x86_64 && ./install.sh --offline .
```

That runs `uv tool install --offline --no-index --find-links .` (or pip with
`--no-index` when uv is missing), with the dependency versions pinned in
`uv.lock`. Wheelhouses exist for Python 3.11 and 3.12 on x86_64 and aarch64.
model-proxy isn't in them; its wheel is a separate release asset.

**Hacking on the code instead?** Use `uv sync` to create a local `.venv/` and
invoke via `uv run llmctl ...` from inside the repo — that picks up edits
without reinstalling.

**The engines: `llmctl setup`.** With no argument it lists each backend with
the version found on this host and the one this llmctl was tested with:

```
$ llmctl setup
BACKEND  STATE     VERSION              TESTED   WHERE
llama    found     b11805 (2c54a5ed2)   -        /home/alex/.local/bin/llama-server
vllm     ok        0.35.0               0.35.0   /home/alex/.local/bin/vllm
sglang   missing   -                    0.5.22   -   [llmctl setup sglang]
omni     ok        0.30.0               0.30.0   /home/alex/.venvs/vllm-omni/bin/vllm
decider  found     -                    -        /fast/ml/jev/decider
onnx     ok        1.31.1               1.31.1   /home/alex/.venvs/onnxruntime/bin/python   [onnxruntime-gpu]
triton   ok        2.73.0               -        26.09-py3 (nvcr.io/nvidia/tritonserver)
```

`llmctl setup BACKEND` shows a plan and runs it once you confirm (`--yes`
skips the question, `--dry-run` stops after the plan). It does what the
sections below describe, at the versions pinned in `engines.json`:

- `vllm`, `sglang`: a uv tool (`uv tool install …`, with the pins each needs);
- `omni`, `onnx`: a venv under `~/.venvs`. onnx takes `onnxruntime-gpu` on a
  host with an NVIDIA GPU and `onnxruntime` otherwise (`--cpu` forces it).
  On a Jetson PyPI only has the CPU build; `--index-url URL` names the
  (third-party) index with the onnxruntime-gpu wheel for its JetPack;
- `litert`: a uv tool, `litert-lm-nightly` with NVIDIA's TensorRT-RTX plugin
  (`ai-edge-litert-sdk-nvidia-nightly`) and LiteRT's GPU accelerator
  (`ai-edge-litert-nightly`);
- `strata`: the GitHub release pinned in `engines.json` (JetBrains' fork),
  its archives checked against their SHA-256 and unpacked under
  `~/.local/share/llm-runner/strata` (`--dir` elsewhere);
- `triton`: the image pinned in `images.json` (NGC's iGPU build on a
  Jetson), pulled by digest, or `--archive FILE` from `llmctl images save`;
- `vllm`, `sglang`, `llama` with `--runtime docker`: their image, and
  `config runtime <backend> docker`;
- `llama`, `decider`: checked only. Build llama.cpp and clone decider as
  below.

On a Jetson Orin with JetPack 6, `vllm` and `omni` take the versions tested there
and NVIDIA's CUDA 13 libraries (see [vLLM on a Jetson
Orin](#vllm-and-omni-on-a-jetson-orin)).

An engine already installed at another version is left alone; `--upgrade`
installs the tested one. `--find-links DIR` installs from local wheels,
offline. uv comes from `~/.local/bin` first, then `PATH`.

### 2. `llama-server` (native, on the host)

`llmctl run` shells out to `llama-server`, so the binary must be on `PATH`.
Pick the build that matches your accelerator.

**Arch Linux** (recommended — prebuilt with GPU support):

```bash
# CUDA (NVIDIA)
yay -S llama.cpp-cuda

# Vulkan (AMD / Intel / generic)
sudo pacman -S llama.cpp-vulkan

# CPU-only
sudo pacman -S llama.cpp
```

**Ubuntu** (22.04 / 24.04) — no official package. llama.cpp's GitHub
releases ship prebuilt tarballs for **CPU**, **Vulkan**, **ROCm**, and
**SYCL**, but **not CUDA**. For NVIDIA GPUs you must build from source.

*NVIDIA (CUDA) — build from source*:

```bash
# 1. Prerequisites: NVIDIA driver + CUDA toolkit (nvcc).
#    Verify the driver first:
nvidia-smi

# 2. Install build deps + CUDA toolkit.
sudo apt update
sudo apt install -y build-essential cmake git libcurl4-openssl-dev ccache

# CUDA toolkit — pick ONE:
#   (a) Ubuntu's packaged toolkit (simplest; version tied to Ubuntu release):
sudo apt install -y nvidia-cuda-toolkit
#   (b) Or NVIDIA's official repo for the latest CUDA — see
#       https://developer.nvidia.com/cuda-downloads
#       Then ensure nvcc is on PATH:
#         export PATH=/usr/local/cuda/bin:$PATH
#         export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# 3. Build llama.cpp with CUDA enabled.
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)

# 4. Install into /opt/llama.cpp (keeps the binary next to its .so files —
#    the binaries use RUNPATH=$ORIGIN, so the directory must be intact).
sudo mkdir -p /opt/llama.cpp
sudo cp -a build/bin/. /opt/llama.cpp/

# 5. Put it on PATH (system-wide):
echo 'export PATH=/opt/llama.cpp:$PATH' | sudo tee /etc/profile.d/llama-cpp.sh
sudo chmod +x /etc/profile.d/llama-cpp.sh
# Apply in current shell:
export PATH=/opt/llama.cpp:$PATH

# 6. Verify.
which llama-server && llama-server --version
```

If `cmake` errors out finding CUDA, point it explicitly:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=$(which nvcc) -DCMAKE_BUILD_TYPE=Release
```

To rebuild after `git pull`: `cmake --build build --config Release -j$(nproc)`
(no flags needed — CMake reuses the cached configuration). Only a fresh
configure after `rm -rf build` needs `-DGGML_CUDA=ON` again.

*Non-NVIDIA on Ubuntu — prebuilt tarball:*

Releases are tagged by build number (`bNNNN`); fetch the latest tag and use
the matching tarball. Pick the asset for your accelerator:

| GPU              | Asset substring               |
|------------------|-------------------------------|
| AMD / Intel / generic GPU (Vulkan) | `ubuntu-vulkan-x64.tar.gz` |
| AMD ROCm         | `ubuntu-rocm-7.2-x64.tar.gz`  |
| Intel SYCL       | `ubuntu-sycl-fp16-x64.tar.gz` |
| CPU only         | `ubuntu-x64.tar.gz`           |
| ARM64            | `ubuntu-arm64.tar.gz`         |

```bash
sudo apt update && sudo apt install -y curl tar libcurl4 libgomp1

ASSET_SUBSTR='ubuntu-vulkan-x64.tar.gz'   # change to match your GPU
URL=$(curl -s https://api.github.com/repos/ggml-org/llama.cpp/releases/latest \
  | grep browser_download_url | grep "$ASSET_SUBSTR" | head -1 | cut -d '"' -f 4)
echo "Downloading: $URL"
curl -L "$URL" -o /tmp/llama.tgz

# Tarball top-level is llama-b<BUILD>/; strip it and install to /opt/llama.cpp.
sudo mkdir -p /opt/llama.cpp
sudo tar -xzf /tmp/llama.tgz -C /opt/llama.cpp --strip-components=1
echo 'export PATH=/opt/llama.cpp:$PATH' | sudo tee /etc/profile.d/llama-cpp.sh
sudo chmod +x /etc/profile.d/llama-cpp.sh
export PATH=/opt/llama.cpp:$PATH
llama-server --version
```

**Other distros** — same source build as the NVIDIA path above; install the
equivalent of `build-essential`, `cmake`, `git`, and `libcurl4-openssl-dev`
via your package manager, plus your accelerator's driver/toolkit.

**Several builds (1.21).** Register the builds a machine has by name, pick
the default, and pin a model to another one when it needs to:

```bash
llmctl llama add mainline ~/devel/ml/llama.cpp-b12818/build --default
llmctl llama add unsloth /fast2/llm-runner/llama.cpp-unsloth-b12776/build
llmctl llama                         # the builds, the default, who runs on what
llmctl run inkling-2-mini-ud-q4_k_xl --llama-bin unsloth   # this model only
llmctl llama default unsloth         # everything else, from its next restart
```

A llama model runs on its own `--llama-bin` (a registered name or a path),
else on the `llama-server` its `--env PATH=…` finds, else on the default
build, else on the `llama-server` on PATH. That's worked out again at every
start (`run`, `restart`, `restore`, the supervisor), so models without a
`--llama-bin` move to a new default when they restart. `llmctl ps` shows
each model's BUILD (from the binary it runs, e.g. `b12818 (mainline)`), with
`→` and the build a restart would move it to; `ps -a` shows them for every
node. Over `--node`, `--llama-bin` takes a registered name only. Asking a
binary its version (`--version`) is done with the GPU hidden.

### 3. `vllm` / `sglang` (optional, for Hugging Face checkpoints)

Both are Python packages with a CUDA-specific torch build, so each gets its
own venv rather than going next to `llmctl`. `uv tool install` does that and
puts the CLI in `~/.local/bin`; `--torch-backend` picks the CUDA build of torch
(`auto` detects it from the driver, or name one, e.g. `cu130`):

```bash
uv tool install --python 3.12 --torch-backend auto vllm
vllm --version
```

vLLM only sets a floor on `transformers`, so uv installs the newest one,
which can be newer than the vLLM release was built against. vLLM 0.29 needs
`transformers<5.17` for Mistral 3 / Pixtral (5.17 renamed a class it
imports), so pin it there; `uv tool upgrade` keeps a `--with` pin:

```bash
uv tool install --python 3.12 --torch-backend auto vllm==0.35.0 --with transformers==5.25.1
```

SGLang pins two pre-release dependencies, which uv only installs when they
are named explicitly (check `Requires-Dist` in the release's metadata when
upgrading; for 0.5.22 they are):

```bash
uv tool install --python 3.12 --torch-backend auto sglang==0.5.22 \
    --with cuda-tile==1.6.0rc5 --with 'flash-attn-4>=4.0.0b18'
```

`uv tool upgrade vllm` / `uv tool uninstall sglang` manage them later.
`llmctl` finds each CLI without anything activated: it checks
`$LLM_RUNNER_VLLM_BIN` / `$LLM_RUNNER_SGLANG_BIN`, then the persisted
`vllm_bin` / `sglang_bin` setting, then `PATH`, then the uv tool venv, then a
venv at `~/.venvs/<name>`. If it lives somewhere else:

```bash
llmctl config vllm-bin ~/some/venv/bin/vllm
llmctl config show          # lists the backends, where they resolve, and the toolchain
```

Both JIT-compile CUDA kernels (FlashInfer, sgl-kernel) on first use, which
needs `nvcc` **and** a host C++ compiler that nvcc accepts. llmctl sets one
for every vllm/sglang launch: `CUDA_HOME` from the `nvcc` it finds, and
`CC`/`CXX`/`NVCC_CCBIN` to the newest system GCC (`/usr/bin/g++`,
`/usr/bin/g++-N`) that can compile C++ and that the CUDA headers allow.
That keeps a compiler earlier on `PATH` (e.g. conda's `gcc` without
`cc1plus`) out of the build. `llmctl config show` prints the pair it picked;
`-E CXX=…` (etc.) overrides it per model. If no system GCC is old enough for
your nvcc, install one (Arch: `gcc15`; Ubuntu: `g++-13`) and llmctl picks it
up.

### 4. `decider` (optional, for decision servers)

[Mapika/decider](https://github.com/Mapika/decider) serves *decision* models
— typed questions in, calibrated probabilities out, no text generation — on
the Jev wire (`POST /v1/systemone`). It is a Python package with its own
torch build, so clone it and give it a venv, then point `llmctl` at the
clone:

```bash
git clone https://github.com/Mapika/decider /fast/ml/jev/decider
cd /fast/ml/jev/decider
uv venv --python 3.12 .venv312 && uv pip install -p .venv312/bin/python -e ".[serve]"
llmctl config decider-dir /fast/ml/jev/decider   # or $LLM_RUNNER_DECIDER_DIR
llmctl download Mapika/decider-2b --hf           # an HF checkpoint + decider_config.json
llmctl run decider-2b -p 8009 --wait             # backend auto-detected from decider_config.json
curl -s localhost:8009/v1/systemone -H 'content-type: application/json' \
  -d '{"state": "My card was charged twice.", "questions": {"refund": {"type": "noul", "instructions": "A refund is due."}}}'
```

A checkpoint directory that carries `decider_config.json` is listed with
backend `decider` and served by `decider.serve` (uvicorn from the clone's
`.venv*/bin`). The launch profile is sized for a GPU shared with a
llama-server: CUDA graphs only up to 8 × 1024 tokens, batch ≤ 8, eager
forwards capped at 4,608 padded tokens, bf16 linears,
`DECIDER_TEMPERATURE=1.0` (raw model — apply your own fitted scaling
client-side); decider-2b then takes ~5.6 GB loaded / ~6.1 GB peak on a 4090.
`--n-parallel N` sets the batch, `-E KEY=VALUE` overrides any `DECIDER_*`
knob (e.g. `-E DECIDER_FP8=1` for fp8 linears: ~0.7 GB less, half the
throughput without torch.compile), `-X` appends uvicorn flags. The graph-capture caps
(`DECIDER_WARMUP_MAX_B`, `DECIDER_GRAPH_MAX_T`) need the small `serve.py`
patch kept in enersec-agentic (`benchmark/decisions/serving-decider-footprint.patch`)
until it is upstream; without it they are ignored and the server captures
its default 72 graphs (~20 GB peak for the 2B).

### 5. vLLM-Omni (optional, for image generation)

[vLLM-Omni](https://github.com/vllm-project/vllm-omni) serves diffusers
pipelines such as FLUX.1 behind `POST /v1/images/generations`. It is a
plugin for one vLLM release (same major.minor), and its CLI is `vllm` too, so
it gets a venv of its own instead of going into the `vllm` tool:

```bash
uv venv --python 3.12 ~/.venvs/vllm-omni
uv pip install -p ~/.venvs/vllm-omni --torch-backend auto vllm==0.30.0 vllm-omni==0.30.0
~/.venvs/vllm-omni/bin/python -c 'import vllm, vllm_omni; print(vllm.__version__, vllm_omni.__version__)'
```

llmctl looks for it in `$LLM_RUNNER_OMNI_BIN`, the persisted `omni_bin`
setting, `~/.venvs/vllm-omni/bin/vllm`, `~/venvs/vllm-omni/bin/vllm` and a uv
tool named `vllm-omni`. It never takes the `vllm` on `PATH`, which is plain
vLLM. Elsewhere: `llmctl config omni-bin /path/to/venv/bin/vllm`.

### 6. ONNX Runtime and Triton (optional, for computer-vision models)

The `onnx` backend runs llmctl's own small server (`onnx_server.py`) with the
Python of an ONNX Runtime venv:

```bash
uv venv --python 3.12 ~/.venvs/onnxruntime
uv pip install -p ~/.venvs/onnxruntime onnxruntime-gpu numpy   # `onnxruntime` for CPU only
```

llmctl finds it at `~/.venvs/onnxruntime/bin/python` (or `llmctl config
onnx-bin /path/to/venv/bin/python`, `$LLM_RUNNER_ONNX_BIN`). On a Jetson,
PyPI's `onnxruntime` is CPU only; the CUDA build is the onnxruntime-gpu wheel
made for its JetPack.

The `triton` backend runs NVIDIA's Triton server in Docker, from the image in
`images.json`: Triton 26.09 (`triton`), or on a Jetson NGC's iGPU build
26.02 (`triton-igpu`), which llmctl picks there by itself. `llmctl setup
triton` pulls it by digest. Another image: `llmctl config runtime triton
docker --image …`.

### 7. LiteRT-LM (optional, for `.litertlm` models)

The `litert` backend runs llmctl's `litert_server.py` with the Python of a
LiteRT-LM venv. On an NVIDIA RTX GPU it needs NVIDIA's TensorRT-RTX plugin,
and elsewhere (a Jetson) LiteRT's GPU accelerator:

```bash
uv tool install litert-lm-nightly --with ai-edge-litert-sdk-nvidia-nightly \
    --with ai-edge-litert-nightly
```

(`llmctl setup litert` installs the tested versions.) llmctl finds the
tool's `python`, or `llmctl config litert-bin /path/to/venv/bin/python`
(`$LLM_RUNNER_LITERT_BIN`). TensorRT-RTX is for RTX cards; on a Jetson
LiteRT-LM would run on its GPU (WebGPU) backend, untested.

### 8. Strata (optional, for Qwen4-35B-A3B and Inkling-2-Mini)

```bash
llmctl setup strata --dir /data/strata      # ~1.2 GB unpacked
llmctl config strata-cache /data/strata/prepared
```

Strata is an engine for two MoE models that keeps the experts a session
uses on the GPU (an adaptive expert cache), streams Qwen4's 10.7 GiB engram
from disk and drafts with DFlash2. There are two, and a machine can have both
(see [The original Strata](#the-original-strata)). The commands above install
[JetBrains' fork](https://github.com/JetBrains-Hardware/Strata) of
[Strata](https://github.com/Niko1221/Strata): `setup` downloads the release
pinned in `engines.json` (CUDA 13.5, NVIDIA GPUs from Turing on), checks the
archives' SHA-256 and unpacks them. A release brings its own Python, CUDA runtime and
server (`server/strata_server.py`), which llmctl runs. Elsewhere:
`llmctl config strata-bin /path/to/release/server/strata_server.py`
(`$LLM_RUNNER_STRATA_BIN`).

The first start of a Qwen4 GGUF prepares it into `strata-cache` (default
`.strata-prepared` in the models dir): a trunk and a repacked copy of the
experts, about the size of the GGUF, in under a minute. See
[Qwen4 on Strata](#qwen4-on-strata).

#### The original Strata

```bash
scripts/build-strata.sh                     # or: scripts/build-strata.sh ~/my/checkout /data/strata
llmctl strata add original ~/.local/share/llm-runner/strata/v0.2.49-<commit>
llmctl strata default original
llmctl strata                               # the builds, the default, who runs on what
```

The script builds [Strata](https://github.com/Niko1221/Strata) for this PC's
NVIDIA card (or your own checkout of it) and prints the folder it made; it
needs git, uv, cmake, ninja, gcc and the CUDA toolkit. Here it serves Qwen4
GGUFs in two files, and Inkling stays on JetBrains' fork. It reads the GGUF in
place: the first start only writes a 0.4 GB index, and packs the DFlash2
drafter, under `strata-cache`.

Strata models run on the default: the one `llmctl strata default NAME` set
(the same setting as `strata-bin`), else the newest install in strata's folder,
the original first. To keep a model on another one, start it with
`--strata-build NAME` (`llmctl strata add jetbrains PATH` names it); pins and
restarts keep the choice. Models without one move to a new default at their
next start. `llmctl setup strata` doesn't change the default when that is the
original: it adds its release as `jetbrains`.

`-X` passes the engine's own flags to either, but they're two programs, so a
flag of one may be unknown to the other. For the original llmctl sets
`--prefill auto:16384` (prompts are read in pieces as large as fit) and keeps
shared instructions from their first read on; `-X "--prefill 4096"` or
`-E STRATA_ROOT_CKPT_EXACT=0` undo that.

#### On a Jetson

(AGX Orin, JetPack 6) The release of JetBrains' fork doesn't run: it needs CUDA
13, and JetPack 6's driver has 12.x. Build the engine there from the same
release instead (about 15 minutes on an AGX Orin):

```bash
scripts/build-strata-jetson.sh            # builds in ~/strata, sets strata-bin
```

It builds the release's tag as JetBrains' release build does (Qwen4's
`q4_lite` shape), with the Jetson's CUDA toolkit for its GPU and CPU, then
puts the engine beside the release's own Python and server. `llmctl setup`
counts it as the tested release. On a Jetson `run --backend strata` keeps the
whole KV cache resident (`--kv-resident 0`): Strata sizes itself like a
graphics card and would stream all but the newest 16k tokens, which with
memory shared with the CPU only costs time.

## Models

Models are discovered dynamically under `MODELS_DIR`:

- any `*.gguf` file is a **llama** model, keyed by its filename stem. Any
  `*mmproj*.gguf` in the same folder is auto-attached as the vision projector;
- any directory holding a Hugging Face checkpoint (`config.json` plus
  `*.safetensors`/`*.bin` weights) is a **vllm** model, keyed by the directory
  name. `--backend sglang` serves the same directory on SGLang;
- any directory holding a computer-vision model (an ONNX graph, in Triton's
  layout `1/model.onnx` or alone in the folder) is an **onnx** model, keyed by
  the directory name. `--backend triton` serves it on Triton (see
  [Computer-vision models](#computer-vision-models-onnx-on-onnx-runtime-or-triton));
- any `*.litertlm` file (a symlink to one works) is a **litert** model, keyed
  by its filename stem (see [LiteRT-LM models](#litert-lm-models)).

`llmctl list` shows which backend each key resolves to.

### Get a model with `llmctl download`

```bash
llmctl download unsloth/gemma-4-E4B-it-GGUF   # GGUF repo → pick a quant → llama
llmctl download Qwen/Qwen3-8B                 # no GGUFs → whole checkpoint → vllm
llmctl download some/repo --hf                # force the checkpoint even if GGUFs exist
```

A checkpoint repo is snapshotted whole (safetensors, config, tokenizer),
skipping legacy `.bin`/`.pth` weights when safetensors are present and any
`original/` or `consolidated*` files. Gated repos need `hf auth login` or
`$HF_TOKEN`. Local layout: `MODELS_DIR/<repo-name-lowercased>/`, so
`Qwen/Qwen3-8B` becomes the key `qwen3-8b`.

You'll get an arrow-key picker listing every quant in the repo with file size.
After selecting, the matching `mmproj` (vision projector) and any
speculative/MTP drafter (e.g. an `MTP/*-MTP.gguf`) are auto-fetched alongside —
the drafter is flattened into the model folder so `run` can pair it
automatically (see [Speculative decoding](#speculative-decoding-mtp-drafters)).

`download` also saves the model's recommended sampling: the
`generation_config.json` of the repo the GGUF was quantized from (the card's
`base_model`), next to the GGUF. `run` passes it to llama-server (see
[Start a model](#start-a-model)).

Some repos keep two layouts of the same quants. Unsloth's Inkling 2 Mini has
its own layout at the root, which only Unsloth's llama.cpp reads. The layout
mainline llama.cpp reads sits in `Mainline_Support/`, as `.gguf_file` files.
When a repo has such mainline copies of quants, drafters or projectors,
`download` offers only those for that kind and saves them as `.gguf`;
`Old_Support/` and imatrix files are never offered:

```bash
llmctl download unsloth/Inkling-2-Mini-GGUF     # → Inkling-2-Mini-UD-Q4_K_XL.gguf, …
```

A quant split into several files (`…-00001-of-00002.gguf`, `…-00002-of-00002.gguf`)
is one entry in the picker, with the size of all of them, and `download` fetches
every file. `llmctl list`, `rm`, `--estimate` and the fit check treat the set as
one model, keyed without the suffix: `qwen4-35b-a3b-ud-iq4_xs`. `--file` takes any
file of the set, or the quant's name alone when only one quant has it:

```bash
llmctl download unsloth/Qwen4-35B-A3B-GGUF --file UD-IQ4_XS --into qwen4-35b-a3b
llmctl download unsloth/Qwen4-35B-A3B-GGUF --into qwen4-35b-a3b \
    --file engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file      # another engram table
```

Skip the picker for scripting with `--file` (the repo path, or the name it is
saved as):

```bash
llmctl download unsloth/gemma-4-E4B-it-GGUF --file gemma-4-E4B-it-Q4_K_M.gguf
```

Other flags:

- `--no-mmproj` — don't download the vision projector
- `--no-draft` — don't download the speculative/MTP drafter
- `--subdir <name>` — override the target subdir (default: repo name, lowercased, `-GGUF` stripped)

A repo of ONNX exports (no GGUFs, no safetensors), such as
`onnx-community/rfdetr_small-ONNX`, becomes a CV model: pick one graph (or
`--file onnx/model_fp16.onnx`); llmctl fetches it with its external data and
the repo's JSON files and README, and writes a `model.toml` naming the graph,
the repo, revision and licence. When the graph's height and width are
dynamic, the preprocessor's size goes into the TensorRT build shapes.

### Import a fine-tune with `llmctl import`

A model you trained yourself isn't on a hub. `import` copies it from a local
folder or file into `MODELS_DIR` and records where it came from:

```bash
llmctl import ~/train/ext1/build/frames --name ext1 --version 1.0.0 \
    --license Apache-2.0 --base-model rfdetr-medium     # a CV model (ONNX + spec.toml)
llmctl import ~/out/my-tune-Q4_K_M.gguf --name my-tune --license apache-2.0
llmctl import ~/out/qwen3-8b-sft --license apache-2.0  # an HF checkpoint folder
```

- **Licence:** required (`--license`, an SPDX id or `other`) unless a model
  card in the folder states one in its YAML front matter (`license:`, along
  with `base_model:` and `model_version:`, which fill in `--base-model` and
  `--version`). `llmctl list` shows it with the version.
- **CV models** land in Triton's layout: the graph becomes `1/model.onnx`
  (external-data files keep their names beside it); `spec.toml`,
  `config.pbtxt` and the card are copied as they are. A `model.toml` records
  task, version, licence, base model, source and the graph's sha256. With
  several graphs in the folder, `--onnx FILE` says which.
- **GGUF** files are renamed to `<name>.gguf`, so the key is the name;
  `mmproj` files beside them come along. Checkpoint and diffusers folders are
  copied whole (hidden files left out).
- **Versions:** an existing name is refused; import each version under its
  own `--name` (e.g. `ext1-1.1.0`), or `--replace` one that isn't running.
- `--json` prints `{name, folder, format, license, version, base_model,
  files, bytes}`. `llmctl update` leaves imported models alone.

### Update a downloaded model

`download` records the source repo in a `.llmctl-source.json` sidecar in the
model folder, so you can re-check it later without retyping the repo:

```bash
llmctl update                          # pick from models with a recorded source
llmctl update gemma-4-31b-it-ud-q4_k_xl # by model key (uses the recorded repo)
llmctl update unsloth/gemma-4-31B-it-GGUF  # by repo id (for manually-placed models)
```

`update` revalidates against the remote and re-downloads **only what changed** —
`hf_hub_download` compares the commit/etag, so unchanged files are reported `up
to date` and skipped. Handy when a repo fixes a quant or **adds an `mtp-`
drafter after you first pulled** (the new drafter lands beside the model and
auto-attaches on `run`). Models downloaded before provenance tracking (or placed
by hand) have no recorded repo — pass the repo id once and it's recorded going
forward.

### Copy models from another node with `llmctl sync`

Machines in one cluster ([the registry](#several-machines-as-one-the-registry))
can copy each other's models, which is faster than downloading them again and
works for the ones that are on no hub, like a fine-tune:

```bash
llmctl sync orin                           # tick from a list of what this machine lacks
llmctl sync ws qwen4-35b-a3b-ud-iq4_xs     # one model, by its key on ws
llmctl sync ws 'bge-*'                     # a pattern, or a model folder's name
llmctl sync ws --all                       # every model of ws that isn't here
llmctl sync ws --all --dry-run             # only compare the two machines
llmctl sync ws bge-m3-q8_0 --node orin     # from ws to orin, started from here
```

It copies one way, from the node you name to this machine, and never deletes.
A model comes with the projector and drafter it uses, its labels and its
recorded source repo (so `llmctl update` works), into the same folder as there;
if you already have it in another folder, missing files go there. Your own
labels, sampling defaults and projector stay. Pins, profiles and Strata's
prepared files aren't copied.

Files that are here already are skipped. They're compared by size and by a
checksum of their start, middle and end, so a model trained or quantized again
under the same name counts as different. Such a model is left alone unless you
add `--replace` (or confirm it in the list).

Files go from gateway to gateway with the cluster token: no SSH keys, no
Hugging Face, and it works in offline mode. Every 4 MiB is checked as it
arrives. Ctrl-C or a lost connection loses nothing: the same command goes on
where it stopped. Until a model is complete it sits in `.sync/` in the models
dir, so it can't be started half-copied. An unfinished download on the other node
is skipped. Both machines need llmctl 1.54 or later.

### Run a model as another node does with `llmctl clone`

```bash
llmctl clone                                # pick a node, then what runs there
llmctl clone orin reranker                  # by its name or its pin's
llmctl clone ws coding -c 131072            # with some `run` options of your own
llmctl clone orin reranker --dry-run        # only show what it would do
llmctl clone orin embedder --pin embedder   # and pin it here
llmctl clone orin embedder --node laptop    # start it on laptop, from here
```

Starts a model with the options it has on the other node, copying it first if it
isn't here. What is running can be cloned, and pins that aren't up. It shows the
plan and asks; `-y` skips that. Only the files that launch reads are copied: no
projector with `--no-vision`, no llama.cpp drafter for Strata. The other copy keeps running, and the two don't
follow each other afterwards.

- **Names.** It answers to the same names as there, the roles it serves in a set
  included, so those calls can come here too: the node with the lower priority
  number gets them first. The sets themselves don't change.
- **This machine's own:** the port, the cards, vLLM's share of the memory and the
  paths, which move to the model's folder here. `--owner` isn't taken over.
- **llama.cpp.** The build of the same name here, else one of the same version,
  else this machine's default, with a note. A build with a name of its own
  (`ocr`: a patched one) has to be registered here under that name
  (`llmctl llama add`), or pick another with `--llama-bin`.
- **Room.** When it took more GPU memory there than is free here, it says so and
  offers the settings, filled in. Without a terminal it isn't started, unless
  you give options that make it smaller, or `--force`.
- A different model of that name here is left alone; `--replace` copies over it.
- Both nodes need 1.55. With `--node`, a launch that uses `-X`, `-E` or `--image`
  can't be cloned: remote control doesn't allow those. Run it on that machine.
- The cluster token opens the list (`/node/v1/launches`), `-E` values included.

### Delete a model with `llmctl rm`

```bash
llmctl rm                              # pick from the models on disk
llmctl rm gemma-4-e4b-it-q8_0          # by model key; lists files + size, then asks
llmctl rm gemma-4-e4b-it-q8_0 -y       # skip the confirmation
```

For a GGUF, the shared mmproj / drafter are only deleted along with the last
quant in their folder, and the folder goes too once nothing but the
provenance sidecar is left. A vllm checkpoint is deleted as a whole directory.
`rm` refuses while the model is running and drops it from the autostart
manifest.

### Layout convention

`llmctl download` writes one folder per HF repo, with a subfolder for the
format: `gguf/`, `checkpoint/` or `cv/` (1.51). Multiple quants of the same base
model share a folder along with a single shared mmproj:

```
$MODELS_DIR/
├── gemma-4-e4b-it/gguf/
│   ├── gemma-4-E4B-it-Q4_K_M.gguf
│   ├── gemma-4-E4B-it-Q8_0.gguf
│   └── mmproj-F16.gguf                  ← shared by both quants
├── gemma-4-31b-it/gguf/
│   ├── gemma-4-31B-it-Q4_K_M.gguf
│   └── gemma-4-31B-it-Q8_0-MTP.gguf     ← MTP drafter, auto-attached on run
└── qwen3-8b/checkpoint/
    └── config.json, *.safetensors       ← `llmctl run qwen3-8b`
```

Files right in the model's folder, without the subfolder, work the same: that
is where downloads went before 1.51. Nothing is moved, and a download of that
format joins the files already there, beside their mmproj and drafter.
`--subdir FOLDER` puts files right in a folder of your choice.

If you place GGUFs manually, follow the same convention: each base model in
its own folder, with its `mmproj` and/or drafter alongside. A GGUF whose name
contains `mtp`, `-assistant`, `-draft`, or `-eagle` is treated as a drafter for
its sibling base model, not as a model in its own right.

**Several formats of one model (1.24).** Give the model one folder and each
format a subfolder; the top folder is the group every variant joins:

```
$MODELS_DIR/inkling-2-mini/          ← group inkling-2-mini
├── gguf/          Inkling-2-Mini-UD-Q4_K_XL.gguf, mmproj-F16.gguf, dspark-…gguf
├── checkpoint/    config.json, *.safetensors, mtp.safetensors   (vllm/sglang)
└── cv/            an ONNX model                                  (onnx/triton)
```

`llmctl download` puts a GGUF repo in `gguf/`, a checkpoint (vllm, decider,
diffusers) in `checkpoint/` and an ONNX model in `cv/`, in a folder named after
the repo; `--into inkling-2-mini` names the folder (also for `import` and
`install`, which make a subfolder only with it). GGUFs keep their file names as ids
(`inkling-2-mini-ud-q4_k_xl`); a directory model inside a model folder is
named by its path (`inkling-2-mini-checkpoint`), so every model's
`checkpoint/` differs. While it's the only model in its folder, the folder's
name works too (`llmctl run qwen3-8b`), and clients can always ask for the
folder's name, its group. The old layout (GGUFs right in the model folder) is
the same group as before, and the two can mix. Each format keeps its own
download record, labels, `generation_config.json` and caches; `llmctl rm`
deletes one format's subfolder, then the model folder when it's empty, and
refuses while anything inside it is running. Don't put two formats in one
folder: they'd share and overwrite all of that.

### Reuse an existing collection

```bash
export LLM_RUNNER_MODELS_DIR=/fast/ml/models
```

## Usage

### List on-disk models

```bash
llmctl list               # by key
llmctl list -t            # most recently used first (same as --sort used)
llmctl list --sort size   # largest first
```

Shows discovered models with key, size, when each was last used, labels,
draft marker, and path:

```
KEY                     SIZE  LAST USED   LABELS                       DRAFT  PATH
gemma-4-31b-it-q4_k_m   17G   8m ago      chat,reasoning,tools         yes    gemma-4-31b-it/gemma-4-31B-it-Q4_K_M.gguf
gemma-4-e4b-it-q4_k_m   2.4G  2d ago      chat,vision,reasoning,tools         gemma-4-e4b-it/gemma-4-E4B-it-Q4_K_M.gguf
bge-m3-q8_0             605M  2026-09-14  embed                               bge-m3/bge-m3-Q8_0.gguf
flux.1-dev              31G   never       image                               flux.1-dev
```

`llmctl list --label vision` lists only the models with that label (repeat
`--label` to need several). See [Labels](#labels). Your [pins](#pin-a-model-as-it-runs-now) come before the
models.

**LAST USED** is the later of a model's last request through this machine's
gateway and its last start by `llmctl run`. A request that another node's
gateway forwards here counts here, where the model ran. A request straight to
a model's port doesn't count; `speedtest` goes there, so benchmarks don't
either. The gateway keeps the times in `usage.json` in the state dir, writing
them at most every 30 s and when it exits. For a model used before llmctl 1.17,
the latest start in `events.jsonl` stands in. After 60 days the column shows a
date.

The key is the filename stem lowercased; collisions across folders are
disambiguated by prefixing with the parent dir name. A `DRAFT` marker means a
speculative/MTP drafter sits alongside and is auto-attached on `run` (see
[Speculative decoding](#speculative-decoding-mtp-drafters)).

A `decide` label flags a calibrated decision model (e.g. Quyet): an
ordinary checkpoint whose answer is the next-token probability of option
letters under a vendor-specific prompt, rescaled with fitted temperatures. It
is detected from a `quyet_config.json` beside the weights or a
`decision-model` tag in the GGUF header. `run` still serves it on llama/vllm
(and prints a note), but only a client that builds its prompt and reads the
letter logprobs gets meaningful answers.

### Start a model

```bash
llmctl run                          # interactive picker, then the launch-options menu
llmctl run gemma-4-e4b-it-q4_k_m    # by key → llama-server
llmctl run gemma-4-e4b-it-q4_k_m -i # by key, with the launch-options menu
llmctl run qwen3-8b --wait          # HF checkpoint → vllm; --wait blocks until /health
```

After an interactive pick, a launch-options menu lists the settings that apply
to that model, with **Start** on top so Enter launches with what's shown:

```
? Launch h2o-lightning-4b.q8_0 on llama  (Enter starts; * = not default)
 » ▶ Start
     Profile         last  ▸
   * Vision          off (saves ~1 GB)
     Image encoder   GPU
     Reasoning       model default
   * Context         8,192
     KV cache        f16
     Checkpoints     auto (off: decision model)
     Parallel slots  auto
     Group           auto (h2o-lightning-4b)
   ↺ Reset to defaults
```

Enter on a two-valued setting toggles it; the others open a value list. The
choices are remembered per model (state dir, `launch.json`) and preselected
next time, and they're recorded like typed flags, so `restart` and autostart
reuse them. `-i` shows the menu for a named model, `--no-menu` skips it. Flags
you type still apply and show in the menu. **Group** offers auto (the
model's folder), none, the groups already running in the cluster, and
"other…" to type a name (see [the registry](#several-machines-as-one-the-registry)).

For a Hugging Face checkpoint, a **Backend** row comes first when SGLang is
installed too (`llmctl config show` lists what is): Enter toggles between
vllm (the default) and sglang. The menu title and the rows that follow switch
to the chosen engine, and values that still fit are kept. The choice is
remembered like the others, so the next menu opens on it, and it is recorded
as `--backend sglang` for `restart` and autostart:

```
? Launch qwen3.5-4b on sglang  (Enter starts; * = not default)
 » ▶ Start
     Profile         default  ▸
   * Backend         sglang
     Context         default (32768)
     KV cache        f16
     Parallel slots  auto
     Group           auto (none)
   ＋ Save as profile…
   ↺ Reset to defaults
```

Settings are a table in
`src/llm_runner/launch.py`; adding one is one entry.

**Profiles** set every row at once. The **Profile** row, right under Start,
opens the list; pick one and press Enter on Start. The menu opens on `last`.

| Profile | For | Sets |
|---|---|---|
| `last` | any model | what this model ran with last time (including its group and backend) |
| `default` | any model | llmctl's defaults, which follow the model: its own sampling (`generation_config.json`) and reasoning |
| `fast` | chat models with a drafter | MTP on, f16 KV, one slot |
| `long` | chat models | 128K context, q8_0 KV, drafter off, one slot |
| `multi` | chat models on llama | 8 GB RAM prompt cache, one slot: several long conversations take turns without reprocessing |
| `serve` | chat models | 4 slots sharing 64K, q8_0 KV, drafter off, 4 checkpoints |
| `lean` | chat models | 8K context, no vision, q8_0 KV, drafter off, no checkpoints |

"Chat models" means llama, vLLM or SGLang, not decision or embedding models; those
get only `last` and `default`. A profile resets the rows it doesn't set to
their defaults, except the group and the backend. The profiles that quantize the KV cache turn
the drafter off, because quantized KV drops MTP acceptance to ~0% (the menu
warns if you combine them by hand). After a profile, change any row; the
Profile row then reads `long (modified)`.

**Save as profile…** stores the current rows under a name in `profiles.json`.
Your profile is offered for models on the same backend that have every row it
sets. `llmctl profile` lists the profiles, `llmctl profile rm NAME` deletes one,
and `llmctl run MODEL --profile NAME` applies one without the menu (flags typed
alongside it win). `restart` and autostart record the flags a profile set, not
its name, so editing a profile never changes a running model.

A profile of your own can also set **Experts in RAM** (1.38), which the
built-in ones leave alone. On ws, `coding` runs Qwen4 at 256K context for long
agent sessions. At 256K on a 24 GB card the model only fits with some experts
in RAM, so the profile says `--cpu-moe auto`:

```bash
llmctl run qwen4-35b-a3b-ud-iq4_xs --profile coding
# sets --ctx-size 262144 --no-vision --draft builtin --kv-quant f16 --n-parallel 1 --cpu-moe auto
```

- Backend: from the model format (`--backend llama|vllm|sglang` to force; see
  [vLLM and SGLang specifics](#vllm-and-sglang-specifics)).
- Default port: first free port from `8080`.
- Default context size: `32768`.
- Before a llama start, `run` checks the weights it will load onto the GPU
  (model, projector unless `--no-mmproj-offload`, drafter) against the free
  GPU memory (on a Jetson, the free system memory). It refuses when they
  can't fit and warns when less than 1 GiB would be left for the KV cache.
  `--force` starts anyway; `--n-gpu-layers` below all skips the check.
  Restarts by the gateway's supervisor don't check.
- Override either: `-p 8081 -c 65536`.
- Reasoning follows the model on llama: the chat template decides (llama-server
  `--reasoning auto`). `--reasoning` / `--no-reasoning` turn it on or off
  (`--reasoning on|off`). Decision models run with it off. On vllm/sglang use
  `--reasoning-parser <name>` to get `reasoning_content` split out. Before 1.16
  reasoning was off unless `--reasoning` was given. `restart` and `resume` bring
  a model started that way back with `--no-reasoning`.
  For a model whose chat template takes an effort level (Inkling's
  `reasoning_effort`; gpt-oss's too), `--reasoning-effort none|minimal|low|
  medium|high|xhigh|max` sets the default, and the launch menu shows a
  "Reasoning effort" row for it. A request can still pick its own with
  `"chat_template_kwargs": {"reasoning_effort": "low"}`. On vllm (since 1.30)
  the flag becomes `--default-chat-template-kwargs '{"reasoning_effort":...}'`,
  and requests can also send a top-level `"reasoning_effort"`; sglang has no
  server-side default, so there it's per request only.
- Sampling follows the model on llama too: with a `generation_config.json`
  beside the GGUF (`download` saves it), its temperature, top-p, top-k and min-p
  become llama-server's defaults for requests that don't set their own. A
  setting the file leaves out gets the neutral value (top-p 1, top-k off, min-p
  0), as vLLM reads it. For Inkling 2 Mini that's temperature 1.0 and no
  truncation, as its card recommends; for Gemma 4, temperature 1.0, top-p 0.95,
  top-k 64. `--sampling server` keeps llama-server's own defaults, and `-X
  '--temp 0.6'` overrides one flag. Without the file nothing is passed.
- Serve an embedding model with `--embeddings` (see [Embedding models](#embedding-models)).
- Process is detached (own session, survives the CLI exit). Stdout/stderr go
  to a per-instance log file under the state dir. `--wait` polls `/health`
  and exits non-zero if the server dies first — useful for vllm/sglang, which
  take a minute or more to load and compile.
- `-X '<args>'` appends anything verbatim to the server command; `-E K=V`
  sets an env var for it. Both are remembered for `restart`/`restore`.

Run an arbitrary GGUF or checkpoint dir outside `MODELS_DIR`:

```bash
llmctl run --ft /path/to/finetune.gguf
llmctl run --ft /path/to/finetune.gguf --name my-ft -p 8082 -c 16384
llmctl run --ft /path/to/hf-checkpoint-dir --name my-ft     # → vllm
llmctl run --ft /path/to/hf-checkpoint-dir --backend sglang
```

### Speculative decoding (MTP drafters)

Models that ship a draft head — e.g. Gemma 4's
[Multi-Token Prediction](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/blob/main/MTP/README.md)
drafter — can generate substantially faster: the small drafter proposes several
tokens per step and the base model verifies them in one pass (often >1.4× on
dense models like Gemma-4-31B). This needs a `llama.cpp` build from **after
2026-06-07**, when MTP landed.

If a drafter sits next to the model (a sibling GGUF whose name contains `mtp`,
`-assistant`, `-draft`, `-eagle` or `dspark` — `llmctl list` shows a `DRAFT` marker), it
is wired up automatically:

```bash
llmctl run gemma-4-31b-it-q4_k_m          # auto-attaches the MTP drafter
```

This emits:

```bash
llama-server -m …/gemma-4-31B-it-Q4_K_M.gguf \
  --model-draft …/gemma-4-31B-it-Q8_0-MTP.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --flash-attn on --ctx-size 32768 …
```

Point at a drafter explicitly (by path or by registry key), or tune the spec
flags:

```bash
# Explicit base + drafter by path (no registry needed)
llmctl run --ft ~/models/gemma-4/gemma-4-31B-it-Q4_K_M.gguf \
  --draft ~/models/gemma-4/gemma-4-31B-it-assistant-Q8_0.gguf

# Tune how many tokens the drafter proposes per step (try 1–6)
llmctl run gemma-4-31b-it-q4_k_m --spec-draft-n-max 4
```

- `--draft <path|key>` — drafter to pair with the model (overrides auto-detect).
- `--no-draft` — ignore an auto-detected drafter and run the base model alone.
- `--spec-type <type>` — `llama-server --spec-type`. Default `draft-dspark`
  for a DSpark block drafter (`dspark-*.gguf`, Inkling 2 Mini's; needs
  llama.cpp b12760 or later), else `draft-mtp`.
- `--spec-draft-n-max <n>` — max draft tokens per step (default `3`; try 1–6).
- `--n-parallel <n>` — server slots (`llama-server --parallel`). **Auto-set to
  `1` when a drafter is attached**, because MTP acceptance and prompt-prefix
  reuse both work best single-stream; raise it only if you need concurrent
  requests. For a client that keeps N short requests in flight (the enersec
  v2 document analysis with `concurrency: N`) use `--n-parallel N`; decode is
  bandwidth-bound so N sequences cost about the same per step as one.
- `--kv-unified` / `--no-kv-unified` — share one KV buffer across the slots
  (`llama-server --kv-unified`), so a slot can use the full `--ctx-size`
  instead of ctx/N. Default on when `--n-parallel > 1`.
- `--cache-ram <MiB>` — host-RAM prompt cache (`llama-server --cache-ram`),
  default `0` (off). Turn it on (the `multi` profile uses `8192`) when several
  long conversations take turns on one slot: a 9K-token Gemma conversation
  came back in 1.3 s instead of 16 s on the Orin, holding ~1.1 GB of RAM.
  Leave it off for many short, distinct prompts: each call saves its state
  (~75 MB on Gemma 26B), +33% per call on the RTX, and the cache fills its
  limit.

Drafters are ignored in `--embeddings` mode.

> **⚠️ Don't combine `--kv-quant` with a drafter.** Quantizing the *target* KV
> cache (`-ctk/-ctv q8_0`) is a known llama.cpp bug that drops MTP/speculative
> acceptance to ~0% — the drafter runs but nothing it proposes is accepted, so
> you get *no* speedup (and pay the drafter's overhead, ending up slower than
> the base model). `llmctl run` warns when you request both. Pick one:
> **f16 KV + MTP** (faster generation, but the larger KV fits less context), or
> **quantized KV + `--no-draft`** (long context, no MTP). You can't have both
> until the upstream bug is fixed.

### Embedding models

Embedding models (e.g. [bge-m3](https://huggingface.co/gpustack/bge-m3-GGUF))
are served in embedding mode, which switches `llama-server` into embedding mode
and drops the chat-only flags (flash-attn, prompt cache, reasoning) that don't
apply to BERT-style models.

Embedding mode is **auto-enabled** when the model's filename matches a known
embedding family (`bge`, `e5`, `gte`, `nomic-embed`, `mxbai-embed`,
`arctic-embed`, `minilm`, or anything containing `embed`), so no flag is needed
for bge-m3:

```bash
llmctl download gpustack/bge-m3-GGUF --file bge-m3-Q8_0.gguf --no-mmproj
llmctl run bge-m3-q8_0
```

Force it either way with `--embeddings` / `--no-embeddings` (e.g. to embed with a
model whose name isn't recognized, or to run a recognized one as a chat server).

In embedding mode the defaults are tuned for bge-m3, so the bare command
above is equivalent to:

```bash
llama-server -m bge-m3-Q8_0.gguf --embeddings --pooling cls -c 8192 -b 8192 -ub 8192
```

- `--pooling [none|mean|cls|last|rank]` sets the pooling strategy (default
  `cls`, which bge-m3 expects). Ignored without `--embeddings`.
- A reranker by its name (`bge-reranker-v2-m3`, `Qwen3-Reranker-0.6B`, any
  `*rerank*`) starts in embedding mode with `--pooling rank`, llama-server's
  `--reranking`, and answers `/v1/rerank`; with `cls` that endpoint answers 501.
- `-c/--ctx-size` defaults to `8192` in embedding mode (vs `32768` for chat).
- `-b/--batch-size` and `-ub/--ubatch-size` default to the context size so a
  full-length input embeds in a single pass. Override either if needed.
- Port auto-selection still applies: with a chat model already on `8080`, the
  embedding server lands on `8081`. Query it at the OpenAI-compatible
  `http://localhost:<port>/v1/embeddings`.

### Image generation (FLUX.1 and other diffusers pipelines)

A diffusers pipeline is a folder with `model_index.json` at the top and one
subfolder of weights per component (`transformer/`, `text_encoder_2/`,
`vae/`, ...). `llmctl list` shows it as one model with backend `omni`, and
`run` starts it on [vLLM-Omni](#5-vllm-omni-optional-for-image-generation):

```bash
hf auth login                                   # FLUX.1 repos are gated: accept the license first
llmctl download black-forest-labs/FLUX.1-schnell
llmctl run flux.1-schnell --wait
curl -s localhost:9000/v1/images/generations -H 'content-type: application/json' -d '{
  "model": "flux.1-schnell", "prompt": "A red fox reading a newspaper in the snow",
  "size": "1024x1024", "num_inference_steps": 4, "guidance_scale": 0.0, "seed": 42,
  "response_format": "b64_json"}' | jq -r '.data[0].b64_json' | base64 -d > fox.png
```

`download` skips the single-file copies at the top of the repo
(`flux1-schnell.safetensors`, `ae.safetensors`, for ComfyUI) since the
pipeline loads from its subfolders; that is ~24 GB less for FLUX.1.

Steps, guidance and seed travel per request, so dev and schnell need nothing
model-specific: schnell wants ~4 steps and `guidance_scale` 0, dev ~28 steps
and 3.5. Text-model options (`--ctx-size`, `--kv-quant`, `--n-parallel`,
`--draft`, ...) don't apply and are ignored with a warning.

**Memory.** `run` keeps the whole pipeline on the GPU when its weights plus
4 GB fit the free VRAM. Otherwise the DiT streams from CPU a block at a time
(`--diffusion-offload-config '{"mode":"layer","components":["dit"]}'`), and
the text encoders too when even the rest doesn't fit. On a Jetson Orin, that
offload also sets `"pin_memory":false` and adds `--vae-use-tiling`. Pass any
offload flag with `-X` to choose yourself. On an RTX 4090 (24 GB), with vLLM-Omni 0.30 in
bf16:

| Model | Steps | 1024² image | Peak VRAM | Ready after |
|---|---|---|---|---|
| FLUX.1-schnell | 4 | 3.7 s | 16 GB | 55 s |
| FLUX.1-dev | 28 | 25 s | 15.5 GB | 46 s |

fp8 doesn't fit FLUX.1 into 24 GB with vLLM-Omni 0.30, either converted at
load (`-X '--quantization fp8'`) or from a torchao fp8 checkpoint: with any
quantization it builds the whole pipeline on the GPU before offloading, and
its FLUX T5 encoder (~9.5 GB) stays bf16. Use bf16 with offload there; fp8
helps on a card with room for the bf16 build.

Through the gateway, `/v1/images/*` goes only to image models and chat,
completions and embeddings never do, so a chat call without `"model"` still
finds the one chat model when FLUX runs beside it.

### LiteRT-LM models

A `.litertlm` file is a whole model in one file: weights, tokenizer, chat
template, and the image encoder when it reads images (`llmctl list` shows
the `vision` label then). `llmctl run` serves it on llmctl's
`litert_server.py`, which is `litert-lm serve` (its OpenAI handlers,
unchanged) made fit for the gateway:

- the model loads before the port opens, so a server that answers is ready
  (about 30 s; the first start on a GPU also compiles it, a few minutes; the
  compiled files are cached next to the model file, so its folder must be
  writable);
- every request goes to that model with the launch's settings, whatever
  `model` the client sends;
- `/health`, and `/metrics` with `litert_requests_running` and
  `litert_requests_waiting`, answer while a request runs, and the gateway sends
  other work to a free copy rather than queueing it here.

```bash
llmctl run qwen4-35b-a3b-litert-q4 --ctx-size 262144 --wait
```

`--ctx-size` is LiteRT-LM's `max_num_tokens`, `--reasoning/--no-reasoning`
its thinking default (a request's `reasoning_effort` still wins). On an
NVIDIA GPU it runs on TensorRT-RTX (LiteRT-LM's `npu` backend), elsewhere on
its GPU backend (WebGPU on Vulkan, from `ai-edge-litert-nightly`, which
`llmctl setup litert` installs too); `-X '--backend gpu'` picks it, and
`-X '--vision-backend gpu'` moves the image encoder off the CPU. Docker is
not offered. On a Jetson AGX Orin the GPU backend works but is slow next to
llama.cpp: the same Qwen4 file wrote 20 tokens/s and read 320 tokens/s of
prompt, where llama.cpp's IQ4_XS writes about 50.

What LiteRT-LM's server does, and llmctl doesn't change:

- One request at a time, and the KV cache of one conversation: a follow-up
  turn of the latest conversation reuses it, any other request (another
  client, a title or sub-agent call) drops it, and the next turn reads its
  whole context again. It suits one user, not many clients.
- The model's thinking is not returned (no `reasoning_content`); `usage`
  counts its tokens. A client shows nothing while the model thinks.
- A reply cut by `max_tokens` still says `finish_reason: "stop"`.
- The model's n-gram table stays in the file and is read as needed, so the
  first long prompt after a start reads it from disk (about twice as long).

Measured on an RTX 4090 with Qwen4-35B-A3B's 4-bit file (`litert-lm-nightly`
0.21.0.dev20261213, 256k context): 210 tokens/s writing after a short prompt,
about 160 after 140k tokens of real text; 140k tokens read in about 35 s
(about 80 s the first time); 22.2 GB of GPU memory at most. `llmctl eval
--full` gave it 92% overall, against 93% for llama.cpp's IQ4_XS of the same
model; it lost a few points on knowledge, coding and tool calls, and wrote at
about 330 tokens/s across the eval, against 220.

### Qwen4 on Strata

```bash
llmctl run qwen4-35b-a3b-ud-iq4_xs --backend strata --ctx-size 262144
```

`--backend strata` serves a Qwen4-35B-A3B or Inkling-2-Mini GGUF on
[Strata](#8-strata-optional-for-qwen4-35b-a3b-and-inkling-2-mini) instead of
llama-server; any other GGUF is refused. Strata picks its own settings for
the GPU it finds (`--preset auto`: on a 24 GB card an int8 KV cache, all of
it on the GPU, and the engram streamed from disk). What llmctl passes:

- `--strata-build NAME`: which Strata, when the machine has more than one;
- `--ctx-size`, `--n-parallel`, `--no-reasoning`, `--no-vision`;
- `--kv-quant` only when given (`q8_0` is Strata's int8, `f16`, `q4_0`);
- the DFlash2 drafter: a `.dflash2` folder beside the GGUF (config.json +
  model.safetensors of `incoai/Qwen4-35B-A3B-DFlash2`) is used by itself (also
  one level up or down, when only one of the two is in the model's `gguf/`), or
  `--draft FOLDER|FILE.pack`; `--no-draft` turns drafting off;
- anything else after `-X`, e.g. `-X "--kv-resident 16384 --kv-early-pf on"`
  (keep only the newest 16k tokens of KV on the GPU and stream the rest;
  `--kv-early-pf` is JetBrains' only, the original doesn't have it).

The llama.cpp options (`--cpu-moe`, `--moe-cache-mib`, `--llama-bin`, …)
don't apply and are ignored with a warning. Strata's port opens once the
model is loaded (about 15 s, plus the first start's preparation). It answers
llama-server's `/props` and `/slots`, so the gateway, `speedtest` and `eval`
treat it like one; an eval is tied to the release's build.

The original Strata 0.2.49 on an RTX 4090 limited to 350 W, with the IQ4_XS
GGUF, DFlash2 and 320k context, in the coding session described below (three
answers per prompt size, which vary by about 20%):

| prompt | read | write |
|---|---|---|
| 16k | 10.2k t/s | 432 t/s |
| 128k | 10.7k t/s | 333 t/s |
| 245k | 9.9k t/s | 298 t/s |

On the same eval questions with five seeds it and JetBrains' fork answered as
many right. The other numbers are JetBrains' fork. Measured on an RTX 4090 with the IQ4_XS GGUF and DFlash2 at 256k context, on
a coding session (a prompt of real source files, then two short follow-ups,
1024 tokens written each turn, reasoning on), against llama.cpp b12977 with
the same GGUF, MTP drafter and a 4.7 GB expert cache:

| prompt | Strata read | Strata write | llama.cpp read | llama.cpp write |
|---|---|---|---|---|
| 16k | 8.3k t/s | 355 t/s | 1.4k t/s | 182 t/s |
| 64k | 11.4k t/s | 350 t/s | 2.8k t/s | 153 t/s |
| 128k | 10.9k t/s | 377 t/s | 2.7k t/s | 128 t/s |
| 230–245k | 10.1k t/s | 327 t/s | 2.5k t/s | 95 t/s |

On an AGX Orin (64 GB, JetPack 6.2, engine built as above), against
llama.cpp b12977 with its MTP drafter, both at 256k context:

| prompt | Strata read | Strata write | llama.cpp read | llama.cpp write |
|---|---|---|---|---|
| 16k | 919 t/s | 47–58 t/s | 641 t/s | 46–48 t/s |
| 64k | 911 t/s | 47–54 t/s | 624 t/s | 41–42 t/s |
| 128k | 872 t/s | 46–52 t/s | 598 t/s | 38–39 t/s |

About 50 GB of the Orin's memory in use either way (with its other models).

On the RTX 4090: 22.7 GB of GPU memory at most, against 23.7 GB; all 10,240 experts fit on
the GPU at 256k. At 384k context (`--ctx-size 393216`) 4% of them don't:
360k tokens are read at 9.3k t/s and written at about 260 t/s. Streaming the
KV cache (`-X "--kv-resident 16384 --kv-early-pf on"`) fits every expert
again but writes no faster (about 260 t/s at 350k, 295 at 128k). A follow-up
turn reuses the cached prompt, as with llama.cpp.

### Computer-vision models (ONNX on ONNX Runtime or Triton)

A CV model is a folder in Triton's model layout, so the same files serve
both backends and a Triton deployment elsewhere:

```
ext1/
  1/model.onnx     the graph (1/model.plan: a prebuilt TensorRT engine)
  spec.toml        optional detector spec (M0's ModelSpec), read as is
  config.pbtxt     optional Triton config; generated when missing
  model.toml       optional llmctl fields: task, version, license, source,
                   which graph (`onnx = "onnx/model_fp16.onnx"`), [tensorrt] shapes
```

`llmctl import` and `llmctl download` write it; a folder holding a single
`.onnx` works too. Both backends answer Triton's HTTP API (KServe v2), so one
client works against either:

```bash
llmctl run ext1                            # onnx: ONNX Runtime, CUDA if present, else CPU
llmctl run ext1 --backend triton --wait    # Triton in Docker: TensorRT on a GPU
curl -s localhost:9000/v2/models/ext1                 # inputs and outputs
curl -s localhost:9000/v2/models/ext1/config          # Triton's model config
curl -s localhost:9000/v2/models/ext1/infer -d '{"inputs": [{"name": "frames",
  "datatype": "UINT8", "shape": [1, 480, 640, 3], "data": [...]}]}'
```

Clients that send tensors with the binary extension
(`Inference-Header-Content-Length`, raw bytes after the JSON header) work
unchanged; so does Triton's `GET /v2/models/<m>/config`, which carries two
parameters M0's detector client reads: `detector_spec` (spec.toml as compact
JSON) and `model_version` (model.toml's `version`).

**onnx.** llmctl's `onnx_server.py` under the ONNX Runtime venv's Python:
one session, requests in parallel, no batching across requests. `-X
'--device cpu'` keeps it off the GPU; `-X '--threads 8'` sets CPU threads.

**triton.** Always in a container: the image in `images.json` (the iGPU
build on a Jetson), `--image`, or `llmctl config runtime triton docker
--image …`. llmctl stages a one-model repository under its
state dir and serves it over HTTP only (no gRPC, no Triton metrics port):

- **On a GPU**, TensorRT. The engine is built on the host, the first time,
  with `trtexec` inside the same Triton image (no network; strongly typed, so
  the graph's own types, e.g. FP16 from ModelOpt), and cached under
  `<state>/engines/<onnx sha256>/trt<version>-sm<cc>-<shapes hash>/` with a
  `build.json` (the ONNX and plan hashes, image, TensorRT version, GPU,
  shapes, max batch) and the trtexec log. A changed graph, image, GPU or
  build shape or flag builds a new one. Build shapes: model.toml's `[tensorrt]` `min`,
  `opt` and `max`; else from spec.toml's layout (`frames`: 1x64x64x3 up to
  16x1080x1920x4, opt 16x720x1280x4; `nchw`: its height and width); else the
  graph's own shape when only the batch is dynamic. Engines are built with
  `--stronglyTyped`, as M0's build-engine.sh does, so precision comes from the
  graph; a build whose log doesn't say `Precision: Strongly Typed` is refused,
  and `build.json` records the precision. TensorRT 11 builds that way anyway;
  TensorRT 10 (Jetson images) would otherwise build an FP16 graph as FP32: on
  orin's Triton 26.02, RF-DETR medium (frames) took 59 ms per batch of two
  720p frames as FP32 (a 125 MB plan) and 27 ms strongly typed (69 MB).
  model.toml's `[tensorrt]` takes extra `flags`, and `strongly_typed = false`
  to leave the flag out.
- **Without a GPU**, the ONNX graph on Triton's ONNX Runtime backend (CPU),
  with a 64 MiB stack (its default segfaults on RF-DETR).
- **The config:** a shipped `config.pbtxt` is kept (renamed to the served
  name, given the two parameters when it lacks them, moved to ONNX Runtime
  and `KIND_CPU` without a GPU). Otherwise llmctl writes one in M0's shape:
  `max_batch_size` 16 (model.toml `max_batch`), dynamic batching with
  preferred sizes 4, 8 and 16 and a 2 ms queue delay, one instance.

Names must suit Triton's API (letters, digits, `.`, `_`, `-`). Through the
gateway, `/v2/models/<name>/...` goes to CV models only and `<name>` may be an
id, a group, a unique prefix or `name@node`; the body passes through untouched.

### How much GPU memory a launch takes: `--estimate`

```bash
llmctl run inkling-2-mini-ud-q4_k_xl --profile last --estimate
llmctl run gemma-4-12b-it-qat-ud-q4_k_xl --ctx-size 32768 --estimate --json --node orin
```

`--estimate` resolves the launch exactly as a start would (profile, menu
defaults, drafter, slots), then prints the GPU memory it would take instead
of starting it, and whether that fits the free memory now. It starts nothing
and saves nothing. For llama it adds up the weights on the GPU, the projector,
the drafter, the KV cache from the GGUF's own layout (whole context on
full-attention layers, a window per slot on sliding ones; `--kv-quant`
counts), a sparse-attention indexer's key cache (Qwen4), and a compute buffer
with the attention mask; a DFlash/DSpark drafter's per-token cost and the
compute buffer are calibrated against measured servers, about ±3%. A model's
own MTP layers (`--draft builtin`) count only when they draft, with the draft
context they run in: their own cache for the whole context and a compute
buffer (`mtp_context`). A Qwen-VL or Kimi projector warms up on a smaller
image than the largest it takes, so its first big image needs more:
`first_image` counts that, and the fit check includes it (Qwen4: 540 MiB).
Qwen4-35B-A3B with MTP and vision comes out about 400 MiB (2%) above what the
4090 measures, so a launch right at the limit may be refused that would just
run; `--force` starts it anyway. vllm
and sglang take their `--gpu-mem` share. `--json` gives `mib`, `parts`,
`context`, `slots`, `kv_type`, `layout`, `free_mib`, `total_mib`,
`fits_now` and `fits_empty`, plus `run_args` (the resolved launch, as
`ps --json` shows it) and `binary` (the llama-server it would run), to start
exactly this launch later.

### Fitting large models into limited VRAM

Three knobs trade quality/speed for memory, in rough order of bang-for-buck:

```bash
# Quantize the KV cache. q8_0 is ~half of f16 and near-lossless; q4_0 halves
# it again. (flash-attn is always on, which q8_0/q4_0 V-cache requires.)
llmctl run gemma-4-31b-it-q4_k_m --kv-quant q8_0

# Shrink the context window — KV cache scales linearly with it.
llmctl run gemma-4-31b-it-q4_k_m --kv-quant q8_0 -c 16384

# Skip the vision projector on a vision model you're using for text only.
llmctl run gemma-4-31b-it-q4_k_m --no-vision

# Keep vision, but encode images on the CPU. That frees the projector's VRAM
# and its compute buffers, so an image no longer needs headroom on the card.
# Images take longer. Gemma 26B at the default launch on a 24 GB card
# needs this (or a smaller context, or no drafter) to read images.
llmctl run gemma-4-26b-a4b-it-ud-q4_k_m --no-mmproj-offload

# Last resort: spill some layers to CPU (it fits, but it's slower).
llmctl run gemma-4-31b-it-q4_k_m --ngl 48
```

For a 17 GB Q4 weight file on a 24 GB card, `--kv-quant q8_0 -c 16384`
(optionally `--no-vision`) is usually enough to fit comfortably.

**Mixture-of-experts models bigger than the GPU: `--cpu-moe` (1.29).** Each
token reads only a few experts, so a MoE model can keep its expert weights in
system RAM and the rest (attention, shared weights, the KV cache) on the GPU,
at a fraction of the speed loss of `--ngl`. `--cpu-moe N` keeps the experts of
the first N layers in RAM (llama.cpp's `--n-cpu-moe N`); `--cpu-moe auto`
picks the fewest that fit the free GPU memory, by the estimate, with 512 MiB
to spare:

```bash
llmctl run inkling-2-mini-ud-q4_k_xl --cpu-moe auto --ctx-size 16384 --estimate   # what it picks
llmctl run inkling-2-mini-ud-q4_k_xl --cpu-moe auto --ctx-size 16384
```

`auto` decides at each start: `llmctl restart`, a rerun or `--profile last`
pick again for the memory free then, while the supervisor's restarts and
`llmctl restore` keep the number it chose. It
moves nothing on a Jetson, whose memory is shared anyway. The run menu has it
as **Experts in RAM** for MoE models. The built-in profiles leave it as it is;
your own profiles may set it (1.38), since they are saved on and for one
machine: a profile saved from the menu keeps the row. A dense
model has no experts: use `--ngl` there. The fit check and `--estimate` count
only what stays on the GPU, and `llmctl ps` shows the share of the weights on
the GPU in its GPU column (`100%`, or `40%` with the rest in RAM).

**Engrams: `--engram` (1.33).** Qwen4 carries an engram: a 20B-parameter
n-gram embedding table, about 30% of a 4-bit quant, from which each token reads
only a few rows. llama.cpp keeps it with the input layer in system RAM (and,
over 4 GiB, reads its rows from disk on demand), so it costs no GPU memory:
Qwen4-35B-A3B UD-IQ4_XS puts 20.5 GB on the GPU and its 11.5 GB engram in RAM.
`--estimate`, the fit check and `ps`'s GPU column count it that way. Unsloth ships
the quant's engram as its last file, and other precisions of it in `engram/`;
`--engram` loads one of those instead (llama.cpp's `--ple`), by a part of its name
in the model folder or by path. A better table costs RAM, not VRAM:

```bash
llmctl run qwen4-35b-a3b-ud-iq4_xs --engram q8_0     # Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

Where the table lives is `--engram-in`: `ram` reads it in at the start, `disk`
reads its rows from the GGUF as they're needed (they then stay in the page
cache while memory allows). `auto`, the default, picks RAM when the table fits
with 16 GiB of free memory to spare, except on a Jetson, whose memory the GPU
shares. On ws, Qwen4 wrote prose at 125-128 t/s with the table in RAM and
116-120 from disk.

Qwen4's GGUF also carries its own MTP layer: `--draft builtin --spec-n-max 2`
drafts with it (llama.cpp's `--spec-type draft-mtp`, no drafter file, about
1 GB more VRAM). On ws it wrote code at 167-184 t/s instead of 127; prose stayed
at 125-129 t/s.

llmctl always passes `--n-gpu-layers` and `--ctx-size`, so llama.cpp's own
`--fit` never moves layers by itself: a llama model is all on the GPU, or
where these options put it, or it fails to start with out-of-memory.

### Labels

A label says what a model is or can do. llmctl detects these from the files,
each time it looks (a projector added later makes a model `vision`):

| Label | When |
|---|---|
| `chat` | It generates text: a llama, vllm or sglang model that isn't one of the others below |
| `vision` | It reads images: a projector (mmproj) beside the GGUF, or a vision tower in the checkpoint |
| `reasoning` | Its chat template can think (`enable_thinking`, `reasoning_content`, `reasoning_effort`) |
| `tools` | Its chat template takes `tools` |
| `ocr` | `ocr` or `docling` in its name: a specialist that reads documents, so not `chat` (it can be `vision`) |
| `embed` | An embedding model (the same check that turns on `--embeddings`) |
| `rerank` | `rerank` in its name |
| `image` | A diffusers pipeline (image generation) |
| `decide` | A decision model, or a decider checkpoint |
| `cv` | A computer-vision model (ONNX) |

```bash
llmctl label                                  # every label, how many models have it
llmctl label show glm-ocr-q8_0                # detected, added, removed
llmctl label add qwen3.6-27b-ud-q4_k_xl code  # a new name makes a new label
llmctl label rm glm-ocr-q8_0 chat             # a detected one stays off
llmctl label edit gemma-4-31b-it-ud-q4_k_xl   # tick them in a checklist
llmctl label reset glm-ocr-q8_0               # back to what's detected
llmctl label create code --about "good at code"   # offer it in the checklists
```

Your changes are kept in the model's folder, in `.llmctl-labels.json`, so
every quant in the folder shares them and they travel with a copy of it (a
GGUF right in MODELS_DIR gets its own `.<file>.llmctl-labels.json`).
`llmctl download` asks for a new model's labels in the same checklist, the
detected ones ticked; `--label NAME` adds one without asking, and without a
terminal the detected ones stay.

A label also works where a model name does:

- **Requests:** `"model": "chat"` reaches a running model labelled chat, on
  any node, when no model or group has that name. Unlike a group's, its
  models needn't be interchangeable, so say which come first: `llmctl label
  prefer chat gemma-4-31b-it inkling-2-mini` (model or group names; the rest
  follow, ready first, then node priority). Each gateway keeps its own order.
  A dedicated model (`run --dedicated`) is never reached by a label.
  A label is never matched by prefix, and `/v1/models` doesn't list labels as
  models; each model shows its own in `llmctl.labels`. A capability
  (`vision`, `reasoning`, `tools`) goes to the chat models that have it while
  there are any, so `"vision"` reaches a general model, not an OCR model or a
  decision model that also reads images. The `/m/<name>/` paths take model
  and group names only.
- **`llmctl run image`** starts the only model labelled image, or lets you pick
  one; **`llmctl chat chat`** talks to one (and stays with it).

### List running models

```bash
llmctl ps
```

Prints PID, port, start time, name, state, owner, runtime (`host`, or `docker`
with the image's short digest), and last its groups and labels. Dead entries
are pruned automatically.
When the gateway is up, its all-models URL is printed underneath.

`llmctl ps --json` adds, for each model, the GPU memory its engine uses
(`vram_mib`, from nvidia-smi, counting child processes such as vLLM's
workers), and the machine's GPUs with their total and free memory (`gpus`). A
Jetson reports its shared system memory instead (`unified: true`), and no
use per model. `llmctl list --json` gives the on-disk models (key, backend,
size in bytes, last use, vision, drafter, decision, path) in `--sort` order.

### Stop a running model

```bash
llmctl stop                        # the only one up, or a picker (paused ones too)
llmctl stop gemma-4-e4b-it-q4_k_m  # by name, running or paused
llmctl stop coding                 # by the name of its pin
llmctl stop 12345                  # by PID
llmctl stop NAME --timeout 0       # SIGKILL at once, for an engine that won't exit
```

Sends `SIGTERM` to the process group; escalates to `SIGKILL` after 10 s
(`--timeout SECONDS`, 0 for at once). The gateway ends the model's requests
first, so clients don't wait out the grace: a stream in progress gets an SSE
`error` event (`model_unavailable`) and ends; a request still waiting for its
reply, and any new one until the engine is gone, gets 503 `model_unavailable`
(or goes to another copy of the model, if one runs). One `requests_cut` event
says how many requests were ended.
A stopped model leaves autostart. So does a model that isn't running (it
crashed, or the supervisor is between restarts): `llmctl stop NAME` takes it
out of autostart, so it isn't restarted or brought back at boot, and stops
a decision endpoint still attached to it.

### Pause and resume a model

```bash
llmctl pause                        # auto-pick if 1 running; picker if many
llmctl pause gemma-4-e4b-it-q4_k_m  # by name (or PID)
llmctl resume                       # auto-pick if 1 paused; picker if many
llmctl resume gemma-4-e4b-it-q4_k_m
```

`pause` stops the model but keeps its autostart entry, marked paused:
`llmctl ps` lists it with STATE `paused`, and `resume` starts it again with
the same `run` args on the same port. A paused model is not restarted by the
supervisor or brought back at boot, its port isn't handed to another `run`,
and the gateway answers 503 `model_unavailable` for it. A decision endpoint
attached to it is paused and resumed with it. `llmctl stop NAME` forgets a
paused model.

### Pin a model as it runs now

When a model runs just the way you want it, pin it:

```bash
llmctl pin qwen4-35b-a3b-ud-iq4_xs qwen-fast   # how it runs now, as "qwen-fast"
llmctl run qwen-fast                           # start it again, exactly so
llmctl pin gemma-4-31b-it-q4_k_m gemma --like qwen-fast   # another model, with that pin's options
llmctl pin                                     # menu: pin what runs; start, clone, rename, move or remove pins
llmctl unpin qwen-fast
```

`llmctl list` shows your pins first, and so does the picker of a bare `llmctl
run`:

```
PIN        MODEL                            GPU    STATE  SETTINGS
qwen-fast  qwen4-35b-a3b-ud-iq4_xs          23.1G  ready  80k, llama.cpp b12977, MTP, drafts 2, 1 slot
docling    granite-docling-v2-2b-text-q8_0  4.8G   -      32k, llama.cpp ocr, --special, 1 slot
```

- A pin keeps every option the model was started with, `-X` and `--llama-bin`
  included, and the llama.cpp build it runs on even when that's just the
  machine's default. (A profile keeps the launch menu's rows, and applies to any
  model.) It doesn't keep the port, `--owner`, `--dedicated` or `--force`.
- It doesn't follow the model: options typed with it (`llmctl run qwen-fast -c
  32768`) are for that start only. To change a pin, pin again under its name
  (`--replace`), or pick Update in the menu.
- `--like PIN` clones a pin for another model on the same engine, which needn't
  be running. GPU is carried over only to a model of the same size (another
  finetune), where it's about the same.
- The name is for starting it. Its API name stays the model's, so clients don't
  notice which pin runs.
- `stop`, `pause`, `resume`, `restart`, `show`, `logs` and `speedtest` take the pin's
  name too, while its model is up as that pin.
- Nothing is stopped to make room. A pin whose model already runs doesn't start;
  stop that one first, or add `--again` for a second copy. STATE `ready, changed` means the model is up, but not as
  this pin.
- GPU is what the model used when it was pinned (`-` on a Jetson or in a
  container, which don't say).
- Pins belong to one machine (`pins.json` in the state dir); `--node` reaches
  another's.

### Re-run a model with its last arguments

Every `llmctl run` records the exact invocation (model, flags, and the port it
landed on) in a manifest, so you never have to remember the args again:

```bash
llmctl autostart list                        # shows each entry's `llmctl run …` line
llmctl restart gemma-4-26b-a4b-it-ud-q4_k_m  # stop (if running) + relaunch, same args, same port
llmctl restart gemma-4-26b-a4b-it-ud-q4_k_m --n-parallel 8   # …with one flag changed
llmctl restart                               # everything running, one at a time
llmctl restore gemma-4-26b-a4b-it-ud-q4_k_m  # relaunch only if not already running
```

Overrides passed to `restart` win over the remembered flags and become the new
remembered set. **Ports are pinned**: a model always comes back on the port it
was first started on. If that port is taken, `restart`/`restore` report an
error rather than silently moving it — pass `--port N` to `restart` to move
it deliberately.

Bare `llmctl restart` restarts everything that is running: the models first,
each back and answering `/health` before the next one stops (so memory never
holds two copies of one, which matters on the Orin), then the decision
endpoints, then the gateway. Handy after `./install.sh` or a deploy, so every
process runs the new llmctl and picks up launch defaults added since (e.g.
`--alias`, groups).

### Auto-restart running models on boot

The same manifest (updated on every `run` and `stop`) brings the whole set
back after a reboot:

```bash
llmctl restore            # relaunch everything that was running pre-reboot
llmctl restore NAME...    # only these entries
llmctl autostart list     # show what restore would bring back
llmctl autostart sync     # reset the manifest to exactly what's running now
```

The gateway starts first, then a Strata model, and the others once that one is
ready (or after 5 minutes): Strata sizes its expert cache to the memory it
finds free, so a model loading beside it would leave it a smaller one.

`restore` is idempotent — anything already running is left alone. To run it
automatically at boot, install a **systemd user service**:

```bash
llmctl autostart install    # writes + enables the unit, enables linger
llmctl autostart status     # unit + manifest state
llmctl autostart uninstall  # remove the unit (manifest is kept)
```

The installer bakes the current `PATH` and `LD_LIBRARY_PATH` into the unit,
so `llama-server` and its CUDA libraries resolve at boot as they do in your
shell; vllm/sglang are recorded by absolute path and get their compilers from
llmctl. `LLM_RUNNER_*` overrides are passed through. Test it without
rebooting:

```bash
systemctl --user start llmctl-restore.service && llmctl ps
```

A model you explicitly `stop` is dropped from the manifest, so it won't come
back on the next boot.

### Tail a model's log

```bash
llmctl logs                        # auto-pick if 1 running; picker if many
llmctl logs gemma-4-e4b-it-q4_k_m
llmctl logs 12345 -n 200
llmctl logs gemma-4-e4b-it-q4_k_m -f   # follow (like `tail -f`); Ctrl-C to stop
```

### Measure a running model's speed

```bash
llmctl speedtest                   # tick models (space), then an options menu (like run's)
llmctl speedtest gemma-4-26b-a4b-it-ud-q4_k_m --profile quick
llmctl speedtest gemma-4-26b-a4b-it-ud-q4_k_m qwen3.5-4b --gen 512   # compare
llmctl speedtest qwen3.5-4b --prompt-tokens 2048,8192 --gen 512 --runs 5
llmctl speedtest gemma-4-26b-a4b-it-ud-q4_k_m --profile load --json
llmctl speedtest --list-profiles
```

`speedtest` sends requests straight to the model's port, so it measures the
server exactly as it was launched: KV cache type, drafter, slots, host or
container. What it reports depends on what the model serves:

| model | measured |
|---|---|
| chat/completion (llama, vllm, sglang) | time to first token, prefill and decode tokens/s per prompt size, total tokens/s with concurrent requests, drafter acceptance |
| embeddings | inputs/s and tokens/s |
| decision endpoint (`decide`, decider) | decisions/s, latency, prefill tokens/s |
| image pipeline (omni) | seconds per image, steps/s |

Every prompt is fresh random text, so a prompt cache can't speed up prefill.
Its length is calibrated against the server's own token counts. Generation
ignores EOS, so every request decodes the same number of tokens. After one
warm-up, the numbers are medians over `--runs`. On llama-server, prefill and
decode come from the server's own `timings`. Elsewhere, the stream is timed
on the client. Drafter acceptance comes from llama-server's timings or from
the change in vLLM's spec-decode counters. Prompt sizes that don't fit the
context are skipped and listed as notes.

With several NAMEs, the models are tested one after another with the same
options. The result is one comparison table per prompt size, with a row for
each model and a "vs best" column. That column ranks by decode t/s (total t/s
with concurrent requests), tokens/s, decisions/s, or seconds per image. If
the models are of different kinds (say, a chat model and an image pipeline),
each kind gets its own menu and its own table. A model that doesn't answer is
skipped with a note.

With no NAME, a checklist of the running models opens: space ticks a model,
`a` ticks them all, and Enter confirms. If only one model is running, it is
picked without asking. Next comes a menu: Run on top, then a Profile row and
one row per option, like `run`'s menu. The profiles are `last` (this model's previous
test, or for several models the previous comparison), `default`, `quick` (one short pass), `long` (16K and 32K prompts, for
prefill speed), `load` (4 concurrent requests), and your own, saved from
the menu. A profile only sets options that apply to the model. Typed flags
win over the profile. `--delete-profile NAME` removes one of yours.

Each test is real load. If the model is already working on requests (from
llama-server's `/slots`, vLLM/SGLang metrics, or the llama-server behind a
decision endpoint), `speedtest` asks before running, or refuses without
`--force` when it isn't on a terminal.

### Evaluate a running model

```bash
llmctl eval inkling-2-mini-ud-q4_k_xl            # light: at most 10 minutes
llmctl eval inkling-2-mini-ud-q4_k_xl --full     # every item, about an hour at ~20 t/s
llmctl eval gemma-4-12b-it-qat-ud-q4_k_xl --suite shop,tools
llmctl eval --list                               # the suites and their sizes
llmctl evals                                     # results on this node, latest per model
llmctl evals --run 20261203-1840-inkling --failed
```

`eval` scores a running chat model on how well it answers and how fast. Every
answer is checked by code, never by another model:

| suite | what | items (light / full) |
|---|---|---|
| knowledge | MMLU-Pro multiple choice, 14 subjects | 10 / 70 |
| math | GSM8K word problems | 8 / 50 |
| coding | HumanEval; the tests run with no network (`unshare -rn`) | 6 / 40 |
| instructions | IFEval's checkable instructions | 8 / 50 |
| tools | BFCL function calls: simple, multiple, irrelevant | 10 / 55 |
| json | extraction into a JSON schema | 6 / 24 |
| long_context | access codes hidden in 8k (light) to 64k tokens | 2 / 6 |
| vision | reading generated tables and labels (vision models only) | 3 / 12 |

The public sets are small fixed subsets shipped with llmctl (licences in
`evals/data/NOTICE`; `scripts/build-eval-data.py` rebuilds them). The light
tier is a subset of the full one. Your own suites, such as a project's
checks written from failures it saw, go in `<config dir>/evals/NAME.yaml`;
[docs/example-suite.yaml](docs/example-suite.yaml) shows the format:
messages, tools, and a check made of `call` (a tool name and argument
patterns), `no_call`, `not_call`, `answer` (regexes and strings) and `any_of`.
An item can carry a `weight` and be `critical` (its failures are listed apart,
in the results and in `/v1/models`).

**Decision endpoints** (`<model>.decide`) get the decision suites instead:
labelled records sent to `/v1/systemone`. The shipped `decisions` suite
(made-up, clear-cut records: 8 light / 14 full) checks that a model answers
sanely at all; a project suite holds your own task. Each labelled question
is one scored row: right when the top answer is the right one. Beside the
score (accuracy) each suite reports log loss, Brier score and calibration
error (ECE): how far its probabilities can be trusted. A project decision
suite reads the same files as `llmctl decide calibrate`:

```yaml
# <config dir>/evals/doc-types.yaml
version: "1"
needs: decide
questions: questions.json       # beside this file: {id: question}
examples: labelled.jsonl        # one {state, answers} per line
```

When no item is marked `light`, the first 20 are. `--calibration FILE`
sends a calibration with every item, to score what its clients get, and
leaves out the records it was fitted on. A decision endpoint is often the
only copy, so it isn't held unless you pass `--hold`: the eval runs beside
its traffic, and its speed is measured that way. A result is tied to the
proxy's version and the llama.cpp build behind it too, so upgrading either
makes it stale.

While it runs, the model is **held**: the gateway sends requests for a group
or label to other models, and answers a request for it by name with 503 and a
Retry-After. Requests already running finish first. Items go one at a time,
interleaved across the suites, and the light tier starts no item after 10
minutes (`--deadline MIN` to change it), so a slow model gets fewer items in
every suite rather than none in the last ones. An item the deadline cuts off
counts as not run. A model that reasons before it answers is measured that
way, as served, with 4k extra tokens per item (8k full), and its light tier
gets 30 minutes: on the Orin, Gemma 4 12B answered all 83 light items in 6.3
minutes with reasoning off, but took about 50 s per item with it on.

Each run is kept on the node (`<state>/evals/`), with every answer, and with
what was measured: the weights, the engine and build, and the launch settings.
`evals` says whether a running model is still that: `current`, `speed stale`
(other slots, drafter, GPU layers or hardware: the scores hold, the speed may
not; a different context size alone keeps both) or `stale` (other weights, engine, or settings that change answers, like
sampling, KV quant or reasoning). Light scores rest on few items each: the
95% intervals in `evals --run ID` show how far to trust them.

**Routing by scores.** The gateway publishes each model's latest result that
still holds as `llmctl.eval` in `/v1/models` (other nodes see it too), and
uses it to order the copies a request may go to. A client picks how with
headers:

```bash
curl lab:9000/v1/chat/completions -H 'X-Llmctl-Route: best' \
     -H 'X-Llmctl-Suites: helpdesk' -H 'X-Llmctl-Min-Score: 0.7' -d '{"model": "chat", ...}'
```

- `X-Llmctl-Route`: `best` (highest score), `fastest` (fewest seconds per
  item), `balanced` (the fastest of those as good as the best, within the
  best's measurement error), or `priority` (the node order, as before).
- `X-Llmctl-Suites`: score on these suites instead of overall.
- `X-Llmctl-Min-Score`: a floor, `0.7` or per suite `helpdesk=0.8,tools=0.9`;
  nothing above it gives 404 `no_model_meets_floor`.

A label like `chat` is routed `balanced` unless the client says otherwise; an
id or group keeps the priority order. Models never evaluated go after
evaluated ones, so with no evals nothing changes. `label prefer` still comes
first. The client guide has the details.

**Tool schemas for llama.cpp (1.34).** llama.cpp (b11804 to at least b12977)
drops a tool's parameters when its schema has a top-level `oneOf`/`anyOf`, and
the call arrives as `{}`. Only some of its tool-call parsers do: those that tag
each argument separately, such as Qwen3-Coder's format (Qwen3.5 to 4) and
GLM's. For a model whose chat template picks one of those, the gateway
reshapes such a schema before the model sees it: one object with every
alternative's parameters, and a sentence in the tool's description naming the
sets it may give. Other models (Gemma 4, Inkling, GPT-OSS, ...) get every
schema as sent. `run --tool-schemas as-is` (or the Tool schemas row in the
launch menu, shown only for those models) turns it off for a model; a client
can opt out per request with `X-Llmctl-Tool-Schemas: as-is`. `llmctl eval`
sends tools as the gateway would, so a project's tool items score what clients get.

### Chatting with a running model

```bash
llmctl chat                        # auto-pick if 1 can chat; picker if many
llmctl chat qwen3.5-4b -s "Answer briefly." -t 0.2
llmctl chat qwen3.5-4b@orin        # keep it to one node
llmctl chat qwen3.5-4b -m "Name three rivers." > rivers.txt   # one message, then exit
git diff | llmctl chat qwen3.5-4b  # piped stdin is one message too
llmctl chat flux.1-dev --size 768x768 --steps 20 -o ~/images
llmctl chat flux.2-klein-4b --image photo.png -m "make the sky stormy"
```

`chat` goes through this machine's gateway, like any client, so it reaches every
model in the cluster, and needs the gateway running (`llmctl gateway start`). What
a message does depends on the model:

| model | a message |
|---|---|
| chat (llama, vllm, sglang) | streams the reply and keeps the conversation. Reasoning shows dimmed and isn't sent back. Tokens and speed follow each reply |
| image pipeline (omni) | is a fresh prompt. The images are saved to `--out` (default: the current folder), their paths printed with the seed used, and they open in your default viewer. With reference images (`--image`, `/image FILE`), prompts become edits. References over about 1 MP are shrunk before sending, your file stays as it is, and the result comes back at the first reference's size unless you `/set size` |

Decision endpoints and models, embedding servers and CV models don't chat, so
the picker leaves them out, and naming one says why.

The picker lists every model in the cluster with its node, this machine's first.
A model on two nodes gets a row for each, and the row you pick stays on that node.
A plain NAME goes wherever the gateway routes it, and can fail over to another node.
Images are saved on the machine running `llmctl chat`, wherever the model runs, and
open there too: with `xdg-open` (`open` on macOS), when the output is a terminal and
there's a desktop. Over plain SSH they are only saved. `--no-open` turns it off, and
`--open` turns it on when the output isn't a terminal.
These calls count in the gateway's metrics and traces like any others; traces
carry metadata only, never a prompt or reply.

In the chat, Enter sends and Alt+Enter starts a new line. Ctrl-C
stops a reply, which also cancels it on the server, and what came so far stays
in the conversation. Ctrl-D leaves. `/help` lists the commands:

| command | what it does |
|---|---|
| `/clear` | text: forget the conversation |
| `/retry` | answer the last message again (images: a new seed, unless one is set) |
| `/system [TEXT]` | text: show or replace the system prompt |
| `/image [FILE]` | images: add a reference image; with no FILE, drop them all |
| `/set KEY VALUE`, `/unset KEY` | send any request field with every message, e.g. `/set top_p 0.9`. For images, `steps`, `negative`, `guidance` and `cfg` stand for `num_inference_steps`, `negative_prompt`, `guidance_scale` and `true_cfg_scale`. `--set KEY=VALUE` does the same from the command line |
| `/exit` | leave |

To send a message that starts with `/`, type `//`. The reply goes to stdout and
everything else (reasoning, numbers, notes) to stderr, so redirecting keeps just
the answer. A one-shot exits with 1 when it gets no complete answer.

`llama-server` also has its own web chat UI at `http://localhost:<port>`: open
the port `llmctl ps` shows.

### Decision endpoints with `llmctl decide`

Calibrated decision models (`DECISION yes` in `llmctl list`) answer typed
questions with probabilities, not chat. Each vendor ships its own prompt
format and calibration, served by its own wrapper. `llmctl run` starts
**systemone-proxy** (`packages/model-proxy`, installed by `./install.sh`)
with the model, next to its llama-server. It rebuilds the vendor's exact prompt (as
token ids), reads the option-letter probabilities from llama-server, applies
the vendor's temperatures, and answers on one `POST /v1/systemone` API that is
the same for every supported model:

```bash
llmctl run rune-26b-a4b-v3-iq4_xs-dyn -p 8180 -c 16384   # the model + its endpoint on :8090
llmctl decide rune-26b-a4b-v3-iq4_xs-dyn --port 8095     # move it, or change its settings
llmctl decide spec rune-26b-a4b-v3-iq4_xs-dyn            # the client contract
llmctl decide profiles                                   # supported models
```

```bash
curl -s localhost:8090/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": {"message": "Please close my card, I lost it yesterday."},
  "questions": {
    "urgent": {"type": "noul", "instructions": "The request is urgent."},
    "intent": {"type": "choice", "instructions": "What does the customer want?",
               "criteria": {"cancel": "close the card", "limit": "change the limit"}}}}'
```

- **Supported:** Quyet-1.0-Large, Rune 26B-A4B v3, Xor 26B-A4B, Bobcat Flash
  1.2, H2O-Lightning-4B, Xevn-4B and iota-decide-4b v0.3. The profile is
  picked from the GGUF's metadata.
- **Served by llama-server itself:** since build b11361, llama-server
  answers `/v1/systemone` for GGUFs that carry llama.cpp's decision metadata
  (`<arch>.decision.*`), for example `ggml-org/vllm-d3-mini-GGUF` (b11572 and
  later) and h2oai's own `h2o-lightning-4b-gguf` files (b11773 and later).
  It then refuses plain completions, so no profile can read them. For these
  models, the proxy runs in *native* mode: it forwards each
  request and gives the same contract (validation, error codes, noul
  confidence, `warnings`, `/v1/spec`), with llama-server's numbers. Text
  only. vllm-d3 attends to the whole prompt at once, so `llmctl run` sets
  `-b`/`-ub` to the context size for it (each prompt must fit one batch).
  The h2o profile stays on the metadata-free GGUF, which reproduces h2o's
  shim exactly, 0.801 noul floor included; native h2o skips the floor.
- **iota-decide-4b v0.3** has no published GGUF (the iota GGUFs on the Hub
  are v0.2, a different architecture). Convert the checkpoint with
  llama.cpp's `convert_hf_to_gguf.py` after moving `joint_head_config.json`
  aside, with `--no-mtp`; the profile's docstring has the steps.
- **One contract:** `llmctl decide spec [MODEL] [--json]` prints the request
  and response format plus the model's specifics (label order, temperatures,
  limits, state truncation, extras). A running endpoint serves the same at
  `GET /v1/spec`. The [client guide](packages/model-proxy/docs/client-guide.md)
  explains how to read it and write a client;
  [adding a profile](packages/model-proxy/docs/adding-a-profile.md) covers
  supporting a new model.
- **Calibration:** `llmctl decide calibrate decide --examples labelled.jsonl
  -o mine.calib.json` runs labelled examples on every decision model behind
  a name, fits each model's probabilities to them and writes a small file.
  A client sends it as `calibration` with its requests, and every calibrated
  model then answers on one scale (0.8 is right about 80% of the time on
  that data), so one threshold works on each. See
  [Calibrating on your own data](packages/model-proxy/docs/client-guide.md#calibrating-on-your-own-data).
- **Self-test:** at startup the proxy checks that the GGUF tokenizes exactly
  like the vendor's tokenizer; it refuses to serve a mismatched model.
- **Lifecycle:** the endpoint is a tracked instance named `<model>.decide`
  (backend `decide` in `llmctl ps`). `llmctl stop <model>` stops its endpoint
  too, and autostart brings both back (the proxy waits for llama-server to
  load). `llmctl run --no-proxy` starts the model alone; `llmctl decide
  <model>` adds the endpoint later. Once it runs, `decide` with no options
  leaves it alone, and with options restarts it with them.
- **Prompt cache:** off by default (`--cache off`), so every call is computed
  fresh. Gemma 4's sliding-window attention made cached prefixes change
  answers. `--cache request` reuses the state prefix within one request only.
- **Memory:** `llmctl run` starts decision models with `--ctx-checkpoints 0`.
  The endpoint never reuses llama-server's prompt cache, and the checkpoints
  it would otherwise keep (up to 32 per slot, large on long prompts) once
  ran the Orin out of memory. Override with `--ctx-checkpoints N` or the
  Checkpoints setting in the launch menu.
- **Quantisation:** temperatures were fitted on bf16/fp8 weights. Prefer Q8_0
  where it fits; Q4 keeps the chosen option but shifts the probabilities.
- **Images (H2O-Lightning-4B only):** send them in a top-level `images` list,
  inline in `state` as data URIs, or as multipart file parts (up to 4, see
  `llmctl decide spec`). llama-server needs a vision projector. The h2o GGUF
  repo has none, but its vision tower is identical to Qwen3.5-4B's, so fetch
  that one into the model's folder and run without `--no-vision`:

  ```bash
  llmctl download unsloth/Qwen3.5-4B-GGUF --file mmproj-F16.gguf --subdir h2o-lightning-4b
  ```

### OCR endpoints with `llmctl ocr`

OCR models each want their own prompt and write their own format. `llmctl
run` starts **ocr-proxy** (`packages/model-proxy`) with a supported one, and
every model then answers the same `POST /v1/ocr`: images and PDFs in,
markdown and blocks (headings, paragraphs, tables, with their positions) out.

```bash
llmctl run unlimited-ocr-2-q8_0        # the model + its endpoint, unlimited-ocr-2-q8_0.ocr
curl http://localhost:9000/v1/ocr -F model=ocr -F file=@scan.pdf -F pages=1-3
llmctl ocr profiles                    # supported models
llmctl ocr spec                        # the client contract
```

| Model | Runs on | Positions | Needs |
|---|---|---|---|
| GLM-OCR | llama.cpp | no | |
| Unlimited-OCR-2 | a patched llama.cpp build | yes | `--llama-bin <that build> -X --special --n-parallel 1` |
| Granite Docling V2 | vLLM | yes | a vLLM that has the model; `run` adds its flags |

- **Same call for any of them:** `"model": "ocr"` (the label) reaches whichever
  is running. The [client guide](packages/model-proxy/docs/ocr-client-guide.md)
  has the request, the reply and the warnings to check;
  [adding an OCR profile](packages/model-proxy/docs/adding-an-ocr-profile.md)
  covers supporting another model.
- **Lifecycle:** as for a decision endpoint: `<model>.ocr`, backend `ocr` in
  `llmctl ps`; it stops, pauses, resumes and restarts with its model.
  `--no-proxy` leaves it out, `llmctl ocr <model>` adds it later or restarts
  it with other settings (`--port`, `--concurrency`).
- The model keeps its own chat API under its own name, for a client that
  wants the model's native format.

  Text-only models reject the `images` field. Without a projector, an image
  request gets `503 vision_unavailable`.

### vLLM and SGLang specifics

A checkpoint runs on vLLM unless `--backend sglang` asks for SGLang. Every
example below works on either; `restart` and `restore` keep the backend.

```bash
llmctl run qwen3-8b --wait                  # block until /health answers (vllm takes ~1 min)
llmctl run qwen3-8b --gpu-mem 0.5           # cap at 50% of *total* VRAM (vllm default 0.9)
llmctl run qwen3-8b --tool-parser hermes    # OpenAI tool calling (--enable-auto-tool-choice)
llmctl run qwen3-8b --reasoning-parser qwen3   # split thinking into reasoning_content
llmctl run qwen3-8b --kv-quant q8_0         # → --kv-cache-dtype fp8 (no 4-bit KV in vllm)
llmctl run qwen3-8b --n-parallel 16         # → --max-num-seqs
llmctl run qwen3-8b --kv-cache-mem 6G       # → --kv-cache-memory-bytes (vllm only)
llmctl run qwen3-8b -X '--max-num-batched-tokens 8192'   # anything else, verbatim
llmctl run qwen3-8b -E VLLM_USE_FLASHINFER_SAMPLER=0     # env var for the server process
llmctl run qwen3-8b --backend sglang --wait               # the same model on SGLang
```

How the shared `run` flags map:

| `llmctl run`        | llama-server                  | vllm serve                         | sglang serve |
|---------------------|-------------------------------|------------------------------------|--------------|
| `--ctx-size N`      | `--ctx-size N`                | `--max-model-len N`                | `--context-length N` |
| `--kv-quant q8_0`   | `--cache-type-k/v q8_0`       | `--kv-cache-dtype fp8`             | `--kv-cache-dtype fp8_e4m3` |
| `--n-parallel N`    | `--parallel N`                | `--max-num-seqs N`                 | `--max-running-requests N` |
| `--gpu-mem F`       | —                             | `--gpu-memory-utilization F`       | `--mem-fraction-static F` |
| `--embeddings`      | `--embeddings --pooling ...`  | `--runner pooling`                 | `--is-embedding` |
| `--draft M`         | `--model-draft M`             | `--speculative-config {draft_model}` | `--speculative-algorithm STANDALONE` (`EAGLE`/`EAGLE3` with `--spec-type eagle`/`eagle3`) |
| `--spec-type mtp`   | —                             | `--speculative-config {mtp}`       | `--speculative-algorithm NEXTN` |
| `--draft builtin`   | —                             | `--speculative-config {mtp}`, or `{dspark}` from the checkpoint (Inkling 2) | — |
| `--spec-type ngram` | (llama types)                 | `--speculative-config {ngram}`     | `--speculative-algorithm NGRAM` |
| `--tool-parser P`   | —                             | `--enable-auto-tool-choice --tool-call-parser P` | `--tool-call-parser P` |
| `--name X`          | display name only             | also `--served-model-name X`       | also `--served-model-name X` |
| `-X ARGS` / `-E K=V`| appended / env                | appended / env                     | appended / env |

`--draft builtin` drafts with the checkpoint's own layers, as its
`config.json` describes them: MTP layers (Qwen3.5/3.6/3.8's
`mtp_num_hidden_layers`, DeepSeek/GLM's `num_nextn_predict_layers`, Granite
Docling V2's `num_mtp_layers`) become
`{"method": "mtp"}`, and Inkling 2's block drafter (`mtp_config`, weights in
`mtp.safetensors`) becomes `{"method": "dspark", "model": <the checkpoint>}`,
which needs a vLLM with Inkling 2 support (orin's nightly image). The launch
menu shows a Drafter row for such checkpoints. `--spec-n-max` sets
`num_speculative_tokens` for MTP layers (default 3); a DSpark drafter drafts its
own block (Inkling 2 Mini: 7, which vLLM requires). Off by default: whether it
pays depends on the text. Inkling 2 Mini on orin drafts code at 37 t/s instead
of 24, but prose and translation run 3-4% slower than without it.

Some checkpoints need vLLM flags that their card asks for and that vLLM can't
read from the files. `run` adds them by `config.json` `model_type` and prints
them as `Model flags:`. `-X` with the same flag replaces one.

| `model_type` | Flags | Why |
|---|---|---|
| `granite_docling` | `--override-generation-config '{"skip_special_tokens":false}' --limit-mm-per-prompt '{"image":1}' --max-num-batched-tokens 16384` | DocLang's tags and location tokens are special tokens, which vLLM drops by default; one page per request; the densest page fits one batch |

Granite Docling V2 2B (`ibm-granite/granite-docling-v2-2b`) runs on orin's
nightly image. Send one page image with the text `<doclang>` (or a task
prompt such as `<doclang> [<table>]`; the model follows no other
instructions), `temperature` 0, `max_tokens` up to 16384. The answer is
DocLang markup; `docling-core`'s `DocLangDocDeserializer` turns it into
Markdown, HTML or JSON. With `--draft builtin`, MTP gives the same output
faster: 55 s instead of 102 s for a dense form page on orin (2,043 tokens).

`--gpu-mem`, `--tool-parser`, `--reasoning-parser` and `--trust-remote-code`
are vllm/sglang-only; `--n-gpu-layers`, `--no-vision`, `--no-mmproj-offload`, `--kv-unified`, `--cache-ram`,
`--reasoning`, `--sampling` and the embedding batch flags are llama-only. Passing one to the
other side prints a warning and ignores it. SGLang always gets
`--enable-metrics` (the gateway reads its queue depth from `/metrics`), and
`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` so `/health` is an instant check
rather than a one-token generation that takes ~1 s.

On hybrid models (mamba / linear-attention layers, e.g. Qwen3.5 — detected from
`layer_types` in `config.json`) SGLang sizes the recurrent-state pool from
memory and then caps concurrency to fit it, whatever `--max-running-requests`
says: the log shows `max_running_requests is capped to 6 by the mamba state
cache (max_mamba_cache_size=34, 5 state slots per request)`. So with
`--n-parallel N` llmctl also passes `--max-mamba-cache-size` = N × 5 + 20%
(at least +4) — 60 for N = 10, which took p95 TTFT at 10 users from 3.6 s to
0.33 s for qwen3.5-9b on a 4090. Setting `--max-mamba-cache-size` or
`--mamba-full-memory-ratio` in `-X` turns this off.

`--kv-cache-mem SIZE` gives vLLM a fixed KV cache (`--kv-cache-memory-bytes`)
instead of sizing it from the memory free at start. Hybrid models (Qwen3.5,
Qwen3.6) need it: a warm restart frees less memory than a cold one expects
and can run out in `chunk_gated_delta_rule`. llmctl warns when a hybrid
model starts on vLLM without it. Take the size from a good start's log line
`Available KV cache memory: 4.73 GiB`.

`--gpu-mem` is how vllm and sglang share the card. vllm reserves that
fraction of **total** GPU memory up front (all of it, as KV cache — even for
a tiny model) and refuses to start if it isn't free. SGLang's fraction covers
weights and the KV pool; its activations and CUDA graphs come out of the
rest. When omitted, llmctl computes it from the VRAM free at launch (minus
1.5 GB headroom capped at 0.9 for vllm, which holds up to ~0.85 GB more than
its share; ~3 GB capped at 0.88 for sglang) and prints the value it chose.
Free memory changes between launches, and so does the KV cache: a benchmark
that needs the same cache every run should pin `--gpu-mem` or
`--kv-cache-mem`. So:

- vllm/sglang alone → it takes ~everything. Fine.
- llama model already running → the default fits in what's left. Fine.
- vllm/sglang first, llama model later → pass a deliberate `--gpu-mem 0.3` or
  the llama model won't fit.

`restart` recomputes the default; `restore` replays the value recorded at
launch.

The model id clients send is the registry key (or `--name`), e.g.
`"model": "qwen3-8b"`; check with `curl localhost:<port>/v1/models`.

## Running multiple models concurrently

```bash
llmctl run gemma-4-e4b-it-q4_k_m       # → 8080
llmctl run gemma-4-31b-it-q4_k_m -p 8081
llmctl run qwen3-8b --gpu-mem 0.3      # vllm alongside the llama instances
llmctl ps
```

Each instance gets its own port and log file. The auto-port picker walks up
from 8080, so omitting `-p` for the second model also works. Backends mix
freely; `ps`, `show` and `autostart list` report which one each instance uses.

### Several GPUs in one machine

`--gpu` says which cards a model runs on:

```bash
llmctl run qwen3-8b                # auto: one card if it fits on one, else the fewest it needs
llmctl run qwen3-8b --gpu 2x       # any two cards
llmctl run qwen3-8b --gpu 0,1      # these, numbered as nvidia-smi does
llmctl run qwen3-8b --gpu all      # every card
```

- `auto` takes the fullest card that still has room, so whole cards stay free
  for big models. Strata, vLLM and SGLang take the emptiest: they size
  themselves to the memory they find.
- llama.cpp spreads over several cards by itself. vLLM and SGLang get
  `--tensor-parallel-size` or `--tp-size` to match, unless `-X` has one.
  Strata, LiteRT-LM, Omni and the CV engines get one card.
- A `--tensor-split`, `--split-mode`, `--main-gpu` or `--device` for llama.cpp
  (`-X`), or your own `CUDA_VISIBLE_DEVICES`, leaves the choice to you.
- After a reboot a model goes back to the cards it had; `run` and `restart`
  choose again.

This is new and was tested without a machine that has two GPUs: check with
`nvidia-smi` where a model landed the first time.

### The same model twice

`llmctl run MODEL` refuses a model that is already up. `--again` starts another
copy beside it, on another card if there is one:

```bash
llmctl run qwen3-8b --again        # → qwen3-8b~2
llmctl run qwen-fast --again       # a pin works too
llmctl stop qwen3-8b~2
```

Clients keep calling `qwen3-8b`: a call goes to the first copy, or to the second
when the first is busy. `/v1/models` lists the model once, with both copies in
`nodes`. Each copy takes its own memory, so on one card it's rarely worth it.

### One port for all of them: the gateway

Writing a client? See the [gateway client guide](docs/gateway-client-guide.md).
Agents get it through the `llmctl-client` skill that `install.sh` installs.

The first `llmctl run` also starts a gateway on port 9000 that serves every
running model through one OpenAI-compatible base URL. Each model keeps its
own port; the gateway routes by the request's `model` field, the way the
OpenAI API does:

```bash
curl http://orin:9000/v1/models          # what's running (+ an "llmctl" block)
curl http://orin:9000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "gemma-4-26b", "messages": [{"role": "user", "content": "hi"}]}'
```

- `GET /v1/models` lists the running models. `id` is the llmctl name, and
  `llmctl` adds backend, port, API (`openai`, `systemone`, `ocr`, ...), context,
  vision, decision flag and status (`ready` / `loading` / `down`).
- `model` may be the exact name or a unique prefix (`"gemma-4-26b"` above),
  and may be left out when only one model is running. An unknown or
  ambiguous name gets an OpenAI-style `404 model_not_found` /
  `400 model_ambiguous` that lists the running ids.
- `POST /v1/systemone` is routed the same way among the decision endpoints
  (`llmctl decide`); `GET /v1/spec` takes the model in an `X-Model` header.
- `POST /v1/ocr` goes to the OCR endpoints (`llmctl ocr`): by the body's
  `model`, or an upload's `model` form field. Their spec is `GET /v1/ocr/spec`.
- `/m/<name>/<path>` reaches any other endpoint of one model, e.g.
  `/m/glm-ocr/props` or llama-server's native `/completion`.
- Streaming (SSE) passes through as it is generated; a client that hangs up
  stops the generation.

It stops with the last `llmctl stop`, is restored at boot with the models,
and shows in `llmctl ps`. `llmctl gateway` prints its URL and routes;
`llmctl gateway start|stop` control it by hand, `llmctl config gateway PORT`
moves it and `llmctl config gateway --off` keeps it from starting.
llama-server instances get `--alias <name>`, so their responses report the
same model id the gateway lists.

For a proxy or Compose health check, `GET /healthz` answers while the gateway
is up, and `GET /readyz` answers 200 only when every model in the autostart
manifest is running and ready (503 with each model's status otherwise). A
crashed model stays in the manifest, so it turns readiness off until the
gateway restarts it (see "Monitoring and operations"). A gateway with no
model declared and none running answers 503 too, because it has nothing
to serve.

### Who can reach the gateway: bind address and API keys

The gateway and every model listen on `0.0.0.0` by default.
`llmctl config bind 127.0.0.1` keeps them on loopback, reachable only through
a proxy on the same host; `llmctl restart` moves what is running.

To publish the gateway (for example through a reverse proxy at
`https://llmctl.example.net`), ask callers from outside for an API key:

```bash
llmctl gateway key add laptop        # prints the key once; only its hash is kept
llmctl gateway auth on               # outside callers now need a key
llmctl gateway key                   # the key names
llmctl gateway key rm laptop         # revoke (applies at once, no restart)
```

- A caller sends `Authorization: Bearer <key>` (what OpenAI clients send for
  their `api_key`) or `X-Api-Key: <key>`; without one it gets
  `401 invalid_api_key`.
- **Local callers need none:** loopback, the private ranges, Tailscale's
  100.64.0.0/10 and IPv6 ULA and link-local. `--local CIDR` replaces that
  list; `--local 127.0.0.0/8` wants keys from the LAN too.
- **Behind a reverse proxy**, a request from a proxy on a local network is
  judged by the client address in its `X-Forwarded-For`, so the proxy doesn't
  make the internet local. `--proxy ADDR` names the proxy, so that a request
  from it without a forwarded address counts as outside.
- Health checks, cluster hops and the registry (which check the cluster
  token) need no key. `llmctl gateway auth` prints the settings.

### Several machines as one: the registry

Gateways on different machines can share one model list. One always-on box
runs the registry; every machine (a *node*) reports its running models to it
every 5 s and gets the rest of the cluster back. Any gateway, the registry's
included, then lists and routes to every model in the cluster.

```bash
lab$  llmctl registry serve                     # prints the join command + token
lab$  llmctl autostart install                  # keep it up across reboots
rtx$  llmctl node set --name rtx --priority 0   # lower number = preferred
rtx$  llmctl registry set 192.168.8.213 --token <token>
orin$ llmctl node set --name orin --priority 1
orin$ llmctl registry set 192.168.8.213 --token <token>
any$  llmctl ps --all                           # every model, and where calls go
```

CALLS/H in `llmctl ps --all` is each copy's share of its model's calls in the
last hour, and how many it answered: `75% (30)` on one node and `25% (10)` on
another. A node counts what its own models answer, whichever gateway the call
came in through; calls straight to a model's port aren't seen. The counts are
kept in `calls.json` in the state dir, so a gateway restart doesn't empty them.

- **Routing.** A model running on several nodes goes to a `ready` instance
  first, then the lowest priority number, then this machine. A call for
  `quyet` made to the RTX's gateway goes to the Orin when only the Orin runs
  it; a model on both goes to the RTX. `"model": "quyet@orin"` (or
  `/m/quyet@orin/...`) pins a node.
- **Failover.** If the chosen instance is unreachable, answers 502/503, has
  just stopped, or refuses the prompt as longer than its context, the call
  goes to the next instance. Only refusals that come before any reply is
  sent count, so a generation is never repeated.
- **Groups.** Every model also answers to its *group*: by default the
  folder it sits in, which by the layout convention holds the quants of one
  model. So `"model": "gemma-4-26b-a4b-it"` reaches the Q8 on the RTX or the
  Q4 on the Orin, whichever routing prefers, and each gets the request under
  its own exact name. A prefix that matches several quants of one group
  (`"gemma-4-26b"`) means the group. `llmctl run MODEL --group NAME` puts a
  model in another group (e.g. two different models you treat as
  interchangeable), `--group none` in none. Several names, comma-separated,
  put it in each: `--group assistant,gemma-4-26b-a4b-it` (or `group:
  [assistant, gemma-4-26b-a4b-it]` in a serving file) lets one stable name
  reach whichever machine's model is up while the model keeps its usual
  group. `/v1/models` lists a group as a model of its own once it has two
  members (`llmctl.members`), and every model shows its `llmctl.group` (the
  first) and, with several, `llmctl.groups`. Exact ids still mean exactly
  that model. Nodes before 1.6 route by the first group only.
- **Dedicated models.** `llmctl run MODEL --dedicated` (1.20) starts a copy
  that only its own name reaches: no group, label, prefix or empty `model`
  routes to it, it isn't a member of its group in `/v1/models`, and it never
  takes over a request for another copy (failover, spill-over). Use it for a
  test (`--dedicated --name gemma-bench`) or a model one client owns (an
  agent's, with `--owner`). **Call it as `id@node`**: when a shared copy with
  the same id runs elsewhere, the plain id reaches the shared one, so that
  nobody else's calls land on a private copy. `run` prints the name to call
  (and warns when there is such a copy), and `run --json` and `ps --json`
  give it as `call_as` (1.40.3). `/v1/models` marks it `llmctl.dedicated: true` (and per copy in
  `nodes`), `llmctl ps` shows `dedicated` in GROUPS, and it's kept across
  restarts (`dedicated: true` in a serving file). Every node must run 1.20:
  the gateway that receives a request does the routing, and an older one
  doesn't know the flag.
- **Spill-over.** Priority decides who gets a call, unless that instance is
  full. When every slot of the preferred instance is busy (llama-server's and
  Strata's `/slots`; waiting requests on vLLM and SGLang; a decision endpoint counts as busy as
  the llama-server behind it), the call goes to the next instance that has a
  free slot right now. If every instance is busy, it queues on the
  preferred one as before, so work only moves to a slower machine when that
  machine is idle. The busy check happens on the machine running the model
  just before the request is sent (a ~1 ms localhost call); a busy remote
  answers at once, nothing is generated twice. `llmctl node set --spill off`
  makes a machine send its calls by priority only. With `--n-parallel 1`
  (one slot), one running request makes an instance busy.
  A free instance more than twice as slow as the busy one (both evals'
  seconds per item, while current) doesn't take the call (1.37): it queues
  on the busy one, whose turn usually comes long before the slow one would
  finish, and the slow one stays as a fallback if the busy one fails. An
  instance without a current eval speed is spilled to as before. The log
  says `spill: … too slow; queueing on …`, and
  `llmctl_spill_waits_total` counts these.
- **Soonest** (1.53). Instead of priority and spill-over, a call can go to the
  copy that should finish it first: its line, the part of the prompt its engine
  doesn't have cached, the answer, all at the speeds seen in recent replies. A
  long chat then stays on the copy that has it cached, unless the line there
  takes longer than reading it again elsewhere. Copies within half a second or
  10% of each other, both free, keep the priority order.
  - A role with several copies (`llmctl set scale`) is routed this way by
    itself. For other calls: `X-Llmctl-Route: soonest`, or `llmctl config route
    soonest` for all that reach this machine's gateway. `X-Llmctl-Route:
    priority` is the way back for one call, `llmctl node set --spill off` for a
    machine's scaled roles.
  - The copies of one model compete. For a role that's all its copies, and a
    chat stays with the model that has been answering it. For a group or label
    the usual order picks the model first. Images and CV models are routed as
    before.
  - A chat is recognised by fingerprints of its messages, made with the cluster
    token; no text is kept or sent. A client that rewrites its history can send
    `X-Llmctl-Session: ID` instead.
  - Replies say why in `X-Llmctl-Why`: `cached`, `free`, `shortest-line` or
    `only` (one copy). `llmctl ps --all` shows where the calls went, and the
    `llmctl_soonest_*` metrics compare what was expected with what happened.
  - `scripts/replay_routing.py` replays a gateway's JSON log against made-up
    copies, to see what a second one would bring.
- **Images** go only to instances that read them (a llama-server with its
  mmproj, or a decision endpoint in front of one); otherwise
  `400 vision_unavailable`.
- **Decision requests** go only to endpoints whose model takes their size
  (questions, choice options, score levels; read from each endpoint's
  `/v1/spec`), so `"model": "decide"` works across models with different
  limits; when none fits, `422 invalid_request`.
- **Health.** The heartbeat is the health check: a node silent for 15 s is
  dropped, a gateway that stops says goodbye and is dropped at once. If the
  registry itself is down, nodes keep the last list for 2 minutes and
  failover covers machines that went away.
- **Token.** Heartbeats and gateway-to-gateway calls carry the cluster token
  (`llmctl registry token` prints it). Without it the registry refuses a node
  and a gateway refuses a forwarded call, so no one can register a fake
  model. Clients need no key unless the gateway asks for one (`gateway auth
  on`). The token travels in plain HTTP: fine on a LAN or Tailscale, not
  across the internet.
- **Versions.** Each heartbeat carries the llmctl version; differing ones
  show as a warning in `llmctl registry` and `llmctl ps --all`, and a node on
  an incompatible cluster protocol is refused with a message saying so.
- In a cluster the gateway stays up with no local models (the machine still
  routes to the others) and comes back with autostart.
- `llmctl registry` shows the nodes, `registry clear` leaves the cluster,
  `registry serve --off` stops hosting it. `node set --advertise URL` sets
  the address others use for this machine when the one the registry sees
  is wrong (NAT, Tailscale).
- `registry set` takes a host (`lab`, port 9000), `host:port`, or a full URL
  for a registry behind a reverse proxy: `https://llmctl.example.net` means
  port 443. Behind a proxy the registry sees the proxy's address, not the
  node's, so for a heartbeat that came through one (see `gateway auth
  --proxy`) it uses the address the node reports on its default route
  instead; a laptop's follows it from network to network.
- **Which address (1.52).** A node also reports its Tailscale address, if it
  has one. After each of its own heartbeats the registry asks every node at
  the address it sees, then at those the node reported (LAN, then Tailscale),
  and uses the first where that node answers, by name. So a laptop is called
  over the LAN at home and over Tailscale away from it, with nothing to set; the
  registry needs Tailscale too. A node that answers nowhere shows `(no
  answer)` in `llmctl registry status`, and calls go to other copies of its
  models without trying it first. `node set --advertise URL` still wins: then
  only that address is used.
- **Away from home.** After each heartbeat a node checks that every other
  node answers, as itself, at the address the registry gave. One that
  doesn't (a laptop on another network can't reach LAN addresses) gets its
  calls through the registry's gateway instead, pinned to the node chosen,
  as an ordinary client call. If that gateway wants an API key
  (`gateway auth on`), give the node one with `llmctl gateway key set`
  (prompts for it), and the clients of its own gateway need none:
  `http://localhost:9000/v1` works at home and away.
- Each gateway port (9000) must be reachable from the other machines, e.g.
  `sudo ufw allow from 192.168.8.0/24 to any port 9000 proto tcp`.

### Sets: models that run together

A set is the models one project needs, started and stopped as one, across
the cluster. It's a list of **roles**: a role is the name clients call, with
the pin that serves it on each node that can (`llmctl pin` first).

```bash
llmctl role put chat ws:aio orin:qwen4-strata   # chat: aio on ws, or the Orin's pin
llmctl role put embed orin:bge-m3 lab:bge-m3
llmctl set new notes chat embed                    # or `llmctl set new notes` to pick
llmctl set start notes                             #   from what runs in the cluster
llmctl set                                      # every set: running, degraded, stopped
llmctl set show notes                              # where each role runs
llmctl set scale notes 2                           # two copies of each role
llmctl set stop notes
```

- **Where a role runs.** `set start` takes the roles that run nowhere yet,
  biggest pin first, and starts each on the first node by priority (ws 0,
  then orin 1, ...) that has a pin for it and the memory: the GPU's free
  memory, or a Jetson's, minus 512 MiB. With several GPUs each is counted on
  its own, and the pin's `--gpu` is kept to. A model that holds much system RAM
  (Qwen4 on Strata) also needs that free, if its pin was made since 1.53
  (`llmctl pin MODEL NAME --replace` records it). It never stops a role's only
  copy to make room: a role that fits nowhere leaves the set *degraded*, and `set start`
  says why (`ws has 3.9 GiB free, needs 22.6 GiB; orin has no pin qs`).
- **Calling a role.** A model that serves a role answers to the role's name
  as one more group, from any node's gateway: clients ask for `chat`,
  wherever it landed. `role:chat` reaches only the role (never a label or
  prefix match, and 404 while it runs nowhere), and a role's OCR or decision
  endpoint answers to it on `/v1/ocr` or `/v1/systemone`.
- **Sharing.** Roles are cluster-wide and unique by name. Two sets that list
  `chat` share one running copy; a role that needs other settings is another
  role. A role's pin that already runs (started by hand, or for another set)
  is used as it is.
- **Several copies.** `llmctl set scale notes 2` keeps two copies of each of the
  set's roles running, `… 2 ocr=1` two of each but one `ocr`, `… 1` goes back.
  - Each copy gets a GPU of its own, on the pins the role has: the best node by
    priority first, spread out over nodes of equal priority. A second copy on
    one machine needs a second GPU there.
  - Clients still call `chat`. A call goes to the copy that should finish it
    first, so a chat stays where it's cached (see "Soonest" under routing).
  - Extra copies come after every role's first, where there's room. With too
    little, the set still runs: `set ls` shows `chat 1/2`, `set show` says why.
    When a role runs nowhere and an extra copy of another takes its room, that
    copy is let go.
  - Sets that share a role share its copies: with `notes` at 2 and `research` at
    1, `chat` runs twice.
- **Stopping.** `set stop` lets the set's roles go. A model stops once no
  running set needs it, after its open requests finish; one you started by
  hand keeps running (`set show` marks it "by hand"), until you hand it to
  the set with `llmctl set own notes`.
- **Keeping them running.** The registry checks the running sets every 5
  seconds:
  - a node that goes away keeps its roles for 2 minutes (a gateway restart
    moves nothing), then they start elsewhere;
  - a role on a worse node goes back to a better one once that node has been
    back a minute and has room, or at once if its pin runs there again. The
    old copy is let go when the new one is ready, after its open requests;
  - a role that fits nowhere is retried every pass; a start that failed on a
    node isn't tried there again for 5 minutes;
  - it waits 30 seconds after the registry itself starts.
  Every start, take-over, let-go and wait is in the registry's `llmctl
  events` (as `role:NAME`).
- **Stopping a set's model by hand** (`llmctl stop` or `pause`) asks whether
  to stop it here (the sets run the role on another node, and not here again
  until its pin is started here or `set start`), to hold the role off in its
  sets until the next `set start`, or to stop the sets. Away from a terminal
  it stops it here, so a script or a GPU queue standing a model aside just
  moves the role, and gets it back when it starts the pin again.
- **Draining a node.** `llmctl node drain` takes a machine out of the sets,
  e.g. to free its GPU for other work: nothing is started there, and each of
  its set models is handed over, started on another node (or taken over
  where its pin runs) and let go here once the new copy is ready. Whatever
  still serves a set there after 2 minutes (`--within`) is stopped anyway,
  even with nowhere else to go; `--now` stops them at once. Models outside
  sets keep running. `llmctl node undrain` lets the sets back, and roles
  return at the registry's next pass if there's room. `llmctl node` and
  `llmctl registry` show a drained node.
- `llmctl ps` shows a SETS column on a machine whose models serve sets.
- The registry keeps the sets (`sets.json` in its state directory) and starts
  models on the nodes through their gateways, with the cluster token; the
  commands work from any node. Design: [docs/sets.md](docs/sets.md).

### Control another machine: `--node`

Any command that manages models runs on another node when you add `--node
NAME`, here in your terminal: its pickers, launch menu and prompts work as
they do on that machine, with its models, engines and remembered choices.

```bash
llmctl run --node orin                     # orin's picker and launch menu
llmctl run inkling-2-mini-ud-q4_k_xl --node orin --no-draft
llmctl ps --node orin
llmctl list -t --node orin                 # orin's models, most recently used first
llmctl stop --node orin                    # orin's picker of running models
llmctl apply serving.yaml --node orin      # the file is sent along
llmctl speedtest --node orin
```

`--node` can go anywhere before `--`, and the node's own name (or `local`) runs
here. Output keeps stdout and stderr apart when you pipe it, so `llmctl ps --json
--node orin | jq` works, and the exit code is the remote command's. Ctrl-C reaches
the command on the node.

**Nothing is allowed until the node says so.** On the machine to be controlled:

```bash
llmctl gateway control on             # accept remote control
llmctl gateway control allow rtx      # from rtx (its gateway and its CLI)
llmctl gateway control                # show the settings
```

A node proves itself with the cluster token and must call from the address
the registry has for it, so another machine with the token can't pass for
rtx. A client that isn't a node (a laptop, a script) uses a control key instead:

```bash
llmctl gateway key add laptop --control    # on the node; prints the key once
LLMCTL_CONTROL_KEY=<key> llmctl ps --node http://192.168.8.115:9000
```

A key made without `--control` can't control anything, and the gateway's LAN
exemption (no key needed from the local network) never applies to control.
Calls from the machine itself (loopback) are always let in once control is on.

What runs remotely: `run` (`start`), `stop`, `ps`, `list`, `chat`,
`speedtest`, `download`, `update`, `sync`, `rm`, `restart`, `pause`, `resume`, `pin`, `unpin`,
`restore`, `logs`, `events`, `apply`, `decide`, `ocr`, `show`, `verify`, `profile`,
`autostart list|status`, `registry status` and `version`. What doesn't: set-up
of the machine (`config`, `gateway`, `registry set|serve|token|clear`, `node`,
`setup`, `import`, `install`, `images`, `cache`, `autostart install|sync`),
and the options that would run any program or write anywhere there (`-X`,
`-E`/`--env`, `--ft`, `--image`, `--allow-tag`, `chat --out`). A serving file
sent with `apply --node` may not have `args`, `env` or `image` in an entry.

The node runs the command as its own `llmctl` and logs each one (`control:
node rtx runs llmctl run …`). Events it writes carry `remote` (`node rtx`,
`key laptop`, `local`) in `llmctl events --json`. A node on llmctl older than
1.17 answers that it has no remote control.

## Production: containers, bundles and serving files

For a server that runs from pinned images, installs models from offline
bundles and is described by a file. Everything here works without network
access. The compatibility promise for these interfaces is in
[docs/compatibility.md](docs/compatibility.md).

### Run a backend in a container

```bash
llmctl images                               # the images this llmctl was tested with
docker pull vllm/vllm-openai@sha256:c291…   # or `llmctl images load FILE` offline
llmctl config runtime vllm docker           # every vllm start from now on
llmctl config runtime llama docker --image ghcr.io/ggml-org/llama.cpp@sha256:…
llmctl run qwen3-8b --runtime docker --gpu 1     # or per launch
llmctl config runtime vllm host             # back to host processes
```

vLLM, SGLang and llama.cpp can run in Docker; host processes stay the
default. What a container start does:

- The image must be pinned by digest (`repo@sha256:…`); `--allow-tag` accepts
  a tag for development. llmctl never pulls: a missing image is an error.
- GPUs come through CDI (`--device nvidia.com/gpu=N`) when the host has CDI
  specs (`nvidia-ctk cdi generate`), else `--gpus`. `--gpu` picks them (see
  [Several GPUs](#several-gpus-in-one-machine)); on the host runtime it sets
  `CUDA_VISIBLE_DEVICES`.
- The model's folder is mounted read-only at `/model`, `MODELS_DIR` at
  `/models`. Files outside `MODELS_DIR` aren't visible in the container.
- The port is published on the bind address only (`llmctl config bind`); the
  engine listens on `0.0.0.0` inside. The container joins the `bridge`
  network unless `config runtime … --network NAME` says otherwise. Docker
  can't publish a port from a container with no network, so block egress on
  the host: a `DOCKER-USER` iptables rule that drops new outbound
  connections from the Docker bridge.
- DNS: `config runtime … --dns IP[,IP]` (or `run --dns`, or `dns:` in a
  serving file) passes `--dns` to `docker run`; the default is Docker's own.
  On a user-defined network without egress, Docker's embedded resolver can
  still answer outside names when it forwards from the host (typically when
  the host's resolver is a local one, such as systemd-resolved), which
  leaves a DNS channel out. `--dns 127.0.0.1` closes it: container names
  still resolve, outside names don't. `run --dns ''` drops a configured list
  for one launch. The setting is kept with the launch, so restarts and
  `restore` keep it.
- It runs as your user, with the offline and telemetry variables set and
  no host compiler: the image brings its own.
- `docker run` stays attached, so `ps`, `logs`, `stop`, `--wait`, `restart`
  and `restore` work as for host processes. `stop` also runs `docker stop`.

The image and its digest are reported in `ps`, in `/v1/models` (the
`llmctl` object's `runtime`, `image`, `image_digest` and `image_id`, per node
too), in the first lines of the model's log, and in the gateway's log when it
starts routing to the model.

### vLLM and Omni on a Jetson Orin

PyPI's torch and vLLM are built against CUDA 13, and JetPack 6's driver stops at
12.6. NVIDIA's `cuda-compat-orin` package runs CUDA 13's user-mode libraries on
that kernel driver, so the wheels work without a reflash, root or any change to
the host's CUDA. `llmctl setup` handles all of it on an Orin with JetPack 6:

```bash
llmctl setup vllm                  # vLLM 0.33 as a uv tool
llmctl setup omni                  # vLLM-Omni 0.32 in ~/.venvs/vllm-omni
llmctl setup vllm --runtime docker # or a vLLM nightly in a container, built on the Orin
```

Each one unpacks the package under `~/.local/share/llm-runner/cuda-compat-orin`
(checked against the SHA256 in `engines.json`), installs the versions tested
there, and ends by running a tensor operation on the GPU, because a torch with no
kernels for a GPU still reports CUDA as available. `llmctl run` then puts those
libraries on `LD_LIBRARY_PATH` for vLLM and Omni only. llama.cpp and everything
else keep the host's CUDA 12.6.

The container route builds `llmctl/vllm-orin:<version>` from the Dockerfile
shipped with llmctl (about 6 minutes; it downloads prebuilt wheels) and pins the
runtime to it by ID. Since 1.28 the image runs a vLLM nightly (commit 09cfb1a6,
from that commit's own wheel index) rather than the host's 0.33, for models only
vLLM main serves, such as Inkling 2's official checkpoint. There's no published image that runs on an Orin. An offline host can use
`--find-links DIR` for the host install, with the wheels and the `.deb` in `DIR`.
Omni has no container runtime.

`nvidia-smi` reports no memory on a Jetson, so llmctl sizes vLLM and Omni from
`/proc/meminfo`, leaving 6 GiB more than elsewhere: the memory is shared with the
system, and CUDA counts less of it as free than `MemAvailable` does.

vLLM's native kernels include `sm_87`, the Orin's architecture, but torch's don't,
so CUDA compiles those from PTX when they first launch. FlashInfer's kernels stay
disabled. Measured on a 64 GB AGX Orin:

| model | result |
|---|---|
| `gemma-4-12b-it-qat-w4a16-ct` (vLLM, 4-bit, Marlin kernels) | 18 t/s decode, about 1,000 t/s prefill; image input works |
| `qwen3-0.6b` (vLLM) | 112 t/s decode, about 12,000 t/s prefill |
| `flux.2-klein-4b` (Omni, 4 steps) | 8.6 s for 1024×1024, 2.9 s for 512×512, on the GPU with no offload; edits work |

Speculative decoding, tool calling and larger models haven't been tried there.

### Images on hosts without a registry

```bash
# where the registry is reachable (needs skopeo):
llmctl images save vllm -o vllm.tar          # or repo@sha256:…
# on the offline host:
llmctl images load vllm.tar --json
llmctl images                                # present, loaded as fba1a5021627
llmctl images --protect                      # tag images prune would delete
```

`docker save` of `repo@sha256:<index>` loses that name: after `docker load`
the image has no tag and no digest, so the pinned ref doesn't resolve. Its
image ID survives, and the registry links the two (index → platform
manifest → config). llmctl runs the pinned ref by that ID:

- `images.json` lists, per platform, the manifest and config digest of each
  image llmctl ships. On Docker's classic store (overlay2) a loaded image's
  ID is its config digest, so a plain `docker load` is enough there.
- `llmctl images load` checks an archive before loading it: against the
  index and manifest that `llmctl images save` put in it
  (`llmctl-image.json`), or, for a plain `docker save` archive, against
  `images.json`. After the load the ID must be the archive's config digest
  (classic store) or the digest of the manifest it carries (containerd
  store, the default on fresh Docker 29 installs). It records the ID, so the
  pinned ref resolves on either store. Use it on containerd-store hosts.
- The pinned ref stays the identity: `ps`, `apply` and the compile-cache
  rule `digest` see the index digest; `image_id` records what ran, and the
  model log says "run by ID". No tag is ever used to find an image.
- An image with no tag (pulled by digest, or loaded) is what `docker image
  prune` deletes. `images load` and `images --protect` tag it
  `llmctl/<repo>:<digest12>` to prevent that.

`llmctl images load --json` prints `{"ok", "ref", "image_id", "tag",
"platform", "config", "manifest", "verified_by", "host_platform"}`; `save
--json` prints `{"ok", "ref", "platform", "config", "manifest", "file",
"size"}`. Exit codes: 3 not a docker save archive or no chain names the
image (or, for `save`, not pinned), 4 a digest doesn't match, 6 docker,
skopeo or the registry unavailable, or (`save`) the image isn't on this host.

### Install a model bundle

A bundle is a directory with an `llmctl-manifest.json` and the files it
lists:

```json
{
  "schema": "llmctl-manifest/1",
  "name": "qwen3.5-9b",
  "model": {"id": "Qwen/Qwen3.5-9B", "revision": "4f1c…", "format": "hf",
            "license": "apache-2.0", "license_file": "LICENSE"},
  "files": [{"path": "config.json", "size": 1534, "sha256": "9b1e…"}, …],
  "caches": [{"kind": "vllm", "path": "cache/vllm", "engine": "vllm",
              "engine_version": "0.29.0", "image": "vllm/vllm-openai@sha256:…",
              "gpu_arch": "sm_89"}]
}
```

```bash
llmctl manifest /fast/ml/models/qwen3.5-9b --license apache-2.0 --revision 4f1c…
llmctl install /media/usb/qwen3.5-9b --name qwen3.5-9b-2026.10.1
llmctl install oci://zot.local:5000/models/qwen3.5-9b@sha256:… --plain-http
llmctl verify qwen3.5-9b-2026.10.1
```

`install` copies only the listed files, hashing each one, into a temporary
folder under `MODELS_DIR`, and renames it into place only when every size
and sha256 matches. Anything else (a changed byte, a missing file, a
symlink) refuses the whole install and leaves nothing behind. An existing
folder is never touched: install versions side by side under `--name`, or
pass `--replace` (refused while that folder is served). `oci://` refs must
be pinned by digest and are pulled with the `oras` CLI.

The installed folder keeps the manifest (`.llmctl-manifest.json`) and a
provenance sidecar (`.llmctl-source.json`: model id, revision, licence, each
file's sha256 and the manifest's own sha256). `llmctl list` shows the
revision and licence; `llmctl verify` re-hashes against the sidecar; `llmctl
update` refuses an installed model. llmctl doesn't check signatures: sign
the manifest bytes, and the per-file hashes cover the rest.

Manifest rules: paths are relative POSIX paths without `..`; `size` is in
bytes and `sha256` is lowercase hex; files under a `caches` path are listed
in `files` like any other; unknown top-level keys are ignored.

With `--json`, `install`, `verify` and `cache export` print one JSON object
on stdout (messages go to stderr) and exit with:

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | anything else |
| 2 | usage error |
| 3 | bad manifest (unreadable, unknown schema, unsafe path, missing key) |
| 4 | checksum or size mismatch, or a listed file missing |
| 5 | name conflict (the folder exists, or `--replace` while it's served) |
| 6 | source unreachable (`oras` missing, or the pull failed) |

### Ship a warm compile cache

vLLM compiles the model with `torch.compile` and Triton on its first start
(17 s for Qwen3-0.6B on a 4090, minutes for big models), and a cold start
leaves less memory for the KV cache. Containers keep these caches per model
under `<state>/cache/<name>/<folder>-<digest>/`, mounted at `/cache`, so the
second start is warm. To ship a warm cache in a bundle:

```bash
llmctl run qwen3.5-9b --runtime docker --wait      # compiles once
llmctl cache export qwen3.5-9b /bundles/qwen3.5-9b --json
llmctl manifest /bundles/qwen3.5-9b --license apache-2.0 …   # lists cache/vllm
```

On the target, the first start of the installed model seeds its cache from
the bundle when the shipped cache's image digest and GPU architecture match
the launch (rule `digest`), and logs `cache: seeded … cache rule: digest`.
The host runtime may also use a cache built with the same vLLM version
(rule `engine_version`, logged as a dev fallback, since it doesn't pin torch
or CUDA). Otherwise the start compiles (`cache rule: none`). Because the
model is mounted at `/model`, a cache built under one folder name hits
under another; for Qwen3-0.6B the warm start took torch.compile from 17.4 s
to 0.2 s and left 0.5 GiB more for the KV cache.

### Serving files: `llmctl apply`

A YAML file says what runs on a host:

```yaml
version: 1
models:
  qwen35-9b:                          # the name clients call
    model: qwen3.5-9b-2026.10.1       # a model key or folder under MODELS_DIR
    group: qwen3.5-9b                 # a route name that stays across versions
    backend: vllm                     # default: from the model's format
    runtime: docker                   # default: `config runtime`
    port: 8101                        # required; ports are pinned
    gpu: 0
    ctx: 32768
    n_parallel: 8
    kv_cache_mem: 6G
    restart: on-failure               # or never; restart_max: 5 (in 10 min)
    args: ["--max-num-batched-tokens", "8192"]
    env: {VLLM_LOGGING_LEVEL: INFO}
  h2o:
    model: h2o-lightning-4b-q8_0      # a llama-server decision model
    port: 8102
    group: [decider, h2o-lightning-4b]  # one name or several
    decide:                           # its decision endpoint, h2o.decide
      port: 8192                      # required
      profile: h2o-lightning-4b       # default: detected from the GGUF
      cache: off                      # or request
      concurrency: 4                  # default: the model's n_parallel
      args: []                        # more `systemone-proxy serve` flags
  scans:
    model: unlimited-ocr-2-q8_0       # an OCR model
    port: 8103
    ocr:                              # its OCR endpoint, scans.ocr
      port: 8193                      # required; also profile, concurrency, args
```

```bash
llmctl apply host.yaml bundles/*.yaml --dry-run   # what would change
llmctl apply host.yaml bundles/*.yaml             # make it so
llmctl apply host.yaml --prune                    # and stop what isn't listed
```

Each entry is started as `llmctl run <model> --name <key> --port <port> …`
would start it, so it's recorded, restarted and restored like any other.
An entry running with the same arguments and runtime is left alone; a
changed one is restarted; a missing one is started. Stops happen before
starts, and each start waits for `/health` (`--no-wait` doesn't). Files
merge: a bundle can ship a one-model fragment next to the host file. The
same model name or port in two places is an error, and every error names
the file and line. `--json` prints the actions; exit 3 means invalid files,
1 that a start failed.

Rolling back is applying the previous version's file: `model` changes, the
name and group don't, and the old version's cache is already warm. On the
4090 that took 38 s for Qwen3-0.6B in a container.

Keys: `model`, `port`, `args`, `env`, and the `run` options `backend`,
`group` (`null` for none), `runtime`, `image`, `allow_tag`, `dns` (a list), `gpu`, `ctx`,
`n_parallel`, `gpu_mem`, `kv_cache_mem`, `kv_quant`, `tool_parser`,
`reasoning_parser`, `trust_remote_code`, `reasoning` (`true`/`false`; leave it
out for the model's default), `sampling`, `embeddings`,
`no_vision`, `no_mmproj_offload`, `draft`, `no_draft`, `spec_type`, `spec_n_max`,
`n_gpu_layers`, `cpu_moe` (a number or `auto`), `kv_unified`, `ctx_checkpoints`, `cache_ram`, `batch_size`,
`ubatch_size`, `restart`, `restart_max`, `owner`, `proxy` (`false`: no
decision or OCR endpoint).

`decide:` starts the entry's decision endpoint (`<name>.decide`) as
`llmctl decide start <name> --port …` would, right after its model, and
`ocr:` its OCR endpoint (`<name>.ocr`). It is
restarted whenever its model is, or when its own keys change; a key left
out accepts whatever runs. `--prune` stops a pruned model's endpoint too.
A decision or OCR model without the key still gets an endpoint (`run` starts
it), on the first free port from 8090.

## Monitoring and operations

What a monitoring stack (Prometheus or VictoriaMetrics, Loki or
VictoriaLogs, an OpenTelemetry collector) reads from a node, and what
happens when a model dies. The names below are covered by
[docs/compatibility.md](docs/compatibility.md).

### Metrics

Every gateway serves Prometheus text format:

| Endpoint | What |
|---|---|
| `GET /metrics` | the gateway's own metrics (below) |
| `GET /metrics/sd` | [HTTP service discovery](https://prometheus.io/docs/prometheus/latest/http_sd/) JSON: one target per local engine, with `__metrics_path__` and `model`, `node`, `backend` labels |
| `GET /metrics/backends/<model>` | that engine's own `/metrics` (vLLM, SGLang, llama-server), with `model`, `node`, `backend` added to every sample |

Gateway metrics, labelled `model`, `node` (where the model ran) and
`backend`:

| Metric | Type |
|---|---|
| `llmctl_requests_total{…,status}` | counter, by HTTP status |
| `llmctl_request_errors_total{…,code}` | counter, by error code (`model_unavailable`, `model_not_found`, `busy`, `stream_aborted`, `client_left`, or the engine's own) |
| `llmctl_request_duration_seconds` | histogram, call to last byte |
| `llmctl_time_to_first_token_seconds` | histogram, streamed calls: call to first event (buckets 0.05…60 s) |
| `llmctl_tokens_total{…,direction="in"\|"out"}` | counter, from the replies' `usage` (streams only with `stream_options.include_usage`; the engines' own counters are under `/metrics/backends`) |
| `llmctl_requests_in_flight`, `llmctl_requests_queued` | gauges: being relayed; waiting for an engine slot |
| `llmctl_spills_total{model,from_node,to_node}`, `llmctl_spill_waits_total{model,node}`, `llmctl_failovers_total{model,from_node,reason}` | counters |
| `llmctl_soonest_calls_total{model,node,why}` | counter, calls routed `soonest` (1.53) by what decided it |
| `llmctl_soonest_cached_tokens_total{model,node,kind}`, `llmctl_soonest_wait_seconds_total{model,node,kind}` | counters, `kind` `expected` or `real`: prompt tokens found cached, time in line |
| `llmctl_node_up{node}` | 1 for nodes in the cluster view, 0 for ones that left |
| `llmctl_instance_state{…,state}` | 1 for each local model's state: `starting`, `ready`, `restarting`, `crashed`, `down` |
| `llmctl_instance_restarts_total{model,node}` | supervisor restarts |
| `llmctl_build_info{version,node}` | 1 |

GPU readings of the machine the gateway runs on, labelled `node`, `gpu`
(the index) and `name`, taken once per scrape. A value the card can't report
is left out. On a Jetson memory is the machine's (used = `MemTotal` −
`MemAvailable`), power is the GPU+SoC rail, and there is no power limit.

| Metric | Type |
|---|---|
| `llmctl_gpu_memory_total_bytes`, `llmctl_gpu_memory_used_bytes` | gauges |
| `llmctl_gpu_utilization_ratio` | gauge, 0..1 |
| `llmctl_gpu_power_watts`, `llmctl_gpu_power_limit_watts` | gauges |
| `llmctl_gpu_temperature_celsius` | gauge |
| `llmctl_gpu_clock_hertz` | gauge, core (SM) clock |
| `llmctl_model_gpu_memory_bytes{model,node,backend}` | gauge, each local model's processes (as in `ps --json`; not on a Jetson or for container runtimes) |

[monitoring/](monitoring/) has a Grafana dashboard for all of these and the
engines' metrics, and the Prometheus scrape jobs for it.

A call is counted by the gateway the client called, not again by a node it
was handed to, so sums over all scraped gateways don't double count.
llama-server runs with `--metrics` (models started before 1.2 get it at
their next restart).

Scrapes follow the API-key rules of `/v1`: open from the local networks,
otherwise they need a key. `llmctl gateway metrics-token` makes a
scrape-only token instead, so the monitoring host holds nothing that can
run a model:

```yaml
# vmagent / Prometheus
scrape_configs:
  - job_name: llmctl
    bearer_token_file: /etc/vmagent/llmctl-token
    static_configs: [{targets: ["ws:9000", "orin:9000"]}]
  - job_name: llmctl-engines
    bearer_token_file: /etc/vmagent/llmctl-token
    http_sd_configs:
      - url: http://ws:9000/metrics/sd
        bearer_token_file: /etc/vmagent/llmctl-token
      - url: http://orin:9000/metrics/sd
        bearer_token_file: /etc/vmagent/llmctl-token
```

### When a model dies

The gateway supervises the models in the autostart manifest that it has
seen ready. One that crashes is restarted from its launch spec after 2, 4,
8 … s (capped at 60 s); after 5 restarts within 10 minutes it's left down
as `crashed`, and 10 minutes ready resets the count. `run --restart never`
leaves it down at once, `--restart-max N` changes the limit, and serving
files take `restart:` and `restart_max:`. `llmctl stop` takes a model out
of the manifest first, so a stop is never mistaken for a crash, and a
model that dies before it was ever ready (a failed load) isn't restarted:
it gets a `start_failed` event naming its log.

A planned restart is not a crash either. When `llmctl apply` restarts a
model (new files, new flags), it holds the model first: the supervisor
leaves it alone, and the model is supervised again once the new instance
is ready. Callers never see it vanish, because the gateway answers 503
until the new instance is ready.

What clients see:

- A call for a configured model that is down gets **503
  `model_unavailable`** with `Retry-After`, in the OpenAI error format.
  Other nodes' instances of the model are tried first. The same goes for
  a model that `apply` is restarting (`Retry-After: 30`) and one whose
  engine is still loading (`Retry-After: 10`), never a 404 in between.
- A stream whose engine dies ends with one last SSE event,
  `data: {"error": {"code": "model_unavailable", …}}`, and a clean end
  of the response, instead of a cut connection.

`llmctl ps` shows each model's STATE and RESTARTS (`--json` for scripts),
including down models the gateway is restarting; `/v1/models` lists down
models with `status: restarting` or `crashed`. Every model that was started
and not stopped has a row, running or not: one that isn't being restarted
(the gateway is off, the machine booted without `restore`, its start failed,
or it died in the 2 s since the supervisor last looked) shows STATE `down`.
So a model missing from `ps` was stopped.

Programs that start models read `llmctl run MODEL --json` (with `--wait` to
block until it answers) instead of its messages. It prints one JSON object
on stdout, and everything else on stderr:

```json
{"name": "qwen3-8b", "pid": 41210, "port": 8101, "backend": "vllm",
 "started_at": 1795467340.5, "group": "qwen3-8b", "owner": "gpuq-12 A3",
 "model_path": "/models/qwen3-8b", "runtime": null,
 "log": "~/.local/state/llm-runner/logs/qwen3-8b-8101-1795467340.log",
 "ready": true, "error": null}
```

The keys are those of `ps --json` (without the supervisor's), plus `log`
and `ready`: `true` once it answers, `null` without `--wait`, and `false`
when the wait failed. Then `error` says why, and the exit code is 1. A
command-line mistake exits 2 with no JSON. To follow the model after that,
read `ps --json`, not llmctl's state files.

When several people or agent sessions share a machine, tag who started what:
`llmctl run MODEL --owner A1` (or `LLMCTL_OWNER=A1` in that session's
environment, or `owner:` in a serving file). The tag shows in `llmctl ps`
(OWNER), in `llmctl events` and their `owner` key, and in the `llmctl`
block of `/v1/models`. Restarts, `restore` and the supervisor keep it, and
a decision endpoint takes its model's. It's only a label: it grants
nothing, and a different tag is no reason for `apply` to restart a model.

`llmctl events [-f] [--json]` lists what happened to models, one JSON line
each in `<state>/events.jsonl`:

| event | when | by |
|---|---|---|
| `started` | a model was launched (pid, port, log) | `run`, `apply` |
| `ready` | it answered `/health` | `run --wait`, `apply --wait`, `supervisor` |
| `start_failed` | it exited, or wasn't ready in time, before it was ever ready (log) | `run --wait`, `apply --wait`, `supervisor` |
| `stopped` | it was stopped on purpose (`apply` gives the reason) | `stop`, `apply` |
| `requests_cut` | the gateway ended requests to it because it was being stopped (`requests`: how many) | gateway |
| `restarting`, `restarted`, `restart_failed`, `crashed`, `starting`, `forgotten` | crash handling | `supervisor` |

Each line has `ts`, `model`, `event` and `detail`, plus `pid`, `port`,
`by`, `reason` and `log` when they apply. `llmctl logs NAME` shows the last
log of a model that isn't running, such as one that failed to start. `scripts/chaos-test.py MODEL` kills a model mid-stream and
checks the error arrives within 10 s and the model serves again within
120 s.

### Logs, request ids and traces

```bash
llmctl config gateway-log json                 # one JSON object per line
llmctl config gateway-otlp http://lab:4318     # export spans (off by default)
llmctl gateway restart                         # both take effect at a restart
```

Straight to [Phoenix](https://phoenix.arize.com), which takes OTLP protobuf
only, with a Phoenix project per API key:

```bash
llmctl config gateway-otlp http://lab:6006 --protocol protobuf \
    --header "Authorization=Bearer <phoenix api key>"   # when Phoenix has auth on
llmctl config gateway-otlp-project helpdesk my-app   # calls with key "helpdesk"
llmctl config gateway-otlp-project '*' none                # export no other call
llmctl gateway restart
```

A project per key needs the client to send its key (`llmctl gateway key add
helpdesk`), even from the LAN where the gateway doesn't ask for one.

- JSON lines have `ts`, `level`, `node`, `event` and `msg`. Each call
  logs `event: "request"` with `request_id`, `trace_id`, `method`, `path`,
  `model`, `backend`, `served_by`, `status`, `code`, `duration_ms`,
  `ttft_ms`, `tokens_in`, `tokens_out`, `bytes_out` and `client`; since 1.53
  also `tokens_cached` and `why` (for calls routed `soonest`).
  Supervisor, failover, spill, relay and cluster events have their own
  `event`. Health checks and scrapes aren't logged.
- No prompt or reply text is logged, in any mode. The engines don't log
  prompts either: llmctl never passes vLLM's `--enable-log-requests`,
  SGLang's `--log-requests` or llama-server's `--verbose`.
- `X-Request-Id` from the client is kept (up to 128 visible characters),
  otherwise one is made. It goes to the engine and comes back on every
  reply, errors included.
- The gateway continues the client's W3C `traceparent` (or starts a trace),
  and sends each engine a `traceparent` for its upstream attempt. With an
  OTLP endpoint it exports a server span per call and a client span per
  attempt, from a background queue that drops spans rather than slowing
  calls. Failover attempts, `/v1/systemone` and `/v1/embeddings` are
  covered the same way; `tracestate` passes through. vLLM exports its own
  spans when started with `args: ["--otlp-traces-endpoint",
  "http://lab:4317"]`; the pinned image includes the OpenTelemetry SDK.
- Spans carry metadata only, never prompts, replies, tool calls, decision
  state or questions, or embedding inputs. Resource: `service.name`
  (`llmctl-gateway`), `service.version`, `host.name`, and with a project
  `openinference.project.name`. The server span (`POST /v1/...`):
  `http.request.method`, `url.path` (no query), `llmctl.request_id`,
  `llmctl.node`, `llmctl.key_name` (the API key's name, when projects are
  set), `http.response.status_code`, `error.type`, `llmctl.model`,
  `llmctl.backend`, `llmctl.served_by`, `llmctl.ttft_ms`,
  `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`,
  `llmctl.failovers`, and from llama-server's `timings`
  `llmctl.prefill_ms`, `llmctl.prefill_tokens`, `llmctl.cached_tokens`,
  `llmctl.decode_ms`, `llmctl.decode_tokens_per_s`. Each attempt span
  (`upstream <model>`): `llmctl.model`, `llmctl.node`, `server.address`,
  `server.port`, `http.response.status_code`, `error.type`.
- `LLM_RUNNER_GATEWAY_LOG`, `LLM_RUNNER_GATEWAY_OTLP`,
  `LLM_RUNNER_GATEWAY_OTLP_PROTOCOL` and `LLM_RUNNER_GATEWAY_OTLP_HEADERS`
  (`Name=value,Name2=value2`) override the settings.

## Configuration

### `MODELS_DIR` resolution order

1. `$LLM_RUNNER_MODELS_DIR` if set (e.g. `/fast/ml/models`).
2. The persisted `models_dir` from `llmctl config models-dir <path>` (see below).
3. `<repo>/models/` if it already exists (developer convenience).
4. `$XDG_DATA_HOME/llm-runner/models` (default `~/.local/share/llm-runner/models`).

### Persisting the models dir with `llmctl config`

Save a models directory so you don't have to export `LLM_RUNNER_MODELS_DIR`
every session:

```bash
llmctl config models-dir /fast/ml/models          # persist it
llmctl config models-dir /fast/ml/models --create # ... creating it if missing
llmctl config models-dir                          # print the stored value
llmctl config show                                # config file + effective dir
```

Settings are written to `$XDG_CONFIG_HOME/llm-runner/config.json` (default
`~/.config/llm-runner/config.json`); override the location with
`$LLM_RUNNER_CONFIG_DIR`. The `$LLM_RUNNER_MODELS_DIR` env var, if set, still
takes precedence over the persisted value.

Other persisted settings:

| Command | Setting |
|---|---|
| `llmctl config vllm-bin <path>` (`--clear`) | The `vllm` CLI; `$LLM_RUNNER_VLLM_BIN` overrides it (see the vllm/sglang install section). |
| `llmctl config sglang-bin <path>` (`--clear`) | The `sglang` CLI; `$LLM_RUNNER_SGLANG_BIN` overrides it. |
| `llmctl config gateway PORT` (`--off`) | The gateway port, default 9000. |
| `llmctl config bind HOST` (`--reset`) | The address the gateway and models listen on, default `0.0.0.0`. |
| `llmctl config route soonest\|default` | How this machine's gateway chooses between copies of a model (1.53). |
| `llmctl config offline on\|off` | Offline mode (below); `$LLM_RUNNER_OFFLINE` overrides it. |
| `llmctl gateway auth`, `gateway key` | API keys (see the gateway section). |
| `llmctl node set`, `registry set` | Cluster membership (see the registry section). |

`llmctl config show` prints them all, with secrets masked.

### Offline hosts and telemetry

Every backend starts with telemetry off (`VLLM_NO_USAGE_STATS`,
`VLLM_DO_NOT_TRACK`, `DO_NOT_TRACK`, `HF_HUB_DISABLE_TELEMETRY`); `-E` can
still override them. On an air-gapped host, `llmctl config offline on` (or
`LLM_RUNNER_OFFLINE=1`) makes `download` and `update` refuse, and starts
backends with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so they load
from disk or fail instead of trying the network. `llmctl sync` still copies
models from your other machines.

### State and logs

State (`running.json` + per-instance logs) is resolved in this order:

1. `$LLM_RUNNER_STATE_DIR` if set.
2. `<repo>/.state/` if it already exists (handy when developing in-repo).
3. `$XDG_STATE_HOME/llm-runner` (default `~/.local/state/llm-runner`).

Contents:

- `running.json` — registry of active PIDs (reconciled on every `ps`/`stop`).
- `autostart.json` — manifest of models to bring back via `llmctl restore`
  (survives reboots; updated on `run`/`stop`).
- `logs/` — per-instance log files, named `<key>-<port>-<timestamp>.log`.
- `cache/` — per-model compile caches for container (and bundle) starts.

Wipe state if it ever desyncs from reality:

```bash
rm -rf ~/.local/state/llm-runner
```
