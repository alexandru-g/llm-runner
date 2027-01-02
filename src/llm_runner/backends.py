"""Serving backends: how to find each server binary and build its argv.

Nine backends are supported:

``llama``
    llama.cpp's ``llama-server`` serving a single GGUF. The argv builder for
    it lives in ``cli._build_llama_cmd`` (it predates this module and carries
    a lot of tuning history in its comments).

``vllm``
    ``vllm serve`` on a Hugging Face-format checkpoint directory (safetensors
    + ``config.json``). vLLM is a Python package with its own CUDA torch, so
    it lives in its own venv — ``uv tool install vllm`` — which
    :func:`find_engine` finds; the location can be pinned with ``llmctl
    config vllm-bin`` or ``$LLM_RUNNER_VLLM_BIN``.

``sglang``
    ``sglang serve`` on the same checkpoint directories, installed and found
    the same way (``uv tool install sglang``, ``llmctl config sglang-bin``,
    ``$LLM_RUNNER_SGLANG_BIN``). Never picked automatically: a checkpoint
    runs on it with ``--backend sglang``.

``decider``
    Mapika/decider's ``decider.serve`` (uvicorn) on a decider checkpoint
    directory — an HF checkpoint that also carries ``decider_config.json``.
    It speaks the Jev wire (``POST /v1/systemone``: typed questions in,
    probabilities out; no text generation). The package lives in its own
    clone + venv; point llmctl at it with ``llmctl config decider-dir`` or
    ``$LLM_RUNNER_DECIDER_DIR``. The default launch profile is sized for a
    GPU shared with a llama-server (graphs ≤ 8 × 1024 tokens, batch ≤ 8,
    fp8 linears, raw model temperature) — see :func:`build_decider_cmd`.

``omni``
    vLLM-Omni's ``vllm serve --omni`` on a diffusers pipeline directory
    (``model_index.json`` + one subfolder per component, e.g. FLUX.1), which
    answers ``POST /v1/images/generations``. vLLM-Omni is a plugin for a
    matching vLLM release and its CLI is ``vllm`` too, so it gets a venv of
    its own (``~/.venvs/vllm-omni``) rather than sharing the ``vllm`` tool;
    ``vllm`` on PATH is never taken for it. Pin another location with
    ``llmctl config omni-bin`` or ``$LLM_RUNNER_OMNI_BIN``.

``onnx``
    ONNX Runtime on a computer-vision model folder (:mod:`llm_runner.cv`),
    behind Triton's HTTP API (KServe v2), CUDA or CPU. The server is
    llmctl's own ``onnx_server.py``, run by the Python of an ONNX Runtime
    venv (``~/.venvs/onnxruntime``, or ``llmctl config onnx-bin``).

``triton``
    NVIDIA Triton Inference Server on the same folders, always in a
    container: TensorRT on a GPU (the engine built on the host and cached),
    ONNX Runtime on a host without one.

``litert``
    Google's LiteRT-LM on a ``.litertlm`` file, behind its OpenAI API. On an
    NVIDIA RTX GPU it runs through TensorRT-RTX (LiteRT-LM's ``npu``
    backend). The server is llmctl's ``litert_server.py`` (``litert-lm
    serve``'s handlers, the model loaded before the port opens, one request
    at a time), run by the Python of a LiteRT-LM venv: ``uv tool install
    litert-lm-nightly --with ai-edge-litert-sdk-nvidia-nightly``, or
    ``llmctl config litert-bin``. Host only, never picked for a GGUF.

``strata``
    The Strata engine (JetBrains' fork by default, ``engines.json``) on a
    Qwen4-35B-A3B or Inkling-2-Mini GGUF: an adaptive expert cache on the
    GPU, the engram streamed from disk, and DFlash2 drafting. The server is
    the release's ``server/strata_server.py`` run by its own bundled Python;
    it prepares a Qwen4 GGUF once (a trunk and a repacked copy of the
    experts, in ``llmctl config strata-cache``) and loads before it
    listens. Installed by ``llmctl setup strata``; NVIDIA GPUs from Turing
    on, not a Jetson Orin (no sm_87 build). Only when asked for.
"""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from llm_runner import config

LLAMA = "llama"
VLLM = "vllm"
SGLANG = "sglang"
DECIDER = "decider"
OMNI = "omni"
ONNX = "onnx"
TRITON = "triton"
LITERT = "litert"
STRATA = "strata"
# Not model servers: the proxies (packages/model-proxy) that start with a
# model of their kind and sit in front of it, with one API for every model of
# that kind. See PROXIES.
DECIDE = "decide"
OCR = "ocr"
# Not a model server either: the `llmctl gateway` router that puts every
# running model behind one port. Started with the first model.
GATEWAY = "gateway"
BACKENDS = (LLAMA, VLLM, SGLANG, DECIDER, OMNI, ONNX, TRITON, LITERT, STRATA)
# Engines that serve a Hugging Face checkpoint dir behind an OpenAI /v1 API.
# They take the same llmctl options and are interchangeable for a model.
HF_ENGINES = (VLLM, SGLANG)
# Python-packaged engines found by find_engine (and `llmctl config <x>-bin`).
PY_ENGINES = (*HF_ENGINES, OMNI)
# Computer-vision backends: Triton's HTTP API on a CV model folder (cv.py).
CV_BACKENDS = (ONNX, TRITON)
# Engines whose binary `llmctl config <x>-bin` pins.
BIN_ENGINES = (*PY_ENGINES, ONNX, LITERT, STRATA)
# LiteRT-LM's model files.
LITERT_SUFFIX = ".litertlm"


# Set for every process llmctl starts. vLLM sends usage stats home unless told
# not to; huggingface_hub (in vLLM and decider) reports telemetry the same way.
NO_TELEMETRY_ENV = {
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "DO_NOT_TRACK": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
# Added in offline mode: load models from disk only, never ask the hub.
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


# SGLang's /health generates a token by default and answers after ~1 s, the
# gateway's whole probe timeout, so models flapped to "down". Off, it is a
# cheap readiness check (503 while starting) like llama-server's and vLLM's.
SGLANG_ENV = {"SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0"}


def launch_env(offline: bool, backend: str | None = None) -> dict[str, str]:
    """The environment llmctl sets for ``backend`` (``-E`` still wins): no
    telemetry, offline mode, for vllm/sglang the CUDA toolchain their kernel
    JIT compiles with (:func:`toolchain_env`), and what vLLM needs on an Orin
    or with a cache folder it can't write."""
    return {**NO_TELEMETRY_ENV, **(OFFLINE_ENV if offline else {}),
            **(toolchain_env() if backend in PY_ENGINES else {}),
            **(_orin_compat_env() if backend in PY_ENGINES else {}),
            **(_vllm_cache_env() if backend in (VLLM, OMNI) else {}),
            **(SGLANG_ENV if backend == SGLANG else {})}


def _orin_compat_env() -> dict[str, str]:
    """CUDA 13's user-mode libraries first, where ``llmctl setup`` put them."""
    compat = orin_compat_dir() if is_orin_jetpack6() else None
    if compat is None:
        return {}
    inherited = os.environ.get("LD_LIBRARY_PATH")
    return {"LD_LIBRARY_PATH": f"{compat}:{inherited}" if inherited else str(compat)}


def _vllm_cache_env() -> dict[str, str]:
    """A cache folder of its own when vLLM's default exists but can't be written
    (left by a run as root): vLLM would stop at its first compile otherwise."""
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    default = root / "vllm"
    if not default.exists() or os.access(default, os.W_OK):
        return {}
    return {"VLLM_CACHE_ROOT": str(root / "llm-runner" / "vllm")}


def with_bind_host(cmd: list[str], backend: str, host: str) -> list[str]:
    """``cmd`` set to listen on ``host``. A recorded command keeps the address
    it was launched with, so replaying one (restore, restart) rewrites it to
    the current ``llmctl config bind``."""
    cmd = list(cmd)
    if "--host" in cmd[:-1]:
        cmd[cmd.index("--host") + 1] = host
    elif "--http-address" in cmd[:-1]:          # tritonserver
        cmd[cmd.index("--http-address") + 1] = host
    elif backend in (*PROXIES, GATEWAY):
        # Recorded before llmctl passed --host; both default to 0.0.0.0.
        cmd += ["--host", host]
    if backend in PROXIES:
        cmd = with_installed_proxy(cmd, backend)
        if "--backend" in cmd[:-1]:
            # The model behind it moved to the same address.
            i = cmd.index("--backend") + 1
            port = urlsplit(cmd[i]).port
            if port is not None:
                cmd[i] = config.local_url(port, bind=host)
    return cmd


def with_installed_proxy(cmd: list[str], backend: str) -> list[str]:
    """A proxy's recorded ``cmd`` on the CLI installed now: an install can
    move it (the package was renamed)."""
    found = find_proxy(backend) if backend in PROXIES else None
    return [found, *cmd[1:]] if found else list(cmd)


# ---------------------------------------------------------------- binaries --

def find_llama_server() -> str | None:
    return shutil.which("llama-server")


# $LLM_RUNNER_<X>_BIN overrides discovery of each Python-packaged engine.
_BIN_ENV = {VLLM: "LLM_RUNNER_VLLM_BIN", SGLANG: "LLM_RUNNER_SGLANG_BIN",
            OMNI: "LLM_RUNNER_OMNI_BIN", ONNX: "LLM_RUNNER_ONNX_BIN",
            LITERT: "LLM_RUNNER_LITERT_BIN", STRATA: "LLM_RUNNER_STRATA_BIN"}
# (venv / uv tool name, executable) where they differ from the backend name.
# vLLM-Omni's CLI is `vllm` from a venv that also holds vllm-omni; the onnx
# backend runs llmctl's server with the Python of an onnxruntime venv, and the
# litert backend its own with the Python of LiteRT-LM's (uv tool) venv.
_ENGINE_DIST = {OMNI: ("vllm-omni", "vllm"), ONNX: ("onnxruntime", "python"),
                LITERT: ("litert-lm-nightly", "python")}


def bin_env_var(backend: str) -> str:
    return _BIN_ENV[backend]


def _uv_tool_dir() -> Path:
    """Where ``uv tool install`` puts each tool's venv."""
    env = os.environ.get("UV_TOOL_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share") / "uv" / "tools"


def find_engine(backend: str) -> str | None:
    """Locate the ``vllm`` / ``sglang`` CLI, or vLLM-Omni's ``vllm``.

    Order: ``$LLM_RUNNER_<X>_BIN`` → ``config.json`` ``<x>_bin`` → PATH → the
    venv ``uv tool install <x>`` made → a venv at ``~/.venvs/<x>``,
    ``~/venvs/<x>`` or ``~/<x>/.venv``. Returns an absolute path (or None)
    so the recorded launch argv keeps working from a systemd unit whose PATH
    lacks ``~/.local/bin``. For omni, ``<x>`` is ``vllm-omni`` and PATH is
    skipped: the ``vllm`` there is plain vLLM. For onnx it is the ``python``
    of a venv named ``onnxruntime``.
    """
    env = os.environ.get(_BIN_ENV[backend])
    if env:
        p = Path(env).expanduser()
        return str(p) if p.is_file() else None

    configured = config.get_engine_bin(backend)
    if configured and configured.is_file():
        return str(configured)

    if backend == STRATA:
        # The newest install there: the original Strata (scripts/build-strata.sh)
        # before a release of JetBrains' fork (`llmctl setup strata`).
        from llm_runner import strata_builds
        found = [c for c in sorted(strata_home().glob("*/" + STRATA_SERVER), reverse=True)
                 if c.is_file() and (c.parent.parent / STRATA_PYTHON).is_file()]
        found.sort(key=lambda c: not strata_builds.is_original(c))
        return str(found[0]) if found else None

    dist, exe = _ENGINE_DIST.get(backend, (backend, backend))
    if backend not in _ENGINE_DIST:
        on_path = shutil.which(exe)
        if on_path:
            return str(Path(on_path).absolute())

    home = Path.home()
    for c in (_uv_tool_dir() / dist / "bin" / exe,
              home / ".venvs" / dist / "bin" / exe,
              home / "venvs" / dist / "bin" / exe,
              home / dist / ".venv" / "bin" / exe):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def find_decider_dir() -> Path | None:
    """The decider clone: ``$LLM_RUNNER_DECIDER_DIR`` → config ``decider_dir``.
    A dir counts when it holds the package (``decider/serve.py``)."""
    env = os.environ.get("LLM_RUNNER_DECIDER_DIR")
    if env:
        p = Path(env).expanduser()
        return p if (p / "decider" / "serve.py").is_file() else None
    from llm_runner import config
    configured = config.get_decider_dir()
    if configured and (configured / "decider" / "serve.py").is_file():
        return configured
    return None


def find_decider() -> str | None:
    """``uvicorn`` inside the decider clone's venv (``.venv*/bin/uvicorn``);
    it is what ``scripts/serve.sh`` upstream execs. Absolute, like vllm."""
    root = find_decider_dir()
    if root is None:
        return None
    for venv in sorted(root.glob(".venv*")):
        bin_ = venv / "bin" / "uvicorn"
        if bin_.is_file() and os.access(bin_, os.X_OK):
            return str(bin_.resolve())
    return None


@dataclass(frozen=True)
class Proxy:
    """A kind of proxy. Its instance is named ``<model>.<backend>``."""
    backend: str
    command: str                    # its CLI, from packages/model-proxy
    path: str                       # the API it answers
    what: str                       # in messages
    engines: tuple[str, ...]        # the backends it can sit in front of

    @property
    def suffix(self) -> str:
        return f".{self.backend}"


PROXIES = {
    DECIDE: Proxy(DECIDE, "systemone-proxy", "/v1/systemone", "decision endpoint", (LLAMA,)),
    OCR: Proxy(OCR, "ocr-proxy", "/v1/ocr", "OCR endpoint", (LLAMA, VLLM, SGLANG)),
}


def find_proxy(backend: str) -> str | None:
    """A proxy's CLI (packages/model-proxy in this repo): its variable
    (``$LLM_RUNNER_SYSTEMONE_PROXY``, ``$LLM_RUNNER_OCR_PROXY``) → PATH → the
    package's own ``.venv`` in a source checkout. Absolute, so systemd
    restores find it."""
    command = PROXIES[backend].command
    env = os.environ.get("LLM_RUNNER_" + command.upper().replace("-", "_"))
    if env:
        p = Path(env).expanduser()
        return str(p.resolve()) if p.is_file() else None
    on_path = shutil.which(command)
    if on_path:
        return str(Path(on_path).resolve())
    local = Path(__file__).resolve().parents[2] / "packages" / "model-proxy" / ".venv" / "bin" / command
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return None


# A Strata release, unpacked: the server script and the Python it brings.
STRATA_SERVER = "server/strata_server.py"
STRATA_PYTHON = "python/bin/python3"
# Engines that size themselves to the memory they find free when they start
# (Strata's expert cache): what loads beside one meanwhile takes its room.
FILLS_MEMORY = (STRATA,)
# The GGUF architectures Strata's server serves.
STRATA_ARCHS = {"qwen4": ("qwen4", "qwen4exp", "qwen4_moe", "qwen4exp_q4_lite"),
                "inkling": ("inkling2", "inkling2_loop")}


def strata_home() -> Path:
    """Where `llmctl setup strata` unpacks releases (one folder per tag)."""
    from llm_runner import config
    return config.get_path_setting("strata_home") or (
        Path.home() / ".local" / "share" / "llm-runner" / "strata")


def strata_root(server_script: str | Path) -> Path:
    """The release folder a ``server/strata_server.py`` belongs to."""
    return Path(server_script).resolve().parent.parent


def strata_family(model_path: Path) -> str | None:
    """``qwen4`` or ``inkling`` for a GGUF Strata serves, else None."""
    if model_path.suffix != ".gguf" or not model_path.is_file():
        return None
    arch = gguf_metadata(model_path, lambda k: k == "general.architecture").get(
        "general.architecture")
    return next((fam for fam, archs in STRATA_ARCHS.items() if arch in archs), None)


def strata_version(server_script: str | Path) -> str | None:
    """``<engine version> (<build id>)`` from the release's build-info.json."""
    try:
        info = json.loads((strata_root(server_script) / "build-info.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    build = info.get("build_id") or info.get("version")
    return f"{info.get('engine_version') or '?'} ({build})" if build else info.get(
        "engine_version")


def strata_drafter(model_path: Path) -> Path | None:
    """A DFlash2 drafter kept with a Qwen4 GGUF: ``.dflash2/`` beside it (a
    Hugging Face folder with model.safetensors and config.json, or a packed
    ``*.pack``). Hidden, so model discovery doesn't list it as a model.

    Else the one elsewhere in the same model folder, as the GGUF can lie right
    in it or in its ``gguf/``: ``<model>/.dflash2`` or ``<model>/gguf/.dflash2``."""
    here = model_path.parent
    other = here.parent if here.name == "gguf" else here / "gguf"
    for d in (here / ".dflash2", other / ".dflash2"):
        if (d / "model.safetensors").is_file() and (d / "config.json").is_file():
            return d
        packs = sorted(d.glob("*.pack")) if d.is_dir() else []
        if packs:
            return packs[0]
    return None


_STRATA_SHARD1 = re.compile(r"-00001-of-00002\.gguf$", re.IGNORECASE)
_STRATA_MMPROJ = ("mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf")


def _strata_stamp(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    st = path.stat()
    return {"name": path.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def strata_unblock_prepare(model_path: str | Path, cache: Path, vision: bool) -> bool:
    """Let Strata prepare a Qwen4 GGUF again when its cached bundle is out of date.

    Strata's --auto-prepare redoes a bundle whose stamp (.strata-source.json:
    the two GGUF files and the projector, by name, size and mtime) no longer
    matches, but its preparation then refuses to write over the bundle's
    ple.gguf, a symlink to the GGUF it would read (release 0385cd90c). A new
    download or a switch of --no-vision would leave the model unable to start.
    This removes that symlink, and only that, when the stamp is out of date;
    the preparation makes it again. True when it did."""
    shard1 = Path(model_path).resolve()
    if not _STRATA_SHARD1.search(shard1.name):
        return False                       # a one-file GGUF: no PLE beside it to link
    stem = _STRATA_SHARD1.sub("", shard1.name)
    link = cache.resolve() / stem / "ple.gguf"
    if not link.is_symlink():
        return False
    ple = shard1.with_name(_STRATA_SHARD1.sub("-00002-of-00002.gguf", shard1.name))
    mmproj = None
    if vision:
        mmproj = next((d / n for d in (shard1.parent, shard1.parent.parent)
                       for n in _STRATA_MMPROJ if (d / n).is_file()), None)
    expected = {"schema": 1, "shard1": _strata_stamp(shard1),
                "ple": _strata_stamp(ple.resolve() if ple.is_file() else None),
                "mmproj": _strata_stamp(mmproj.resolve() if mmproj else None)}
    try:
        recorded = json.loads((link.parent / ".strata-source.json").read_text())
    except (OSError, ValueError):
        recorded = None
    if recorded == expected:
        return False
    link.unlink()
    return True


def strata_script(cmd) -> str | None:
    """The server script in a Strata launch's command."""
    return next((str(a) for a in cmd if str(a).endswith("strata_server.py")), None)


def strata_build(cmd) -> str | None:
    """The build id of the Strata release a launch command runs (``0385cd90c``)."""
    script = strata_script(cmd)
    if not script:
        return None
    try:
        info = json.loads((Path(script).parent.parent / "build-info.json").read_text())
    except (OSError, ValueError):
        return None
    return str(info.get("build_id") or "") or None


def strata_has_vision(model_path: str | Path, cmd) -> bool:
    """Strata reads images with the projector beside the GGUF (mmproj-*.gguf),
    unless started with --no-vision."""
    return "--no-vision" not in list(cmd) and any(
        Path(model_path).parent.glob("mmproj*.gguf"))


def litert_server_script() -> str:
    """llmctl's wrapper around ``litert-lm serve`` for the litert backend, run
    by the LiteRT-LM venv's Python (it imports nothing from llmctl)."""
    return str(Path(__file__).resolve().with_name("litert_server.py"))


def onnx_server_script() -> str:
    """llmctl's KServe v2 server for the onnx backend, run by the
    onnxruntime venv's Python (it imports nothing from llmctl)."""
    return str(Path(__file__).resolve().with_name("onnx_server.py"))


def find(backend: str) -> str | None:
    if backend == TRITON:
        # Triton runs in a container only; what it needs is docker.
        return shutil.which("docker")
    if backend == LLAMA:
        return find_llama_server()
    if backend == DECIDER:
        return find_decider()
    if backend in PROXIES:
        return find_proxy(backend)
    if backend == GATEWAY:
        return sys.executable    # it is llmctl itself (python -m llm_runner)
    return find_engine(backend)


def missing_hint(backend: str) -> str:
    if backend == LLAMA:
        return ("`llama-server` binary not found on PATH. Install llama.cpp "
                "(https://github.com/ggml-org/llama.cpp) and ensure llama-server "
                "is on PATH.")
    if backend in PROXIES:
        command = PROXIES[backend].command
        return (f"`{command}` not found. Install it from this repo with "
                "`uv tool install ./packages/model-proxy` (re-run ./install.sh), "
                f"or point at it with $LLM_RUNNER_{command.upper().replace('-', '_')}.")
    if backend == DECIDER:
        return ("decider clone not found. `git clone https://github.com/Mapika/decider`, "
                "create its venv (`uv venv --python 3.12 .venv312 && uv pip install "
                "-p .venv312/bin/python -e \".[serve]\"`) and point llmctl at it with "
                "`llmctl config decider-dir /path/to/decider` (or $LLM_RUNNER_DECIDER_DIR).")
    if backend == ONNX:
        return ("ONNX Runtime not found. It gets a venv of its own: `uv venv --python 3.12 "
                "~/.venvs/onnxruntime && uv pip install -p ~/.venvs/onnxruntime "
                "onnxruntime-gpu numpy` (plain `onnxruntime` for CPU only; on a Jetson, the "
                "onnxruntime-gpu wheel for its JetPack), or point at another venv's python "
                "with `llmctl config onnx-bin /path/to/venv/bin/python` (or "
                "$LLM_RUNNER_ONNX_BIN).")
    if backend == TRITON:
        return ("The triton backend runs in Docker; install the docker CLI.")
    if backend == STRATA:
        return ("Strata not found. `llmctl setup strata` downloads the release llmctl was "
                "tested with (JetBrains' fork) and unpacks it; or point at an unpacked "
                "release's server script with `llmctl config strata-bin "
                "/path/to/release/server/strata_server.py` (or $LLM_RUNNER_STRATA_BIN).")
    if backend == LITERT:
        return ("LiteRT-LM not found. Install it as a uv tool with NVIDIA's TensorRT-RTX "
                "plugin: `uv tool install --prerelease allow litert-lm-nightly --with "
                "ai-edge-litert-sdk-nvidia-nightly` (llmctl finds its venv's python), or "
                "point at another venv's python with `llmctl config litert-bin "
                "/path/to/venv/bin/python` (or $LLM_RUNNER_LITERT_BIN).")
    if backend == OMNI:
        return ("vLLM-Omni not found. It needs a venv of its own with the matching vLLM "
                "release: `uv venv --python 3.12 ~/.venvs/vllm-omni && uv pip install "
                "-p ~/.venvs/vllm-omni --torch-backend auto vllm==0.30.0 vllm-omni==0.30.0` "
                "(llmctl finds it there), or point at another one with `llmctl config "
                "omni-bin /path/to/venv/bin/vllm` (or $LLM_RUNNER_OMNI_BIN).")
    return (f"`{backend}` CLI not found. Install it in its own venv with "
            f"`uv tool install --torch-backend auto {backend}` (llmctl finds it "
            f"there), or point at another one with `llmctl config {backend}-bin "
            f"/path/to/venv/bin/{backend}` (or ${_BIN_ENV[backend]}).")


# --------------------------------------------------------------- toolchain --

# vLLM and SGLang JIT-compile CUDA kernels (FlashInfer, sgl-kernel) on first
# use. nvcc hands host code to $NVCC_CCBIN, else the first `gcc` on PATH;
# FlashInfer passes `-ccbin $CC` and links with $CXX. Left to the inherited
# environment that can be a compiler without C++ (conda base's gcc: "cannot
# execute 'cc1plus'") or one newer than nvcc accepts, so launches pin all
# of them to a system GCC that nvcc supports.
_SYSTEM_BIN_DIRS = (Path("/usr/bin"), Path("/usr/local/bin"))
_CUDA_ROOTS = (Path("/usr/local/cuda"), Path("/opt/cuda"))


def find_nvcc() -> Path | None:
    """nvcc from ``$CUDA_HOME``/``$CUDA_PATH`` → PATH → /usr/local/cuda,
    /opt/cuda."""
    for var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(var)
        if root and (Path(root) / "bin" / "nvcc").is_file():
            return Path(root) / "bin" / "nvcc"
    on_path = shutil.which("nvcc")
    if on_path:
        return Path(on_path).resolve()
    return next((r / "bin" / "nvcc" for r in _CUDA_ROOTS
                 if (r / "bin" / "nvcc").is_file()), None)


def nvcc_max_gcc(cuda_root: Path) -> int | None:
    """Newest GCC major this CUDA's nvcc accepts, read from the version check
    in its ``crt/host_config.h`` (``#if __GNUC__ > N`` → error). None when
    the header is missing or the check isn't there."""
    for header in [cuda_root / "include" / "crt" / "host_config.h",
                   *sorted(cuda_root.glob("targets/*/include/crt/host_config.h"))]:
        try:
            m = re.search(r"#if\s+__GNUC__\s*>\s*(\d+)", header.read_text(errors="replace"))
        except OSError:
            continue
        if m:
            return int(m.group(1))
    return None


def _gcc_major(compiler: Path) -> int | None:
    try:
        out = subprocess.run([str(compiler), "-dumpversion"], capture_output=True,
                             text=True, timeout=5, check=True).stdout
        return int(out.strip().split(".")[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _has_cc1plus(gxx: Path) -> bool:
    """Whether this g++ can compile C++ (``-print-prog-name`` echoes the bare
    name back when cc1plus isn't installed)."""
    try:
        out = subprocess.run([str(gxx), "-print-prog-name=cc1plus"], capture_output=True,
                             text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return os.path.isabs(out) and os.path.isfile(out)


def host_compiler(max_major: int | None) -> tuple[str, str] | None:
    """``(gcc, g++)`` from the system bin dirs: the newest ``g++``/``g++-N``
    with a matching ``gcc`` that can compile C++ and is no newer than
    ``max_major``. Only system dirs, so an env's compiler on PATH never wins."""
    found: list[tuple[int, int, Path, Path]] = []
    for d in _SYSTEM_BIN_DIRS:
        for gxx in [d / "g++", *sorted(d.glob("g++-[0-9]*"))]:
            gcc = d / gxx.name.replace("g++", "gcc", 1)
            if not (gxx.is_file() and gcc.is_file()):
                continue
            major = _gcc_major(gxx)
            if major is None or (max_major is not None and major > max_major):
                continue
            # Prefer the unversioned name at equal versions (it's the default).
            found.append((major, gxx.name == "g++", gxx, gcc))
    for _, _, gxx, gcc in sorted(found, reverse=True):
        if _has_cc1plus(gxx):
            return str(gcc), str(gxx)
    return None


@functools.cache
def toolchain_env() -> dict[str, str]:
    """``CUDA_HOME``, ``CC``, ``CXX`` and ``NVCC_CCBIN`` for vllm/sglang
    launches; empty without nvcc (no JIT to feed). Compilers are left out
    when no system GCC fits, and then the inherited ones apply."""
    nvcc = find_nvcc()
    if nvcc is None:
        return {}
    cuda_root = nvcc.parent.parent
    env = {"CUDA_HOME": str(cuda_root)}
    pair = host_compiler(nvcc_max_gcc(cuda_root))
    if pair:
        gcc, gxx = pair
        env |= {"CC": gcc, "CXX": gxx, "NVCC_CCBIN": gxx}
    return env


# ------------------------------------------------------------ model format --

# Weight files vLLM can load from a checkpoint directory. A dir with
# ``config.json`` but none of these is a tokenizer-only / adapter repo.
_HF_WEIGHT_GLOBS = ("*.safetensors", "*.bin", "*.pt", "*.pth")


def is_hf_model_dir(path: Path) -> bool:
    """True if ``path`` looks like a Hugging Face checkpoint vLLM can serve."""
    if not (path.is_dir() and (path / "config.json").is_file()):
        return False
    return any(next(path.glob(g), None) is not None for g in _HF_WEIGHT_GLOBS)


def _weights_size(folder: Path) -> int:
    return sum(f.stat().st_size for g in _HF_WEIGHT_GLOBS for f in folder.glob(g)
               if f.is_file())


def diffusers_components(path: Path) -> dict[str, int]:
    """``{component: weight bytes}`` for each component ``model_index.json``
    names that has a subfolder of weights (transformer, text_encoder_2, vae,
    ...); {} if ``path`` is not a diffusers pipeline. Components without
    weights (scheduler, tokenizers) are left out."""
    try:
        index = json.loads((path / "model_index.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(index, dict):
        return {}
    out = {}
    for name in index:
        sub = path / name
        if not name.startswith("_") and sub.is_dir():
            size = _weights_size(sub)
            if size:
                out[name] = size
    return out


def is_diffusers_dir(path: Path) -> bool:
    """A diffusers pipeline (e.g. FLUX.1): ``model_index.json`` at the top
    and the weights in one subfolder per component. Its subfolders carry
    their own ``config.json`` + weights but are parts, not models."""
    return path.is_dir() and bool(diffusers_components(path))


def hf_dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def hf_has_vision(path: Path) -> bool:
    """Best-effort: multimodal checkpoints ship a preprocessor / vision config."""
    if (path / "preprocessor_config.json").is_file():
        return True
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return "vision_config" in cfg or any(
        "ForConditionalGeneration" in a for a in cfg.get("architectures", []))


def hf_is_hybrid(path: Path) -> bool:
    """True for a hybrid checkpoint: some layers keep a recurrent (mamba /
    linear-attention) state instead of a KV cache, e.g. Qwen3.5's
    ``layer_types`` of ``linear_attention`` + ``full_attention``. VLM wrappers
    keep that under ``text_config``; Nemotron-H spells it as a
    ``hybrid_override_pattern`` with ``M`` for mamba layers."""
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    for c in (cfg, cfg.get("text_config")):
        if not isinstance(c, dict):
            continue
        types = c.get("layer_types")
        if isinstance(types, list) and any(
                isinstance(t, str) and ("linear" in t or "mamba" in t) for t in types):
            return True
        if "M" in str(c.get("hybrid_override_pattern", "")):
            return True
    return False


# vLLM flags a model's card asks for that vLLM can't take from the checkpoint,
# by config.json ``model_type``. `run` adds each unless -X already sets it.
_VLLM_MODEL_FLAGS: dict[str, tuple[tuple[str, str], ...]] = {
    # Granite Docling V2 (IBM's card): DocLang's tags and location tokens are
    # special tokens, which vLLM drops from the text unless skip_special_tokens
    # is false (a request can still set it); one page per request; the
    # densest page's image tokens fit in one 16k batch.
    "granite_docling": (
        ("--override-generation-config", '{"skip_special_tokens":false}'),
        ("--limit-mm-per-prompt", '{"image":1}'),
        ("--max-num-batched-tokens", "16384"),
    ),
}


def vllm_model_flags(path: Path, extra: list[str] | tuple[str, ...] = ()) -> list[str]:
    """The flags :data:`_VLLM_MODEL_FLAGS` gives ``path``'s model type, less
    those ``extra`` sets (``--flag V``, ``--flag=V`` or ``--flag.key V``)."""
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return []
    flags = _VLLM_MODEL_FLAGS.get(cfg.get("model_type", "")) if isinstance(cfg, dict) else None
    if not flags:
        return []
    given = {a.partition("=")[0].partition(".")[0] if a.startswith("--") else a
             for a in extra}
    return [tok for flag, val in flags if flag not in given for tok in (flag, val)]


def _gguf_general_tags(path: Path) -> list[str]:
    """``general.tags`` from a GGUF header, or [] if absent/unreadable. Only
    the leading ``general.*`` block is read (a few KB), never the tensors."""
    import struct
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
              10: "Q", 11: "q", 12: "d"}
    try:
        with path.open("rb") as f:
            def read(fmt: str):
                n = struct.calcsize(fmt)
                return struct.unpack(fmt, f.read(n))

            def string() -> str:
                (n,) = read("<Q")
                return f.read(n).decode("utf-8", "replace")

            def value(t: int):
                if t == 8:
                    return string()
                if t == 9:
                    et, n = read("<IQ")
                    return [value(et) for _ in range(n)]
                return read("<" + scalar[t])[0]

            if f.read(4) != b"GGUF":
                return []
            (version,) = read("<I")
            if version < 2:
                return []
            _, n_kv = read("<QQ")
            for _ in range(n_kv):
                key = string()
                (t,) = read("<I")
                if not key.startswith("general."):
                    return []  # writers emit general.* first; tags would be there
                v = value(t)
                if key == "general.tags":
                    return [str(x) for x in v] if isinstance(v, list) else []
    except (OSError, struct.error, KeyError, ValueError):
        pass
    return []


def gguf_metadata(path: Path, want) -> dict:
    """Every GGUF header key ``want(key)`` accepts, reading the whole key-value
    block. Arrays that aren't wanted are skipped, not decoded (the tokenizer
    alone is ~10 MB on Qwen3.5, and llama.cpp's decision keys come after it)."""
    import struct
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
              10: "Q", 11: "q", 12: "d"}
    size = {k: struct.calcsize("<" + v) for k, v in scalar.items()}
    out: dict = {}
    try:
        with path.open("rb") as f:
            def read(fmt: str):
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

            def value(t: int, keep: bool):
                if t == 8:
                    (n,) = read("<Q")
                    if keep:
                        return f.read(n).decode("utf-8", "replace")
                    f.seek(n, 1)
                    return None
                if t == 9:
                    et, n = read("<IQ")
                    if not keep and et in size:
                        f.seek(size[et] * n, 1)
                        return None
                    items = [value(et, keep) for _ in range(n)]
                    return items if keep else None
                return read("<" + scalar[t])[0]

            if f.read(4) != b"GGUF" or read("<I")[0] < 2:
                return {}
            _, n_kv = read("<QQ")
            for _ in range(n_kv):
                (n,) = read("<Q")
                key = f.read(n).decode("utf-8", "replace")
                (t,) = read("<I")
                keep = want(key)
                v = value(t, keep)
                if keep:
                    out[key] = v
    except (OSError, struct.error, KeyError, ValueError):
        pass
    return out


def gguf_tensors(path: Path) -> dict[str, int]:
    """``{tensor name: bytes in the file}`` from a GGUF's tensor index, in file
    order (1.29). A tensor's size is the gap to the next one's offset (so it
    includes alignment padding). Empty if it isn't a GGUF; a split model's
    first file only lists its own tensors."""
    import struct
    skip = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            def read(fmt: str):
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

            def value(t: int):
                if t == 8:
                    (n,) = read("<Q")
                    f.seek(n, 1)
                elif t == 9:
                    et, n = read("<IQ")
                    if et in skip:
                        f.seek(skip[et] * n, 1)
                    else:
                        for _ in range(n):
                            value(et)
                else:
                    f.seek(skip[t], 1)

            if f.read(4) != b"GGUF" or read("<I")[0] < 2:
                return {}
            n_tensors, n_kv = read("<QQ")
            align = 32
            for _ in range(n_kv):
                (n,) = read("<Q")
                key = f.read(n)
                (t,) = read("<I")
                if key == b"general.alignment" and t == 4:
                    (align,) = read("<I")
                else:
                    value(t)
            infos = []
            for _ in range(n_tensors):
                (n,) = read("<Q")
                name = f.read(n).decode("utf-8", "replace")
                (dims,) = read("<I")
                f.seek(8 * dims + 4, 1)                 # the shape, then the type
                (offset,) = read("<Q")
                infos.append((offset, name))
            data = -(-f.tell() // align) * align
    except (OSError, struct.error, KeyError, ValueError):
        return {}
    infos.sort()
    ends = [o for o, _ in infos[1:]] + [size - data]
    return {name: end - off for (off, name), end in zip(infos, ends)}


def gguf_is_noncausal(path: Path) -> bool:
    """A model that attends to the whole prompt at once (``<arch>.attention.causal``
    false, e.g. vllm-d3): llama-server must take each prompt in one batch."""
    if path.suffix != ".gguf":
        return False
    meta = gguf_metadata(path, lambda k: k.endswith(".attention.causal"))
    return any(v is False for v in meta.values())


# Weights that are an ordinary LLM checkpoint but are meant to be read as a
# calibrated decision (letter-logprob readout over a vendor-specific prompt,
# e.g. Quyet), not chatted with.
_DECISION_SIDECARS = ("quyet_config.json",)
# GGUF ``general.tags`` (copied from the model card) that mark one. Generic
# ones like "classification" / "calibration" are left out on purpose.
_DECISION_TAGS = {"decision-model", "decision-making", "typed-decisions",
                  "typed-classification", "jevbench"}
# File names of known decision-model GGUFs, for headers without tags (e.g.
# Livesport's rune-26b-a4b-v3-Q8_0.gguf carries neither tags nor a basename).
_DECISION_FILENAMES = re.compile(
    r"^(rune-26b-a4b|xor-26b-a4b|bobcat-flash|h2o-lightning|quyet-1\.0|xevn-4b|"
    r"iota-decide-4b-v0\.3|vllm-d3)", re.I)


def is_decision_model(path: Path) -> bool:
    """Best-effort: a decision-model checkpoint dir (vendor config sidecar) or
    GGUF (one of ``_DECISION_TAGS`` in its header, or the sidecar beside it)."""
    folder = path if path.is_dir() else path.parent
    if any((folder / s).is_file() for s in _DECISION_SIDECARS):
        return True
    if path.suffix != ".gguf":
        return False
    tags = _gguf_general_tags(path)
    if tags:
        return bool(_DECISION_TAGS & set(tags))
    return bool(_DECISION_FILENAMES.match(path.name))


def is_decider_model_dir(path: Path) -> bool:
    """A decider checkpoint: an HF checkpoint dir that also ships
    ``decider_config.json`` (fitted temperature, version, option limits)."""
    return is_hf_model_dir(path) and (path / "decider_config.json").is_file()


def litert_has_vision(path: Path) -> bool:
    """A ``.litertlm`` file with an image encoder: its header (the first
    64 KiB) lists the sections, ``tf_lite_vision_encoder`` among them."""
    try:
        st = path.stat()
    except OSError:
        return False
    return _litert_header_has(str(path), st.st_mtime_ns, b"tf_lite_vision_encoder")


@functools.lru_cache(maxsize=64)
def _litert_header_has(path: str, mtime_ns: int, marker: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(65536)
    except OSError:
        return False
    return head.startswith(b"LITERTLM") and marker in head


def infer_backend(path: Path) -> str:
    """``omni`` for a diffusers pipeline dir, ``onnx`` for a CV model folder
    (or an ``.onnx`` file), ``decider`` for a decider checkpoint dir,
    ``vllm`` for any other HF checkpoint dir, ``llama`` for anything else
    (GGUF), ``litert`` for a ``.litertlm`` file."""
    from llm_runner import cv
    if path.suffix == ".onnx":
        return ONNX
    if path.suffix == LITERT_SUFFIX:
        return LITERT
    if path.is_dir():
        if is_diffusers_dir(path):
            return OMNI
        if cv.is_cv_dir(path) and not is_hf_model_dir(path):
            return ONNX
        return DECIDER if is_decider_model_dir(path) else VLLM
    return LLAMA


def is_jetson() -> bool:
    """An NVIDIA Jetson (L4T): its GPU is integrated, so images built for
    discrete GPUs don't run there."""
    return Path("/etc/nv_tegra_release").exists()


def is_orin_jetpack6() -> bool:
    """A Jetson Orin on JetPack 6 (L4T r36): its driver stops at CUDA 12.6, while
    PyPI's torch and vLLM need 13 (``cuda-compat-orin`` closes the gap)."""
    try:
        return Path("/etc/nv_tegra_release").read_text().startswith("# R36")
    except OSError:
        return False


def orin_compat_root() -> Path:
    """Where ``llmctl setup`` unpacks ``cuda-compat-orin``."""
    xdg = os.environ.get("XDG_DATA_HOME")
    data = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return data / "llm-runner" / "cuda-compat-orin"


def orin_compat_dir() -> Path | None:
    """The folder of CUDA 13's libraries, when they have been unpacked."""
    return next(iter(sorted(orin_compat_root().glob("usr/local/cuda-*/compat_orin"))), None)


def health_path(backend: str) -> str:
    """The path that answers 200 once ``backend``'s server is ready: Triton
    has only KServe's; every other server (llmctl's onnx server too) has
    ``/health``."""
    return "/v2/health/ready" if backend == TRITON else "/health"


# -------------------------------------------------------------- vllm argv --

def gpu_memory_mib(device: int = 0) -> tuple[int, int] | None:
    """(free, total) MiB for ``device`` via nvidia-smi, or None if unavailable.
    A Jetson's nvidia-smi reports no memory: its GPU shares the system's."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={device}", "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
        free, total = (int(x) for x in out.strip().splitlines()[0].split(","))
        return free, total
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return _system_memory_mib() if is_jetson() else None


def _system_memory_mib() -> tuple[int, int] | None:
    """(available, total) MiB from /proc/meminfo."""
    try:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
                    if ":" in line)
        return (int(info["MemAvailable"].split()[0]) // 1024,
                int(info["MemTotal"].split()[0]) // 1024)
    except (OSError, ValueError, KeyError, IndexError):
        return None


# vLLM's own default for --gpu-memory-utilization (0.9 / 0.92 depending on
# version). It checks the fraction against *total* VRAM at startup and aborts
# if that much isn't free, so we never ask for more than is actually free.
VLLM_DEFAULT_GPU_MEM = 0.9
# (headroom MiB, cap) per engine. vLLM's fraction is meant to cover all it
# allocates, but it overshoots: ministral-3-14b FP8 on a 24 GB card (vLLM
# 0.2x, CUDA graph profiling on) asked for 0.79 = 18.64 GiB and held 19.48
# GiB when it died, 0.84 GiB over (non-torch memory and CUDA graph
# estimates). With 768 MiB of headroom that start ran out of memory, so the
# headroom is that overshoot plus ~0.7 GiB for other tenants (a desktop)
# growing between this reading and vLLM's own. Free memory moves with them,
# so the share still varies between launches: pin --gpu-mem or --kv-cache-mem
# where a run must be repeatable. SGLang's --mem-fraction-static covers only
# weights + KV pool; activations and CUDA graphs come out of what is left,
# so it needs more. Its cap leaves the same share free on an idle card.
_GPU_MEM_POLICY = {VLLM: (1536, VLLM_DEFAULT_GPU_MEM), SGLANG: (3072, 0.88)}


# A Jetson's memory is shared with the system, and MemAvailable counts page cache
# CUDA doesn't see as free: 55.8 GiB available was 53.3 GiB to vLLM on an Orin.
_JETSON_EXTRA_HEADROOM_MIB = 6144


def _tightest(devices: Sequence[int]) -> tuple[int, int] | None:
    """:func:`gpu_memory_mib` of the card with the smallest share free: an
    engine split over cards takes the same share of each."""
    known = [m for d in devices or (0,) if (m := gpu_memory_mib(d)) is not None and m[1]]
    return min(known, key=lambda m: m[0] / m[1], default=None)


def default_gpu_mem(backend: str = VLLM,
                    devices: Sequence[int] = (0,)) -> tuple[float, str] | None:
    """Pick ``backend``'s GPU memory fraction from the VRAM free right now on
    the cards it will run on.

    Returns ``(fraction, reason)`` or None when nvidia-smi is unavailable (then
    the engine's own default applies). The fraction is what's free minus the
    engine's headroom, capped and floored at 0.05, rounded down to 2 decimals
    so vLLM's free-memory check doesn't fail on rounding.
    """
    mem = _tightest(devices)
    if mem is None:
        return None
    free, total = mem
    headroom, cap = _GPU_MEM_POLICY[backend]
    if is_jetson():
        headroom += _JETSON_EXTRA_HEADROOM_MIB
    usable = max(free - headroom, 0)
    frac = min(cap, int(usable / total * 100) / 100)
    frac = max(frac, 0.05)
    return frac, f"{free} MiB of {total} MiB free"

# How the HF engines spread a model over cards: the first spelling is what
# llmctl passes, the rest are what a person may have typed with -X.
_PARALLEL_FLAGS = {
    VLLM: (("--tensor-parallel-size", "-tp"), ("--pipeline-parallel-size", "-pp"),
           ("--data-parallel-size", "-dp")),
    SGLANG: (("--tp-size", "--tensor-parallel-size", "--tp"),
             ("--pp-size", "--pipeline-parallel-size"),
             ("--dp-size", "--data-parallel-size", "--dp"))}


def cards_asked(backend: str, extra: list[str]) -> int | None:
    """How many cards ``extra``'s own parallel flags use; None without any."""
    n, given = 1, False
    for names in _PARALLEL_FLAGS.get(backend, ()):
        for i, a in enumerate(extra):
            name, eq, val = a.partition("=")
            if name in names:
                val = val if eq else (extra[i + 1] if i + 1 < len(extra) else "")
                if val.isdigit():
                    n, given = n * int(val), True
    return n if given else None


def split_args(backend: str, cards: int, extra: list[str]) -> list[str]:
    """What makes ``backend`` use ``cards`` GPUs (vLLM and SGLang use one
    unless told; the others spread by themselves or can't)."""
    if cards < 2 or backend not in _PARALLEL_FLAGS or cards_asked(backend, extra) is not None:
        return []
    return [_PARALLEL_FLAGS[backend][0][0], str(cards)]


# llama.cpp KV-cache quant names → vLLM --kv-cache-dtype. vLLM has no 4-bit
# KV cache; q4_0 is rejected in the CLI before we get here.
_KV_DTYPE = {"f16": "auto", "q8_0": "fp8"}

# Speculative-decoding methods vLLM accepts in --speculative-config. The
# llama-style default "draft-mtp" is not one of them: with a --draft model we
# use "draft_model", otherwise no speculation.
VLLM_SPEC_METHODS = ("ngram", "eagle", "eagle3", "mtp", "draft_model")


def build_vllm_cmd(vllm_bin: str, model_path: Path, *, name: str, port: int,
                   ctx_size: int, kv_quant: str = "f16",
                   gpu_mem: float | None = None,
                   n_parallel: int | None = None,
                   embeddings: bool = False,
                   draft_path: Path | None = None,
                   spec_type: str = "draft-mtp", spec_n_max: int = 3,
                   tool_parser: str | None = None,
                   reasoning_parser: str | None = None,
                   reasoning_effort: str | None = None,
                   trust_remote_code: bool = False,
                   host: str = "0.0.0.0",
                   extra: list[str] | None = None) -> list[str]:
    cmd = [
        vllm_bin, "serve", str(model_path),
        "--host", host,
        "--port", str(port),
        # Stable model id for /v1 clients (otherwise it's the full path).
        "--served-model-name", name,
        "--max-model-len", str(ctx_size),
    ]
    if gpu_mem is not None:
        cmd += ["--gpu-memory-utilization", f"{gpu_mem:g}"]
    if n_parallel is not None:
        cmd += ["--max-num-seqs", str(n_parallel)]
    dtype = _KV_DTYPE.get(kv_quant, "auto")
    if dtype != "auto":
        cmd += ["--kv-cache-dtype", dtype]
    if embeddings:
        cmd += ["--runner", "pooling"]
    else:
        if tool_parser:
            cmd += ["--enable-auto-tool-choice", "--tool-call-parser", tool_parser]
        if reasoning_parser:
            cmd += ["--reasoning-parser", reasoning_parser]
        # The effort a template that takes one (Inkling's) thinks with when a
        # request doesn't say; a request's reasoning_effort or
        # chat_template_kwargs still wins.
        if reasoning_effort is not None:
            cmd += ["--default-chat-template-kwargs",
                    json.dumps({"reasoning_effort": reasoning_effort}, separators=(",", ":"))]
        spec = _speculative_config(draft_path, spec_type, spec_n_max)
        if spec:
            cmd += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if extra:
        cmd += extra
    return cmd


def _speculative_config(draft_path: Path | None, spec_type: str,
                        n: int) -> dict | None:
    if draft_path is not None:
        # The checkpoint's own drafter (run --draft builtin): MTP layers draft
        # from the target itself; Inkling 2's DSpark weights sit in its folder.
        if spec_type == "mtp":
            return {"method": "mtp", "num_speculative_tokens": n}
        if spec_type == "dspark":
            # The block size is the checkpoint's (vLLM requires exactly it).
            return {"method": "dspark", "model": str(draft_path)}
        method = spec_type if spec_type in ("eagle", "eagle3") else "draft_model"
        return {"method": method, "model": str(draft_path),
                "num_speculative_tokens": n}
    if spec_type in ("ngram", "mtp"):
        cfg: dict = {"method": spec_type, "num_speculative_tokens": n}
        if spec_type == "ngram":
            cfg["prompt_lookup_max"] = 4
        return cfg
    return None


# ------------------------------------------------------------- sglang argv --

# llama.cpp KV-cache quant names → SGLang --kv-cache-dtype. Its 4-bit KV
# (nvfp4 / fp4_mx_block16) needs Blackwell, so q4_0 is rejected like vLLM's.
_SGLANG_KV_DTYPE = {"f16": "auto", "q8_0": "fp8_e4m3"}
# llmctl --spec-type → --speculative-algorithm. With a --draft model, eagle /
# eagle3 name the drafter's kind and anything else is a plain small model
# (STANDALONE); without one, mtp is the checkpoint's own MTP head (NEXTN).
_SGLANG_SPEC_DRAFT = {"eagle": "EAGLE", "eagle3": "EAGLE3"}
_SGLANG_SPEC_SELF = {"mtp": "NEXTN", "ngram": "NGRAM"}
# Mamba-state slots SGLang holds per running request on a hybrid model
# (radix cache on, no speculation). It sizes that pool from memory, not from
# --max-running-requests, and then caps the requests to fit — 0.5.22 logs
# "max_running_requests is capped to 6 by the mamba state cache
# (max_mamba_cache_size=34, 5 state slots per request)". SGLang-internal
# (kv_cache_configurator._calculate_mamba_ratio), so it may change.
SGLANG_MAMBA_SLOTS_PER_REQUEST = 5
# Flags that size the mamba pool themselves: if -X has one, leave it be.
_SGLANG_MAMBA_POOL_FLAGS = ("--max-mamba-cache-size", "--mamba-full-memory-ratio")


def sglang_mamba_cache_size(n_parallel: int) -> int:
    """``--max-mamba-cache-size`` that admits ``n_parallel`` requests: their
    slots plus 20% (at least 4) headroom for spec decoding or a bumped ratio."""
    slots = n_parallel * SGLANG_MAMBA_SLOTS_PER_REQUEST
    return slots + max(4, -(-slots // 5))


def build_sglang_cmd(sglang_bin: str, model_path: Path, *, name: str, port: int,
                     ctx_size: int, kv_quant: str = "f16",
                     gpu_mem: float | None = None,
                     n_parallel: int | None = None,
                     embeddings: bool = False,
                     draft_path: Path | None = None,
                     spec_type: str = "draft-mtp", spec_n_max: int = 3,
                     tool_parser: str | None = None,
                     reasoning_parser: str | None = None,
                     trust_remote_code: bool = False,
                     host: str = "0.0.0.0",
                     extra: list[str] | None = None) -> list[str]:
    """``sglang serve`` with the same options as :func:`build_vllm_cmd`."""
    cmd = [
        sglang_bin, "serve",
        "--model-path", str(model_path),
        "--host", host,
        "--port", str(port),
        "--served-model-name", name,
        "--context-length", str(ctx_size),
        # Prometheus /metrics: the gateway reads the queue depth from it.
        "--enable-metrics",
    ]
    if gpu_mem is not None:
        cmd += ["--mem-fraction-static", f"{gpu_mem:g}"]
    if n_parallel is not None:
        cmd += ["--max-running-requests", str(n_parallel)]
        # On hybrid models that alone doesn't lift SGLang's mamba-pool cap.
        if not _sets_any(extra, _SGLANG_MAMBA_POOL_FLAGS) and hf_is_hybrid(model_path):
            cmd += ["--max-mamba-cache-size", str(sglang_mamba_cache_size(n_parallel))]
    dtype = _SGLANG_KV_DTYPE.get(kv_quant, "auto")
    if dtype != "auto":
        cmd += ["--kv-cache-dtype", dtype]
    if embeddings:
        cmd.append("--is-embedding")
    else:
        if tool_parser:
            cmd += ["--tool-call-parser", tool_parser]
        if reasoning_parser:
            cmd += ["--reasoning-parser", reasoning_parser]
        cmd += _sglang_spec_args(draft_path, spec_type, spec_n_max)
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if extra:
        cmd += extra
    return cmd


def _sets_any(extra: list[str] | None, flags: tuple[str, ...]) -> bool:
    """True if ``extra`` passes any of ``flags`` (``--f v`` or ``--f=v``)."""
    return any(a == f or a.startswith(f + "=") for a in extra or () for f in flags)


def _sglang_spec_args(draft_path: Path | None, spec_type: str, n: int) -> list[str]:
    if draft_path is not None:
        algo = _SGLANG_SPEC_DRAFT.get(spec_type, "STANDALONE")
        args = ["--speculative-algorithm", algo,
                "--speculative-draft-model-path", str(draft_path)]
    elif spec_type in _SGLANG_SPEC_SELF:
        algo = _SGLANG_SPEC_SELF[spec_type]
        args = ["--speculative-algorithm", algo]
    else:
        return []
    if algo == "NGRAM":
        return args + ["--speculative-num-draft-tokens", str(n)]
    # A chain of n drafted tokens: n steps, one candidate each, n + 1 verified.
    return args + ["--speculative-num-steps", str(n), "--speculative-eagle-topk", "1",
                   "--speculative-num-draft-tokens", str(n + 1)]


# ------------------------------------------------------------ decider argv --

# Launch profile for a decision server sharing the GPU with a llama-server.
# Upstream defaults capture CUDA graphs up to 32 × 1536 tokens (~20 GB peak
# for a 2B model); these keep decider-2b at ~5.6 GB loaded / ~6.1 GB peak
# (measured 2026-09-21 on a 4090, batch 4) and let the long tail (> 1024
# tokens) run eagerly one or two rows at a time. `-E KEY=VALUE` overrides
# any of them; `-E DECIDER_FP8=1` trades ~0.7 GB for half the throughput
# (fp8 without torch.compile is slower on Ada).
DECIDER_DEFAULT_ENV = {
    "DECIDER_COMPILE": "0",              # graphs already give the batched speed; compile costs a 4-minute start
    "DECIDER_FP8": "0",                  # bf16 linears: 50 dec/s vs 27 for fp8 e4m3 on the 4090
    "DECIDER_MAX_BATCH": "8",            # rows per forward = the client's concurrency (--n-parallel)
    "DECIDER_WARMUP_MAX_B": "8",         # graphs captured up to this batch size
    "DECIDER_GRAPH_MAX_T": "1024",       # ... and this length; longer rows run eagerly
    "DECIDER_MAX_FWD_TOKENS": "4608",    # padded tokens per eager forward: caps the long-row activations
    "DECIDER_TEMPERATURE": "1.0",        # raw model; the client applies its own fitted scaling
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def build_decider_cmd(uvicorn_bin: str, decider_dir: Path, model_path: Path, *,
                      port: int, n_parallel: int | None = None,
                      host: str = "0.0.0.0",
                      extra: list[str] | None = None) -> tuple[list[str], dict[str, str]]:
    """``(argv, env)`` for ``decider.serve``. The model and every knob travel
    in the environment (that is the server's interface); ``--app-dir`` makes
    the package importable without a cwd change."""
    cmd = [uvicorn_bin, "decider.serve:app", "--app-dir", str(decider_dir),
           "--host", host, "--port", str(port)]
    if extra:
        cmd += extra
    env = dict(DECIDER_DEFAULT_ENV)
    env["DECIDER_MODEL"] = str(model_path)
    if n_parallel is not None:
        env["DECIDER_MAX_BATCH"] = str(n_parallel)
        env["DECIDER_WARMUP_MAX_B"] = str(n_parallel)
    return cmd, env


# -------------------------------------------------------------- omni argv --

# vLLM-Omni flags that choose how weights move between CPU and GPU. One in -X
# replaces llmctl's pick.
OMNI_OFFLOAD_FLAGS = ("--diffusion-offload-config", "--enable-cpu-offload",
                      "--enable-layerwise-offload", "--enable-distributed-layerwise-offload")
# Denoiser components (the bulk of a pipeline, run once per step) and the
# text encoders (run once per prompt), by diffusers component name.
_DIT_COMPONENTS = ("transformer", "transformer_2", "unet")
# Activations, the VAE decode and CUDA context on top of resident weights. A
# 1024² FLUX.1 image peaked at 15.5 GB with 13.3 GB of non-DiT weights
# resident (vLLM-Omni 0.30, RTX 4090).
_OMNI_HEADROOM_MIB = 4096


def default_omni_offload(model_path: Path,
                         devices: Sequence[int] = (0,)) -> tuple[list[str], str]:
    """``(args, reason)``: the offload a diffusers pipeline needs to fit the
    VRAM free now. Everything on the GPU when it fits; otherwise the DiT
    streams from CPU a block at a time (``mode: layer``), plus the text
    encoders when even the rest doesn't fit. Weights only move when
    unquantized: vLLM-Omni 0.30 builds a quantized pipeline on the GPU
    whatever the offload, so fp8 doesn't help on a 24 GB card."""
    comps = diffusers_components(model_path)
    mib = 1024 * 1024
    total = sum(comps.values()) // mib
    dit = sum(s for c, s in comps.items() if c in _DIT_COMPONENTS) // mib
    encoders = sum(s for c, s in comps.items() if c.startswith("text_encoder")) // mib
    mem = _tightest(devices)
    if mem is not None and mem[0] >= total + _OMNI_HEADROOM_MIB:
        return [], f"{total} MiB of weights fit in {mem[0]} MiB free"
    components = ["dit"]
    if mem is not None and mem[0] < total - dit + _OMNI_HEADROOM_MIB and encoders:
        components.append("text_encoder")
    why = (f"{total} MiB of weights, {mem[0]} MiB free" if mem is not None
           else "free VRAM unknown")
    cfg: dict = {"mode": "layer", "components": components}
    tiling = []
    if is_orin_jetpack6():
        # Unified memory, so pinning gains nothing, and NvMap can't pin this
        # much. With the weights in memory, the VAE decode needs tiling to fit.
        cfg["pin_memory"] = False
        tiling = ["--vae-use-tiling"]
    return ["--diffusion-offload-config", json.dumps(cfg, separators=(",", ":")), *tiling], why


def build_litert_cmd(python: str, model_path: Path, *, name: str, port: int,
                     ctx_size: int, host: str = "0.0.0.0", reasoning: bool | None = None,
                     extra: list[str] | None = None) -> list[str]:
    """``litert_server.py`` on a ``.litertlm`` file: TensorRT-RTX (``npu``)
    where an NVIDIA GPU is, else LiteRT-LM's GPU backend (WebGPU). ``extra``
    comes last, so ``-X '--backend gpu'`` or ``-X '--vision-backend gpu'``
    win (argparse keeps the last value)."""
    cmd = [python, "-I", litert_server_script(), "--model", str(model_path),
           "--name", name, "--host", host, "--port", str(port),
           "--max-num-tokens", str(ctx_size),
           "--backend", "npu" if shutil.which("nvidia-smi") and not is_jetson() else "gpu",
           "--parallel", "1"]
    if reasoning is not None:
        cmd += ["--thinking", "on" if reasoning else "off"]
    return cmd + list(extra or [])


def build_strata_cmd(server: str, model_path: Path, *, name: str, port: int,
                     ctx_size: int, prepare_dir: Path, host: str = "0.0.0.0",
                     kv_quant: str | None = None, n_parallel: int | None = None,
                     reasoning: bool | None = None, vision: bool = True,
                     draft: Path | None = None, no_draft: bool = False,
                     extra: list[str] | None = None) -> list[str]:
    """``strata_server.py`` on a Qwen4 or Inkling GGUF (a Qwen4 split's first
    file), with its release's Python. ``--preset auto`` picks the settings
    for the GPU's memory (KV cache, experts kept in RAM, draft window) for
    every flag not given here or in ``extra``, which comes last and wins.
    A Qwen4 GGUF is prepared once into ``prepare_dir``; the gateway holds
    the API key, so the server takes none."""
    root = strata_root(server)
    cmd = [str(root / STRATA_PYTHON), "-I", "-B", str(server), "--model", str(model_path),
           "--auto-prepare", "--prepare-dir", str(prepare_dir), "--preset", "auto",
           "--alias", name, "--host", host, "--port", str(port), "--no-api-key",
           "--ctx-size", str(ctx_size)]
    if kv_quant:
        cmd += ["--kv-cache", kv_quant]          # f16, q8_0 → int8, q4_0 (Strata maps them)
    if n_parallel:
        cmd += ["--parallel", str(n_parallel)]
    if reasoning is not None:
        cmd += ["--reasoning", "on" if reasoning else "off"]
    if not vision:
        cmd.append("--no-vision")
    if no_draft:
        cmd += ["--drafting", "off"]
    elif draft is not None:
        cmd += ["--draft-model", str(draft)]
    return cmd + list(extra or [])


def build_omni_cmd(vllm_bin: str, model_path: Path, *, name: str, port: int,
                   offload: list[str] | None = None, host: str = "0.0.0.0",
                   extra: list[str] | None = None) -> list[str]:
    """``vllm serve --omni`` on a diffusers pipeline. ``offload`` is
    :func:`default_omni_offload`'s args, dropped when ``extra`` picks an
    offload mode itself."""
    cmd = [vllm_bin, "serve", str(model_path), "--omni",
           "--host", host, "--port", str(port),
           "--served-model-name", name]
    if offload and not any(a.split("=")[0] in OMNI_OFFLOAD_FLAGS for a in extra or []):
        cmd += offload
    if extra:
        cmd += extra
    return cmd
