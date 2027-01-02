"""CLI for managing background model servers (llama-server / vllm / sglang)."""
from __future__ import annotations

import contextlib
import datetime as dt
import getpass
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import click

from llm_runner import __version__
from llm_runner import backends
from llm_runner import bundle
from llm_runner import containers
from llm_runner import images
from llm_runner import labels as labels_mod
from llm_runner import llama_builds, strata_builds
from llm_runner import config as config_mod
from llm_runner import process as proc
from llm_runner import tool_schemas as tool_schemas_mod
from llm_runner import usage as usage_mod
from llm_runner import pins as pins_mod
from llm_runner import sets as sets_mod
from llm_runner import sync as sync_mod
from llm_runner import clone as clone_mod
from llm_runner import registry
from llm_runner import cv
from llm_runner import engines as engines_mod
from llm_runner.backends import (BIN_ENGINES, CV_BACKENDS, DECIDER, GATEWAY, HF_ENGINES, LITERT,
                                 LLAMA, OMNI, ONNX, PY_ENGINES, SGLANG, STRATA, TRITON, VLLM)
from llm_runner.registry import MODELS_DIR, ModelSpec, discover_models


_port_in_use = proc.port_in_use


def _claimed_ports(name: str) -> dict[int, str]:
    """Ports of instances other than ``name``, whether they listen yet or not:
    a model still loading (or an endpoint waiting for one), a paused one, one
    the supervisor is about to restart. ``{port: whose}``"""
    out = {s.port: s.name for s in proc.autostart_list() if s.name != name}
    out.update((p.port, p.name) for p in proc.list_running() if p.name != name)
    return out


def _next_free_port(start: int = 8080, name: str = "") -> int:
    """The first free port from ``start``, for the instance ``name``."""
    claimed = _claimed_ports(name)
    p = start
    while p in claimed or _port_in_use(p):
        p += 1
    return p


def _build_llama_cmd(model_path: Path, mmproj: Path | None, port: int, ctx_size: int,
                     reasoning: bool | None, *, kv_quant: str = "f16",
                     n_gpu_layers: int = 999, embeddings: bool = False,
                     pooling: str = "cls", batch_size: int | None = None,
                     ubatch_size: int | None = None, draft_path: Path | None = None,
                     spec_type: str = "draft-mtp", spec_n_max: int = 3,
                     n_parallel: int | None = None,
                     cache_ram: int = 0,
                     kv_unified: bool | None = None,
                     mmproj_offload: bool = True,
                     sampling: list[str] | None = None,
                     reasoning_effort: str | None = None,
                     host: str = "0.0.0.0",
                     extra: list[str] | None = None) -> list[str]:
    if embeddings:
        # Embedding models (e.g. BERT-style bge-m3) take no chat/generation
        # flags: flash-attn isn't supported, and the prompt-cache / reasoning
        # options are meaningless. Keep it to the embedding essentials.
        # Batch/ubatch default to the context size so a full-length input
        # embeds in a single pass (bge-m3 uses cls pooling).
        batch = batch_size or ctx_size
        ubatch = ubatch_size or ctx_size
        return [
            "llama-server",
            "--model", str(model_path),
            "--n-gpu-layers", str(n_gpu_layers),
            "--ctx-size", str(ctx_size),
            "--batch-size", str(batch),
            "--ubatch-size", str(ubatch),
            "--threads", "8",
            "--port", str(port),
            "--host", host,
            "--embeddings",
            "--pooling", pooling,
            "--metrics",
            *(extra or []),
        ]
    cmd = [
        "llama-server",
        "--model", str(model_path),
        "--n-gpu-layers", str(n_gpu_layers),
        "--ctx-size", str(ctx_size),
        "--flash-attn", "on",
        "--cache-reuse", "256",
        # Host-RAM prompt cache. Off by default: every call saves its state
        # (~75 MB for a short prompt on Gemma 26B), so short, distinct prompts
        # pay ~+33% per call on the RTX (llama.cpp b9780; the enersec v2
        # pipeline once paid +147%) and the cache fills its RAM limit. It pays
        # off when long conversations take turns on a slot: see --cache-ram
        # and the `multi` launch profile.
        "--cache-ram", str(cache_ram),
        "--threads", "8",
        "--port", str(port),
        "--host", host,
        # Prometheus /metrics, re-exported by the gateway (/metrics/backends/…).
        "--metrics",
    ]
    if n_parallel is not None:
        cmd.extend(["--parallel", str(n_parallel)])
    # A non-causal model (vllm-d3) takes each prompt in one physical batch.
    if batch_size is not None:
        cmd.extend(["--batch-size", str(batch_size)])
    if ubatch_size is not None:
        cmd.extend(["--ubatch-size", str(ubatch_size)])
    # With an explicit --parallel N llama-server splits the context N ways per
    # slot (32k/4 = 8k each) and refuses a longer prompt. Unified KV lets the
    # slots share the whole buffer instead: N short requests batch together
    # and a lone long one can still use all of it. Default: on for N > 1.
    if kv_unified is None:
        kv_unified = bool(n_parallel and n_parallel > 1)
    if kv_unified:
        cmd.append("--kv-unified")
    # f16 is llama.cpp's default; only override when quantizing the KV cache.
    # q8_0/q4_0 for the V cache require flash-attn, which is always on above.
    if kv_quant != "f16":
        cmd.extend(["--cache-type-k", kv_quant, "--cache-type-v", kv_quant])
    # None: as the chat template has it (llama-server's --reasoning auto).
    if reasoning is not None:
        cmd.extend(["--reasoning", "on" if reasoning else "off"])
    # The default effort a chat template that takes one (Inkling's) thinks
    # with; a request's own chat_template_kwargs still wins.
    if reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    if sampling:
        cmd.extend(sampling)
    if mmproj and mmproj.exists():
        cmd.extend(["--mmproj", str(mmproj)])
        # The vision encoder on the CPU: no VRAM for its weights and compute
        # buffers (Gemma 26B's image crash on a 24 GB card), slower images.
        if not mmproj_offload:
            cmd.append("--no-mmproj-offload")
    # Speculative decoding: pair the base model with a drafter (e.g. a Gemma-4
    # MTP head). llama-server runs the drafter to propose up to spec_n_max
    # tokens per step and the base model verifies them in one pass.
    if draft_path and draft_path.exists():
        # `--draft builtin` (the drafter is the model's own MTP layers): no
        # separate drafter file; llama.cpp loads the layers for draft-mtp.
        own = draft_path == model_path
        cmd.extend([
            *(() if own else ("--model-draft", str(draft_path))),
            "--spec-type", spec_type,
            "--spec-draft-n-max", str(spec_n_max),
        ])
    if extra:
        cmd.extend(extra)
    return cmd


def _builtin_draft(model_path: Path, backend: str,
                   spec_type: str | None) -> tuple[Path, str]:
    """``--draft builtin``: the model's own drafter, and how it's run: vLLM's
    method (``mtp`` or ``dspark``), or llama-server's ``draft-mtp`` for a GGUF
    with MTP layers (Qwen4)."""
    if backend not in (VLLM, LLAMA):
        raise click.UsageError("--draft builtin drafts with a model's own MTP layers, on "
                               "vllm or llama.")
    method = registry.builtin_drafter(model_path)
    if method is None:
        where = "in the GGUF" if backend == LLAMA else "in its config.json"
        raise click.UsageError(f"{model_path.name} has no drafter of its own (no MTP layers "
                               f"{where}); pass one with --draft PATH.")
    if backend == LLAMA:
        if spec_type is not None and spec_type != "draft-mtp":
            raise click.UsageError("--draft builtin drafts with draft-mtp; drop --spec-type.")
        return model_path, "draft-mtp"
    if spec_type is not None and spec_type != method:
        raise click.UsageError(f"--draft builtin drafts with {method}; drop --spec-type.")
    return model_path, method


def _resolve_draft(draft_spec: str | None, auto_spec: ModelSpec | None,
                   backend: str = LLAMA) -> Path | None:
    """Resolve the speculative drafter (llama ``--model-draft`` / vllm
    ``--speculative-config`` / sglang ``--speculative-draft-model-path``).

    ``draft_spec`` (from ``--draft``) may be a path (GGUF file, or checkpoint
    dir for vllm/sglang), a registry key, or — vllm/sglang only — a Hugging
    Face repo id the engine fetches itself. When it is omitted, fall back to
    the drafter auto-attached to ``auto_spec`` (a sibling ``*-MTP`` /
    ``*-assistant`` GGUF), if any — llama only, since that file is a GGUF.
    """
    hf = backend in HF_ENGINES
    if draft_spec:
        p = Path(draft_spec).expanduser()
        if p.is_file() or (hf and p.is_dir()):
            return p.resolve()
        specs = discover_models()
        if draft_spec in specs:
            cand = specs[draft_spec]
            # The registry names an engine per format; the format must match.
            if (cand.backend in HF_ENGINES) != hf:
                raise click.BadArgumentUsage(
                    f"--draft '{draft_spec}' is a {cand.backend} model; the "
                    f"drafter must match the {backend} backend.")
            return cand.model_path
        if hf and re.fullmatch(r"[\w.-]+/[\w.-]+", draft_spec):
            return Path(draft_spec)  # HF repo id; the engine downloads it
        raise click.BadArgumentUsage(
            f"--draft '{draft_spec}' is neither an existing model file/dir nor a "
            "known model key."
        )
    if hf:
        return None
    return auto_spec.draft_path if auto_spec else None


def _engram_file(engram: str, model_path: Path) -> Path:
    """``run --engram``: the engram table file a name or path means, for a
    model that has one."""
    from llm_runner import estimate as est
    if not est.engram_bytes(registry.split_files(model_path)):
        raise click.BadOptionUsage("--engram", f"{model_path.name} has no engram "
                                   "(per-layer token embedding table) to swap.")
    given = Path(engram).expanduser()
    if given.is_file():
        return given.resolve()
    folder = model_path.parent
    found = sorted({f.resolve() for d in (folder, folder / "engram", folder.parent / "engram")
                    if d.is_dir() for f in d.iterdir()
                    if f.is_file() and registry.is_engram_file(f.name)
                    and engram.lower() in f.name.lower()})
    if len(found) == 1:
        return found[0]
    have = sorted({f.name for d in (folder, folder / "engram") if d.is_dir()
                   for f in d.iterdir() if registry.is_engram_file(f.name)})
    raise click.BadOptionUsage("--engram", (
        f"'{engram}' matches several engram tables: " + ", ".join(f.name for f in found))
        if found else f"No engram table matching '{engram}' beside {model_path.name}"
        + (f" (there: {', '.join(have)})" if have else
           " (`llmctl download REPO --file engram/<file>` fetches one)") + ".")


# llama.cpp reads a per-layer embedding table this big from disk on demand
# (--lazy-mode auto); smaller ones it keeps in RAM anyway.
_LAZY_MIN = 4 << 30
# `--engram-in auto` keeps it in RAM when this much would still be free.
_ENGRAM_RAM_SPARE_MIB = 16384


def _engram_residency(engram_in: str, cmd: list[str], extra_args: list[str]) -> list[str]:
    """``--engram-in``: llama.cpp's ``--lazy-mode`` for a big engram (Qwen4's),
    unless -X sets it. Says where the table goes."""
    from llm_runner import estimate as est
    from llm_runner import gpu
    if any(a in ("--lazy-mode", "-lzm") for a in extra_args):
        return []
    size = est.engram_bytes([f for f in est.model_files(cmd) if f.is_file()])
    if size < _LAZY_MIN:
        return []
    gib = f"{size / (1 << 30):.1f} GiB"
    where = engram_in
    if where == "auto":
        mem = backends._system_memory_mib()
        where = "ram" if not gpu.is_jetson() and mem and \
            mem[0] >= size / (1 << 20) + _ENGRAM_RAM_SPARE_MIB else "disk"
    if where == "ram":
        click.echo(f"Engram: {gib} kept in RAM (--lazy-mode off).")
        return ["--lazy-mode", "off"]
    click.echo(f"Engram: {gib} read from disk as needed (--lazy-mode on).")
    return ["--lazy-mode", "on"]


def _run_option_args(ctx: click.Context) -> list[str]:
    """Rebuild the option part of the `llmctl run` argv from the params the
    user passed on the command line (defaults are omitted so re-detection —
    e.g. embeddings-by-filename — still applies on a re-run). ``--port`` is
    left out: the manifest pins it separately. So are ``--wait``, ``--menu``,
    ``--profile`` and ``--json``: they're about this invocation, not the launch (a
    profile's values are recorded as the flags they set)."""
    return [x for flag, value in _run_option_pairs(ctx)
            for x in ((flag,) if value is None else (flag, value))]


def _run_option_pairs(ctx: click.Context) -> list[tuple[str, str | None]]:
    """:func:`_run_option_args` as ``(flag, value)``; a switch's value is None."""
    src = click.core.ParameterSource.COMMANDLINE
    args: list[tuple[str, str | None]] = []
    for p in ctx.command.params:
        if not isinstance(p, click.Option) or p.name in (
                "port", "wait", "menu", "profile", "as_json", "force", "estimate",
                "on_cards", "again"):
            continue
        source = ctx.get_parameter_source(p.name)
        # An owner from $LLMCTL_OWNER is kept too, so a restart from elsewhere
        # doesn't drop it.
        if source != src and not (p.name == "owner" and
                                  source == click.core.ParameterSource.ENVIRONMENT):
            continue
        val = ctx.params[p.name]
        if p.is_flag:
            if p.secondary_opts:  # --x/--no-x pair: emit whichever side was chosen
                args.append((p.opts[0] if val else p.secondary_opts[0], None))
            elif val:
                args.append((p.opts[0], None))
        elif p.multiple:
            args += [(p.opts[0], str(v)) for v in val]
        elif val is not None:
            args.append((p.opts[0], str(val)))
    return args


def _resolve_runtime(backend: str, kind: str | None, image: str | None,
                     allow_tag: bool, gpu: str | None, dns: str | None = None) -> dict:
    """The runtime for one launch: the flags, else ``config runtime``."""
    choice = _gpu_choice(gpu)
    try:
        dns_ips = None if dns is None else containers.parse_dns(dns)
    except ValueError as e:
        raise click.BadOptionUsage("--dns", str(e)) from None
    configured = containers.runtime_from_config(backend, config_mod.load())
    if image and kind == containers.HOST:
        raise click.UsageError("--image needs --runtime docker.")
    if backend == TRITON:
        if kind == containers.HOST:
            raise click.UsageError("triton runs in a container only (no --runtime host).")
        kind = containers.DOCKER
    kind = kind or (containers.DOCKER if image else configured["kind"])
    # What auto and 2x come to is worked out once the model's size is known
    # (_pick_cards); on a machine with one GPU they are it.
    runtime: dict = {"kind": kind, **choice}
    if kind != containers.DOCKER:
        if dns_ips:
            raise click.UsageError("--dns only applies to --runtime docker.")
        return runtime
    if backend not in containers.CONTAINER_BACKENDS:
        raise click.UsageError(f"{backend} has no container runtime; use --runtime host.")
    if containers.docker_bin() is None:
        raise click.UsageError("--runtime docker needs the docker CLI on PATH.")
    ref = image or (configured.get("image") if configured["kind"] == containers.DOCKER
                    else None) or containers.default_image(backend)
    if not ref:
        raise click.UsageError(f"No image for {backend}: `llmctl setup {backend} --runtime docker`, "
                               "--image repo@sha256:… or "
                               f"`llmctl config runtime {backend} docker --image …`.")
    if not containers.is_pinned(ref) and not allow_tag:
        raise click.UsageError(f"{ref} is not pinned by digest. Use repo@sha256:…, or "
                               "--allow-tag for development.")
    try:
        digest = containers.resolve_digest(ref, proc.STATE_DIR)
    except containers.ContainerError as e:
        raise click.UsageError(str(e)) from None
    runtime.update(image=ref, digest=digest)
    if configured.get("network"):
        runtime["network"] = configured["network"]
    # --dns '' drops a configured list for this launch.
    if dns_ips if dns_ips is not None else configured.get("dns"):
        runtime["dns"] = dns_ips if dns_ips is not None else configured["dns"]
    expected = containers.expected_images().get(containers.image_key(backend)) or {}
    if expected.get("image") == ref and expected.get("engine_version"):
        runtime["engine_version"] = expected["engine_version"]
    return runtime


def _gpu_choice(spec: str | None) -> dict:
    """``--gpu`` as a launch records it: ``gpus`` (the cards, "all" until
    :func:`_pick_cards` has picked) and, with several GPUs here, the
    ``gpu_choice`` they came from."""
    from llm_runner import gpu
    try:
        choice = gpu.AUTO if spec is None else containers.parse_gpus(spec)
    except ValueError as e:
        raise click.BadOptionUsage("--gpu", str(e)) from None
    here = [g.index for g in gpu.gpus()]
    n = gpu.count_of(choice)
    if n is not None and n > max(len(here), 1):
        raise click.BadOptionUsage("--gpu", f"--gpu {spec}: this machine has "
                                            f"{len(here) or 'no known'} GPU(s).")
    if choice not in (gpu.AUTO, "all") and n is None:
        missing = [i for i in choice.split(",") if here and int(i) not in here]
        if missing:
            raise click.BadOptionUsage("--gpu", f"--gpu {spec}: no GPU {', '.join(missing)} "
                                                f"here (there is {', '.join(map(str, here))}).")
        return {"gpus": choice}
    return {"gpus": "all"} if len(here) < 2 or choice == "all" else \
        {"gpus": "all", "gpu_choice": choice}


# How long after its start a model may still be taking its memory.
_SETTLING = 180.0


def _free_cards() -> dict[int, float]:
    """MiB free per GPU, less what models started a moment ago have yet to
    take (two `run`s in a row mustn't pick the same card)."""
    from llm_runner import gpu
    free = {g.index: float(g.free_mib) for g in gpu.gpus() if g.free_mib is not None}
    young = [p for p in proc.list_running() if time.time() - p.started_at < _SETTLING
             and (p.runtime or {}).get("gpu_mib")]
    if not young:
        return free
    used = gpu.tree_mib([p.pid for p in young], gpu.process_mib())
    for p in young:
        on = [int(i) for i in p.runtime["gpus"].split(",") if i.isdigit() and int(i) in free]
        for i in on:
            free[i] -= max(p.runtime["gpu_mib"] - (used.get(p.pid) or 0), 0) / len(on)
    return free


def _weights_mib(model_path: Path) -> int:
    if model_path.is_file():
        return model_path.stat().st_size >> 20
    # One format only: some repos also ship a .bin or .pth of the same weights.
    # The folder itself first, then its parts' folders (an image model's).
    for glob in ("*.safetensors", "**/*.safetensors", "**/*"):
        files = [f for f in model_path.glob(glob) if f.is_file()]
        whole = [f for f in files if not f.name.startswith("consolidated")]   # Mistral's twin
        if files:
            return sum(f.stat().st_size for f in whole or files) >> 20
    return 0


def _pick_cards(runtime: dict, backend: str, need: float, *, extra: list[str],
                env: dict[str, str], on_cards: str | None = None) -> None:
    """Settle ``runtime["gpus"]`` for a launch that needs ``need`` MiB, on a
    machine with several GPUs. Left as it is when the cards were named, or
    when the launch's own flags or environment pick them."""
    from llm_runner import gpu
    choice = runtime.get("gpu_choice")
    if choice is None:
        if runtime["gpus"] != "all":
            runtime["gpu_mib"] = int(need)      # for the next launch's choice
        return
    own = env.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    if on_cards:
        runtime["gpus"] = containers.parse_gpus(on_cards)
    elif choice == gpu.AUTO and (own is not None or backend == LLAMA and any(
            a.partition("=")[0] in _LLAMA_CARD_FLAGS for a in extra)):
        return
    else:
        free = _free_cards()
        if not free:
            return
        hf = backend in HF_ENGINES
        count = gpu.count_of(choice) or backends.cards_asked(backend, extra)
        if count and count > len(free):
            raise click.UsageError(f"That takes {count} GPUs; this machine has {len(free)}.")
        fill = backend in backends.FILLS_MEMORY or hf or backend == OMNI
        split = hf or backend == LLAMA
        order = sorted(free, key=lambda i: (-free[i], i))
        cards = gpu.choose(free, need, fill=fill, split=split, count=count, equal=hf) or \
            order[:count or (len(order) if backend == LLAMA else 1)]
        runtime["gpus"] = ",".join(str(i) for i in sorted(cards))
        # An engine that takes all it finds: nothing else goes there meanwhile.
        need = sum(max(free[i], 0) for i in cards) if fill else need
    runtime["gpu_mib"] = int(need)
    n = len(runtime["gpus"].split(","))
    click.echo(f"GPU{'s' if n > 1 else ''}: {runtime['gpus']} of "
               f"{len(gpu.gpus())} (--gpu to choose).")


# llama-server's own flags for spreading over cards: with one of them given,
# it keeps seeing every card.
_LLAMA_CARD_FLAGS = ("--device", "-dev", "--split-mode", "-sm", "--tensor-split", "-ts",
                     "--main-gpu", "-mg")


def _card_numbers(runtime: dict) -> list[int]:
    """The cards a launch gets, by nvidia-smi's numbers."""
    from llm_runner import gpu
    spec = runtime.get("gpus") or "all"
    if spec == "all":
        return [g.index for g in gpu.gpus()] or [0]
    return [int(i) for i in spec.split(",") if i.isdigit()] or [0]


def _require_backend(backend: str) -> str:
    """Return the server binary for ``backend`` or fail with an install hint."""
    binary = backends.find(backend)
    if binary is None:
        raise click.UsageError(backends.missing_hint(backend))
    return binary


# `run` options that only mean something to llama-server, or only to the HF
# engines (vllm, sglang). Passing one to the other side is almost certainly
# a mistake (or a stale `restart` override), so warn instead of silently
# dropping it.
_LLAMA_ONLY_PARAMS = {
    "reasoning": "--reasoning/--no-reasoning", "sampling": "--sampling",
    "n_gpu_layers": "--n-gpu-layers", "cpu_moe": "--cpu-moe",
    "no_vision": "--no-vision", "no_mmproj_offload": "--no-mmproj-offload",
    "kv_unified": "--kv-unified/--no-kv-unified",
    "cache_ram": "--cache-ram", "ctx_checkpoints": "--ctx-checkpoints",
    "pooling": "--pooling",
    "batch_size": "--batch-size", "ubatch_size": "--ubatch-size",
}
_HF_ENGINE_PARAMS = {
    "gpu_mem": "--gpu-mem", "tool_parser": "--tool-parser",
    "reasoning_parser": "--reasoning-parser",
    "trust_remote_code": "--trust-remote-code",
}
# llama-server (--reasoning-effort) and vllm (--default-chat-template-kwargs)
# both take these; sglang has no server-side default for them.
_LLAMA_VLLM_PARAMS = {"reasoning_effort": "--reasoning-effort"}


# Text-model options an image pipeline has no use for.
_TEXT_MODEL_PARAMS = {
    "ctx_size": "--ctx-size", "kv_quant": "--kv-quant", "n_parallel": "--n-parallel",
    "embeddings": "--embeddings/--no-embeddings", "draft_spec": "--draft",
}


def _warn_foreign_flags(ctx: click.Context, backend: str) -> None:
    src = click.core.ParameterSource.COMMANDLINE
    hf = "vllm/sglang"
    if backend == DECIDER:
        # decider takes only --port / --n-parallel / -X / -E; everything
        # engine-specific is meaningless there.
        groups = {LLAMA: _LLAMA_ONLY_PARAMS, hf: _HF_ENGINE_PARAMS}
    elif backend == OMNI or backend in CV_BACKENDS:
        # An image pipeline or a CV model takes --port / --name / -X / -E and
        # the runtime flags; everything else travels per request.
        groups = {LLAMA: _LLAMA_ONLY_PARAMS, hf: _HF_ENGINE_PARAMS,
                  "text-model": _TEXT_MODEL_PARAMS}
    elif backend == STRATA:
        # Strata takes the context, KV cache, slots, reasoning, --no-vision and
        # the drafter; its expert placement is its own (-X for its flags).
        groups = {LLAMA: {k: v for k, v in _LLAMA_ONLY_PARAMS.items()
                          if k not in ("reasoning", "no_vision")},
                  hf: _HF_ENGINE_PARAMS,
                  "text-model": {"embeddings": "--embeddings/--no-embeddings"}}
    elif backend == LITERT:
        # LiteRT-LM takes the context and --reasoning/--no-reasoning; its KV
        # cache, slots and the rest are its own (-X for its server's flags).
        groups = {LLAMA: {k: v for k, v in _LLAMA_ONLY_PARAMS.items() if k != "reasoning"},
                  hf: _HF_ENGINE_PARAMS,
                  "llama/vllm/sglang": {k: v for k, v in _TEXT_MODEL_PARAMS.items()
                                        if k != "ctx_size"}}
    else:
        groups = {hf: _HF_ENGINE_PARAMS} if backend == LLAMA else {LLAMA: _LLAMA_ONLY_PARAMS}
    if backend not in (LLAMA, VLLM):
        groups["llama/vllm"] = _LLAMA_VLLM_PARAMS
    for other, foreign in groups.items():
        used = [flag for name, flag in foreign.items()
                if ctx.get_parameter_source(name) == src]
        if used:
            click.echo(f"warning: {other}-only option(s) ignored for {backend}: "
                       f"{', '.join(used)}", err=True)


def _strata_cmd(ctx: click.Context, server: str, model_path: Path, *, name: str, port: int,
                ctx_size: int, kv_quant: str, n_parallel: int | None, reasoning: bool | None,
                vision: bool, draft_spec: str | None, no_draft: bool,
                extra: list[str]) -> list[str]:
    """Strata's command: the KV cache only when --kv-quant was given (else its
    GPU preset's, int8 for Qwen4), and the drafter from --draft (a DFlash2
    folder or .pack) or the one kept beside the GGUF (``.dflash2/``)."""
    explicit = ctx.get_parameter_source("kv_quant") == click.core.ParameterSource.COMMANDLINE
    original = strata_builds.is_original(server)
    if original and backends.strata_family(model_path) != "qwen4":
        raise click.UsageError("The original Strata is set up here for Qwen4 GGUFs; JetBrains' "
                               "fork serves this one (run it without --strata-build).")
    draft = None
    if draft_spec and not no_draft:
        p = Path(draft_spec).expanduser()
        if not p.exists():
            raise click.BadOptionUsage("--draft", f"--draft '{draft_spec}': Strata takes a "
                                       "DFlash2 folder (model.safetensors + config.json) "
                                       "or a packed .pack file.")
        draft = p.resolve()
    elif not no_draft and backends.strata_family(model_path) == "qwen4":
        draft = backends.strata_drafter(model_path)
        if draft is not None:
            click.echo(f"Drafter: DFlash2 at {draft} (--no-draft to leave it out).")
        elif original:
            click.echo(f"No DFlash2 drafter: none at {model_path.parent / '.dflash2'}. "
                       "It writes without one.")
        else:
            click.echo(f"No DFlash2 drafter: none at {model_path.parent / '.dflash2'}. "
                       "Strata drafts with the model's own MTP layer if it has one.")
    if backends.is_jetson() and not any(a.split("=")[0] == "--kv-resident" for a in extra):
        # Strata sizes itself like a graphics card with that much memory and keeps only the newest
        # 16k tokens of KV cache resident; with memory shared with the CPU that streaming only costs
        # (Orin, 128k: decode 25-35 against 46-52 t/s, prefill 517 against 872).
        extra = ["--kv-resident", "0", *extra]
        click.echo("Jetson: the whole KV cache stays resident (-X \"--kv-resident N\" to stream it).")
    cache = registry.strata_cache()
    cache.mkdir(parents=True, exist_ok=True)
    if not original and backends.strata_family(model_path) == "qwen4" and \
            backends.strata_unblock_prepare(model_path, cache, vision):
        click.echo(f"Strata will prepare {Path(model_path).name} again into {cache} "
                   "(the GGUF, its projector or --no-vision changed).")
    return backends.build_strata_cmd(
        server, model_path, name=name, port=port, ctx_size=ctx_size, prepare_dir=cache,
        host=config_mod.get_bind_host(), kv_quant=kv_quant if explicit else None,
        n_parallel=n_parallel, reasoning=reasoning, vision=vision, draft=draft,
        no_draft=no_draft, extra=extra)


def _cv_cmd(backend: str, binary: str, model_path: Path, *, name: str, port: int,
            runtime: dict, extra: list[str]) -> list[str]:
    """The command serving a CV model (see :mod:`llm_runner.cv`).

    onnx: llmctl's KServe v2 server under the onnxruntime venv's Python,
    with the Triton-style config it answers /config with. triton: a
    one-model repository staged under the state dir (the config, and the
    ONNX graph or a TensorRT engine built for this GPU and cached), served
    by tritonserver over HTTP only."""
    try:
        m = cv.load(model_path)
    except cv.CVError as e:
        raise click.UsageError(str(e)) from None
    gpus = runtime.get("gpus") or "all"
    host_gpu = cv.gpu(containers.first_gpu(gpus)) if gpus != containers.NO_GPU else None
    stage = proc.STATE_DIR / "cv" / name
    try:
        if backend == ONNX:
            if m.onnx is None:
                raise click.UsageError(f"{model_path} has a TensorRT engine but no ONNX "
                                       "graph; serve it with --backend triton.")
            stage.mkdir(parents=True, exist_ok=True)
            cfg = stage / "config.json"
            cfg.write_text(json.dumps(cv.server_config(m, name, gpu=host_gpu is not None),
                                      indent=2) + "\n")
            return [binary, "-I", backends.onnx_server_script(), "--model", str(m.onnx),
                    "--name", name, "--host", config_mod.get_bind_host(), "--port",
                    str(port), "--config", str(cfg), *extra]
        if host_gpu is None:
            runtime["gpus"] = containers.NO_GPU
        shipped_ort = bool(m.config and re.search(r'^\s*backend:\s*"onnxruntime"', m.config,
                                                  re.M))
        engine = "tensorrt" if host_gpu and not shipped_ort else "onnxruntime"
        if engine == "onnxruntime":
            if m.onnx is None:
                raise click.UsageError(f"{model_path} has only a TensorRT engine, and this "
                                       "host has no GPU to run it.")
            if m.config and "tensorrt_plan" in m.config:
                click.echo("No GPU here: serving the ONNX graph on Triton's ONNX Runtime "
                           "backend (CPU) instead of TensorRT.")
            model_file = m.onnx
        elif m.onnx is None:
            click.echo("warning: no ONNX graph, so the shipped 1/model.plan is served as is; "
                       "it only loads on the GPU and TensorRT version it was built for.",
                       err=True)
            model_file = m.plan
        else:
            model_file = _triton_engine(m, runtime, host_gpu)
        text = cv.triton_config(m, name, engine=engine, gpu=host_gpu is not None)
        repo = cv.stage_repository(stage / "repo", name, text, model_file)
    except cv.CVError as e:
        raise click.UsageError(str(e)) from None
    click.echo(f"Triton: {engine} on {host_gpu.name if host_gpu else 'CPU'}; repository "
               f"{repo / name}")
    return ["tritonserver", f"--model-repository={repo}", "--http-address",
            config_mod.get_bind_host(), "--http-port", str(port), "--allow-grpc=false",
            "--allow-metrics=false", "--model-control-mode=none", *extra]


def _triton_engine(m: cv.CVModel, runtime: dict, host_gpu: cv.GPU) -> Path:
    """This host's TensorRT engine for ``m``: from the engine cache (keyed by
    the ONNX file, TensorRT version, GPU and build shapes), else built now
    with trtexec in the Triton image."""
    assert m.onnx is not None
    found = images.local_image(runtime["image"], proc.STATE_DIR)
    run_image = found[0] if found else runtime["image"]
    trt = cv.image_tensorrt_version(run_image) or \
        "img-" + (runtime.get("digest") or "").removeprefix("sha256:")[:12]
    inputs, _ = m.io()
    max_batch = m.max_batch(inputs)
    flags = cv.trtexec_flags(m)
    build = cv.EngineBuild(onnx_sha256=cv.sha256(m.onnx), tensorrt=trt, gpu=host_gpu,
                           input=m.input_name(inputs),
                           shapes=cv.build_shapes(m, inputs, max_batch),
                           max_batch=max_batch, flags=flags)
    out = cv.engine_dir(proc.STATE_DIR / "engines", build)
    if (out / "model.plan").is_file():
        click.echo(f"Engine: cached {out / 'model.plan'}")
        return out / "model.plan"
    return cv.build_engine(m, build, out, image=run_image,
                           gpu_args=containers.gpu_args(runtime.get("gpus") or "all"),
                           served_image=runtime["image"], log=click.echo)


def _log_tail(path: str, lines: int = 25) -> str:
    """The last ``lines`` lines of a log, indented; empty if unreadable."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(f.tell() - 64 * 1024, 0))
            tail = f.read().decode("utf-8", "replace").splitlines()[-lines:]
    except OSError:
        return ""
    return "\n".join("  " + line for line in tail)


def _wait_healthy(rec: proc.RunningProcess, timeout: float) -> bool:
    """Poll ``/health`` until the server answers 200, the process dies, or
    ``timeout`` elapses. llama-server, vllm and sglang all expose it; Triton
    answers KServe's ``/v2/health/ready`` instead."""
    url = config_mod.local_url(rec.port, backends.health_path(rec.backend))
    deadline = time.time() + timeout
    spinner = "|/-\\"
    i = 0
    while time.time() < deadline:
        if not proc._alive(rec.pid):
            try:
                os.waitpid(rec.pid, os.WNOHANG)      # it's our child: reap it
            except ChildProcessError:
                pass
            click.echo(f"\rServer exited before becoming healthy. Last lines of "
                       f"{rec.log_file}:", err=True)
            click.echo(_log_tail(rec.log_file), err=True)
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    click.echo("\rReady.                    ")
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        click.echo(f"\rWaiting for {url} {spinner[i % 4]} ", nl=False)
        i += 1
        time.sleep(1.0)
    click.echo(f"\rStill not healthy after {timeout:.0f}s; it may just be slow "
               f"to load — check `llmctl logs {rec.name}`.", err=True)
    return False


class _AliasGroup(click.Group):
    """Commands under a second name, left out of --help."""

    ALIASES = {"ls": "list", "start": "run"}

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        return super().get_command(ctx, self.ALIASES.get(cmd_name, cmd_name))

    def main(self, args=None, *a, **kw):
        # `--node NAME` anywhere: run the command on that node, in this terminal.
        from llm_runner import control
        argv = list(sys.argv[1:] if args is None else args)
        node, rest = control.split_node(argv)
        if node is not None:
            if not control.is_self(node):
                code = control.exec_remote(node, rest)
                if kw.get("standalone_mode", True):
                    sys.exit(code)
                return code
            argv = rest
        return super().main(argv, *a, **kw)


def _node_option(f):
    """``--node`` in a command's --help. `_AliasGroup.main` takes it off the
    command line before click sees it, so it never reaches the command."""
    return click.option(
        "--node", "node", metavar="NAME", expose_value=False,
        help="Run this on another node of the cluster, here in your terminal "
             "(menus and pickers included). The node allows it with `llmctl gateway "
             "control`; NAME can also be a gateway URL, with $LLMCTL_CONTROL_KEY.")(f)


@click.group(cls=_AliasGroup)
@click.version_option(__version__, "--version", "-V", prog_name="llmctl")
@_node_option
def cli() -> None:
    """Manage local model servers (llama-server for GGUF, vllm for HF
    checkpoints).

    Add --node NAME to a command that manages models to run it on another
    node: `llmctl run --node orin`, `llmctl ps --json --node orin`."""


@cli.command()
def version() -> None:
    """Print the llmctl version."""
    click.echo(f"llmctl {__version__}")


@cli.group()
def config() -> None:
    """View and edit persisted configuration."""


@config.command("show")
def config_show() -> None:
    """Show the config file, stored settings, and the effective models dir."""
    stored = config_mod.load()
    exists = config_mod.CONFIG_FILE.exists()
    click.echo(f"Config file: {config_mod.CONFIG_FILE}"
               + ("" if exists else "  (not created yet)"))
    if stored:
        click.echo("\nStored settings:")
        for key, val in stored.items():
            if key in ("cluster_token", "gateway_upstream_key", "gateway_metrics_token"):
                val = "(set; `llmctl registry token` prints the token)" \
                    if key == "cluster_token" else "(set)"
            elif key == "gateway_keys" and isinstance(val, dict):
                val = ", ".join(sorted(val))
            elif key == "gateway_otlp_headers":         # a collector's API key
                val = ", ".join(f"{k}: (set)" for k in val) if isinstance(val, dict) \
                    else "(set)"
            click.echo(f"  {key} = {val}")
    else:
        click.echo("\n(no settings stored)")
    click.echo(f"\nEffective models dir: {registry._resolve_models_dir()}")
    if os.environ.get("LLM_RUNNER_MODELS_DIR"):
        click.echo("  (overridden by $LLM_RUNNER_MODELS_DIR)")
    click.echo("\nBackends:")
    for backend in backends.BACKENDS:
        found = backends.find(backend)
        click.echo(f"  {backend:<6} {found or '(not found)'}")
    for engine in BIN_ENGINES:
        var = backends.bin_env_var(engine)
        if os.environ.get(var):
            click.echo(f"  ({engine} overridden by ${var})")
    if os.environ.get("LLM_RUNNER_DECIDER_DIR"):
        click.echo("  (decider overridden by $LLM_RUNNER_DECIDER_DIR)")
    tc = backends.toolchain_env()
    click.echo("\nCUDA toolchain (vllm/sglang kernel JIT):")
    if not tc:
        click.echo("  (nvcc not found)")
    else:
        limit = backends.nvcc_max_gcc(Path(tc["CUDA_HOME"]))
        click.echo(f"  CUDA_HOME={tc['CUDA_HOME']}"
                   + (f"  (nvcc takes GCC ≤ {limit})" if limit else ""))
        click.echo(f"  CC={tc['CC']}  CXX={tc['CXX']}" if "CC" in tc else
                   "  (no system GCC nvcc accepts — the inherited compilers apply)")
    click.echo("\nRuntimes (`llmctl config runtime`):")
    for backend in containers.CONTAINER_BACKENDS:
        rt = containers.runtime_from_config(backend, stored)
        line = rt["kind"] + (f"  {rt.get('image')}" if rt["kind"] == containers.DOCKER else "")
        click.echo(f"  {backend:<6} {line}")
    click.echo(f"  GPUs via {'CDI' if containers.has_cdi() else '--gpus'}")
    gw_port = config_mod.get_gateway_port()
    click.echo(f"\nGateway: {'off' if gw_port is None else f'port {gw_port}'}")


@config.command("runtime")
@click.argument("backend", required=False,
                type=click.Choice(list(containers.CONTAINER_BACKENDS)))
@click.argument("kind", required=False, type=click.Choice(list(containers.RUNTIMES)))
@click.option("--image", default=None, metavar="REF",
              help="Image for docker, pinned by digest (repo@sha256:…). Default: the "
                   "one this llmctl was tested with (`llmctl images`).")
@click.option("--network", default=None,
              help="Docker network the containers join (default: bridge).")
@click.option("--dns", default=None, metavar="IP[,IP…]",
              help="DNS servers for the containers (docker --dns; default: Docker's). "
                   "On a network without egress, 127.0.0.1 keeps container names "
                   "resolving and stops outside names.")
@click.option("--allow-tag", is_flag=True, default=False,
              help="Accept an image by tag (development only).")
def config_runtime(backend: str | None, kind: str | None, image: str | None,
                   network: str | None, dns: str | None, allow_tag: bool) -> None:
    """Run BACKEND's servers as host processes or Docker containers.

    \b
      llmctl config runtime                       # show
      llmctl config runtime vllm docker           # the tested image
      llmctl config runtime vllm docker --image vllm/vllm-openai@sha256:…
      llmctl config runtime vllm docker --network appnet --dns 127.0.0.1
      llmctl config runtime vllm host

    Applies to new starts; `run --runtime` overrides it per launch. Running
    servers keep the runtime they started with."""
    cfg = config_mod.load()
    if backend is None:
        for b in containers.CONTAINER_BACKENDS:
            rt = containers.runtime_from_config(b, cfg)
            click.echo(f"{b:<6} {rt['kind']}"
                       + (f"  {rt.get('image')}" if rt["kind"] == containers.DOCKER else "")
                       + (f"  network={rt['network']}" if rt.get("network") else "")
                       + (f"  dns={','.join(rt['dns'])}" if rt.get("dns") else ""))
        return
    if kind is None:
        raise click.UsageError("Give the runtime: host or docker.")
    entry: dict = {"kind": kind}
    if kind == containers.DOCKER:
        ref = image or containers.default_image(backend)
        if not ref:
            raise click.UsageError(f"No tested image for {backend}; pass --image.")
        if not containers.is_pinned(ref) and not allow_tag:
            raise click.UsageError(f"{ref} is not pinned by digest (repo@sha256:…); "
                                   "--allow-tag accepts it for development.")
        entry["image"] = ref
        if network:
            entry["network"] = network
        try:
            if dns_ips := containers.parse_dns(dns):
                entry["dns"] = dns_ips
        except ValueError as e:
            raise click.BadOptionUsage("--dns", str(e)) from None
        if containers.inspect_image(ref) is None:
            click.echo(f"note: {ref} is not on this host yet; `docker pull` or "
                       "`docker load` it before starting a model.", err=True)
    elif image or network or dns:
        raise click.UsageError("--image, --network and --dns only apply to docker.")
    runtimes = dict(cfg.get("runtime") or {})
    runtimes[backend] = entry
    config_mod.update(runtime=runtimes)
    click.echo(f"{backend}: {kind}" + (f"  {entry['image']}" if "image" in entry else ""))


@cli.group("images", invoke_without_command=True)
@click.option("--json", "as_json", is_flag=True, help="Print images.json as shipped.")
@click.option("--protect", is_flag=True,
              help="Tag present images that have no tag, so `docker image prune` "
                   "doesn't delete them.")
@click.pass_context
def images_cmd(ctx: click.Context, as_json: bool, protect: bool) -> None:
    """The container images this llmctl version was tested with, and images
    loaded from archives.

    An image pulled by digest or loaded from an archive has no tag, and
    `docker image prune` deletes such images; --protect tags them
    llmctl/<repo>:<digest>. llmctl never runs an image by that tag."""
    if ctx.invoked_subcommand is not None:
        return
    imgs = containers.expected_images()
    if as_json:
        click.echo(json.dumps({"schema": "llmctl-images/1", "llmctl": __version__,
                               "images": imgs}, indent=2))
        return
    refs = {e["image"]: (backend, e.get("tag", "")) for backend, e in imgs.items()}
    for ref in images.loaded(proc.STATE_DIR):
        refs.setdefault(ref, ("loaded", ""))
    unprotected = 0
    for ref, (label, tag) in refs.items():
        found = images.local_image(ref, proc.STATE_DIR)
        if found is None:
            state = "not on this host"
        else:
            state = "present" + (f", loaded as {found[1][7:19]}" if found[0] != ref else "")
            if images.dangling(ref, proc.STATE_DIR):
                if protect:
                    state += f", now tagged {images.protect(ref, found[1])}"
                else:
                    state += ", no tag (prune would delete it)"
                    unprotected += 1
        click.echo(f"{label:<6} {ref}\n       {tag + '  ' if tag else ''}{state}")
    if unprotected:
        click.echo(f"\n{unprotected} image(s) have no tag; `llmctl images --protect` "
                   "keeps `docker image prune` from deleting them.", err=True)


@images_cmd.command("load")
@click.argument("archive", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print one JSON result on stdout; messages go to stderr.")
def images_load(archive: Path, as_json: bool) -> None:
    """Load a `docker save` archive so llmctl can run it offline.

    Before loading, the archive's image is checked against the registry
    chain: the one `llmctl images save` put in the archive, or for a plain
    `docker save` archive, the config digests in images.json. After `docker
    load`, the image's ID must be the archive's config digest (classic
    store) or its manifest digest (containerd store). llmctl records the ID,
    runs the pinned ref by it, and tags the image so prune leaves it.

    \b
    Exit codes: 0 loaded, 3 not a docker save archive or no chain names its
    image, 4 a digest doesn't match, 6 docker unavailable, 1 anything else.
    """
    if not as_json:
        click.echo(f"Checking {archive} ...", err=True)
    try:
        result = images.load(archive, proc.STATE_DIR)
    except bundle.BundleError as e:
        _bundle_fail(e, as_json)
        return
    if as_json:
        click.echo(json.dumps(result, indent=2))
        return
    click.echo(f"Loaded {result['ref']}\n  {result['platform']}, image {result['image_id']} "
               f"(checked through {result['verified_by']}), tagged {result['tag']}")
    if result["platform"] != result["host_platform"]:
        click.echo(f"warning: this host is {result['host_platform']}; the image won't run here.",
                   err=True)


@images_cmd.command("save")
@click.argument("image")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True,
              help="Archive to write.")
@click.option("--platform", "plat", default=None,
              help="Platform of the local image (default: this host's, e.g. linux/amd64).")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print one JSON result on stdout; messages go to stderr.")
def images_save(image: str, output: Path, plat: str | None, as_json: bool) -> None:
    """Write IMAGE (repo@sha256:… or a backend name) to an archive that
    `llmctl images load` checks offline.

    It's a `docker save` archive with one more file, llmctl-image.json,
    holding the registry's index and manifest for the image (read with
    skopeo, which must be installed). Plain `docker load` still reads it.

    \b
    Exit codes: 0 written, 3 not pinned by digest, 4 the local image isn't
    the registry's, 6 not on this host / skopeo missing / registry
    unreachable, 1 anything else.
    """
    ref = containers.default_image(image) if image in containers.CONTAINER_BACKENDS else image
    if not ref:
        raise click.BadArgumentUsage(f"No shipped image for {image}.")
    if not as_json:
        click.echo(f"Saving {ref} ...", err=True)
    try:
        result = images.save(ref, output, proc.STATE_DIR, plat)
    except bundle.BundleError as e:
        _bundle_fail(e, as_json)
        return
    if as_json:
        click.echo(json.dumps(result, indent=2))
        return
    click.echo(f"Wrote {result['file']} ({_fmt_size(result['size']).strip()}): {ref}, "
               f"{result['platform']}, config {result['config']}")


def _engine_bin_command(engine: str) -> None:
    """Register `llmctl config <engine>-bin`."""
    @config.command(f"{engine}-bin")
    @click.argument("path", required=False,
                    type=click.Path(dir_okay=False, path_type=Path))
    @click.option("--clear", is_flag=True, help="Forget the stored path.")
    def command(path: Path | None, clear: bool) -> None:
        if clear:
            config_mod.set_engine_bin(engine, None)
            click.echo(f"{engine}_bin cleared")
            return
        if path is None:
            configured = config_mod.get_engine_bin(engine)
            if configured:
                click.echo(str(configured))
            else:
                found = backends.find_engine(engine)
                click.echo(f"(not set; {'auto-detected ' + found if found else engine + ' not found'})")
            return
        if not path.expanduser().is_file():
            click.echo(f"warning: {path} does not exist", err=True)
        saved = config_mod.set_engine_bin(engine, path)
        click.echo(f"{engine}_bin set to {saved}")
        var = backends.bin_env_var(engine)
        if os.environ.get(var):
            click.echo(f"note: ${var} is set and overrides this.", err=True)

    if engine == OMNI:
        command.help = (
            "Persist the path to vLLM-Omni's `vllm` CLI, or print it when PATH is "
            "omitted.\n\nOnly needed when it lives somewhere llmctl doesn't look: "
            "~/.venvs/vllm-omni, or a uv tool named vllm-omni (`vllm` on PATH is "
            "plain vLLM and never used for it). Example:\n\n"
            "\b\n  llmctl config omni-bin ~/envs/vllm-omni/bin/vllm")
        return
    if engine == ONNX:
        command.help = (
            "Persist the Python of the venv holding onnxruntime (the onnx backend runs "
            "llmctl's server with it), or print it when PATH is omitted.\n\nOnly needed "
            "when the venv isn't ~/.venvs/onnxruntime. Example:\n\n"
            "\b\n  llmctl config onnx-bin ~/envs/ort/bin/python")
        return
    command.help = (
        f"Persist the path to the `{engine}` CLI, or print it when PATH is omitted.\n\n"
        f"Only needed when {engine} lives somewhere llmctl doesn't look: PATH, the "
        f"venv `uv tool install {engine}` made, or ~/.venvs/{engine}. Example:\n\n"
        f"\b\n  llmctl config {engine}-bin ~/envs/{engine}/bin/{engine}")


for _engine in BIN_ENGINES:
    _engine_bin_command(_engine)


@config.command("decider-dir")
@click.argument("path", required=False,
                type=click.Path(file_okay=False, path_type=Path))
@click.option("--clear", is_flag=True, help="Forget the stored path.")
def config_decider_dir(path: Path | None, clear: bool) -> None:
    """Persist the Mapika/decider clone dir (its .venv*/bin/uvicorn serves
    decider checkpoints), or print it when PATH is omitted. Example:

      llmctl config decider-dir /fast/ml/jev/decider
    """
    if clear:
        config_mod.set_decider_dir(None)
        click.echo("decider_dir cleared")
        return
    if path is None:
        configured = config_mod.get_decider_dir()
        click.echo(str(configured) if configured else "(not set)")
        return
    resolved = Path(path).expanduser().resolve()
    if not (resolved / "decider" / "serve.py").is_file():
        click.echo(f"warning: {resolved}/decider/serve.py does not exist", err=True)
    saved = config_mod.set_decider_dir(resolved)
    click.echo(f"decider_dir set to {saved}")
    if os.environ.get("LLM_RUNNER_DECIDER_DIR"):
        click.echo("note: $LLM_RUNNER_DECIDER_DIR is set and overrides this.", err=True)


@config.command("strata-cache")
@click.argument("path", required=False, type=click.Path(file_okay=False, path_type=Path))
@click.option("--clear", is_flag=True, help="Back to the default.")
def config_strata_cache(path: Path | None, clear: bool) -> None:
    """Where the strata backend keeps the models it prepares (a Qwen4 GGUF
    becomes a trunk and a repacked copy of its experts, about the size of
    the GGUF), or print it when PATH is omitted. Default: .strata-prepared in
    the models dir. Example:

      llmctl config strata-cache /data/strata/prepared
    """
    if clear:
        config_mod.set_path_setting("strata_cache", None)
    elif path is not None:
        config_mod.set_path_setting("strata_cache", path)
    click.echo(str(registry.strata_cache()))


@config.command("gateway")
@click.argument("port", required=False, type=click.IntRange(1, 65535))
@click.option("--off", is_flag=True, help="Don't start the gateway with the first model.")
def config_gateway(port: int | None, off: bool) -> None:
    """Set the all-models gateway port (default 9000), or turn it off.

    The gateway starts with the first `llmctl run` and serves every running
    model on one port. With no PORT, print the current setting.
    """
    if off:
        config_mod.set_gateway_port(None)
        click.echo("gateway off (a running one keeps going: `llmctl gateway stop`)")
        return
    if port is None:
        current = config_mod.get_gateway_port()
        click.echo("off" if current is None else str(current))
        return
    config_mod.set_gateway_port(port)
    click.echo(f"gateway port set to {port}")
    gw = _gateway_record()
    if gw and gw.port != port:
        click.echo(f"note: the running gateway is on {gw.port}; "
                   "`llmctl gateway stop && llmctl gateway start` moves it.", err=True)


@config.command("gateway-log")
@click.argument("fmt", required=False, type=click.Choice(["text", "json"]))
def config_gateway_log(fmt: str | None) -> None:
    """Set the gateway's log format: text (default) or json (one JSON object
    per line, for Vector/Loki/VictoriaLogs). JSON request lines carry
    request_id, trace_id, model, status, timings and token counts, never
    prompt or reply text. Takes effect at `llmctl gateway restart`.
    LLM_RUNNER_GATEWAY_LOG overrides it. With no FMT, print the setting."""
    if fmt is None:
        click.echo(config_mod.load().get("gateway_log_format") or "text")
        return
    config_mod.update(gateway_log_format=None if fmt == "text" else fmt)
    click.echo(f"gateway log format: {fmt} (from the next `llmctl gateway restart`)")


@config.command("gateway-otlp")
@click.argument("endpoint", required=False)
@click.option("--protocol", type=click.Choice(["json", "protobuf"]), default=None,
              help="OTLP/HTTP encoding. Default json; Phoenix takes protobuf only.")
@click.option("--header", "headers", multiple=True, metavar="NAME=VALUE",
              help="A header on every export, e.g. 'Authorization=Bearer <key>' for a "
                   "Phoenix with auth on. Repeatable; replaces the saved ones.")
@click.option("--clear", is_flag=True, help="Stop exporting spans.")
def config_gateway_otlp(endpoint: str | None, protocol: str | None, headers: tuple[str, ...],
                        clear: bool) -> None:
    """Export the gateway's trace spans over OTLP/HTTP to a collector, e.g.
    http://lab:4318, or straight to Phoenix (http://lab:6006, --protocol
    protobuf). Off by default: nothing leaves this machine. Trace context
    (traceparent) reaches the models either way. Spans carry no prompts or
    replies (README: Traces). Takes effect at `llmctl gateway restart`;
    LLM_RUNNER_GATEWAY_OTLP, _OTLP_PROTOCOL and _OTLP_HEADERS override it.
    With no arguments, print the setting (header values hidden)."""
    if clear:
        config_mod.update(gateway_otlp_endpoint=None, gateway_otlp_protocol=None,
                          gateway_otlp_headers=None)
        click.echo("gateway span export: off (from the next `llmctl gateway restart`)")
        return
    if endpoint is None and protocol is None and not headers:
        cfg = config_mod.load()
        url = cfg.get("gateway_otlp_endpoint")
        if not url:
            click.echo("off")
            return
        click.echo(f"{url}  ({cfg.get('gateway_otlp_protocol') or 'json'})"
                   + "".join(f"\n  header {k}: (set)" for k in cfg.get("gateway_otlp_headers") or {}))
        for key, project in (cfg.get("gateway_otlp_projects") or {}).items():
            click.echo(f"  project {project or '(not exported)'}: "
                       f"{'every other call' if key == '*' else 'key ' + key}")
        return
    if endpoint is None and not config_mod.load().get("gateway_otlp_endpoint"):
        raise click.UsageError("Give the ENDPOINT first, e.g. http://lab:6006.")
    changes: dict = {}
    if endpoint is not None:
        u = urllib.parse.urlsplit(endpoint)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise click.BadParameter("an http(s):// URL, e.g. http://collector:4318",
                                     param_hint="ENDPOINT")
        changes["gateway_otlp_endpoint"] = endpoint.rstrip("/")
    if protocol is not None:
        changes["gateway_otlp_protocol"] = None if protocol == "json" else protocol
    if headers:
        parsed = {}
        for h in headers:
            name, eq, value = h.partition("=")
            if not eq or not re.fullmatch(r"[A-Za-z0-9-]+", name.strip()):
                raise click.BadParameter(f"{name.strip() or h!r}: NAME=VALUE",
                                         param_hint="--header")
            parsed[name.strip()] = value.strip()
        changes["gateway_otlp_headers"] = parsed
    config_mod.update(**changes)
    cfg = config_mod.load()
    url = cfg["gateway_otlp_endpoint"]
    click.echo(f"gateway spans go to {url}{'' if url.endswith('/v1/traces') else '/v1/traces'} "
               f"as {cfg.get('gateway_otlp_protocol') or 'json'} "
               "(from the next `llmctl gateway restart`)")


@config.command("gateway-otlp-project")
@click.argument("key", required=False)
@click.argument("project", required=False)
@click.option("--remove", is_flag=True, help="Forget KEY's project.")
def config_gateway_otlp_project(key: str | None, project: str | None, remove: bool) -> None:
    """Send the spans of calls made with API key KEY (its name, from
    `llmctl gateway key`) to Phoenix project PROJECT, as the resource
    attribute openinference.project.name. KEY '*' is every other call
    (no key, or one without a project); without it those carry no project
    (Phoenix's default). PROJECT 'none' exports no spans for those calls.
    Takes effect at `llmctl gateway restart`. With no arguments, list them."""
    projects = dict(config_mod.load().get("gateway_otlp_projects") or {})
    if key is None:
        for k, v in projects.items():
            click.echo(f"{k}\t{v or '(not exported)'}")
        if not projects:
            click.echo("(none: spans carry no project)")
        return
    if remove:
        if projects.pop(key, None) is None:
            raise click.UsageError(f"No project is set for {key!r}.")
    elif not project:
        raise click.UsageError("Give a PROJECT, or --remove.")
    else:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.:/-]{0,127}", project):
            raise click.BadParameter("letters, digits, spaces and '_.:/-', up to 128",
                                     param_hint="PROJECT")
        projects[key] = "" if project == "none" else project
    config_mod.update(gateway_otlp_projects=projects or None)
    click.echo(f"{key}: {'removed' if remove else project if project != 'none' else 'not exported'} "
               "(from the next `llmctl gateway restart`)")


@config.command("bind")
@click.argument("host", required=False)
@click.option("--reset", is_flag=True, help=f"Back to {config_mod.DEFAULT_BIND_HOST} "
                                           "(every interface).")
def config_bind(host: str | None, reset: bool) -> None:
    """Set the address the gateway and every backend listen on.

    The default, 0.0.0.0, listens on every interface. 127.0.0.1 keeps
    everything on this machine, behind whatever proxy fronts it. Applies to
    what starts next; running models and the gateway keep their address until
    restarted (`llmctl restart`). With no HOST, print the current setting.
    """
    if reset:
        host = config_mod.DEFAULT_BIND_HOST
    if host is None:
        click.echo(config_mod.get_bind_host())
        return
    try:
        socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise click.BadParameter(f"can't resolve '{host}': {e}", param_hint="HOST")
    config_mod.set_bind_host(host)
    click.echo(f"bind address set to {host}")
    if config_mod.get_cluster().enabled and host in ("127.0.0.1", "localhost", "::1"):
        click.echo("warning: this machine is in a cluster; other nodes can't reach a "
                   "gateway on loopback.", err=True)
    if proc.list_running():
        click.echo("note: running processes keep their address until restarted "
                   "(`llmctl restart`).", err=True)


@config.command("route")
@click.argument("how", required=False, type=click.Choice(["soonest", "default"]))
def config_route(how: str | None) -> None:
    """Set how this machine's gateway chooses between copies of a model.

    \b
    soonest  the copy that will finish the call first, by its line, the part of
             the chat it still has cached and its speed
    default  by node priority, moving on when a copy is busy. A set's role with
             several copies (`llmctl set scale`) is routed soonest all the same.

    Applies at once, to calls that reach this machine's gateway. One call can
    ask for something else with the X-Llmctl-Route header. With no argument,
    print the current setting."""
    if how is None:
        click.echo(config_mod.route_from(config_mod.load()) or "default")
        return
    config_mod.update(gateway_route=None if how == "default" else how)
    click.echo(f"calls to a model with several copies: {how}")


@config.command("offline")
@click.argument("state", required=False, type=click.Choice(["on", "off"]))
def config_offline(state: str | None) -> None:
    """Never reach Hugging Face: on an air-gapped host, or to be sure.

    On: `download` and `update` refuse, and every backend starts with
    HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1, so it loads from disk or
    fails rather than trying the network. LLM_RUNNER_OFFLINE=1 (or 0)
    overrides the setting. With no STATE, print whether it is on.
    """
    if state is None:
        on = config_mod.is_offline()
        why = " (from LLM_RUNNER_OFFLINE)" if os.environ.get("LLM_RUNNER_OFFLINE") else ""
        click.echo(("on" if on else "off") + why)
        return
    config_mod.set_offline(state == "on")
    click.echo(f"offline mode {state}")
    if proc.list_running():
        click.echo("note: running models keep their environment until restarted "
                   "(`llmctl restart`).", err=True)


def _require_online(what: str) -> None:
    if config_mod.is_offline():
        raise click.UsageError(
            f"Offline mode is on, so `{what}` won't reach Hugging Face. Copy the model "
            f"from another node with `llmctl sync`, or into {MODELS_DIR} by hand, or "
            "`llmctl config offline off`.")


@config.command("models-dir")
@click.argument("path", required=False,
                type=click.Path(file_okay=False, path_type=Path))
@click.option("--create", is_flag=True,
              help="Create the directory if it does not exist.")
def config_models_dir(path: Path | None, create: bool) -> None:
    """Persist the models directory, or print it when PATH is omitted."""
    if path is None:
        configured = config_mod.get_models_dir()
        if configured:
            click.echo(str(configured))
        else:
            click.echo(f"(not set; using {registry._resolve_models_dir()})")
        return
    resolved = Path(path).expanduser().resolve()
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    elif not resolved.exists():
        click.echo(f"warning: {resolved} does not exist "
                   "(pass --create to make it)", err=True)
    saved = config_mod.set_models_dir(resolved)
    click.echo(f"models_dir set to {saved}")
    if os.environ.get("LLM_RUNNER_MODELS_DIR"):
        click.echo("note: $LLM_RUNNER_MODELS_DIR is set and overrides this.",
                   err=True)


@cli.command("list")
@click.option("--sort", "sort_by", type=click.Choice(["key", "used", "size"]), default="key",
              show_default=True,
              help="Order: by key, by last use (most recent first), or by size (largest first).")
@click.option("-t", "by_time", is_flag=True, help="Same as --sort used.")
@click.option("--label", "with_labels", multiple=True, metavar="LABEL",
              help="Only models with this label (repeat: with all of them). "
                   "`llmctl label` lists the labels.")
@click.option("--json", "as_json", is_flag=True,
              help="Machine-readable JSON: models_dir and the models, in the chosen order.")
def list_cmd(sort_by: str, by_time: bool, with_labels: tuple[str, ...], as_json: bool) -> None:
    """List models discovered on disk under MODELS_DIR (also `llmctl ls`).

    GGUF files are served by llama-server; Hugging Face checkpoint
    directories (config.json + safetensors) by vllm, or by decider.serve when
    they carry a decider_config.json; diffusers pipelines (model_index.json,
    e.g. FLUX.1) by vLLM-Omni (backend omni) for image generation.

    LAST USED is the model's last request through this machine's gateway, or
    its last start by `llmctl run`, whichever is later. A request straight to
    a model's port (such as `speedtest`) doesn't count.

    LABELS says what each model is or can do (chat, vision, reasoning, tools,
    embed, image, decide, ...): detected from its files, with your changes
    (`llmctl label`).

    Your pins come first, in their own order (`llmctl pin`).
    """
    specs = discover_models()
    tags = {key: labels_mod.of_spec(spec) for key, spec in specs.items()}
    if with_labels:
        want = {labels_mod.check_name(x) for x in with_labels}
        specs = {k: v for k, v in specs.items() if want <= set(tags[k])}
    pinned = [r for r in _pin_rows(tags) if not with_labels or r["model"] in specs]
    used = _last_used(specs)
    if by_time or sort_by == "used":
        specs = dict(sorted(specs.items(), key=lambda kv: (-(used.get(kv[0]) or 0), kv[0])))
    elif sort_by == "size":
        specs = dict(sorted(specs.items(), key=lambda kv: (-(kv[1].size or 0), kv[0])))
    if as_json:
        click.echo(json.dumps({"models_dir": str(MODELS_DIR), "pins": pinned, "models": [
            {"key": key, "backend": spec.backend, "size": spec.size,
             "last_used": used.get(key), "vision": spec.has_vision, "draft": spec.has_draft,
             "decision": spec.decision, "labels": tags[key], "path": str(spec.model_path)}
            for key, spec in specs.items()]}, indent=2))
        return
    click.echo(f"Models dir: {MODELS_DIR}")
    if pinned:
        click.echo("")
        _print_pins(pinned)
    if not specs:
        click.echo(f"\n(no models labelled {', '.join(with_labels)})" if with_labels else
                   "\n(no models found — use `llmctl download <repo>` to fetch one)")
        return
    key_w = max(20, max(len(k) for k in specs))
    tag_w = max(6, max(len(",".join(tags[k])) for k in specs))
    sources = {key: _read_source(s.model_path if s.model_path.is_dir() else s.model_path.parent)
               for key, s in specs.items()}
    click.echo("")
    click.echo(f"{'KEY':<{key_w}}  {'BACKEND':<7}  {'SIZE':>8}  {'LAST USED':<10}  "
               f"{'LABELS':<{tag_w}}  {'DRAFT':<6}  {'REVISION':<12}  {'LICENSE':<12}  PATH")
    click.echo("-" * (key_w + tag_w + 91))
    for key, spec in specs.items():
        size = _fmt_size(spec.size).strip()
        draft = "yes" if spec.has_draft else ""
        src = sources[key]
        meta = _cv_meta(spec) if not (src.get("license") and src.get("revision")) else {}
        rev = str(src.get("revision") or meta.get("revision") or meta.get("version") or "")[:12]
        lic = str(src.get("license") or meta.get("license") or "")[:12]
        rel = spec.model_path.relative_to(MODELS_DIR) if spec.model_path.is_relative_to(MODELS_DIR) else spec.model_path
        last = usage_mod.ago(used.get(key))
        click.echo(f"{key:<{key_w}}  {spec.backend:<7}  {size:>8}  {last:<10}  "
                   f"{','.join(tags[key]):<{tag_w}}  {draft:<6}  {rev:<12}  {lic:<12}  {rel}")


def _last_used(specs: dict) -> dict[str, float | None]:
    """``{key: last use}``: usage.json by model path; for a model without an
    entry, its latest start in events.jsonl (under its key)."""
    recorded = usage_mod.load()
    starts: dict[str, float] | None = None
    out: dict[str, float | None] = {}
    for key, spec in specs.items():
        t = usage_mod.last_used(recorded.get(str(spec.model_path)))
        if t is None:
            if starts is None:
                starts = usage_mod.starts_from_events()
            t = starts.get(key)
        out[key] = t
    return out


def _cv_meta(spec: ModelSpec) -> dict:
    """A CV model folder's model.toml (licence, revision, version), for what
    its recorded source lacks (a folder made by hand, or downloaded)."""
    if spec.backend != ONNX:
        return {}
    try:
        return cv.load(spec.model_path).meta
    except cv.CVError:
        return {}


def _profile_flags(values: dict) -> str:
    """A profile's values as the `run` flags they stand for."""
    opts = {p.name: p for p in run.params if isinstance(p, click.Option)}
    out = []
    for name, value in values.items():
        o = opts.get(name)
        if o is None:
            continue
        if o.is_flag:
            if value:
                out.append(o.opts[0])
        elif value is not None:
            out.append(f"{o.opts[0]} {value}")
    return " ".join(out) or "(defaults)"


@cli.group("profile", invoke_without_command=True)
@click.pass_context
def profile_group(ctx: click.Context) -> None:
    """Launch profiles: named sets of `run` options.

    Pick one in the launch menu's Profile row, or with `llmctl run MODEL
    --profile NAME`. Save your own from the menu (Save as profile…).
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(profile_list)


@profile_group.command("list")
def profile_list() -> None:
    """List the built-in profiles and yours."""
    from llm_runner import launch
    rows = [("last", "any model", "its last run (launch.json)", ""),
            ("default", "any model", "as the model ships: its sampling and reasoning", "")]
    rows += [(p.name, p.audience, p.blurb,
              _profile_flags(p.values)) for p in launch.PROFILES]
    rows += [(n, f"chat on {r.get('backend', '?')}", "yours", _profile_flags(r["values"]))
             for n, r in sorted(launch.user_profiles().items())]
    w = [max(len(r[i]) for r in rows) for i in range(3)]
    click.echo(f"{'NAME':<{w[0]}}  {'FOR':<{w[1]}}  {'USE':<{w[2]}}  SETS")
    for name, for_, use, sets in rows:
        click.echo(f"{name:<{w[0]}}  {for_:<{w[1]}}  {use:<{w[2]}}  {sets}".rstrip())
    click.echo("\nchat: llama or vllm, not decision or embedding models. A profile "
               "resets the rows it doesn't set to their defaults; the group stays.")


@profile_group.command("rm")
@click.argument("name")
def profile_rm(name: str) -> None:
    """Delete one of your profiles."""
    from llm_runner import launch
    if name in launch.RESERVED:
        raise click.UsageError(f"'{name}' is built in.")
    if not launch.delete_profile(name):
        raise click.UsageError(f"No profile '{name}'. Yours: "
                               + (", ".join(launch.user_profiles()) or "(none)"))
    click.echo(f"Deleted profile '{name}'.")


# --------------------------------------------------------------- pins --

def _pins() -> list[dict]:
    """The pins; a pins.json that can't be read is said once and counts as none."""
    try:
        return pins_mod.load()
    except pins_mod.PinError as e:
        click.echo(f"warning: {e}", err=True)
        return []


def _pin_options(args: list[str], backend: str, *, binary: str | None = None
                 ) -> tuple[list[str], list[tuple[str, str | None]]]:
    """A launch's ``run`` argv (without ``--port``) as a pin holds it:
    ``(what comes before the options, the options)``. Left out is whose run it was
    (``--owner``, ``--dedicated``: gpuq adds both to its jobs), and
    ``--gpu-mem`` where it does nothing. ``binary`` is the llama-server it runs
    on, pinned when the launch leaves that to the machine's default: a build
    that's fine today may not be tomorrow's default."""
    ctx = run.make_context("run", list(args))
    src = click.core.ParameterSource
    # engines that size themselves and ignore --gpu-mem (gpuq adds it to every job)
    drop = ["owner", "dedicated"] + (["gpu_mem"] if backend in (LLAMA, STRATA, LITERT)
                                     else [])
    if proc.copy_of(ctx.params["ft_name"] or ""):
        drop.append("ft_name")          # which copy it was
    for name in drop:
        ctx.set_parameter_source(name, src.DEFAULT)
    if binary and not ctx.params["llama_bin"]:
        ctx.params["llama_bin"] = llama_builds.name_of(binary) or binary
        ctx.set_parameter_source("llama_bin", src.COMMANDLINE)
    model = ctx.params["model"]
    return [model] if model else [], _run_option_pairs(ctx)


def _pin_args(args: list[str], backend: str, *, binary: str | None = None) -> list[str]:
    head, options = _pin_options(args, backend, binary=binary)
    return head + [x for flag, value in options
                   for x in ((flag,) if value is None else (flag, value))]


def _pin_settings(pin: dict) -> str:
    try:
        return pins_mod.summary(_pin_options(pin["args"], pin["backend"])[1])
    except click.ClickException:
        return shlex.join(pin["args"][1:])      # an option this llmctl doesn't have


def _launch_args(spec: proc.LaunchSpec, live: proc.RunningProcess | None) -> list[str] | None:
    """``spec``'s launch as a pin would hold it; None if it can't be one (an
    endpoint, the gateway, or started before llmctl kept a launch's options)."""
    if not spec.run_args or spec.backend in (GATEWAY, *backends.PROXIES):
        return None
    binary = None
    if spec.backend == LLAMA and (spec.runtime or {}).get("kind") != containers.DOCKER:
        binary = llama_builds.running(live.pid) if live else None
        if not binary or Path(binary).name != llama_builds.BINARY:
            try:
                binary = llama_builds.resolve(spec.llama_bin, spec.env)
            except llama_builds.BuildError:
                binary = None
    try:
        return _pin_args(spec.run_cmd()[1:-2], spec.backend, binary=binary)   # -2: --port N
    except click.ClickException:
        return None


def _launches() -> dict[str, tuple[proc.LaunchSpec, proc.RunningProcess | None, list[str]]]:
    """What can be pinned: every model started and not stopped, running or not."""
    live = {p.name: p for p in proc.list_running()}
    out = {}
    for spec in [*proc.autostart_list(), *proc.paused_list()]:
        args = _launch_args(spec, live.get(spec.name))
        if args is not None:
            out[spec.name] = (spec, live.get(spec.name), args)
    return out


def _pin_of(args: list[str], pins: list[dict]) -> str | None:
    """The pin that stands for a launch."""
    for p in pins:
        try:
            if _pin_args(p["args"], p["backend"]) == args:
                return p["name"]
        except click.ClickException:
            continue
    return None


def _launch_named(identifier: str) -> str:
    """``identifier``, or for a pin's name the model that is up (running,
    paused or crashed) as that pin. A model's own name or PID comes first."""
    if proc.find(identifier) or proc.autostart_find(identifier):
        return identifier
    try:
        pin = pins_mod.find(identifier)
    except pins_mod.PinError:
        pin = None
    if pin is None:
        return identifier
    copies = {n: args for n, (_, _, args) in _launches().items()
              if proc.base_name(n) == pin["model"]}
    mine = [n for n, args in copies.items() if _pin_of(args, [pin])]
    if len(mine) == 1:
        return mine[0]
    if mine:
        raise click.UsageError(f"{identifier} is up {len(mine)} times; name one: "
                               f"{', '.join(mine)}.")
    if copies:
        raise click.UsageError(f"Nothing is up as the pin '{identifier}'. {', '.join(copies)} "
                               "is, with other settings; use that name.")
    raise click.UsageError(f"The pin '{identifier}' isn't up (`llmctl run {identifier}` "
                           "starts it).")


def _pins_running() -> dict[str, str | None]:
    """``{model: the pin it runs as}``."""
    pins = _pins()
    return {name: _pin_of(args, pins) for name, (_, _, args) in _launches().items()} \
        if pins else {}


def _launch_state(spec: proc.LaunchSpec, live: proc.RunningProcess | None, states: dict) -> str:
    if live is None and spec.paused:
        return "paused"
    return _ps_state(states.get(spec.name), alive=live is not None)["state"] or "running"


def _pin_rows(tags: dict[str, list[str]] | None = None) -> list[dict]:
    """The pins as ``list --json`` gives them. ``state`` is the model's when it
    runs as this pin, ``model_state`` the model's however it runs; null when
    it isn't up (or paused, or crashed)."""
    from llm_runner import supervisor
    pins = _pins()
    if not pins:
        return []
    specs, up, states = discover_models(), _launches(), supervisor.read_states()
    rows = []
    for p in pins:
        key = p["args"][0] if p["args"] and not p["args"][0].startswith("-") else None
        spec = specs.get(registry.resolve_key(key, specs)[0] or "") if key else None
        state, args = None, []
        # The model or a copy of it (ID~2): one that runs as this pin, if any.
        copies = [up[n] for n in sorted(up) if proc.base_name(n) == p["model"]]
        if copies:
            launch, live, args = next((c for c in copies if _pin_of(c[2], [p])), copies[0])
            state = _launch_state(launch, live, states)
        rows.append({
            "name": p["name"], "model": p["model"], "backend": p["backend"],
            "run_args": p["args"], "settings": _pin_settings(p),
            "vram_mib": p.get("vram_mib"), "pinned_at": p.get("pinned_at"),
            "on_disk": spec is not None or key is None,
            "size": spec.size if spec else None,
            "labels": (tags or {}).get(spec.key) or labels_mod.of_spec(spec) if spec else [],
            "state": state if state and _pin_of(args, [p]) else None,
            "model_state": state})
    return rows


def pins_report() -> list[dict]:
    """This machine's pins as its gateway tells the registry (sets): name,
    model, backend, vram_mib, ram_mib, group, gpu (its ``--gpu``), and
    ``launches``: what runs as this pin (``launch``: the first of them)."""
    pins = _pins()
    if not pins:
        return []
    specs, up = discover_models(), _launches()
    out = []
    for p in pins:
        key = p["args"][0] if p["args"] and not p["args"][0].startswith("-") else None
        spec = specs.get(registry.resolve_key(key, specs)[0] or "") if key else None
        launches, group = [], None
        for name, (spec_l, live, args) in up.items():
            if proc.base_name(name) == p["model"] and live is not None and _pin_of(args, [p]):
                launches.append(name)
                group = (registry.split_groups(spec_l.group) or [""])[0]
        launches.sort()             # ID before ID~2
        if group is None:
            given = next((p["args"][i + 1] for i, a in enumerate(p["args"][:-1])
                          if a == "--group"), None)
            group = (registry.split_groups(given)[:1] or [""])[0] if given is not None else \
                registry.default_group(spec.model_path) if spec else ""
        out.append({"name": p["name"], "model": p["model"], "backend": p["backend"],
                    "vram_mib": p.get("vram_mib"), "ram_mib": p.get("ram_mib"),
                    "gpu": next((p["args"][i + 1] for i, a in enumerate(p["args"][:-1])
                                 if a == "--gpu"), "auto"),
                    "group": "" if group == "none" else group,
                    "launch": launches[0] if launches else None, "launches": launches})
    return out


def _pin_state_text(row: dict) -> str:
    if not row["on_disk"]:
        return "not on disk"
    if row["model_state"] and not row["state"]:
        return f"{row['model_state']}, changed"
    return row["state"] or "-"


def _print_pins(rows: list[dict]) -> None:
    cells = [(r["name"], r["model"],
              f"{r['vram_mib'] / 1024:.1f}G" if r["vram_mib"] else "-",
              _pin_state_text(r), r["settings"]) for r in rows]
    head = ("PIN", "MODEL", "GPU", "STATE", "SETTINGS")
    w = [max(len(c[i]) for c in [head, *cells]) for i in range(4)]
    for c in [head, None, *cells]:
        click.echo("-" * (sum(w) + 30) if c is None else
                   "  ".join([*(f"{x:<{w[i]}}" for i, x in enumerate(c[:4])), c[4]]).rstrip())
    if any(r["model_state"] and not r["state"] and r["on_disk"] for r in rows):
        click.echo("changed = the model is up, but not as it was pinned.")


def _run_pin(ctx: click.Context, pin: dict) -> None:
    """``llmctl run`` PIN: the pin's options, then those typed with it (which win)."""
    for name, flag in (("profile", "--profile"), ("menu", "--menu")):
        if ctx.params[name]:
            raise click.UsageError(f"'{pin['name']}' is a pin: it starts as it was pinned, "
                                   f"without {flag}. Options typed with it win.")
    model, again = pin["model"], ctx.params["again"]
    if pin["args"] and not pin["args"][0].startswith("-"):
        specs = discover_models()
        if registry.resolve_key(pin["args"][0], specs)[0] is None:
            raise click.UsageError(f"'{pin['name']}' pins {pin['args'][0]}, which isn't on disk "
                                   f"any more. `llmctl unpin {pin['name']}` removes the pin.")
    live = proc.find(model)
    if live and not ctx.params["estimate"] and not again:
        as_pin = _pins_running().get(model) == pin["name"]
        raise click.ClickException(
            f"{model} is already running on port {live.port}"
            + (f", as '{pin['name']}'." if as_pin else
               f", but not as '{pin['name']}'."
               + (f" It belongs to {live.owner}." if live.owner else "")
               + f" Stop it first: llmctl stop {model}")
            + ". --again starts another copy beside it.")
    sub = run.make_context("run", [*pin["args"], *_run_option_args(ctx)], parent=ctx)
    for name in ("port", "wait", "as_json", "force", "estimate", "on_cards", "again"):
        sub.params[name] = ctx.params[name]
        sub.set_parameter_source(name, ctx.get_parameter_source(name))
    sub.params["menu"] = False
    ctx.meta["llmctl.pin"] = pin["name"]
    with sub:
        return run.invoke(sub)


def _pin_name_problem(name: str, pins: list[dict], *, replace: bool) -> str | None:
    """Why ``name`` can't name a pin; None if it can."""
    if not pins_mod.NAME.fullmatch(name):
        return "A pin's name is letters, digits, '.', '_' and '-'."
    specs = discover_models()
    if registry.resolve_key(name, specs)[0] is not None:
        return f"'{name}' is a model; pick another name."
    if name in labels_mod.known([]) or any(name in labels_mod.of_spec(x) for x in specs.values()):
        return f"'{name}' is a label (`llmctl run {name}`); pick another name."
    if not replace and any(p["name"] == name for p in pins):
        return f"There is already a pin '{name}'."
    return None


def _pin_launch(name: str, model: str) -> None:
    """Pin how ``model`` is up now, as ``name`` (replacing that pin)."""
    from llm_runner import gpu
    spec, live, args = _launches()[model]
    model = proc.base_name(model)
    old = next((p for p in pins_mod.load() if p["name"] == name), None)
    vram = ram = None
    if live and (spec.runtime or {}).get("kind") != containers.DOCKER:
        vram = gpu.tree_mib([live.pid], gpu.process_mib()).get(live.pid)
        ram = gpu.tree_ram_mib(live.pid)
    if old and old["args"] == args:
        vram, ram = vram or old.get("vram_mib"), ram or old.get("ram_mib")
    pins_mod.put({"name": name, "model": model, "backend": spec.backend, "args": args,
                  "vram_mib": vram, "ram_mib": ram, "pinned_at": time.time()})
    pin = pins_mod.find(name)
    click.echo(f"{'Updated' if old else 'Pinned'} '{name}': {model}, {_pin_settings(pin)}"
               + (f" ({vram / 1024:.1f} GiB on the GPU)" if vram else ""))
    click.echo(f"Start it with: llmctl run {name}")


def _clonable(pin: dict, specs: dict[str, ModelSpec]) -> dict[str, ModelSpec]:
    """The models ``pin``'s options can be given to: those on its engine (or on
    one that serves the same kind of model; for a Strata pin, the GGUFs Strata
    serves)."""
    kin = next((set(x) for x in (HF_ENGINES, CV_BACKENDS) if pin["backend"] in x),
               {pin["backend"]})
    if pin["backend"] == STRATA:
        # Strata serves GGUFs found as llama models: the two families it knows.
        return {k: x for k, x in specs.items()
                if x.backend == LLAMA and backends.strata_family(x.model_path)}
    return {k: x for k, x in specs.items() if x.backend in kin}


def _clone_pin(pin: dict, key: str, name: str) -> None:
    """Pin model ``key`` as ``name``, with ``pin``'s options."""
    specs = discover_models()
    if not pin["args"] or pin["args"][0].startswith("-"):
        raise click.UsageError(f"'{pin['name']}' pins a file (--ft), not a model on disk.")
    if key not in _clonable(pin, specs):
        raise click.UsageError(f"'{pin['name']}' runs on {pin['backend']}; {key} runs on "
                               f"{specs[key].backend}.")
    # Measured, so only worth something for a model as large (another finetune
    # of the same one); otherwise it's known once it's pinned running.
    was = specs.get(registry.resolve_key(pin["args"][0], specs)[0] or "")
    alike = was is not None and was.size and specs[key].size \
        and abs(specs[key].size / was.size - 1) < 0.02
    old = pins_mod.find(name)
    new = {"name": name, "model": key, "backend": pin["backend"],
           "args": [key, *pin["args"][1:]],
           "vram_mib": pin.get("vram_mib") if alike else None,
           "ram_mib": pin.get("ram_mib") if alike else None, "pinned_at": time.time()}
    pins_mod.put(new)
    click.echo(f"{'Updated' if old else 'Pinned'} '{name}': {key}, {_pin_settings(new)} "
               f"(as '{pin['name']}')")
    for flag, value in _pin_options(new["args"], new["backend"])[1]:
        if flag != "--llama-bin" and value and "/" in value:
            click.echo(f"note: it keeps {flag} {value}; check that it suits {key}.")
    click.echo(f"Start it with: llmctl run {name}")


def _questionary():
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError("questionary not installed. Use `llmctl pin MODEL NAME` and "
                               "`llmctl unpin NAME`.") from e
    return questionary


def _asked(question):
    answer = question.ask()
    if answer is None:
        raise click.Abort()
    return answer


def _ask_pin_name(prompt: str, default: str = "", *, taken: str = "confirm") -> str | None:
    """A pin's name; None when it's another pin's and shouldn't be replaced."""
    q, pins = _questionary(), pins_mod.load()
    ok = taken == "confirm"
    name = _asked(q.text(prompt, default=default, validate=lambda x: _pin_name_problem(
        x.strip(), pins, replace=ok) or True)).strip()
    if ok and any(p["name"] == name for p in pins) and not _asked(
            q.confirm(f"Replace the pin '{name}'?", default=False)):
        return None
    return name


def _pick_clone_target(pin: dict, specs: dict[str, ModelSpec]) -> str:
    others = {k: x for k, x in _clonable(pin, specs).items() if k != pin["model"]}
    if not others:
        raise click.UsageError(f"No other model here runs on {pin['backend']}.")
    return _pick_model_interactively(others, f"Model to run as '{pin['name']}' does:")


def _pin_menu(ctx: click.Context) -> None:
    """A bare ``llmctl pin``: pin what's up, and start, change or drop pins."""
    q = _questionary()
    cursor = None
    while True:
        rows, up = _pin_rows(), _launches()
        if not rows and not up:
            click.echo("Nothing is running, and nothing is pinned. Start a model with "
                       "`llmctl run`, then pin it.")
            return
        from llm_runner import supervisor
        states, choices = supervisor.read_states(), []
        pins = pins_mod.load()
        as_pin = {m: _pin_of(args, pins) for m, (_, _, args) in up.items()}
        w = max(len(x) for x in [*up, *(r["name"] for r in rows)])
        if up:
            choices.append(q.Separator("Pin a model as it runs now"))
        for m, (spec, live, args) in up.items():
            settings = _pin_settings({"args": args, "backend": spec.backend})
            choices.append(q.Choice(
                f"＋ {m:<{w}}  {_launch_state(spec, live, states):<10}  {settings}"
                + (f"  (pinned as '{as_pin[m]}')" if as_pin[m] else ""), value=("new", m)))
        if rows:
            choices.append(q.Separator("Your pins"))
        for r in rows:
            choices.append(q.Choice(
                f"  {r['name']:<{w}}  {_pin_state_text(r):<10}  {r['model']}: {r['settings']}",
                value=("pin", r["name"])))
        choices += [q.Separator(" "), q.Choice("  Done", value=("done", ""))]
        kind, what = _asked(q.select(
            "Pins", choices=choices, use_shortcuts=False, instruction=" ",
            default=next((c for c in choices if getattr(c, "value", None) == cursor), None)))
        if kind == "done":
            return
        cursor = (kind, what)
        if kind == "new":
            name = _ask_pin_name("Name for the pin:", as_pin[what] or "")
            if name is not None:
                _pin_launch(name, what)
                cursor = ("pin", name)
            continue
        row = next(r for r in rows if r["name"] == what)
        done, cursor = _pin_submenu(ctx, row, rows, can_update=(
            row["model"] in up and not row["state"]))
        if done:
            return


def _pin_submenu(ctx: click.Context, row: dict, rows: list[dict], *,
                 can_update: bool) -> tuple[bool, tuple[str, str]]:
    """One pin's actions: ``(whether the menu is done, where its cursor goes)``."""
    q, name = _questionary(), row["name"]
    while True:
        at = [r["name"] for r in pins_mod.load()].index(name)
        choices = []
        if row["on_disk"] and not (row["model_state"] and proc.find(row["model"])):
            choices.append(q.Choice("▶ Start", value="start"))
        if can_update:
            choices.append(q.Choice("↻ Update to how it runs now", value="update"))
        specs = discover_models()
        if row["run_args"][0] in specs and set(_clonable(row, specs)) - {row["model"]}:
            choices.append(q.Choice("⧉ Clone for another model", value="clone"))
        choices.append(q.Choice("✎ Rename", value="rename"))
        if at > 0:
            choices.append(q.Choice("↑ Move up", value=-1))
        if at < len(rows) - 1:
            choices.append(q.Choice("↓ Move down", value=1))
        choices += [q.Choice("✕ Unpin", value="unpin"), q.Choice("← Back", value="back")]
        title = f"{name}  ({at + 1} of {len(rows)}: {row['model']}, {row['settings']})"
        picked = _asked(q.select(title, choices=choices, use_shortcuts=False, instruction=" "))
        if picked == "start":
            _start_pin(ctx, name)
            return True, ("pin", name)
        if picked == "update":
            _pin_launch(name, row["model"])
            return False, ("pin", name)
        if picked == "clone":
            key = _pick_clone_target(row, specs)
            new = _ask_pin_name(f"Name for {key}'s pin:")
            if new is None:
                continue
            _clone_pin(pins_mod.find(name), key, new)
            return False, ("pin", new)
        if picked == "rename":
            new = _ask_pin_name("New name:", name, taken="refuse")
            if new and new != name:
                pins_mod.rename(name, new)
                return False, ("pin", new)
            continue
        if picked in (-1, 1):
            pins_mod.move(name, picked)
            continue
        if picked == "unpin" and _asked(q.confirm(f"Remove the pin '{name}'? (The model stays.)",
                                                  default=False)):
            pins_mod.remove(name)
            click.echo(f"Unpinned '{name}'.")
        elif picked == "unpin":
            continue
        return False, ("pin", name)


def _start_pin(ctx: click.Context, name: str) -> None:
    sub = run.make_context("run", [name, "--no-menu"], parent=ctx)
    with sub:
        run.invoke(sub)


def _pin_name(key: str, name: str | None, replace: bool) -> str:
    """The name `pin MODEL [NAME]` gives the pin: checked, or asked for."""
    if name is None:
        if not _interactive():
            raise click.UsageError(f"Name the pin: llmctl pin {key} NAME")
        name = _ask_pin_name("Name for the pin:")
        if name is None:
            raise click.Abort()
        return name
    ask = _interactive() and not replace
    problem = _pin_name_problem(name, pins_mod.load(), replace=replace or ask)
    if problem:
        raise click.UsageError(problem + (
            " --replace replaces it." if pins_mod.find(name) else ""))
    if ask and pins_mod.find(name) and not click.confirm(
            f"Replace the pin '{name}'?", default=False):
        raise click.Abort()
    return name


@cli.command("pin")
@click.argument("model", required=False)
@click.argument("name", required=False)
@click.option("--like", metavar="PIN",
              help="Clone PIN: pin MODEL, any model on disk, with PIN's options.")
@click.option("--replace", is_flag=True, help="Replace the pin of that name, without asking.")
@click.pass_context
def pin_cmd(ctx: click.Context, model: str | None, name: str | None, like: str | None,
            replace: bool) -> None:
    """Keep how MODEL runs now as a pin called NAME.

    `llmctl run NAME` starts it again the same way: every option it was started
    with, on the same llama.cpp build. `llmctl list` shows the pins first. Its
    API name doesn't change: clients keep asking for MODEL.

    MODEL is the name or PID of a running (or paused) model. Without NAME you're
    asked for one. A bare `llmctl pin` opens a menu to pin what's running, and to
    start, clone, rename, reorder or remove pins; away from a terminal it lists
    them.

    `llmctl pin MODEL NAME --like PIN` pins another model with PIN's options; it
    needn't be running.
    """
    try:
        if like is not None:
            source, specs = pins_mod.find(like), discover_models()
            if source is None:
                raise click.UsageError(f"No pin '{like}'. Yours: " + (
                    ", ".join(p["name"] for p in pins_mod.load()) or "(none)"))
            if model is None:
                if not _interactive():
                    raise click.UsageError(f"Name the model: llmctl pin MODEL NAME --like {like}")
                model = _pick_clone_target(source, specs)
            key = _key(model, specs)
            if key is None:
                raise click.UsageError(f"Unknown model '{model}'. `llmctl list` shows them.")
            return _clone_pin(source, key, _pin_name(key, name, replace))
        if model is None:
            if replace:
                raise click.UsageError("--replace needs MODEL and NAME.")
            if _interactive():
                return _pin_menu(ctx)
            rows = _pin_rows()
            return _print_pins(rows) if rows else click.echo(
                "No pins. `llmctl pin MODEL NAME` pins how a model runs now.")
        live, up = proc.find(model), _launches()
        key = live.name if live else model
        if key not in up:
            if live and live.backend in (GATEWAY, *backends.PROXIES):
                raise click.UsageError(f"{key} is an endpoint: pin the model it serves, and "
                                       "it starts with it.")
            if live or proc.autostart_find(key):
                raise click.UsageError(f"llmctl doesn't know the options {key} was started with. "
                                       "Stop it, start it with `llmctl run`, and pin that.")
            raise click.UsageError(
                f"'{model}' isn't running. Start it the way you want it, then pin it."
                + (f" Running now: {', '.join(up)}." if up else ""))
        name = _pin_name(key, name, replace)
        _pin_launch(name, key)
    except pins_mod.PinError as e:
        raise click.ClickException(str(e)) from e


@cli.command("unpin")
@click.argument("name", required=False)
def unpin_cmd(name: str | None) -> None:
    """Remove the pin called NAME. The model itself stays."""
    try:
        pins = pins_mod.load()
        if name is None:
            if not pins:
                raise click.UsageError("No pins.")
            if not _interactive():
                raise click.UsageError("Name the pin: " + ", ".join(p["name"] for p in pins))
            q = _questionary()
            w = max(len(p["name"]) for p in pins)
            name = _asked(q.select("Select a pin to remove:", use_shortcuts=False, choices=[
                q.Choice(f"{p['name']:<{w}}  {p['model']}: {_pin_settings(p)}", value=p["name"])
                for p in pins]))
        if not pins_mod.remove(name):
            raise click.UsageError(f"No pin '{name}'. Yours: "
                                   + (", ".join(p["name"] for p in pins) or "(none)"))
        click.echo(f"Unpinned '{name}'.")
    except pins_mod.PinError as e:
        raise click.ClickException(str(e)) from e


# ------------------------------------------------------ strata builds --

@cli.group("strata", invoke_without_command=True)
@click.pass_context
def strata_group(ctx: click.Context) -> None:
    """The Stratas on this machine: the original and JetBrains' fork.

    Strata models run on the default (`llmctl strata default NAME`), or on the
    build they're started with: `run --strata-build NAME`, which pins keep.
    `llmctl strata add NAME PATH` names one.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(strata_list)


@strata_group.command("list")
def strata_list() -> None:
    """The builds, the default, and which models run on which."""
    own = backends.find_engine(STRATA)
    own = str(Path(own).resolve()) if own else None
    using: dict[str, list[str]] = {}
    for p in proc.list_running():
        script = backends.strata_script(p.cmd or []) if p.backend == STRATA else None
        if script:
            using.setdefault(str(Path(script).resolve()), []).append(p.name)
    have = {n: str(Path(p).resolve()) for n, p in strata_builds.builds().items()}
    paths = {p: n for n, p in have.items()}
    for path in [*([own] if own else []), *using]:
        paths.setdefault(path, "-")
    if not paths:
        click.echo("No Strata here. `llmctl setup strata` installs JetBrains' fork; "
                   "`llmctl strata add NAME PATH` names one you have.")
        return
    rows = [("*" if path == own else " ", name, backends.strata_version(path) or "?",
             "original" if strata_builds.is_original(path) else "JetBrains",
             str(backends.strata_root(path)), using.get(path, [])) for path, name in paths.items()]
    w, v = max(len(r[1]) for r in rows), max(len(r[2]) for r in rows)
    for star, name, version, kind, root, names in rows:
        click.echo(f"{star} {name:<{w}}  {version:<{v}}  {kind:<9}  {root}"
                   + (f"\n    {' ' * w}  running: {', '.join(names)}" if names else ""))
    click.echo("\n* = the default for Strata models without a --strata-build of their own.")


@strata_group.command("add")
@click.argument("name")
@click.argument("path", type=click.Path(exists=True))
def strata_add(name: str, path: str) -> None:
    """Name a Strata: PATH is its folder, a release of JetBrains' fork or what
    scripts/build-strata.sh built from the original."""
    try:
        server = strata_builds.add(name, path)
    except strata_builds.BuildError as e:
        raise click.UsageError(str(e)) from e
    click.echo(f"{name}: {backends.strata_version(server) or 'version unknown'}  "
               f"{backends.strata_root(server)}\nUse it with: llmctl run MODEL --backend strata "
               f"--strata-build {name}")


@strata_group.command("default")
@click.argument("name", required=False)
def strata_default(name: str | None) -> None:
    """Set the build Strata models run on by default (shows it without NAME).
    Running models move to it at their next restart."""
    if name is None:
        own = backends.find_engine(STRATA)
        click.echo(f"{strata_builds.name_of(own) or '(no name)'}: {backends.strata_version(own) or '?'}  "
                   f"{backends.strata_root(own)}" if own else "No Strata here.")
        return
    try:
        server = strata_builds.set_default(name)
    except strata_builds.BuildError as e:
        raise click.UsageError(str(e)) from e
    click.echo(f"Default Strata: {name} ({backends.strata_version(server) or '?'}).")


@strata_group.command("rm")
@click.argument("name")
def strata_rm(name: str) -> None:
    """Forget a build (its files stay). Pins that name it can't start."""
    if not strata_builds.remove(name):
        raise click.UsageError(f"No Strata build '{name}'. `llmctl strata list` shows them.")
    click.echo(f"Removed Strata build '{name}'.")
    using = [p["name"] for p in _pins()
             if any(a == "--strata-build" and b == name for a, b in zip(p["args"], p["args"][1:]))]
    if using:
        click.echo(f"warning: {', '.join(using)} {'is' if len(using) == 1 else 'are'} pinned to it "
                   "and won't start until it's added again.", err=True)


# ------------------------------------------------------- llama builds --

@cli.group("llama", invoke_without_command=True)
@click.pass_context
def llama_group(ctx: click.Context) -> None:
    """llama.cpp builds on this machine, and which one llama models run on.

    Register builds by name (`llmctl llama add mainline ~/llama.cpp/build`) and
    pick the default (`llmctl llama default mainline`). A llama model runs on
    its own `run --llama-bin NAME|PATH`, else on the llama-server its `--env
    PATH=…` finds, else on the default, else on the llama-server on PATH. It's
    worked out at each start, so models move to a new default when they
    restart; `llmctl ps` shows each model's build, and → where a restart would
    move it.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(llama_list)


@llama_group.command("list")
def llama_list() -> None:
    """The builds, the default, and which models run on which."""
    have = llama_builds.builds()
    default = llama_builds.default()
    using: dict[str, list[str]] = {}
    for p in proc.list_running():
        if p.backend == LLAMA and not (p.runtime or {}).get("kind") == containers.DOCKER:
            exe = llama_builds.running(p.pid)
            if exe:
                using.setdefault(os.path.realpath(exe), []).append(p.name)
    rows = []
    for name, path in have.items():
        rows.append(("*" if name == default else " ", name, llama_builds.version(path) or "?",
                     path, using.pop(os.path.realpath(path), [])))
    on_path = llama_builds.on_path()
    if on_path:
        rows.append(("*" if default is None else " ", "(PATH)",
                     llama_builds.version(on_path) or "?", on_path,
                     using.pop(os.path.realpath(on_path), [])))
    for exe, names in using.items():          # running on a build that isn't listed
        rows.append((" ", "(other)", llama_builds.version(exe) or "?", exe, names))
    if not rows:
        click.echo("No llama-server found. `llmctl llama add NAME PATH` registers one.")
        return
    w = max(len(r[1]) for r in rows)
    v = max(len(r[2]) for r in rows)
    for star, name, ver, path, names in rows:
        click.echo(f"{star} {name:<{w}}  {ver:<{v}}  {path}"
                   + (f"\n    {' ' * w}  running: {', '.join(names)}" if names else ""))
    click.echo("\n* = the default for llama models without a --llama-bin of their own.")


@llama_group.command("add")
@click.argument("name")
@click.argument("path", type=click.Path(exists=True))
@click.option("--default", "make_default", is_flag=True, help="Also make it the default.")
def llama_add(name: str, path: str, make_default: bool) -> None:
    """Register a llama.cpp build: PATH is its llama-server, or a directory with
    it (bin/, build/bin/)."""
    try:
        binary = llama_builds.add(name, path)
        if make_default:
            llama_builds.set_default(name)
    except llama_builds.BuildError as e:
        raise click.UsageError(str(e)) from e
    click.echo(f"{name}: {llama_builds.version(binary) or 'version unknown'}  {binary}"
               + ("  (default)" if make_default else ""))
    if make_default:
        _note_default_moves()


@llama_group.command("rm")
@click.argument("name")
def llama_rm(name: str) -> None:
    """Forget a build (its files stay). Models pinned to it can't restart."""
    pinned = [s.name for s in proc.autostart_list() if s.llama_bin == name]
    if not llama_builds.remove(name):
        raise click.UsageError(f"No build '{name}'. `llmctl llama list` shows them.")
    click.echo(f"Removed build '{name}'.")
    if pinned:
        click.echo(f"warning: {', '.join(pinned)} run with --llama-bin {name} and won't "
                   "restart until it's added again or they're started with another.", err=True)


@llama_group.command("default")
@click.argument("name", required=False)
@click.option("--clear", is_flag=True, help="No default: the llama-server on PATH.")
def llama_default(name: str | None, clear: bool) -> None:
    """Set the build llama models run on by default (shows it without NAME).
    Running models move to it at their next restart."""
    if clear:
        llama_builds.set_default(None)
        click.echo("No default build: llama models run the llama-server on PATH.")
        _note_default_moves()
        return
    if name is None:
        d = llama_builds.default()
        click.echo(f"{d}: {llama_builds.builds()[d]}" if d else
                   f"No default build (llama-server on PATH: {llama_builds.on_path() or 'none'}).")
        return
    try:
        llama_builds.set_default(name)
    except llama_builds.BuildError as e:
        raise click.UsageError(str(e)) from e
    click.echo(f"Default build: {name} ({llama_builds.version(llama_builds.builds()[name]) or '?'}).")
    _note_default_moves()


def _note_default_moves() -> None:
    """Say which running models a restart would move to another build."""
    moving = []
    for p in proc.list_running():
        if p.backend != LLAMA or (p.runtime or {}).get("kind") == containers.DOCKER:
            continue
        f = _build_fields({"backend": LLAMA, "pid": p.pid, "runtime": p.runtime}, p)
        if f["build_on_restart"]:
            moving.append(f"{p.name} ({f['build'] or '?'} → {f['build_on_restart']})")
    if moving:
        click.echo("At their next restart: " + "; ".join(moving)
                   + ". `llmctl restart NAME` moves one now.")


# ------------------------------------------------------------- labels --

@cli.group("label", invoke_without_command=True)
@click.pass_context
def label_group(ctx: click.Context) -> None:
    """Labels: what each model is or can do (chat, vision, image, ...).

    llmctl detects chat, vision, reasoning, tools, ocr, embed, rerank, image,
    decide and cv from a model's files; add your own (code, ...) or take a
    detected one away. Changes are kept in the model's folder
    (.llmctl-labels.json), shared by every quant in it.

    A label routes: a request for "chat" goes to a running model labelled
    chat when no model or group has that name (`label prefer` says which
    first). `llmctl run chat` picks among the chat models, `llmctl list
    --label chat` lists them.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(label_list)


def _interactive() -> bool:
    """Someone at a terminal to ask."""
    return sys.stdin.isatty()


def _label_target(model: str | None, prompt: str) -> tuple[str, ModelSpec, dict]:
    specs = discover_models()
    if not specs:
        raise click.UsageError("No models found on disk.")
    if model is None:
        model = _pick_model_interactively(specs, prompt)
    key = _model_key(model, specs)
    if key is None:
        raise click.BadArgumentUsage(f"Unknown model '{model}'. `llmctl list` shows them.")
    return key, specs[key], specs


def _sharing(spec: ModelSpec, specs: dict) -> list[str]:
    """The models whose labels are kept in the same file as ``spec``'s."""
    at = labels_mod.sidecar(spec.model_path)
    return [k for k, s in specs.items() if labels_mod.sidecar(s.model_path) == at]


def _ask_labels(title: str, current: list[str], detected: list[str],
                in_use: list[str] = ()) -> list[str] | None:
    """Tick a model's labels (space toggles, Enter keeps); None if cancelled."""
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError("questionary not installed. Use `llmctl label add/rm`.") from e
    names = labels_mod.known([*current, *in_use])
    w = max(len(n) for n in names)
    choices = [questionary.Choice(
        title=f"{n:<{w}}  {'(detected) ' if n in detected else ''}{labels_mod.about(n)}".rstrip(),
        value=n, checked=n in current) for n in names]
    return questionary.checkbox(
        title, choices=choices,
        instruction="(space toggles, Enter keeps; `llmctl label create` adds one to this list)",
    ).ask()


def _in_use(specs: dict) -> list[str]:
    return sorted({x for s in specs.values() for x in (labels_mod.edits(s.model_path) or {})
                   .get("add", [])})


@label_group.command("list")
def label_list() -> None:
    """Every label: how many models here have it, and what it means."""
    specs = discover_models()
    tags = {k: labels_mod.of_spec(s) for k, s in specs.items()}
    count: dict[str, int] = {}
    for found in tags.values():
        for x in found:
            count[x] = count.get(x, 0) + 1
    names = labels_mod.known(list(count))
    mine = labels_mod.created()
    w = max(5, max(len(n) for n in names))
    click.echo(f"{'LABEL':<{w}}  {'MODELS':>6}  {'FROM':<8}  ABOUT")
    for n in names:
        src = "detected" if n in labels_mod.BUILTIN else "yours" if n in mine else "used"
        click.echo(f"{n:<{w}}  {count.get(n, 0):>6}  {src:<8}  {labels_mod.about(n)}".rstrip())
    prefs = labels_mod.preferences()
    if prefs:
        click.echo("\nPreferred (a request for the label tries these first):")
        for n, order_ in prefs.items():
            click.echo(f"  {n}: {', '.join(order_)}")
    click.echo("\n`llmctl list --label NAME` lists a label's models; `llmctl label show MODEL` "
               "one model's.")


@label_group.command("show")
@click.argument("model", required=False)
def label_show(model: str | None) -> None:
    """A model's labels: detected, added and removed."""
    key, spec, specs = _label_target(model, "Select a model:")
    detected = labels_mod.detect_spec(spec)
    changed = labels_mod.edits(spec.model_path) or {}
    click.echo(f"{key}: {', '.join(labels_mod.of_spec(spec)) or '(none)'}")
    click.echo(f"  detected: {', '.join(detected) or '-'}")
    click.echo(f"  added:    {', '.join(changed.get('add') or []) or '-'}")
    click.echo(f"  removed:  {', '.join(changed.get('remove') or []) or '-'}")
    others = [k for k in _sharing(spec, specs) if k != key]
    if changed or others:
        click.echo(f"  kept in {labels_mod.sidecar(spec.model_path)}"
                   + (f", shared with {', '.join(others)}" if others else ""))


def _change_labels(model: str, add: list[str], remove: list[str]) -> None:
    key, spec, specs = _label_target(model, "")
    current = labels_mod.of_spec(spec)
    wanted = [x for x in current if x not in remove] + [x for x in add if x not in current]
    path = labels_mod.set_labels(spec, wanted)
    click.echo(f"{key}: {', '.join(labels_mod.of_spec(spec)) or '(none)'}")
    others = [k for k in _sharing(spec, specs) if k != key]
    if others:
        click.echo(f"  (kept in {path}, so also for {', '.join(others)})")
    unknown = [x for x in add if x not in labels_mod.known(_in_use(specs))]
    if unknown:
        click.echo(f"  new label: {', '.join(unknown)} (`llmctl label create NAME --about TEXT` "
                   "describes it)")


@label_group.command("add")
@click.argument("model")
@click.argument("names", nargs=-1, required=True, metavar="LABEL...")
def label_add(model: str, names: tuple[str, ...]) -> None:
    """Give MODEL these labels (a new name makes a new label)."""
    _change_labels(model, [labels_mod.check_name(x) for x in names], [])


@label_group.command("rm")
@click.argument("model")
@click.argument("names", nargs=-1, required=True, metavar="LABEL...")
def label_rm(model: str, names: tuple[str, ...]) -> None:
    """Take these labels from MODEL (a detected one stays off)."""
    _change_labels(model, [], [labels_mod.check_name(x) for x in names])


@label_group.command("edit")
@click.argument("model", required=False)
def label_edit(model: str | None) -> None:
    """Tick MODEL's labels in a checklist."""
    key, spec, specs = _label_target(model, "Select a model to label:")
    picked = _ask_labels(f"Labels for {key}:", labels_mod.of_spec(spec),
                         labels_mod.detect_spec(spec), _in_use(specs))
    if picked is None:
        raise click.Abort()
    labels_mod.set_labels(spec, picked)
    click.echo(f"{key}: {', '.join(labels_mod.of_spec(spec)) or '(none)'}")


@label_group.command("reset")
@click.argument("model")
def label_reset(model: str) -> None:
    """Forget MODEL's label changes: back to what's detected."""
    key, spec, _ = _label_target(model, "")
    with contextlib.suppress(FileNotFoundError):
        labels_mod.sidecar(spec.model_path).unlink()
    click.echo(f"{key}: {', '.join(labels_mod.of_spec(spec)) or '(none)'}")


@label_group.command("create")
@click.argument("name")
@click.option("--about", default="", help="What the label means (shown in the lists).")
def label_create(name: str, about: str) -> None:
    """Make a label of your own, so the download checklist offers it."""
    name = labels_mod.check_name(name)
    if name in labels_mod.BUILTIN:
        raise click.UsageError(f"'{name}' is detected by llmctl; it needs no creating.")
    labels_mod.create(name, about)
    click.echo(f"Label '{name}' created. `llmctl label add MODEL {name}` gives it to a model.")


@label_group.command("delete")
@click.argument("name")
def label_delete(name: str) -> None:
    """Delete a label you created (models keep it until `label rm`)."""
    name = labels_mod.check_name(name)
    if name in labels_mod.BUILTIN:
        raise click.UsageError(f"'{name}' is detected by llmctl; `llmctl label rm MODEL "
                               f"{name}` takes it from one model.")
    if not labels_mod.delete(name):
        raise click.UsageError(f"No label '{name}' of yours. Yours: "
                               + (", ".join(labels_mod.created()) or "(none)"))
    click.echo(f"Deleted label '{name}'.")


@label_group.command("prefer")
@click.argument("label")
@click.argument("names", nargs=-1, metavar="[MODEL|GROUP]...")
@click.option("--clear", is_flag=True, help="Forget the order.")
def label_prefer(label: str, names: tuple[str, ...], clear: bool) -> None:
    """Which models a request for LABEL goes to first, in order.

    Without names, prints the order. Names are model or group names as the
    gateway knows them, on any node; the models not named come after, ready
    and local first. Kept on this machine: each gateway uses its own.

      llmctl label prefer chat gemma-4-31b-it inkling-2-mini
    """
    label = labels_mod.check_name(label)
    if clear:
        labels_mod.set_preference(label, [])
        click.echo(f"{label}: no preferred order.")
        return
    if names:
        labels_mod.set_preference(label, list(dict.fromkeys(names)))
    order_ = labels_mod.preferences().get(label)
    click.echo(f"{label}: {', '.join(order_)}" if order_ else
               f"{label}: no preferred order (ready, then node priority, then local).")


@cli.command()
@click.argument("model", required=False)
@click.option("--backend", type=click.Choice(["auto", LLAMA, VLLM, SGLANG, DECIDER, OMNI,
                                              ONNX, TRITON, LITERT, STRATA]),
              default="auto", show_default=True,
              help="Serving engine. auto = llama-server for a GGUF, vllm for a "
                   "Hugging Face checkpoint directory, omni (vLLM-Omni) for a "
                   "diffusers pipeline, onnx (ONNX Runtime) for a CV model, litert "
                   "(LiteRT-LM) for a .litertlm file. sglang "
                   "serves the same checkpoints as vllm, triton (in Docker; "
                   "TensorRT on a GPU) the same CV models as onnx, and strata a "
                   "Qwen4-35B-A3B or Inkling-2-Mini GGUF; all three only when "
                   "asked for.")
@click.option("--port", "-p", type=int, default=None,
              help="Listen port. Auto-selected starting at 8080 if omitted or taken.")
@click.option("--ctx-size", "-c", type=int, default=None,
              help="Context size (default: 32768 for chat, 8192 for --embeddings). "
                   "vllm: --max-model-len, sglang: --context-length.")
@click.option("--ft", "ft_path",
              type=click.Path(exists=True, path_type=Path),
              help="Path to a finetuned GGUF file, or an HF checkpoint directory "
                   "for vllm/sglang (bypasses the registry).")
@click.option("--name", "ft_name", default=None,
              help="Override the display name (useful with --ft). For vllm/sglang this "
                   "is also the model id clients send (--served-model-name).")
@click.option("--group", "group_name", default=None,
              help="Second name the gateway routes by, shared by interchangeable "
                   "models (e.g. every quant of one model, across machines). Default: "
                   "the model's folder, e.g. gemma-4-26b-a4b-it. 'none' for no group. "
                   "Several, comma-separated, answer to each (assistant,gemma-4-26b-a4b-it); "
                   "the first is the one shown.")
@click.option("--owner", "owner", default=None, envvar="LLMCTL_OWNER", metavar="TAG",
              help="Who is starting it, e.g. a session's name (A1). Shown in `llmctl ps` "
                   "and `llmctl events`, and kept across restarts. Default: "
                   "$LLMCTL_OWNER, else none.")
@click.option("--llama-bin", "llama_bin", default=None, metavar="NAME|PATH",
              help="The llama.cpp build to run it on: a build registered with `llmctl "
                   "llama add`, or a llama-server path (or its build directory). Kept "
                   "across restarts. Default: this machine's default build (`llmctl llama "
                   "default`), worked out again at each start.")
@click.option("--strata-build", "strata_build", default=None, metavar="NAME",
              help="The Strata to run it on: a build named with `llmctl strata add`, e.g. "
                   "the original Strata beside JetBrains' fork. Kept across restarts. "
                   "Default: this machine's (`llmctl strata default`).")
@click.option("--dedicated", is_flag=True, default=False,
              help="Only its own name reaches it: no group, label or prefix routes "
                   "requests to it, and it never takes over for another copy. For a test "
                   "or one client's model (e.g. an agent's). Kept across restarts.")
@click.option("--tool-schemas", "tool_schemas", type=click.Choice(["reshape", "as-is"]),
              default=None,
              help="llama.cpp models whose tool-call parser drops the parameters beside a "
                   "top-level oneOf/anyOf (Qwen3-Coder's format: Qwen3.5-4, GLM, DeepSeek, "
                   "...; calls come back as {}): reshape such schemas into one object "
                   "before the model sees them (the default for these models), or send "
                   "them as-is. Other models always get them as sent. Kept across restarts.")
@click.option("--proxy/--no-proxy", "proxy", default=True,
              help="A decision or OCR model also gets its endpoint: the proxy that answers "
                   "/v1/systemone or /v1/ocr the same way for every model of its kind. "
                   "--no-proxy starts the model alone. Kept across restarts.")
@click.option("--estimate", is_flag=True, default=False,
              help="Don't start it: print how much GPU memory it would take, and whether "
                   "it fits (llama: weights, projector, drafter, the KV cache from the "
                   "GGUF's layout, compute; vllm/sglang: their --gpu-mem share). Resolves "
                   "--profile and the defaults as a start would; no menu. --json for JSON.")
@click.option("--force", is_flag=True, default=False,
              help="Start even when the model's weights look too big for the free GPU "
                   "memory (llama; checked before starting, not remembered for restarts).")
@click.option("--wait/--no-wait", "wait", default=False,
              help="Block until the server answers /health (or exits). Handy for "
                   "vllm/sglang, which take a minute or more to load and compile.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print one JSON object on stdout when done: the model as `ps --json` "
                   "shows it, plus log and ready. Everything else goes to stderr.")
@click.option("--menu/--no-menu", "-i", "menu", default=None,
              help="Show the launch-options menu (backend, vision, drafter, reasoning, "
                   "context, KV cache, slots) before starting. On by default when "
                   "MODEL is picked interactively; choices are remembered per model.")
@click.option("--profile", "profile", default=None, metavar="NAME",
              help="Set the launch options from a profile: last, default, fast, "
                   "long, multi, serve, lean, or one saved from the menu (`llmctl "
                   "profile list`). Flags typed alongside it win. With the menu, "
                   "the menu opens on it.")
@click.option("--extra", "-X", "extra", multiple=True,
              help="Extra argument(s) appended verbatim to the server command; "
                   "repeatable, each value is shell-split. e.g. "
                   "-X '--max-num-batched-tokens 8192'.")
@click.option("--env", "-E", "env_pairs", multiple=True, metavar="KEY=VALUE",
              help="Environment variable for the server process; repeatable. "
                   "Remembered for restart/restore. e.g. "
                   "-E VLLM_USE_FLASHINFER_SAMPLER=0.")
@click.option("--runtime", "runtime_kind", type=click.Choice(["host", "docker"]),
              default=None,
              help="Run the server as a host process or in a Docker container. "
                   "Default: `llmctl config runtime <backend>` (host unless set).")
@click.option("--image", default=None, metavar="REF",
              help="Container image (implies --runtime docker), pinned by digest: "
                   "repo@sha256:…. Default: the configured image, else the one this "
                   "llmctl was tested with (`llmctl config runtime`).")
@click.option("--allow-tag", is_flag=True, default=False,
              help="Accept an image by tag instead of digest (development only).")
@click.option("--dns", "dns", default=None, metavar="IP[,IP…]",
              help="DNS servers for the container (docker --dns). Default: `llmctl "
                   "config runtime <backend> --dns`, else Docker's. 127.0.0.1 stops "
                   "outside names resolving; '' drops a configured list.")
@click.option("--gpu", "gpu", default=None, metavar="auto|Nx|N[,N…]|all",
              help="On a machine with several GPUs, which ones it runs on. auto (the "
                   "default): one card if the model fits on one, else the fewest it "
                   "needs. 2x: any two cards. 0 or 0,1: these, numbered as nvidia-smi "
                   "does. all: every card. vllm and sglang get their parallel flag to "
                   "match.")
@click.option("--on-cards", "on_cards", default=None, hidden=True,
              help="The cards the sets' registry picked for this start (not kept).")
@click.option("--again", is_flag=True, default=False,
              help="Start another copy of a model that is already up here, as MODEL~2: "
                   "calls for MODEL go to whichever is free. Each needs its own memory.")
@click.option("--restart", "restart", type=click.Choice(["on-failure", "never"]),
              default=None,
              help="If the server crashes after it was ready: the gateway restarts it "
                   "(on-failure, the default; backoff 2 s…60 s) or leaves it down.")
@click.option("--restart-max", "restart_max", type=click.IntRange(1, 100), default=None,
              help="Give up (state: crashed) after this many restarts in 10 minutes "
                   "(default 5).")
@click.option("--kv-cache-mem", "kv_cache_mem", default=None, metavar="SIZE",
              help="vllm only: fixed KV cache size per GPU (--kv-cache-memory-bytes), "
                   "e.g. 6G, instead of sizing it from free memory. Hybrid models "
                   "(Qwen3.5/3.6) need it for reliable warm restarts.")
@click.option("--reasoning/--no-reasoning", default=None,
              help="Turn reasoning on or off (llama-server --reasoning on|off). Default: "
                   "as the model's chat template has it, except decision models, which "
                   "run with it off. llama only; for vllm/sglang see --reasoning-parser.")
@click.option("--reasoning-effort", "reasoning_effort",
              type=click.Choice(["none", "minimal", "low", "medium", "high", "xhigh", "max"]),
              default=None,
              help="How hard a model whose chat template takes an effort (e.g. Inkling) "
                   "thinks by default: llama-server --reasoning-effort, vllm "
                   "--default-chat-template-kwargs. Requests can still set their own "
                   "(reasoning_effort, chat_template_kwargs). Default: the template's. "
                   "llama and vllm.")
@click.option("--sampling", type=click.Choice(["model", "server"]), default="model",
              help="Default sampling for requests that don't set their own. model (the "
                   "default): the model's generation_config.json, which `download` saves "
                   "beside the GGUF; a setting it leaves out is neutral (top-p 1, top-k "
                   "off, min-p 0). server: llama-server's own defaults. llama only.")
@click.option("--kv-quant", type=click.Choice(["f16", "q8_0", "q4_0"]),
              default="f16",
              help="Quantize the KV cache to save VRAM. q8_0 ≈ half the f16 size "
                   "and is near-lossless; q4_0 halves it again with some quality "
                   "cost. Great for fitting big models / long context in VRAM. "
                   "vllm/sglang: q8_0 → an fp8 KV cache (no 4-bit KV there).")
@click.option("--gpu-mem", "gpu_mem", type=click.FloatRange(0.05, 1.0), default=None,
              help="vllm/sglang only: fraction of *total* GPU memory the engine "
                   "may claim (vllm --gpu-memory-utilization, sglang "
                   "--mem-fraction-static). The default is computed from the VRAM "
                   "currently free, minus headroom (more for sglang, whose "
                   "fraction leaves out activations) — pass it to pin a value.")
@click.option("--tool-parser", "tool_parser", default=None,
              help="vllm/sglang only: enable OpenAI tool calling with this parser "
                   "(--tool-call-parser), e.g. hermes, "
                   "llama3_json, mistral, pythonic, qwen3_coder.")
@click.option("--reasoning-parser", "reasoning_parser", default=None,
              help="vllm/sglang only: split reasoning into reasoning_content with this "
                   "parser (--reasoning-parser), e.g. deepseek_r1, qwen3.")
@click.option("--trust-remote-code", is_flag=True, default=False,
              help="vllm/sglang only: allow the checkpoint's custom modeling code.")
@click.option("--n-gpu-layers", "--ngl", "n_gpu_layers", type=int, default=999,
              help="Layers to offload to GPU (default: all). Lower it to spill "
                   "the rest onto CPU when VRAM is tight (slower, but it fits).")
@click.option("--cpu-moe", "cpu_moe", default=None, metavar="N|auto",
              help="MoE models: keep the expert weights of the first N layers in system "
                   "RAM (llama.cpp's --n-cpu-moe), so a model bigger than the GPU runs. "
                   "auto picks the fewest that fit the free GPU memory. Slower than all "
                   "on the GPU; the attention and shared weights stay there.")
@click.option("--engram", "engram", default=None, metavar="NAME|PATH",
              help="Models with an engram (Qwen4): load this engram table instead of the "
                   "one that came with the quant, e.g. q8_0 for an "
                   "...-engram-Q8_0.gguf_file in its model folder (or its engram/), or a "
                   "path. It stays in system RAM like the default one: a better table "
                   "costs RAM, not GPU memory.")
@click.option("--engram-in", "engram_in", type=click.Choice(["auto", "ram", "disk"]),
              default="auto", show_default=True,
              help="Models with an engram over 4 GiB (Qwen4): keep the table in RAM "
                   "(read once at start), or read its rows from disk as they're needed "
                   "(llama.cpp's --lazy-mode). auto: RAM when it fits with 16 GiB of "
                   "free memory to spare, except on a Jetson, whose memory the GPU "
                   "shares; disk otherwise.")
@click.option("--no-vision", is_flag=True, default=False,
              help="Skip the vision projector (mmproj) to free ~1-1.5 GB of VRAM "
                   "on vision models you only use for text.")
@click.option("--no-mmproj-offload", is_flag=True, default=False,
              help="Run the vision projector (mmproj) on the CPU instead of the GPU: "
                   "it frees the projector's VRAM, and images take longer to encode.")
@click.option("--draft", "draft_spec", default=None,
              help="Speculative/MTP drafter to pair with MODEL for faster "
                   "generation (llama-server --model-draft). Accepts a path to "
                   "a GGUF or a registry key. If omitted, a drafter sitting "
                   "beside the model (*-MTP / *-assistant / *-draft) is "
                   "auto-attached. vllm: 'builtin' drafts with the checkpoint's "
                   "own MTP layers (Qwen3.5, Inkling 2, DeepSeek, GLM).")
@click.option("--no-draft", is_flag=True, default=False,
              help="Don't use a speculative drafter even if one is auto-detected "
                   "next to the model.")
@click.option("--spec-type", "spec_type", default=None,
              help="Speculative decoding type (llama-server --spec-type). Default: "
                   "draft-dspark for a DSpark drafter (dspark-*.gguf), draft-dflash for a "
                   "DFlash one (dflash-*.gguf), else draft-mtp, "
                   "for Gemma-4-style MTP drafters. Only used when a drafter is attached.")
@click.option("--spec-draft-n-max", "--spec-n-max", "spec_n_max", type=int,
              default=3,
              help="Max draft tokens proposed per step (llama-server "
                   "--spec-draft-n-max). Try 1-6; default 3. Only used when a "
                   "drafter is attached.")
@click.option("--n-parallel", "--np", "n_parallel", type=int, default=None,
              help="Server slots (llama-server --parallel). More slots = more "
                   "concurrent requests, but they split the KV cache and weaken "
                   "prompt-prefix reuse. Defaults to 1 when a drafter is attached "
                   "(MTP + prefix reuse work best single-stream); otherwise "
                   "llama-server auto-selects. vllm: --max-num-seqs (default 256), "
                   "sglang: --max-running-requests.")
@click.option("--kv-unified/--no-kv-unified", "kv_unified", default=None,
              help="Share one KV buffer across all slots (llama-server "
                   "--kv-unified) so each slot may use the full --ctx-size "
                   "rather than ctx/N. Default: on when --n-parallel > 1.")
@click.option("--ctx-checkpoints", "ctx_checkpoints", type=click.IntRange(min=0), default=None,
              help="Context checkpoints llama-server keeps per slot for prompt-cache "
                   "reuse (llama-server --ctx-checkpoints; its default is 32). Each "
                   "can be hundreds of MB on long prompts. Default: 0 (off) for "
                   "decision models, which never reuse the cache; llama-server's "
                   "own default otherwise.")
@click.option("--cache-ram", "cache_ram", type=int, default=0, show_default=True,
              help="Host-RAM prompt cache in MiB (llama-server --cache-ram). "
                   "0 disables it. Worth enabling when several long conversations "
                   "take turns on one slot: each comes back from RAM instead of "
                   "being reprocessed (a 9K-token Gemma switch on the Orin: 16 s "
                   "-> 1.3 s; ~1.1 GB of RAM each). Short, distinct prompts pay "
                   "for the per-call save (+33% with Gemma 26B on the RTX) and "
                   "fill the limit. The `multi` profile sets it.")
@click.option("--embeddings/--no-embeddings", "embeddings", default=None,
              help="Run as an embedding server instead of a chat/completion "
                   "server (drops flash-attn, prompt cache, reasoning). "
                   "Auto-enabled for known embedding models (bge, e5, gte, "
                   "nomic-embed, ...) by filename; pass --embeddings or "
                   "--no-embeddings to force it either way.")
@click.option("--pooling", type=click.Choice(["none", "mean", "cls", "last", "rank"]),
              default=None,
              help="Pooling strategy for --embeddings mode. Default: rank for a "
                   "reranker by its name (llama-server's --reranking, which serves "
                   "/v1/rerank), else cls, which bge-m3 expects. Ignored without "
                   "--embeddings.")
@click.option("--batch-size", "-b", type=int, default=None,
              help="llama-server's logical batch size. Default: the context size for "
                   "--embeddings and for non-causal models (vllm-d3), else llama-server's.")
@click.option("--ubatch-size", "-ub", "ubatch_size", type=int, default=None,
              help="llama-server's physical batch size. Default: the context size for "
                   "--embeddings and for non-causal models (vllm-d3), else llama-server's.")
@click.pass_context
def run(ctx: click.Context, model: str | None, backend: str, port: int | None,
        ctx_size: int | None, ft_path: Path | None, ft_name: str | None,
        group_name: str | None, owner: str | None, llama_bin: str | None,
        strata_build: str | None, dedicated: bool,
        tool_schemas: str | None, proxy: bool, estimate: bool, force: bool, wait: bool,
        as_json: bool,
        menu: bool | None, profile: str | None, extra: tuple[str, ...], env_pairs: tuple[str, ...],
        runtime_kind: str | None, image: str | None, allow_tag: bool, dns: str | None, gpu: str | None,
        restart: str | None, restart_max: int | None,
        kv_cache_mem: str | None,
        reasoning: bool | None, reasoning_effort: str | None, sampling: str,
        kv_quant: str, gpu_mem: float | None, tool_parser: str | None,
        reasoning_parser: str | None, trust_remote_code: bool,
        n_gpu_layers: int, cpu_moe: str | None, engram: str | None, engram_in: str,
        no_vision: bool,
        no_mmproj_offload: bool,
        embeddings: bool | None, pooling: str | None, batch_size: int | None,
        ubatch_size: int | None, draft_spec: str | None, no_draft: bool,
        spec_type: str | None, spec_n_max: int, n_parallel: int | None,
        cache_ram: int, kv_unified: bool | None, ctx_checkpoints: int | None,
        on_cards: str | None, again: bool) -> None:
    """Start MODEL in the background (also `llmctl start`).

    GGUF models run on llama-server; Hugging Face checkpoint directories run
    on vllm (or sglang with --backend sglang), or on decider.serve when they
    carry a decider_config.json; diffusers pipelines (e.g. FLUX.1) run on
    vLLM-Omni and answer /v1/images/generations; CV models (ONNX) run on ONNX
    Runtime, or on Triton with --backend triton, and answer Triton's HTTP API
    (/v2/models/NAME/infer). Use --ft <path> to bypass the registry.

    MODEL can also be a pin (`llmctl pin`), which starts as it was pinned, with
    any options typed here on top; or a label (`llmctl run image`): you pick one
    of the models labelled so, or it starts the only one. `llmctl label` lists
    the labels.
    """
    if as_json and "run_json_out" not in ctx.meta:
        # Messages (here, in the menu and in helpers) go to stderr; stdout
        # carries only the JSON object.
        ctx.meta["run_json_out"] = sys.stdout
        with contextlib.redirect_stdout(sys.stderr):
            return ctx.invoke(run.callback, **ctx.params)
    json_out = ctx.meta.get("run_json_out") if as_json else None
    if estimate:
        menu = False            # an estimate resolves the launch; it saves no choices

    endpoint: proc.RunningProcess | None = None     # its decision or OCR endpoint

    def report(rec: proc.RunningProcess, ready: bool | None, error: str | None = None) -> None:
        if json_out is not None:
            out = {**_model_fields(rec), "run_args": list(run_args), "log": rec.log_file,
                   "ready": ready, "error": error}
            if endpoint is not None:
                px = backends.PROXIES[endpoint.backend]
                out["endpoint"] = {"name": endpoint.name, "port": endpoint.port,
                                   "backend": endpoint.backend, "path": px.path,
                                   "call_as": _call_as(endpoint.name, endpoint.dedicated)}
            json_out.write(json.dumps(out, indent=2) + "\n")
            json_out.flush()

    spec: ModelSpec | None = None
    if ft_path:
        if profile:
            raise click.UsageError("--profile needs a model from the registry, not --ft.")
        name = ft_name or f"ft:{ft_path.stem if ft_path.is_file() else ft_path.name}"
        model_path = ft_path.resolve()
        mmproj: Path | None = None
        detected = backends.infer_backend(model_path)
    else:
        specs = discover_models()
        if not specs:
            raise click.UsageError(
                "No models found on disk. Run `llmctl download <repo>` first, "
                "or use --ft <path> to point at a GGUF directly."
            )
        picked = not model
        # A pin starts here again as its model, with its options.
        pins = {} if "llmctl.pin" in ctx.meta else {p["name"]: p for p in _pins()}
        if picked:
            model, pin = _pick_model_or_pin_interactively(specs, pins)
        else:
            pin = pins.get(model) if model not in specs else None
        if pin is not None:
            return _run_pin(ctx, pin)
        if picked:
            pass
        elif model not in specs and registry.resolve_key(model, specs)[0] is None \
                and labels_mod.NAME.fullmatch(model):
            # A label: pick one of its models (the only one, without asking).
            from llm_runner.cluster import chat_first
            tagged = {k: labels_mod.of_spec(v) for k, v in specs.items()}
            keys = chat_first([k for k in specs if model in tagged[k]], model, tagged.get)
            labelled = {k: specs[k] for k in keys}
            if len(labelled) > 1 and not _interactive():
                raise click.BadArgumentUsage(
                    f"Several models are labelled {model}; name one:\n  "
                    + "\n  ".join(labelled))
            if labelled:
                picked = True
                model = (next(iter(labelled)) if len(labelled) == 1 else
                         _pick_model_interactively(labelled, f"Select a {model} model to run:"))
        model = _key(model, specs) or model
        if model not in specs:
            available = "\n  ".join(specs)
            raise click.BadArgumentUsage(
                f"Unknown model '{model}'. Available:\n  {available}"
            )
        spec = specs[model]
        if ((menu or (menu is None and picked)) and sys.stdin.isatty()) or profile:
            from llm_runner import launch
            target = launch.Target(spec, spec.backend if backend == "auto" else backend)
            if (menu or (menu is None and picked)) and sys.stdin.isatty():
                shown = launch.configure(ctx, target, profile)
            else:
                launch.apply_profile(ctx, target, profile, save=not estimate)
                shown = True
            if shown:
                # Start over with the chosen values, as if they had been typed.
                return ctx.invoke(run.callback, **{**ctx.params, "model": model,
                                                   "menu": False, "profile": None})
        model_path = spec.model_path
        mmproj = None if no_vision else spec.mmproj_path
        name = ft_name or spec.key
        detected = spec.backend

    # Backend: what the model format implies unless the user forces it. A
    # GGUF *can* be forced onto vllm/sglang (experimental there, needs a
    # tokenizer via -X) but an HF directory can never run on llama-server.
    if backend == "auto":
        backend = detected
    elif backend not in CV_BACKENDS and detected == ONNX:
        raise click.UsageError(
            f"'{model_path.name}' is a CV model; --backend onnx or triton serves it.")
    elif backend in CV_BACKENDS and detected != ONNX:
        raise click.UsageError(
            f"'{model_path.name}' is not a CV model (an ONNX graph); the {backend} backend "
            "serves those.")
    elif backend != OMNI and detected == OMNI:
        raise click.UsageError(
            f"'{model_path.name}' is a diffusers pipeline; only --backend omni serves it.")
    elif backend != LITERT and detected == LITERT:
        raise click.UsageError(
            f"'{model_path.name}' is a LiteRT-LM model; only --backend litert serves it.")
    elif backend == LITERT and detected != LITERT:
        raise click.UsageError(
            f"'{model_path.name}' is not a LiteRT-LM model (.litertlm); the litert backend "
            "serves those.")
    elif backend == STRATA and backends.strata_family(model_path) is None:
        raise click.UsageError(
            f"'{model_path.name}' is not a GGUF Strata serves; it takes Qwen4-35B-A3B "
            "and Inkling-2-Mini.")
    elif backend == LLAMA and model_path.is_dir():
        raise click.UsageError(
            f"'{model_path.name}' is a Hugging Face checkpoint directory; "
            "llama-server only loads GGUF files. Use --backend vllm or sglang.")
    elif backend == DECIDER and not backends.is_decider_model_dir(model_path):
        raise click.UsageError(
            f"'{model_path.name}' is not a decider checkpoint (no decider_config.json).")
    elif backend == OMNI and not backends.is_diffusers_dir(model_path):
        raise click.UsageError(
            f"'{model_path.name}' is not a diffusers pipeline (no model_index.json); "
            "the omni backend serves image-generation pipelines.")
    if backend in CV_BACKENDS:
        if ft_path and not ft_name:
            name = model_path.stem if model_path.is_file() else model_path.name
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise click.UsageError(f"'{name}' can't name a CV model (Triton's API takes "
                                   "letters, digits, '.', '_' and '-'); pass --name.")
        if again:
            raise click.UsageError("--again isn't for CV models: give the copy a name (--name).")
    if again:
        copy = proc.next_copy_name(name)
        if copy != name:
            name = copy         # kept in run_args, so a restart brings back this copy
            ctx.params["ft_name"] = name
            ctx.set_parameter_source("ft_name", click.core.ParameterSource.COMMANDLINE)
    elif not estimate and (up := proc.find(name)) is not None:
        raise click.ClickException(
            f"{name} is already running on port {up.port}. `llmctl restart {name}` starts it "
            "again; `llmctl run … --again` starts another copy beside it.")
    runtime = _resolve_runtime(backend, runtime_kind, image, allow_tag, gpu, dns)
    if llama_bin is not None and (backend != LLAMA or runtime["kind"] == containers.DOCKER):
        raise click.UsageError("--llama-bin picks a llama.cpp build on this host; it doesn't "
                               "apply to " + ("a container" if backend == LLAMA else backend)
                               + ".")
    if strata_build is not None and backend != STRATA:
        raise click.UsageError(f"--strata-build picks a Strata on this host; it doesn't apply to {backend}.")
    # A container brings its own engine; the host needn't have one.
    if runtime["kind"] == containers.DOCKER:
        binary = backend
    elif backend == LLAMA:
        try:
            binary = llama_builds.resolve(llama_bin, None) or _require_backend(backend)
        except llama_builds.BuildError as e:
            raise click.BadOptionUsage("--llama-bin", str(e)) from e
    elif backend == STRATA:
        try:
            binary = strata_builds.resolve(strata_build) or _require_backend(backend)
        except strata_builds.BuildError as e:
            raise click.BadOptionUsage("--strata-build", str(e)) from e
    else:
        binary = _require_backend(backend)
    _warn_foreign_flags(ctx, backend)
    if engram is not None and backend != LLAMA:
        raise click.UsageError("--engram swaps a GGUF's engram table (llama-server).")
    if kv_cache_mem is not None:
        if backend != VLLM:
            raise click.UsageError("--kv-cache-mem is vllm-only (--kv-cache-memory-bytes).")
        if not re.fullmatch(r"\d+(\.\d+)?[kKmMgGtT]?", kv_cache_mem):
            raise click.BadOptionUsage("--kv-cache-mem",
                                       f"--kv-cache-mem takes a size like 6G, not '{kv_cache_mem}'")
    if backend in HF_ENGINES and kv_quant == "q4_0":
        raise click.UsageError(f"{backend} has no 4-bit KV cache here; use "
                               "--kv-quant q8_0 (→ fp8) or f16.")
    # decider.serve speaks the decision protocol itself; on the other engines a
    # decision model only serves raw completions.
    decision = backend not in (DECIDER, OMNI, LITERT, STRATA, *CV_BACKENDS) and (
        spec.decision if spec else backends.is_decision_model(model_path))
    if decision:
        click.echo(f"note: '{model_path.name}' is a decision model — its answers are "
                   "letter logprobs over a vendor-specific prompt, read by its own "
                   "client. Chat output from it is not meaningful.", err=True)

    # Default embeddings mode by filename when the user didn't force it.
    stem = model_path.stem if model_path.is_file() else model_path.name
    if backend in (OMNI, LITERT, STRATA) or backend in CV_BACKENDS:
        embeddings = False
    elif embeddings is None:
        embeddings = registry.looks_like_embedding_model(stem, model_path)
        if embeddings:
            click.echo(f"Detected embedding model '{stem}' — starting "
                       "in --embeddings mode (use --no-embeddings to override).")
    # A reranker needs rank pooling: with cls, /v1/rerank answers 501.
    if pooling is None:
        pooling = "rank" if embeddings and registry.looks_like_reranker(stem) else "cls"
        if pooling == "rank":
            click.echo(f"Detected reranker '{stem}' — rank pooling, serves /v1/rerank "
                       "(--pooling cls to override).")

    if port is not None and _port_in_use(port):
        raise click.UsageError(f"Port {port} is already in use.")
    for s in proc.paused_list():
        if port is not None and s.port == port and s.name != name:
            click.echo(f"note: {s.name} was paused on port {port}; it is forgotten "
                       "(no longer resumable).", err=True)
    chosen_port = port or _next_free_port(name=name)

    # Context defaults differ by mode: embedding models run a short context.
    if ctx_size is None:
        ctx_size = 8192 if embeddings else 32768

    # Speculative drafters don't apply to embedding servers.
    draft_path: Path | None = None
    if embeddings:
        if draft_spec:
            click.echo("Ignoring --draft: speculative decoding doesn't apply to "
                       "embedding servers.", err=True)
    elif not no_draft and backend not in (OMNI, LITERT, STRATA) and backend not in CV_BACKENDS:
        if draft_spec == registry.BUILTIN_DRAFT:
            draft_path, spec_type = _builtin_draft(model_path, backend, spec_type)
        else:
            draft_path = _resolve_draft(draft_spec, spec, backend)
    if spec_type is None:
        spec_type = registry.draft_spec_type(draft_path) if draft_path else "draft-mtp"

    extra_args = [tok for chunk in extra for tok in shlex.split(chunk)]
    env: dict[str, str] = {}
    for pair in env_pairs:
        key, sep, val = pair.partition("=")
        if not sep or not key:
            raise click.BadOptionUsage("--env", f"--env expects KEY=VALUE, got '{pair}'")
        env[key] = val

    from llm_runner import gpu as gpu_mod
    several_gpus = len(gpu_mod.gpus()) > 1
    if backend != LLAMA and several_gpus:
        # llama's is estimated from its command, below; the others are sized by
        # their weights, and take one card unless vllm or sglang needs more.
        _pick_cards(runtime, backend, _weights_mib(model_path) * 1.15 + 2048, extra=extra_args,
                    env=env, on_cards=on_cards)
    if backend == DECIDER:
        decider_dir = backends.find_decider_dir()
        assert decider_dir is not None  # _require_backend found uvicorn under it
        cmd, launch_env = backends.build_decider_cmd(
            binary, decider_dir, model_path, port=chosen_port,
            n_parallel=n_parallel, host=config_mod.get_bind_host(), extra=extra_args)
        env = {**launch_env, **env}      # -E overrides the profile defaults
    elif backend == OMNI:
        offload: list[str] = []
        if not any(a.split("=")[0] in backends.OMNI_OFFLOAD_FLAGS for a in extra_args):
            offload, why = backends.default_omni_offload(model_path, _card_numbers(runtime)[:1])
            click.echo(f"Offload: {' '.join(offload) or 'none'} ({why}); pass an offload "
                       "flag with -X to override.")
        cmd = backends.build_omni_cmd(binary, model_path, name=name, port=chosen_port,
                                      offload=offload, host=config_mod.get_bind_host(),
                                      extra=extra_args)
    elif backend in CV_BACKENDS:
        cmd = _cv_cmd(backend, binary, model_path, name=name, port=chosen_port,
                      runtime=runtime, extra=extra_args)
    elif backend == STRATA:
        cmd = _strata_cmd(ctx, binary, model_path, name=name, port=chosen_port,
                          ctx_size=ctx_size, kv_quant=kv_quant, n_parallel=n_parallel,
                          reasoning=reasoning, vision=not no_vision, draft_spec=draft_spec,
                          no_draft=no_draft, extra=extra_args)
    elif backend == LITERT:
        cmd = backends.build_litert_cmd(binary, model_path, name=name, port=chosen_port,
                                        ctx_size=ctx_size, host=config_mod.get_bind_host(),
                                        reasoning=reasoning, extra=extra_args)
    elif backend in HF_ENGINES:
        cards = _card_numbers(runtime)
        split = backends.split_args(backend, len(cards), extra_args) \
            if runtime.get("gpus") != "all" or gpu == "all" else []
        used = cards[:backends.cards_asked(backend, extra_args) or (len(cards) if split else 1)]
        if gpu_mem is None:
            picked = backends.default_gpu_mem(backend, used)
            if picked:
                gpu_mem, why = picked
                click.echo(f"Using --gpu-mem {gpu_mem:g} ({why}); pass --gpu-mem "
                           "to override.")
        build = backends.build_vllm_cmd if backend == VLLM else backends.build_sglang_cmd
        cmd = build(
            binary, model_path, name=name, port=chosen_port, ctx_size=ctx_size,
            kv_quant=kv_quant, gpu_mem=gpu_mem, n_parallel=n_parallel,
            embeddings=embeddings, draft_path=draft_path, spec_type=spec_type,
            spec_n_max=spec_n_max, tool_parser=tool_parser,
            reasoning_parser=reasoning_parser,
            trust_remote_code=trust_remote_code, host=config_mod.get_bind_host(),
            extra=[*split, *extra_args],
            **({"reasoning_effort": _vllm_effort(reasoning_effort, extra_args)}
               if backend == VLLM else {}))
        if backend == VLLM:
            model_flags = backends.vllm_model_flags(model_path, extra_args)
            if model_flags:
                cmd += model_flags
                click.echo(f"Model flags: {shlex.join(model_flags)} (its card's; -X the "
                           "same flag to override).")
        if kv_cache_mem is not None:
            cmd += ["--kv-cache-memory-bytes", kv_cache_mem]
        if backend == VLLM and kv_cache_mem is None and "--kv-cache-memory-bytes" not in \
                " ".join(extra_args) and backends.hf_is_hybrid(model_path):
            click.echo("warning: hybrid model without a fixed KV size; a warm restart can "
                       "run out of memory in chunk_gated_delta_rule. Pass --kv-cache-mem "
                       "(e.g. the size the first start logged as 'Available KV cache "
                       "memory').", err=True)
    else:
        # Known llama.cpp footgun: quantizing the *target* KV cache zeroes MTP /
        # speculative acceptance, so the drafter runs but never gets accepted —
        # you pay its cost for no speedup. Warn loudly rather than silently emit it.
        if draft_path and kv_quant != "f16":
            click.echo(
                f"warning: --kv-quant {kv_quant} quantizes the target KV cache, which "
                "drops MTP/speculative acceptance to ~0% in llama.cpp — the drafter "
                "will run with no speedup. Either keep f16 KV to use MTP (fits less "
                "context), or pass --no-draft to drop the unused drafter and reclaim "
                "its overhead.", err=True)

        # Speculative decoding and prompt-prefix reuse both work best
        # single-stream, so default to one slot when a drafter is attached
        # (override with --n-parallel).
        if n_parallel is None and draft_path is not None:
            n_parallel = 1
            click.echo("Using --n-parallel 1 (best for MTP acceptance + prompt-cache "
                       "reuse); pass --n-parallel N to override.")
        # A non-causal model (vllm-d3) must take each prompt in one physical
        # batch, or llama-server refuses it; let a prompt use the whole context.
        if not embeddings and backends.gguf_is_noncausal(model_path):
            batch_size = batch_size or ctx_size
            ubatch_size = ubatch_size or batch_size
            click.echo(f"Non-causal model: --batch-size {batch_size} --ubatch-size "
                       f"{ubatch_size} (each prompt is processed in one batch).")

        if reasoning is None and decision:
            reasoning = False
        sampling_args: list[str] = []
        if sampling == "model" and not embeddings and not decision:
            sampling_args = registry.sampling_args(model_path, skip=extra_args)
            if sampling_args:
                click.echo(f"Sampling: {' '.join(sampling_args)} (the model's "
                           "generation_config.json; --sampling server for llama-server's "
                           "defaults).")
        if reasoning is False and reasoning_effort is not None:
            raise click.UsageError("--reasoning-effort sets how hard it thinks; with "
                                   "--no-reasoning it doesn't think at all. Drop one.")
        cmd = _build_llama_cmd(model_path, mmproj, chosen_port, ctx_size, reasoning,
                               kv_quant=kv_quant, n_gpu_layers=n_gpu_layers,
                               embeddings=embeddings, pooling=pooling,
                               batch_size=batch_size, ubatch_size=ubatch_size,
                               draft_path=draft_path, spec_type=spec_type,
                               spec_n_max=spec_n_max, n_parallel=n_parallel,
                               cache_ram=cache_ram, kv_unified=kv_unified,
                               mmproj_offload=not no_mmproj_offload,
                               sampling=sampling_args, reasoning_effort=reasoning_effort,
                               host=config_mod.get_bind_host(), extra=extra_args)
        # Report the llmctl name as the model id (as --served-model-name
        # does) instead of the GGUF path, so it matches the gateway's /v1/models.
        if not any(a in ("--alias", "-a") for a in extra_args):
            cmd += ["--alias", name]
        if engram is not None:
            cmd += ["--ple", str(_engram_file(engram, model_path))]
        cmd += _engram_residency(engram_in, cmd, extra_args)
        moe = [] if cpu_moe is None or cpu_moe == "auto" else \
            _cpu_moe_args(cpu_moe, cmd, model_path, extra_args, runtime)
        if several_gpus:
            from llm_runner import estimate as est
            try:
                need = est.llama([*cmd, *moe])["mib"]
            except (OSError, ValueError, KeyError, TypeError):
                need = _weights_mib(model_path) * 1.15
            _pick_cards(runtime, backend, need + sets_mod.MARGIN_MIB, extra=extra_args, env=env,
                        on_cards=on_cards)
        cmd += moe
        if cpu_moe == "auto":       # moves what doesn't fit the cards it got
            cmd += _cpu_moe_args(cpu_moe, cmd, model_path, extra_args, runtime)
        # Decision endpoints never reuse the prompt cache (cache_prompt off), but
        # llama-server still saves up to 32 context checkpoints per slot, each
        # tens to hundreds of MB on a long prompt. That OOM-killed Quyet on the
        # 64 GB Orin, so they default to off there (unless -X sets them).
        if ctx_checkpoints is None and decision and not any(
                a in ("--ctx-checkpoints", "-ctxcp", "--swa-checkpoints") for a in extra_args):
            ctx_checkpoints = 0
        if ctx_checkpoints is not None:
            cmd += ["--ctx-checkpoints", str(ctx_checkpoints)]
    # Remember the llmctl-level invocation (with the interactively-picked model
    # made explicit) so `restart`/`autostart list` can show and re-issue it.
    run_args = ([] if ft_path else [model]) + _run_option_args(ctx)
    if group_name is not None and group_name.lower() != "none" and not all(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", g) for g in group_name.split(",")):
        raise click.UsageError("A group name is letters, digits, '.', '_' and '-' "
                               "(several: comma-separated).")
    if owner is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.:@/-]{0,63}", owner):
        raise click.UsageError("An owner tag is up to 64 letters, digits, spaces and "
                               "'_.:@/-', starting with a letter or digit.")
    owner = owner or None
    if group_name is None:
        group = "" if ft_path else registry.default_group(model_path)
    else:
        group = "" if group_name.lower() == "none" else group_name
    group = ",".join(dict.fromkeys(g for g in registry.split_groups(group) if g != name))
    # Tool schemas llama.cpp's parser would empty (tool_schemas): reshaped
    # unless asked otherwise; the switch is only for models it applies to.
    tool_format = tool_schemas_mod.format_of(backend, cmd, model_path)
    if tool_schemas and tool_format is None:
        raise click.BadOptionUsage(
            "tool_schemas", f"--tool-schemas is only for llama.cpp models whose tool-call "
            f"parser drops the parameters beside a top-level oneOf/anyOf; {name}'s "
            + ("template keeps them." if backend == LLAMA else f"engine ({backend}) keeps them."))
    tool_setting = tool_schemas_mod.AS_IS if tool_schemas == tool_schemas_mod.AS_IS else None
    if estimate:
        host_llama = backend == LLAMA and runtime["kind"] != containers.DOCKER
        return _print_estimate(name, backend, cmd, runtime, gpu_mem, json_out,
                               run_args=run_args, binary=binary if host_llama else None)
    if backend == LLAMA and not force:
        # A built-in drafter is the model's own layers: already in its weights.
        _fit_check(model_path, mmproj if not no_mmproj_offload else None,
                   None if draft_path == model_path else draft_path,
                   n_gpu_layers, runtime, cmd=cmd)
    rec = proc.start(name=name, cmd=cmd, port=chosen_port,
                     model_path=str(model_path), run_args=run_args,
                     backend=backend, env=env, group=group, runtime=runtime,
                     restart=restart, restart_max=restart_max, owner=owner,
                     dedicated=dedicated, llama_bin=llama_bin, tool_schemas=tool_setting)
    usage_mod.note_start(str(model_path), rec.name)
    by, why = (ctx.obj or {}).get("by", "run"), (ctx.obj or {}).get("reason")
    proc.record_event(rec.name, "started", f"by {by}" + (f", {why}" if why else "")
                      + f"; pid {rec.pid} port {rec.port}", pid=rec.pid, port=rec.port,
                      by=by, reason=why, log=rec.log_file, owner=owner)
    click.echo(f"Started {rec.name}  pid={rec.pid}  port={rec.port}  backend={backend}"
               + ("  dedicated" if dedicated else f"  group={group}" if group else ""))
    if backend == LLAMA and (runtime or {}).get("kind") != containers.DOCKER:
        exe = llama_builds.running(rec.pid) or llama_builds.resolve(llama_bin, env)
        if exe:
            click.echo(f"llama.cpp: {llama_builds.label(exe)}  {exe}")
    rt = rec.runtime or {}
    if rt.get("kind") == containers.DOCKER:
        click.echo(f"Runtime: docker {rt['image']}  (digest {rt.get('digest')}, "
                   f"container {rt.get('container')})")
    if rt.get("cache_dir"):
        click.echo(f"Cache:   {rt['cache_dir']}  (shipped cache rule: {rt.get('cache_rule')})")
    _ensure_gateway()
    if dedicated:
        click.echo(f"Call it: {_call_as(name, True)}")
        if others := _shared_elsewhere(name):
            click.echo(f"warning: {', '.join(others)} shares a model named {name} too: calls to "
                       f"plain \"{name}\" go there, not to this copy", err=True)
    if env:
        click.echo("Env:     " + " ".join(f"{k}={v}" for k, v in env.items()))
    if draft_path:
        if backend in HF_ENGINES and draft_spec == registry.BUILTIN_DRAFT:
            n = ("the drafter's block size" if spec_type == "dspark"
                 else f"num_speculative_tokens={spec_n_max}")
            click.echo(f"Speculative drafter: the checkpoint's own ({spec_type}, {n})")
        elif draft_spec == registry.BUILTIN_DRAFT:
            click.echo(f"Speculative drafter: the model's own MTP layers (--spec-type "
                       f"{spec_type} --spec-draft-n-max {spec_n_max})")
        elif backend in HF_ENGINES:
            click.echo(f"Speculative drafter: {draft_path.name}  "
                       f"(num_speculative_tokens={spec_n_max})")
        else:
            click.echo(f"Speculative drafter: {draft_path.name}  "
                       f"(--spec-type {spec_type} --spec-draft-n-max {spec_n_max})")
    if tool_format:
        click.echo(f"Tool schemas: as sent (--tool-schemas as-is), though llama.cpp's "
                   f"{tool_format} parser drops parameters beside a top-level oneOf/anyOf"
                   if tool_setting else
                   f"a top-level oneOf/anyOf is reshaped into one object for llama.cpp's "
                   f"{tool_format} parser (--tool-schemas as-is to send them as they are)")
    click.echo(f"Command: {shlex.join(cmd)}")
    click.echo(f"Logs:  {rec.log_file}")
    click.echo(f"Tail:  llmctl logs {rec.name}")
    ready: bool | None = None           # not waited for
    if wait:
        # vllm/sglang load weights, profile memory and capture CUDA graphs
        # before they listen; llama-server is usually up in seconds.
        # Strata prepares a Qwen4 GGUF on its first start (a minute or more).
        timeout = (1200 if backend == STRATA else
                   600 if backend in (*PY_ENGINES, DECIDER, TRITON, LITERT) else 120)
        t0 = time.time()
        if _wait_healthy(rec, timeout=timeout):
            proc.record_event(rec.name, "ready", f"pid {rec.pid} port {rec.port} after "
                              f"{time.time() - t0:.0f} s", pid=rec.pid, port=rec.port, by=by,
                              owner=owner)
            ready = True
        else:
            why = ("exited before it was ready" if not proc._alive(rec.pid)
                   else f"not ready after {timeout} s")
            proc.record_event(rec.name, "start_failed", f"pid {rec.pid} {why}; log "
                              f"{rec.log_file}", pid=rec.pid, by=by, reason=why,
                              log=rec.log_file, owner=owner)
            report(rec, False, why)
            raise SystemExit(1)
    elif backend in HF_ENGINES:
        click.echo(f"Note: {backend} takes a minute or more to become ready; use "
                   "--wait to block on /health.")
    elif backend == DECIDER:
        click.echo("Note: decider loads the weights and captures its CUDA graphs "
                   "before it listens (~30 s); use --wait to block on /health.")
    elif backend == OMNI:
        click.echo("Note: vLLM-Omni loads the pipeline before it listens (~1 min); use "
                   "--wait to block on /health. Generate with POST /v1/images/generations "
                   f"(model \"{name}\"; num_inference_steps, guidance_scale and seed per "
                   "request).")
    elif backend == STRATA:
        click.echo("Note: Strata loads the model before it listens; the first start of a "
                   "Qwen4 GGUF prepares it once (about a minute) in "
                   f"{registry.strata_cache()}. Use --wait to block on /health.")
    elif backend == LITERT:
        click.echo("Note: LiteRT-LM loads the model before it listens (~30 s; the first "
                   "start on a GPU also compiles it, minutes); use --wait to block on "
                   "/health. It serves one request at a time and keeps the KV cache of "
                   "the latest conversation only.")
    if backend in CV_BACKENDS:
        click.echo(f"Infer: POST /v2/models/{name}/infer (Triton's HTTP API; through the "
                   f"gateway too). Config: GET /v2/models/{name}/config.")
    if proxy and (ctx.obj or {}).get("endpoint", True):
        endpoint = _auto_endpoint(rec, wait=wait, by=by)
    report(rec, ready)


@cli.command("ps")
@click.option("--all", "-a", "show_all", is_flag=True,
              help="Every model in the cluster, with the node calls go to (needs the gateway).")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable JSON.")
def ps_cmd(show_all: bool, as_json: bool) -> None:
    """List running models, crashed ones the gateway is restarting, and
    paused ones.

    STATE comes from the gateway's supervisor: starting, ready, restarting
    (down, a restart is due) or crashed (down, given up). RESTARTS counts its
    restarts since the gateway started. `llmctl events -f` follows them.
    STATE down is a model that should run (it was never stopped) but isn't,
    and isn't being restarted: the gateway is off, the machine booted without
    `llmctl restore`, it failed to start, or it died since the supervisor's
    last look (every 2 s). STATE paused is `llmctl pause` (`llmctl resume`
    starts it again)."""
    if show_all:
        return _ps_cluster()
    from llm_runner import supervisor
    procs = proc.list_running()
    states = supervisor.read_states()
    live = {p.name for p in procs}
    rows = [{**_model_fields(p), **_ps_state(states.get(p.name), alive=True)} for p in procs]
    # Every model that was started and never stopped is listed, running or not,
    # so a missing row means stopped (or never started).
    for sp in proc.autostart_list():
        if sp.name in live or sp.paused or sp.backend == GATEWAY:
            continue
        rows.append({"name": sp.name, "pid": None, "port": sp.port, "backend": sp.backend,
                     "started_at": None, **_group_fields(sp.group), "owner": sp.owner,
                     "model_path": sp.model_path, "runtime": sp.runtime,
                     "dedicated": sp.dedicated, "call_as": _call_as(sp.name, sp.dedicated),
                     **_ps_state(states.get(sp.name), alive=False)})
    for sp in proc.paused_list():
        if sp.name not in live:
            rows.append({"name": sp.name, "pid": None, "port": sp.port, "backend": sp.backend,
                         "started_at": None, **_group_fields(sp.group), "owner": sp.owner,
                         "model_path": sp.model_path, "runtime": sp.runtime,
                         "dedicated": sp.dedicated,
                         "call_as": _call_as(sp.name, sp.dedicated),
                         **_ps_state(None, alive=False), "state": "paused"})
    specs = {sp.name: sp for sp in [*proc.autostart_list(), *proc.paused_list()]}
    launches = {**specs, **{p.name: p for p in procs}}
    for r in rows:
        r["labels"] = labels_mod.of_launch(r["name"], r["backend"], r.get("model_path"),
                                           getattr(launches.get(r["name"]), "cmd", None) or [])
        r.update(_build_fields(r, launches.get(r["name"])))
        # The `llmctl run` argv that made it (minus --port), to start it again
        # the same way; null for a launch recorded before run_args existed.
        spec = specs.get(r["name"])
        r["run_args"] = list(spec.run_args) if spec is not None and spec.run_args \
            and r["backend"] != GATEWAY else None
    serving = _serving().load()
    for r in rows:
        r["placement"] = _placement(r, launches.get(r["name"]))
        # The sets' roles it serves (llmctl set), and their sets.
        r["roles"] = sorted((serving.get(r["name"]) or {}).get("roles", {}))
        r["sets"] = sets_mod.sets_of(serving.get(r["name"]))
    if as_json:
        from llm_runner import gpu
        live_pids = [r["pid"] for r in rows if r["pid"]]
        vram = gpu.tree_mib(live_pids, gpu.process_mib())
        for r in rows:
            # A container's engine isn't a child of the `docker run` llmctl knows.
            docker = (r.get("runtime") or {}).get("kind") == containers.DOCKER
            r["vram_mib"] = None if not r["pid"] or docker else vram.get(r["pid"])
        # The pin it runs as: started with the same options, by name or not.
        as_pin = _pins_running()
        for r in rows:
            r["pin"] = as_pin.get(r["name"])
        click.echo(json.dumps({"models": rows, "gpus": [g.as_dict() for g in gpu.gpus()]},
                              indent=2))
        return
    if not rows:
        click.echo("(no models running)")
        return
    # GROUPS and LABELS come last, after the columns scripts read.
    rt_w = max(7, max(len(_runtime_label(r["runtime"])) for r in rows))
    # A dedicated model answers to no group: say so instead.
    grp = {r["name"]: "dedicated" if r.get("dedicated") else
           ",".join(r.get("groups") or ([r["group"]] if r.get("group") else []))
           for r in rows}
    grp_w = max(6, max(len(g) for g in grp.values()))
    tags = {r["name"]: ",".join(r["labels"]) or "-" for r in rows}
    tag_w = max(6, max(len(t) for t in tags.values()))
    built = {r["name"]: _build_text(r) for r in rows}
    # SETS only on a machine whose models serve sets' roles.
    in_sets = {r["name"]: ",".join(r["sets"]) for r in rows}
    set_w = max(4, max(len(v) for v in in_sets.values())) + 1 if any(in_sets.values()) else 0
    from llm_runner import estimate as est
    click.echo(f"{'PID':<8} {'PORT':<6} {'BACKEND':<8} {'STARTED':<20} {'NAME':<28} "
               f"{'STATE':<11} {'RESTARTS':<8} {'OWNER':<10} {'RUNTIME':<{rt_w}} {'GPU':<5} "
               f"{'GROUPS':<{grp_w}} {'LABELS':<{tag_w}} "
               + (f"{'SETS':<{set_w - 1}} " if set_w else "") + "BUILD")
    click.echo("-" * (133 + rt_w + grp_w + tag_w + set_w))
    for r in rows:
        started = (dt.datetime.fromtimestamp(r["started_at"]).strftime("%Y-%m-%d %H:%M:%S")
                   if r["started_at"] else "-")
        state = r["state"] or "-"
        if r["next_restart_in"] is not None:
            state += f" ({r['next_restart_in']:.0f}s)"
        click.echo((f"{r['pid'] or '-':<8} {r['port']:<6} {r['backend']:<8} {started:<20} "
                   f"{r['name']:<28} {state:<11} {r['restarts']:<8} {r['owner'] or '-':<10} "
                   f"{_runtime_label(r['runtime']):<{rt_w}} "
                   f"{est.placement_text(r.get('placement')):<5} "
                   f"{grp[r['name']] or '-':<{grp_w}} "
                   f"{tags[r['name']]:<{tag_w}} "
                   + (f"{in_sets[r['name']] or '-':<{set_w - 1}} " if set_w else "")
                   + f"{built[r['name']]}").rstrip())
    if any(r.get("build_on_restart") for r in rows):
        click.echo("\n→ = a restart moves it to that build (the machine's default, or its "
                   "own --llama-bin). `llmctl llama list` shows the builds.")
    if any((r.get("placement") or {}).get("cpu_mib") for r in rows):
        click.echo("\nGPU = the share of the weights on the GPU; the rest are in system RAM "
                   "(--cpu-moe, --n-gpu-layers), which is slower.")
    gw = _gateway_record()
    if gw:
        click.echo(f"\nAll models: {_gateway_url(gw.port)}  (GET /v1/models lists them)")


def _print_estimate(name: str, backend: str, cmd: list[str], runtime: dict | None,
                    gpu_mem: float | None, json_out, run_args: list[str] | None = None,
                    binary: str | None = None) -> None:
    """`run --estimate`: the GPU memory the launch would take, without starting it.
    The JSON also has ``run_args`` (the launch resolved, profile included, in
    `ps --json`'s shape) and ``binary`` (the llama-server it would run; null
    for other engines and containers), to start exactly this launch later."""
    from llm_runner import estimate as est
    if backend == LLAMA:
        out = est.llama(cmd)
        out["method"] = "llama: GGUF layout + calibrated drafter and compute"
    elif backend in (VLLM, SGLANG):
        # The share the command will run with (resolved by run), else the engine's default.
        flag = est._flag(cmd, "--gpu-memory-utilization", "--mem-fraction-static")
        share = float(flag) if flag else gpu_mem if gpu_mem is not None else (
            0.9 if backend == VLLM else None)
        fit = est.fits(0, runtime)
        total = fit["total_mib"]
        out = {"mib": round(total * share) if total and share else None, "parts": {},
               "notes": [f"{backend} takes {share:.0%} of the GPU's memory up front"
                         if share else f"{backend}'s memory share isn't known"],
               "method": f"{backend}: its --gpu-mem share of the GPU"}
    else:
        out = {"mib": None, "parts": {}, "notes": [f"no estimate for the {backend} backend"],
               "method": None}
    out = {"name": name, "backend": backend, **out,
           **(est.fits(out["mib"], runtime) if out.get("mib") else {}),
           "run_args": list(run_args or []), "binary": binary}
    if json_out is not None:
        json_out.write(json.dumps(out, indent=2) + "\n")
        json_out.flush()
        return
    if out["mib"] is None:
        click.echo(f"{name}: " + "; ".join(out["notes"]))
        return
    click.echo(f"{name} on {backend}: about {out['mib'] / 1024:.1f} GiB of GPU memory "
               f"({out['mib']:,} MiB)")
    for part, mib in out["parts"].items():
        click.echo(f"  {part.replace('_', ' '):<16} {mib:>7,} MiB")
    if "context" in out:
        lay = out.get("layout") or {}
        click.echo(f"  (context {out['context']:,}, {out['slots']} slot(s), KV {out['kv_type']}"
                   + (f"; {lay['full_attention_layers']} of {lay['layers']} layers keep the "
                      f"whole context, {lay['sliding_layers']} a {lay['window']}-token window"
                      if lay else "") + ")")
    for note in out["notes"]:
        click.echo(f"  note: {note}")
    if out.get("free_mib") is not None:
        verdict = ("fits now" if out["fits_now"] else
                   "doesn't fit now, fits an empty GPU" if out["fits_empty"] else
                   "doesn't fit even an empty GPU")
        click.echo(f"GPU: {out['free_mib']:,} of {out['total_mib']:,} MiB free: {verdict}.")
    click.echo("An estimate (about ±3% for llama); --force on a real start skips the check.")


class _WontFit(click.ClickException):
    pass


def _fit_check(model_path: Path, mmproj: Path | None, draft: Path | None,
               n_gpu_layers: int, runtime: dict | None, cmd: list[str] | None = None) -> None:
    """Refuse a llama start whose weights alone exceed the free GPU memory
    (warn when less than 1 GiB would be left for KV cache and buffers). Best
    effort: no GPU information, or layers kept on the CPU, skips it. Experts
    kept in RAM (--cpu-moe) don't count."""
    from llm_runner import estimate as est
    from llm_runner import gpu
    if n_gpu_layers < 999:
        return
    seen = gpu.visible(gpu.gpus(), (runtime or {}).get("gpus"))
    free = [g.free_mib for g in seen if g.free_mib is not None]
    if not free:
        return
    parts = [("weights", model_path), ("projector", mmproj), ("drafter", draft)]
    sizes = [(what, registry.gguf_size(p) >> 20) for what, p in parts
             if p is not None and p.exists()]
    files = [f for f in est.model_files(cmd) if f.is_file()] if cmd else []
    if files and sizes and sizes[0][0] == "weights":
        sizes[0] = ("weights", sum(f.stat().st_size for f in files) >> 20)
    per = est.experts(model_path) if cmd else ()
    in_ram = sum(per[:est.cpu_moe_layers(cmd, len(per))]) >> 20 if per else 0
    if files and est.engram_in_ram(cmd):
        in_ram += est.engram_bytes(files) >> 20
    if in_ram:
        sizes[0] = ("weights", sizes[0][1] - in_ram)
    need, have = sum(mib for _, mib in sizes), sum(free)
    where = (" (shared with the system)" if seen[0].unified else "") + \
        (f" on GPU {','.join(str(g.index) for g in seen)}" if len(seen) > 1 else "")
    detail = " + ".join(f"{what} {mib / 1024:.1f}" for what, mib in sizes)
    if need > have:
        raise _WontFit(
            f"won't fit: {need / 1024:.1f} GiB to load ({detail}), {have / 1024:.1f} GiB free"
            f"{where}. Free some memory, or use --no-vision, --no-mmproj-offload, --no-draft, "
            + ("--cpu-moe auto, " if est.experts(model_path) else "")
            + "--n-gpu-layers N or a smaller quant; --force starts it anyway.")
    if need + 1024 > have:
        click.echo(f"warning: tight fit: {need / 1024:.1f} GiB to load ({detail}), "
                   f"{have / 1024:.1f} GiB free{where}; the KV cache and buffers need more.",
                   err=True)


def _build_text(r: dict) -> str:
    if r.get("backend") == STRATA:
        return r.get("build") or "-"
    if r.get("backend") != LLAMA:
        return "-"
    now, then = r.get("build") or "-", r.get("build_on_restart")
    return f"{now} → {then}" if then else now


def _build_fields(row: dict, launch) -> dict:
    """``llama_bin`` (the launch's own choice), ``build`` and ``binary`` (what it
    runs now), and ``build_on_restart`` when a restart would run another build.
    Host llama models (and a Strata launch's release build); the rest get nulls."""
    out = {"llama_bin": getattr(launch, "llama_bin", None), "build": None, "binary": None,
           "build_on_restart": None}
    if row["backend"] == STRATA:
        out["build"] = backends.strata_build(getattr(launch, "cmd", None) or ())
        return out
    if row["backend"] != LLAMA or (row.get("runtime") or {}).get("kind") == containers.DOCKER:
        return out
    now = llama_builds.running(row.get("pid"))
    try:
        then = llama_builds.resolve(out["llama_bin"], getattr(launch, "env", None))
    except llama_builds.BuildError:
        then = None
    out["binary"], out["build"] = now, llama_builds.label(now)
    if then and (not now or os.path.realpath(then) != os.path.realpath(now)):
        out["build_on_restart"] = llama_builds.label(then)
    return out


def _vllm_effort(value: str | None, extra_args: list[str]) -> str | None:
    """``--reasoning-effort`` for vllm, which takes it as a chat-template
    default. -X's own --default-chat-template-kwargs would replace it (the
    last one wins), so refuse both rather than drop one quietly."""
    if value is not None and any(a.split("=", 1)[0] == "--default-chat-template-kwargs"
                                 for a in extra_args):
        raise click.UsageError("--reasoning-effort and -X --default-chat-template-kwargs "
                               "set the same thing; put reasoning_effort in the -X JSON, "
                               "or use one.")
    return value


def _cpu_moe_args(value: str, cmd: list[str], model_path: Path, extra_args: list[str],
                  runtime: dict | None) -> list[str]:
    """`run --cpu-moe N|auto`: the llama-server arguments that keep the experts
    of the first N layers in system RAM (1.29). auto: the fewest that fit the
    free GPU memory now, by the estimate; none on shared memory (a Jetson)."""
    from llm_runner import estimate as est
    from llm_runner import gpu
    value = value.strip().lower()
    if value != "auto" and not value.isdigit():
        raise click.BadParameter("a number of layers, or auto.", param_hint="--cpu-moe")
    if any(a in ("--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe") for a in extra_args):
        raise click.UsageError("--cpu-moe and -X with llama.cpp's own --n-cpu-moe/--cpu-moe "
                               "set the same thing; use one.")
    per = est.experts(model_path)
    if not per:
        raise click.UsageError(f"{model_path.name} isn't a mixture-of-experts model, so "
                               "--cpu-moe has nothing to move; --n-gpu-layers N keeps "
                               "layers in system RAM instead.")
    if value == "auto":
        seen = gpu.visible(gpu.gpus(), (runtime or {}).get("gpus"))
        free = [g.free_mib for g in seen if g.free_mib is not None]
        if not free or seen[0].unified:
            why = "shares its memory with the system" if free else "has no GPU information"
            click.echo(f"--cpu-moe auto: this machine {why}; every expert stays on the GPU.")
            return []
        n = est.pick_cpu_moe(cmd, sum(free))
        if n is None:
            raise click.ClickException(
                f"won't fit even with every expert in system RAM: {sum(free):,} MiB free on "
                "the GPU. Lower --ctx-size, or use --no-vision/--no-draft.")
    else:
        n = min(int(value), len(per))
    if n == 0:
        if value == "auto":
            click.echo("--cpu-moe auto: it fits; every expert stays on the GPU.")
        return []
    moved = sum(per[:n]) / (1 << 30)
    click.echo(f"Experts: the first {n} of {len(per)} layers' experts in system RAM "
               f"({moved:.1f} GiB; llama.cpp --n-cpu-moe {n}).")
    return ["--n-cpu-moe", str(n)]


def _placement(row: dict, launch) -> dict | None:
    """``ps``'s placement of a running llama model: how much of its weights its
    command puts on the GPU (estimate.placement). None for other engines and
    for models that aren't running."""
    from llm_runner import estimate as est
    cmd = getattr(launch, "cmd", None)
    if row.get("backend") != LLAMA or not row.get("pid") or not cmd:
        return None
    return est.placement(cmd)


def _model_fields(p: proc.RunningProcess) -> dict:
    """A running model as `ps --json` and `run --json` show it (without the
    supervisor's state)."""
    return {"name": p.name, "pid": p.pid, "port": p.port, "backend": p.backend,
            "started_at": p.started_at, **_group_fields(p.group), "owner": p.owner,
            "model_path": p.model_path, "runtime": p.runtime, "dedicated": p.dedicated,
            "call_as": _call_as(p.name, p.dedicated)}


def _call_as(name: str, dedicated: bool) -> str:
    """The ``model`` that reaches this copy and no other. A dedicated copy needs
    its node too: if another node shares a model with the same id, the plain
    id goes there (cluster.reachable)."""
    return f"{name}@{config_mod.gateway_node()}" if dedicated else name


def _shared_elsewhere(name: str) -> list[str]:
    """The nodes sharing a copy called ``name``, as the local gateway sees the
    cluster (best effort)."""
    gw = next((p for p in proc.list_running() if p.backend == GATEWAY), None)
    if gw is None:
        return []
    try:
        with urllib.request.urlopen(config_mod.local_url(gw.port, "/v1/models"), timeout=2) as r:
            data = json.loads(r.read())["data"]
        return sorted({n["node"] for m in data if m["id"] == name
                       for n in m["llmctl"].get("nodes") or [] if not n.get("dedicated")})
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _group_fields(group: str | None) -> dict:
    """``group`` (the first) and, with several, ``groups``: the shape of the
    gateway's /v1/models, so a reader of one group keeps working."""
    names = registry.split_groups(group)
    return {"group": names[0] if names else None, **({"groups": names} if len(names) > 1 else {})}


def _ps_state(st: dict | None, alive: bool) -> dict:
    """``ps`` columns from the supervisor's record (None: not supervised yet,
    e.g. the gateway is off or the model is new)."""
    from llm_runner.supervisor import DOWN_STATES
    st = st or {}
    state = st.get("state")
    if alive and state in DOWN_STATES:
        state = "starting"          # restarted since the gateway last wrote
    elif not alive and state not in DOWN_STATES:
        state = "down"              # not being restarted, or died since the gateway wrote
    return {"state": state, "restarts": st.get("restarts", 0),
            "next_restart_in": st.get("next_restart_in") if not alive else None,
            "last_error": st.get("last_error")}


@cli.command("events")
@click.option("-f", "--follow", is_flag=True, help="Keep printing new events.")
@click.option("-n", "lines", type=int, default=20, show_default=True,
              help="How many past events to show.")
@click.option("--json", "as_json", is_flag=True, help="The JSON lines as written.")
def events_cmd(follow: bool, lines: int, as_json: bool) -> None:
    """What happened to models: starts (`run`, `apply`), readiness, failed
    starts (with the log), stops, and the gateway supervisor's deaths,
    restarts and give-ups."""
    path = proc.STATE_DIR / "events.jsonl"

    def show(line: str) -> None:
        if as_json:
            click.echo(line.rstrip())
            return
        try:
            e = json.loads(line)
        except ValueError:
            return
        click.echo(f"{e.get('ts', '')}  {e.get('model', ''):<28} {e.get('event', ''):<15} "
                   f"{e.get('detail', '')}" + (f"  [owner {e['owner']}]" if e.get("owner") else ""))
    try:
        with open(path) as f:
            for line in f.readlines()[-lines:] if lines > 0 else []:
                show(line)
            while follow:
                line = f.readline()
                if line:
                    show(line)
                else:
                    time.sleep(0.5)
    except FileNotFoundError:
        if not follow:
            click.echo("(no events yet)")
            return
        while not path.exists():
            time.sleep(0.5)
        ctx = click.get_current_context()
        ctx.invoke(events_cmd, follow=True, lines=0, as_json=as_json)
    except KeyboardInterrupt:
        pass


def _runtime_label(rt: dict | None) -> str:
    """``host``, or ``docker vllm-openai@sha256:1a2b3c4d5e6f`` (short digest)."""
    if not rt or rt.get("kind") != containers.DOCKER:
        gpus = (rt or {}).get("gpus")
        return "host" + (f" gpu={gpus}" if gpus and gpus != "all" else "")
    repo = rt.get("image", "").split("@")[0].rsplit("/", 1)[-1].split(":")[0]
    digest = (rt.get("digest") or "").removeprefix("sha256:")[:12]
    return f"docker {repo}@sha256:{digest}"


def _ps_cluster() -> None:
    gw = _gateway_record()
    if gw is None:
        raise click.UsageError("The gateway is not running (it starts with the first model, "
                               "or `llmctl gateway start`).")
    # Groups are listed as models of their own; here each member shows its group.
    models = [m for m in _gateway_get(gw.port, "/v1/models")["data"]
              if "members" not in m["llmctl"]]
    status = _gateway_get(gw.port, "/cluster/v1/status")
    if not models:
        click.echo("(no models running in the cluster)")
    else:
        w = max(len(m["id"]) for m in models)
        def groups(m: dict) -> str:
            if m["llmctl"].get("dedicated"):
                return "dedicated"
            return ",".join(m["llmctl"].get("groups") or [m["llmctl"].get("group") or ""])

        def card(inst: dict) -> str:
            return ",".join(map(str, inst.get("gpus") or []))

        gw_ = max([len(groups(m)) for m in models] + [5])
        # Only a machine with several GPUs puts a model on cards by number.
        cw = max(len(card(i)) for m in models for i in m["llmctl"]["nodes"])
        cw = max(cw, 4) + 1 if cw else 0
        click.echo(f"  {'MODEL':<{w}}  {'GROUP':<{gw_}}  {'NODE':<12} {'PRIO':<5} "
                   f"{'STATUS':<8} {'PORT':<6} {'CTX':<7} {'CARD' if cw else '':<{cw}}{'CALLS/H':<12} "
                   f"{'BUILD':<15} LABELS")
        click.echo("-" * (w + gw_ + 95 + cw))
        for m in sorted(models, key=lambda m: (m["llmctl"].get("group") or m["id"], m["id"])):
            group = groups(m)
            calls = _calls_texts([inst.get("load") for inst in m["llmctl"]["nodes"]])
            for n, inst in enumerate(m["llmctl"]["nodes"]):
                first = n == 0
                node = inst["node"] + (" (here)" if inst["local"] else "")
                click.echo(f"{'→' if first else ' '} {m['id'] if first else '':<{w}}  "
                           f"{group if first else '':<{gw_}}  {node:<12} "
                           f"{inst['priority']:<5} {inst['status']:<8} {inst['port'] or '':<6} "
                           f"{inst['context'] or '':<7} "
                           f"{card(inst):<{cw}}"
                           f"{calls[n]:<12} {inst.get('build') or '':<15} "
                           f"{','.join(m['llmctl'].get('labels') or []) if first else ''}"
                           .rstrip())
        click.echo("\n→ = where calls go (ready first, then lowest priority, then this machine)."
                   "\nA GROUP name reaches its best member on any node; so does a label "
                   "when no model or group has its name."
                   "\nCALLS/H = calls answered in the last hour, and each copy's share of its "
                   "model's." + ("\nCARD = the GPUs it runs on, by number; empty: all of its "
                                 "machine's." if cw else ""))
    _echo_cluster_line(status)


def _calls_texts(loads: list[dict | None]) -> list[str]:
    """``75% (30)`` for each copy of a model: its share of the calls they all
    answered in the last hour, and how many. Just the number when a copy's
    gateway is too old to count (its own stays empty), ``-`` with no calls."""
    counts = [(x if isinstance(x, dict) else {}).get("last_hour") for x in loads]
    if None in counts:
        return ["" if c is None else str(c) for c in counts]
    total = sum(counts)

    def text(n: int) -> str:
        if not total:
            return "-"
        share = round(100 * n / total)
        if n and not share:
            return f"<1% ({n})"
        return f">99% ({n})" if share == 100 and n < total else f"{share}% ({n})"
    return [text(n) for n in counts]


def _echo_cluster_line(status: dict) -> None:
    if not status.get("cluster"):
        click.echo("Not in a cluster (`llmctl registry set URL --token T`).")
        return
    reg = status["registry"]
    if status["registry_ok"]:
        click.echo(f"Cluster: node {status['node']} (priority {status['priority']}), "
                   f"registry {reg}, last heartbeat {status['last_heartbeat_age']}s ago")
    else:
        click.echo(f"Cluster: node {status['node']}, registry {reg}: "
                   f"{status['error'] or 'no heartbeat yet'}", err=True)
    for w in status.get("warnings", []):
        click.echo(f"warning: {w}", err=True)


def _gateway_get(port: int, path: str) -> dict:
    try:
        with urllib.request.urlopen(config_mod.local_url(port, path), timeout=5) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise click.ClickException(f"gateway on port {port} not answering: {e}") from None


@cli.command()
@click.argument("identifier", required=False)
@click.option("--timeout", type=click.FloatRange(min=0), default=10.0, show_default=True,
              help="Seconds from SIGTERM to SIGKILL; 0 kills at once. Requests "
                   "through the gateway are ended at the start either way.")
def stop(identifier: str | None, timeout: float) -> None:
    """Stop a running or paused model by NAME, PID or the name of its pin.

    With no IDENTIFIER: if only one model is running or paused, stop it;
    otherwise show an interactive picker. Away from a terminal paused models
    are left out.
    """
    if identifier is None:
        running = _models_running()
        paused = _paused_models() if _interactive() else []
        if not running and not paused:
            raise click.UsageError("No running models.")
        if running and not paused:
            target = _only_model(running) or _pick_instance_interactively(running)
        elif not running and len(paused) == 1:
            target = paused[0]
        else:
            target = _pick_instance_interactively(running, paused)
        identifier = target.name if isinstance(target, proc.LaunchSpec) else str(target.pid)
    identifier = _launch_named(identifier)
    live = proc.find(identifier)
    _let_sets_go(live.name if live else identifier, "stop")
    rec = proc.stop(identifier, timeout=timeout)
    if rec is None:
        return _forget_down(identifier)
    click.echo(f"Stopped {rec.name}  pid={rec.pid}  port={rec.port}")
    stopped = [rec]
    # A decision or OCR endpoint is useless without its model: take it down too.
    if rec.backend not in backends.PROXIES:
        for p in _proxy_attached_to(rec.port):
            proc.stop(str(p.pid), timeout=timeout)
            click.echo(f"Stopped {p.name}  pid={p.pid}  port={p.port}")
            stopped.append(p)
    for p in stopped:
        if p.backend != GATEWAY:
            proc.record_event(p.name, "stopped", f"by stop; pid {p.pid}", pid=p.pid,
                              port=p.port, by="stop", owner=p.owner)
    if rec.backend != GATEWAY:
        _stop_idle_gateway()


def _stop_idle_gateway() -> None:
    """The gateway came up with the first model and goes down with the last,
    unless this machine is in a cluster (it still routes to the others)."""
    gw = _gateway_record()
    if gw and not _models_running() and not config_mod.get_cluster().enabled:
        proc.stop(str(gw.pid))
        click.echo(f"Stopped gateway  pid={gw.pid}  port={gw.port}  (no models left)")


def _forget_down(name: str) -> None:
    """`stop` for a model that isn't running (it crashed, or failed to
    start): take it out of autostart so the supervisor stops restarting it
    and a reboot doesn't bring it back, with any decision or OCR endpoint
    still attached to its port."""
    from llm_runner import supervisor
    spec = proc.autostart_find(name)
    if spec is None or spec.backend == GATEWAY:
        raise click.UsageError(f"No running model matches '{name}'.")
    state = ("paused" if spec.paused else
             (supervisor.read_states().get(name) or {}).get("state") or "not running")
    proc.autostart_remove(name)
    click.echo(f"Removed {name} from autostart (it was {state}; port {spec.port})")
    proc.record_event(name, "stopped", f"by stop; was {state}", port=spec.port, by="stop",
                      owner=spec.owner)
    for p in _proxy_attached_to(spec.port):
        proc.stop(str(p.pid))
        click.echo(f"Stopped {p.name}  pid={p.pid}  port={p.port}")
        proc.record_event(p.name, "stopped", f"by stop; pid {p.pid}", pid=p.pid,
                          port=p.port, by="stop", owner=p.owner)
    for s in _paused_endpoints_of(spec):
        proc.autostart_remove(s.name)
        click.echo(f"Removed {s.name} from autostart (it was paused; port {s.port})")


@cli.command()
@click.argument("identifier", required=False)
def pause(identifier: str | None) -> None:
    """Stop a running model by NAME, PID or pin, but remember how it was started.

    A paused model stays in the autostart manifest and shows in `llmctl ps`
    as paused, but nothing starts it: not the gateway's supervisor, not
    `llmctl restore` at boot. The gateway answers 503 for it. `llmctl
    resume` starts it again with the same args and port; `llmctl stop`
    forgets it. Its decision or OCR endpoint is paused with it.

    With no IDENTIFIER: if exactly one model is running, pause it;
    otherwise show an interactive picker.
    """
    if identifier is not None:
        identifier = _launch_named(identifier)
    if identifier is not None and proc.find(identifier) is None:
        spec = proc.autostart_find(identifier)
        if spec is not None and spec.paused:
            click.echo(f"{identifier} is already paused (`llmctl resume {identifier}`).")
            return
    target = _resolve_running_target(identifier)
    if target.backend == GATEWAY:
        raise click.UsageError("The gateway can't be paused (`llmctl gateway stop`).")
    if proc.autostart_find(target.name) is None:
        raise click.UsageError(f"{target.name} is not in the autostart manifest, so it "
                               "couldn't be resumed; use `llmctl stop`.")
    _let_sets_go(target.name, "pause")
    paused = [target]
    if target.backend not in backends.PROXIES:
        paused += _proxy_attached_to(target.port)
    # Marked first, so the supervisor never takes the dying process for a crash.
    for p in paused:
        proc.autostart_pause(p.name)
    for p in paused:
        proc.stop(str(p.pid), keep_autostart=True)
        click.echo(f"Paused {p.name}  pid={p.pid}  port={p.port}")
        proc.record_event(p.name, "paused", f"by pause; pid {p.pid}", pid=p.pid,
                          port=p.port, by="pause", owner=p.owner)
    _stop_idle_gateway()
    click.echo(f"Resume with: llmctl resume {target.name}")


@cli.command()
@click.argument("identifier", required=False)
@click.pass_context
def resume(ctx: click.Context, identifier: str | None) -> None:
    """Start a paused model again, with the args and port it ran with.

    An endpoint (decision, OCR) paused with it comes back too. With no IDENTIFIER:
    if exactly one model is paused, resume it; otherwise show an
    interactive picker.
    """
    paused = proc.paused_list()
    if identifier is None:
        if not paused:
            raise click.UsageError("No paused models.")
        models = _paused_models()
        spec = models[0] if len(models) == 1 else _pick_paused_interactively(models)
    else:
        identifier = _launch_named(identifier)
        spec = next((s for s in paused if s.name == identifier), None)
        if spec is None:
            if proc.find(identifier):
                raise click.UsageError(f"{identifier} is running, not paused.")
            raise click.UsageError(f"No paused model matches '{identifier}' (see `llmctl ps`).")
    todo = [spec, *_paused_endpoints_of(spec)]
    for s in todo:
        if _port_in_use(s.port):
            raise click.UsageError(
                f"Port {s.port} ({s.name}'s) is in use. Free it, or move it with "
                f"`llmctl restart {s.name} --port N`.")
    ctx.obj = {**(ctx.obj or {}), "by": "resume"}
    for s in todo:
        rec = _restart_one(ctx, s.name, ())
        if rec is not None and not s.run_args:
            proc.record_event(rec.name, "started", f"by resume; pid {rec.pid} port "
                              f"{rec.port}", pid=rec.pid, port=rec.port, by="resume",
                              log=rec.log_file, owner=rec.owner)
    _ensure_gateway()


def _paused_models() -> list[proc.LaunchSpec]:
    """Paused models for a picker. An endpoint paused with its model comes back
    or goes with it, so the model alone stands for both."""
    paused = proc.paused_list()
    under = {e.name for s in paused for e in _paused_endpoints_of(s)}
    return [s for s in paused if s.name not in under]


def _paused_endpoints_of(spec: proc.LaunchSpec) -> list[proc.LaunchSpec]:
    """Paused decision and OCR endpoints in front of ``spec``'s port."""
    if spec.backend in backends.PROXIES:
        return []
    return [s for s in proc.paused_list()
            if s.backend in backends.PROXIES and _backend_port(s.cmd) == spec.port]


def _resolve_running_target(identifier: str | None) -> proc.RunningProcess:
    """Find a running instance by NAME, PID or pin, or pick interactively if omitted."""
    if identifier is None:
        running = _models_running()
        if not running:
            raise click.UsageError("No running models.")
        return _only_model(running) or _pick_instance_interactively(running)
    target = proc.find(_launch_named(identifier))
    if target is None:
        raise click.UsageError(f"No running model matches '{identifier}'.")
    return target


@cli.command()
@click.argument("identifier", required=False)
def show(identifier: str | None) -> None:
    """Print the exact server command a running model was started with.

    With no IDENTIFIER: if exactly one model is running, show it; otherwise
    show an interactive picker.
    """
    target = _resolve_running_target(identifier)
    click.echo(f"Name:    {target.name}")
    click.echo(f"PID:     {target.pid}")
    click.echo(f"Port:    {target.port}")
    click.echo(f"Backend: {target.backend}")
    click.echo(f"Model:   {target.model_path}")
    click.echo(f"Log:     {target.log_file}")
    if target.env:
        click.echo("Env:     " + " ".join(f"{k}={v}" for k, v in target.env.items()))
    spec = [f for f in ("--model-draft", "--spec-type", "--spec-draft-n-max",
                        "--speculative-config", "--draft-model")
            if f in target.cmd]
    click.echo("Spec:    " + ("yes (" + ", ".join(spec) + ")" if spec else "no"))
    click.echo("\nCommand:")
    click.echo("  " + (shlex.join(target.cmd) if target.cmd else "(not recorded)"))


@cli.command()
@click.argument("identifiers", nargs=-1, metavar="[NAME]...")
@click.option("--profile", "profile", default=None, metavar="NAME",
              help="Set the options from a profile: last, default, quick, long, load, "
                   "or one saved from the menu (--list-profiles). Flags typed "
                   "alongside it win. With the menu, the menu opens on it.")
@click.option("--menu/--no-menu", "-i", "menu", default=None,
              help="Show the options menu before testing. On by default when "
                   "NAME is left out (and stdin is a terminal).")
@click.option("--prompt-tokens", "prompt", default=None, metavar="N[,N…]",
              help="Prompt sizes to test, in tokens (text: the prompt; embeddings: "
                   "each input; decisions: the state). e.g. 512,4096.")
@click.option("--gen", "gen", type=click.IntRange(1, 65536), default=None,
              help="Text: tokens generated per request (EOS ignored).")
@click.option("--concurrency", "-c", "concurrency", type=click.IntRange(1, 256), default=None,
              help="Requests sent at once (text, embeddings, decisions).")
@click.option("--runs", "-r", "runs", type=click.IntRange(1, 100), default=None,
              help="Measured runs per prompt size, after a warm-up.")
@click.option("--inputs", "inputs", type=click.IntRange(1, 4096), default=None,
              help="Embeddings: inputs per request.")
@click.option("--questions", "questions", type=click.IntRange(1, 1024), default=None,
              help="Decisions: questions per request.")
@click.option("--size", "size", default=None, metavar="WxH",
              help="Images: image size, e.g. 1024x1024.")
@click.option("--steps", "steps", type=click.IntRange(1, 1000), default=None,
              help="Images: denoising steps (default: the model's).")
@click.option("--force", is_flag=True, default=False,
              help="Test even while the model is serving other requests.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print the results as JSON.")
@click.option("--list-profiles", is_flag=True, default=False,
              help="List the speedtest profiles and exit.")
@click.option("--delete-profile", "delete_profile", default=None, metavar="NAME",
              help="Delete one of your speedtest profiles and exit.")
def speedtest(identifiers: tuple[str, ...], profile: str | None, menu: bool | None,
              prompt: str | None, gen: int | None, concurrency: int | None,
              runs: int | None, inputs: int | None, questions: int | None,
              size: str | None, steps: int | None, force: bool, as_json: bool,
              list_profiles: bool, delete_profile: str | None) -> None:
    """Measure the speed of running models on their own API.

    Text models: time to first token, prefill and decode tokens/s (and the
    drafter's acceptance). Embedding models: inputs and tokens/s. Decision
    endpoints: decisions/s and latency. Image models: seconds per image.

    Requests go straight to each model's port, with fresh random prompts so
    no prompt cache helps, and the results are medians over the runs. Several
    NAMEs are tested one after another with the same options and compared in
    one table. With no NAME: the only running model, or a list to tick (space
    selects, Enter confirms); then an options menu with profiles, like `run`'s.
    """
    from llm_runner import speedtest as st

    if delete_profile:
        if delete_profile in st.RESERVED:
            raise click.UsageError(f"'{delete_profile}' is built in.")
        if not st.delete_profile(delete_profile):
            raise click.UsageError(f"No speedtest profile '{delete_profile}'. Yours: "
                                   + (", ".join(st.user_profiles()) or "(none)"))
        click.echo(f"Deleted speedtest profile '{delete_profile}'.")
        return
    if list_profiles:
        rows = [("last", "all", "this model's last test", ""),
                ("default", "all", "llmctl's defaults", "")]
        rows += [(p.name, ",".join(p.kinds), p.blurb, _st_flags(p.values))
                 for p in st.PROFILES]
        rows += [(n, r.get("kind", "?"), "yours", _st_flags(r["values"]))
                 for n, r in sorted(st.user_profiles().items())]
        w = [max(len(r[i]) for r in rows) for i in range(3)]
        click.echo(f"{'NAME':<{w[0]}}  {'FOR':<{w[1]}}  {'USE':<{w[2]}}  SETS")
        for row in rows:
            click.echo(f"{row[0]:<{w[0]}}  {row[1]:<{w[1]}}  {row[2]:<{w[2]}}  {row[3]}".rstrip())
        click.echo("\nFOR: text, embed, decide, image. A profile sets only the options "
                   "that apply to the model; the rest keep their defaults.")
        return

    picked = not identifiers
    if picked:
        running = _models_running()
        if not running:
            raise click.UsageError("No running models.")
        only = _only_model(running)
        chosen_procs = [only] if only else _pick_instances_interactively(running)
    else:
        chosen_procs = []
        for ident in identifiers:
            p = proc.find(_launch_named(ident))
            if p is None or p.backend == GATEWAY:
                raise click.UsageError(f"No running model matches '{ident}'.")
            if all(p.name != q.name for q in chosen_procs):
                chosen_procs.append(p)
    cv_models = [p.name for p in chosen_procs if p.backend in CV_BACKENDS]
    if cv_models:
        raise click.UsageError(f"speedtest has no CV models yet: {', '.join(cv_models)}.")
    ocr = [p.name for p in chosen_procs if p.backend == backends.OCR]
    if ocr:
        raise click.UsageError(f"speedtest has no OCR endpoints: {', '.join(ocr)}. Test the "
                               "model behind it.")
    targets = [st.target_of(p) for p in chosen_procs]

    typed = {k: v for k, v in dict(prompt=prompt, gen=gen, concurrency=concurrency,
                                   runs=runs, inputs=inputs, questions=questions,
                                   size=size, steps=steps).items() if v is not None}
    if prompt is not None:
        try:
            typed["prompt"] = ",".join(str(n) for n in st.parse_sizes(prompt))
        except ValueError:
            raise click.BadOptionUsage("--prompt-tokens",
                                       f"--prompt-tokens takes sizes like 512,4096, not '{prompt}'")
    if size is not None:
        try:
            w_, h_ = st.parse_image_size(size)
        except ValueError:
            raise click.BadOptionUsage("--size", f"--size takes WxH like 1024x1024, not '{size}'")
        typed["size"] = f"{w_}x{h_}"

    # One group per kind (normally just one): each gets its own options.
    groups: dict[str, list] = {}
    for t in targets:
        groups.setdefault(t.kind, []).append(t)
    plans = []
    for kind, group in groups.items():
        applies = {s.param for s in st.settings_for(kind)}
        own = {k: v for k, v in typed.items() if k in applies}
        for k in typed.keys() - applies:
            who = group[0].name if len(group) == 1 else f"the {kind} models"
            click.echo(f"note: --{k.replace('_', '-')} doesn't apply to {who} "
                       f"({kind}); ignored.", err=True)
        chosen = st.find_profile(group, profile) if profile else st.profiles_for(group)[0]
        if (menu or (menu is None and picked)) and sys.stdin.isatty():
            values = st.configure(group, chosen, own)
        else:
            values = {**st.resolve(kind, chosen), **own}
        defaults = st.defaults_for(kind)
        st.remember(group, {k: v for k, v in values.items() if v != defaults[k]})
        plans.append((kind, group, values))

    # Every model must answer, and none should be busy, before any test starts.
    down = [(t, why) for t in targets if (why := st.health(t))]
    if down and len(down) == len(targets):
        raise click.UsageError("; ".join(f"{t.name} is {why}" for t, why in down) + ".")
    for t, why in down:
        click.echo(f"note: skipping {t.name}: it is {why}.", err=True)
    skip = {t.name for t, _ in down}
    busy = [(t, n) for t in targets if t.name not in skip and (n := st.active_requests(t))]
    if busy and not force:
        msg = (", ".join(f"{t.name} is working on {n} request(s)" for t, n in busy)
               + " now: the test would compete with them, slow them down and "
               "measure less than the model can do.")
        if not sys.stdin.isatty():
            raise click.UsageError(msg + " Pass --force to test anyway.")
        click.echo(msg, err=True)
        if not click.confirm("Test anyway?", default=False, err=True):
            raise click.Abort()

    todo = [(kind, t, values) for kind, group, values in plans for t in group
            if t.name not in skip]
    live = sys.stderr.isatty() and not as_json
    results: dict[str, list] = {kind: [] for kind, _, _ in plans}
    interrupted = False
    for i, (kind, t, values) in enumerate(todo, 1):
        prefix = f"[{i}/{len(todo)}] {t.name}: " if len(todo) > 1 else ""

        def progress(m: str, prefix: str = prefix) -> None:
            if live:
                click.echo(f"\r\033[K  {prefix}{m}", nl=False, err=True)

        started = time.monotonic()
        try:
            rows, header = st.run(t, values, echo=progress)
        except KeyboardInterrupt:
            interrupted = True
            break
        finally:
            if live:
                click.echo("\r\033[K", nl=False, err=True)
        results[kind].append((t, rows, header))
        if len(todo) > 1 and not as_json:
            click.echo(f"  done: {t.name} ({time.monotonic() - started:.0f} s)", err=True)
    if interrupted:
        if not any(results.values()):
            raise click.Abort()
        click.echo("Interrupted; showing the models finished so far.", err=True)

    def as_dict(t, values, rows, header):
        return {"name": t.name, "backend": t.backend, "port": t.port, "kind": t.kind,
                "drafter": st.has_drafter(t, header), "options": values, **header, "results": rows}

    done = [(kind, t, rows, header, values) for kind, _, values in plans
            for t, rows, header in results[kind]]
    if as_json:
        if len(todo) == 1 and len(done) == 1:
            kind, t, rows, header, values = done[0]
            click.echo(json.dumps(as_dict(t, values, rows, header), indent=2))
        else:
            click.echo(json.dumps({"models": [as_dict(t, v, r, h) for _, t, r, h, v in done]},
                                  indent=2))
    else:
        outputs = []
        for kind, _, values in plans:
            got = results[kind]
            if len(got) == 1:
                t, rows, header = got[0]
                outputs.append(st.render(t, values, rows, header))
            elif got:
                outputs.append(st.render_compare(kind, values, got))
        click.echo("\n\n".join(outputs))
    if not any(r.get("ok") for _, _, rows, _, _ in done for r in rows):
        sys.exit(1)


def _chat_target(identifier: str | None, can_ask: bool, port: int | None):
    """NAME, NAME@NODE or a local PID if given; else the only model in the cluster
    that can chat, or a picker."""
    from llm_runner import chat as chat_mod

    entries = chat_mod.models_on(port)
    if identifier is not None:
        local = proc.find(identifier) if identifier.isdigit() else None
        return chat_mod.resolve(entries, local.name if local else identifier)
    if not entries:
        raise click.UsageError("No running models.")
    able = chat_mod.choices(entries)
    if not able:
        raise click.UsageError(
            "None of the running models can chat:\n"
            + "\n".join(f"  {e['id']}: {chat_mod.refusal(e)}" for e in entries
                        if chat_mod.refusal(e)))
    if len(able) == 1:
        return able[0]
    if not can_ask:
        raise click.UsageError("Several models can chat; name one: "
                               + ", ".join(m.ref for m in able) + ".")
    return _pick_chat_model_interactively(able)


@cli.command()
@click.argument("identifier", required=False, metavar="[NAME]")
@click.option("--message", "-m", default=None, metavar="TEXT",
              help="Send one message, print the answer and exit. Piped stdin does "
                   "the same.")
@click.option("--system", "-s", default=None, metavar="TEXT",
              help="Text models: the system prompt.")
@click.option("--temperature", "-t", type=float, default=None,
              help="Text models: sampling temperature.")
@click.option("--max-tokens", type=click.IntRange(1), default=None,
              help="Text models: longest reply, in tokens.")
@click.option("--size", default=None, metavar="WxH",
              help="Images: image size, e.g. 1024x1024 (default: the model's).")
@click.option("--steps", type=click.IntRange(1, 1000), default=None,
              help="Images: denoising steps (default: the model's).")
@click.option("--negative", default=None, metavar="TEXT",
              help="Images: what to keep out of the image.")
@click.option("--image", "references", multiple=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path), metavar="FILE",
              help="Images: a reference image, which makes prompts edits. Repeatable.")
@click.option("--out", "-o", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Images: folder for the images (default: the current one).")
@click.option("--open/--no-open", "preview", default=None,
              help="Images: open each one in the default viewer. On by default when "
                   "the output is a terminal and there's a desktop.")
@click.option("--seed", type=int, default=None,
              help="Fix the seed (images: otherwise a new one per prompt, printed).")
@click.option("--set", "assignments", multiple=True, metavar="KEY=VALUE",
              help="Any other request field, e.g. --set top_p=0.9. Repeatable.")
def chat(identifier: str | None, message: str | None, system: str | None,
         temperature: float | None, max_tokens: int | None, size: str | None,
         steps: int | None, negative: str | None, references: tuple[Path, ...],
         out: Path | None, preview: bool | None, seed: int | None,
         assignments: tuple[str, ...]) -> None:
    """Chat with a running model anywhere in the cluster, in the terminal.

    Text models stream their replies and keep the conversation. Image models
    (omni) take each message as a prompt, save the images here, wherever the model
    runs, and open them in the default viewer; reference images turn prompts into
    edits. Decision, embedding and CV models don't chat.

    With no NAME: the only model that can chat, or a picker. NAME@NODE keeps it to
    one node. Requests go through this machine's gateway. /help lists the commands
    inside the chat.
    """
    from llm_runner import chat as chat_mod
    from llm_runner import speedtest as st

    piped = message is None and not sys.stdin.isatty()
    port = config_mod.get_gateway_port()
    target = _chat_target(identifier, sys.stdin.isatty(), port)
    if target.status != "ready":
        # Only a hint: a model busy generating an image can miss the gateway's
        # health probe and read as down. The gateway answers if it really is.
        click.echo(f"note: the gateway reports {target.id} on {target.node} as "
                   f"{target.status}; trying anyway.", err=True)

    params: dict = {}
    if seed is not None:
        params["seed"] = seed
    for item in assignments:
        key, eq, value = item.partition("=")
        if not eq or not key:
            raise click.BadOptionUsage("--set", f"--set takes KEY=VALUE, not '{item}'")
        params[key] = chat_mod.parse_value(value)
    if size is not None:
        try:
            w_, h_ = st.parse_image_size(size)
        except ValueError:
            raise click.BadOptionUsage("--size", f"--size takes WxH like 1024x1024, not '{size}'")
        size = f"{w_}x{h_}"

    is_image = target.kind == st.IMAGE
    other_kind = (dict(system=system, temperature=temperature, max_tokens=max_tokens)
                  if is_image else
                  dict(size=size, steps=steps, negative=negative, out=out,
                       image=references or None, open=preview))
    for k, v in other_kind.items():
        if v is not None:
            click.echo(f"note: --{k.replace('_', '-')} doesn't apply to {target.id} "
                       f"({target.kind}); ignored.", err=True)
    try:
        if is_image:
            params |= {k: v for k, v in dict(size=size, steps=steps, negative=negative).items()
                       if v is not None}
            if preview and chat_mod.opener() is None:
                click.echo("note: no desktop here to open images on (or no xdg-open); "
                           "they are only saved.", err=True)
            show = sys.stdout.isatty() if preview is None else preview
            session = chat_mod.ImageSession(target, port, params, out, list(references),
                                            preview=show)
        else:
            params |= {k: v for k, v in dict(temperature=temperature,
                                             max_tokens=max_tokens).items() if v is not None}
            session = chat_mod.TextSession(target, port, params, system)
    except ValueError as e:
        raise click.BadOptionUsage("--set", str(e))

    if piped:
        message = sys.stdin.read().strip()
        if not message:
            raise click.UsageError("Nothing on stdin to send.")
    if message is not None:
        if not session.send(message):
            sys.exit(1)
        return
    chat_mod.repl(session)


def _st_flags(values: dict) -> str:
    """A speedtest profile's values as the flags they stand for."""
    flag = {"prompt": "--prompt-tokens", "gen": "--gen", "concurrency": "--concurrency",
            "runs": "--runs", "inputs": "--inputs", "questions": "--questions",
            "size": "--size", "steps": "--steps"}
    return " ".join(f"{flag.get(k, k)} {v}" for k, v in values.items()
                    if v is not None) or "(defaults)"


@cli.command()
@click.argument("identifier", required=False)
@click.option("--lines", "-n", type=int, default=80, help="Tail length.")
@click.option("--follow", "-f", is_flag=True, default=False,
              help="Keep watching for new output (like `tail -f`; Ctrl-C to stop).")
def logs(identifier: str | None, lines: int, follow: bool) -> None:
    """Print the tail of a running model's log.

    With no IDENTIFIER: if exactly one model is running, tail its log;
    otherwise show an interactive picker. A NAME that isn't running shows
    its last log (a failed start, a stopped model).
    """
    if identifier is None:
        running = _models_running()
        if not running:
            raise click.UsageError("No running models.")
        if len(running) == 1:
            target = running[0]
        else:
            target = _pick_instance_interactively(running)
    else:
        identifier = _launch_named(identifier)
        target = proc.find(identifier)
        if target is None:
            last = proc.last_log(identifier)
            if last is None:
                raise click.UsageError(f"No running model matches '{identifier}', "
                                       "and it has no log.")
            click.echo(f"({identifier} is not running; its last log, {last}, from "
                       f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last.stat().st_mtime))})",
                       err=True)
    log_path = Path(target.log_file) if target is not None else last
    if not log_path.exists():
        raise click.UsageError(f"Log file missing: {log_path}")

    with log_path.open("r", errors="replace") as fh:
        tail = fh.read().splitlines()[-lines:]
        click.echo("\n".join(tail))
        if not follow:
            return
        # fh is now at EOF; stream whatever gets appended until interrupted.
        try:
            while True:
                chunk = fh.read()
                if chunk:
                    click.echo(chunk, nl=False)
                else:
                    time.sleep(0.25)
        except KeyboardInterrupt:
            pass


SERVICE_NAME = "llmctl-restore.service"
_RESTORE_WAIT = 300.0       # s the other models wait for a Strata one to load at boot


def _systemd_user_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "systemd" / "user"


def _build_unit() -> str:
    """Render the systemd user unit that runs `llmctl restore` at boot."""
    llmctl = shutil.which("llmctl") or "llmctl"
    # Pass through llm-runner location overrides so the boot-time service
    # resolves the same models/state as the shell that installed it.
    env_lines = [
        f"Environment={var}={os.environ[var]}"
        for var in ("LLM_RUNNER_MODELS_DIR", "LLM_RUNNER_STATE_DIR",
                    "LLM_RUNNER_CONFIG_DIR", "CUDA_HOME", "CUDA_PATH")
        if os.environ.get(var)
    ]

    # Bake the current PATH/LD_LIBRARY_PATH so llama-server and its shared
    # libs resolve under systemd's otherwise-bare environment. vllm/sglang
    # are recorded by absolute path and get their compilers from llmctl.
    env_lines += [
        f"Environment={var}={os.environ[var]}"
        for var in ("PATH", "LD_LIBRARY_PATH") if os.environ.get(var)
    ]
    exec_start = f"{llmctl} restore"

    env_block = ("\n".join(env_lines) + "\n") if env_lines else ""
    return (
        "[Unit]\n"
        "Description=Restore llm-runner models that were running before reboot\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=oneshot\n"
        "RemainAfterExit=yes\n"
        f"{env_block}"
        f"ExecStart={exec_start}\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


@cli.command()
@click.argument("names", nargs=-1)
def restore(names: tuple[str, ...]) -> None:
    """Relaunch the models that were running before the last reboot.

    Pass NAMES to restore only those manifest entries. Ports are pinned: an
    entry whose port is taken is reported as an error, never moved.

    A Strata model starts before the others and they wait until it's ready: it
    sizes itself to the memory it finds free.
    """
    # Only demand the binaries the manifest actually needs. A vllm/sglang
    # entry records an absolute binary path, so it doesn't depend on PATH.
    specs = [s for s in proc.autostart_list()
             if (not names or s.name in names) and not s.paused]
    in_docker = [s for s in specs if (s.runtime or {}).get("kind") == containers.DOCKER]
    wanted = {s.backend for s in specs if s not in in_docker}
    for backend in sorted(wanted):
        if backends.find(backend) is None:
            click.echo(f"warning: {backends.missing_hint(backend)}", err=True)
    # At boot this user unit can't order itself after the system's docker
    # service, so give the daemon a minute to come up.
    if in_docker and not containers.wait_for_docker(60):
        click.echo("warning: the docker daemon isn't answering; container models will "
                   "fail to start.", err=True)
    results = proc.restore(list(names) or None, host=config_mod.get_bind_host(),
                           wait=lambda rec: _wait_healthy(rec, _RESTORE_WAIT))
    if not results:
        click.echo("Nothing to restore (autostart manifest is empty).")
        return
    failed = False
    for spec, status in results:
        failed |= status.startswith("error")
        click.echo(f"{spec.name:<24}  {status}")
    if _models_running() or config_mod.get_cluster().enabled:
        _ensure_gateway()
    if failed:
        raise SystemExit(1)


@cli.command(context_settings={"ignore_unknown_options": True})
@click.argument("identifier", required=False)
@click.argument("overrides", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
def restart(ctx: click.Context, identifier: str | None,
            overrides: tuple[str, ...]) -> None:
    """Stop IDENTIFIER (if running) and relaunch it with its last `run` args.

    Extra `run` options after the name override the remembered ones and are
    remembered for next time, e.g.:

      llmctl restart gemma-4-26b-a4b-it-ud-q4_k_m --n-parallel 8

    The port is kept the same. Pass --port to move it deliberately.

    With no IDENTIFIER, restart everything that is running, one at a time:
    each model is back and answering before the next one stops (so memory
    never holds two copies), then the decision and OCR endpoints, then the
    gateway.
    """
    if identifier is None:
        if overrides:
            raise click.UsageError("Overrides need a model name: llmctl restart NAME --flag ...")
        return _restart_all(ctx)
    _restart_one(ctx, _launch_named(identifier), overrides)


def _restart_all(ctx: click.Context) -> None:
    running = proc.list_running()
    if not running:
        raise click.UsageError("Nothing is running. Pass a name from `llmctl autostart list`.")
    # Models before the endpoints in front of them; the gateway last, so it
    # comes back on the freshly installed llmctl after everything else.
    rank = {**dict.fromkeys(backends.PROXIES, 1), GATEWAY: 2}
    order = sorted(running, key=lambda p: (rank.get(p.backend, 0), p.started_at))
    click.echo("Restarting one at a time: " + ", ".join(p.name for p in order))
    failed = []
    for p in order:
        click.echo(f"\n== {p.name}")
        try:
            rec = _restart_one(ctx, p.name, ())
        except click.UsageError as e:
            click.echo(f"skipped: {e.format_message()}", err=True)
            failed.append(p.name)
            continue
        slow = rec is not None and rec.backend in (*PY_ENGINES, DECIDER)
        if rec is None or not _wait_healthy(rec, timeout=600 if slow else 300):
            failed.append(p.name)
    if failed:
        click.echo(f"\nNot back: {', '.join(failed)}", err=True)
        raise SystemExit(1)
    click.echo(f"\nAll {len(order)} restarted.")


def _restart_one(ctx: click.Context, identifier: str,
                 overrides: tuple[str, ...]) -> proc.RunningProcess | None:
    live = proc.find(identifier)
    name = live.name if live else identifier
    spec = proc.autostart_find(name)
    if spec is None:
        raise click.UsageError(
            f"'{name}' is not in the autostart manifest "
            "(see `llmctl autostart list`).")
    if not spec.run_args and overrides:
        raise click.UsageError(
            f"'{name}' was recorded before run args were tracked; re-run it "
            "with `llmctl run …` once, then `restart` can take overrides.")
    # Check the binary before taking the live instance down.
    _require_backend(spec.backend)

    if live:
        proc.stop(name)
        click.echo(f"Stopped {name}  pid={live.pid}  port={live.port}")
        # The listen socket closes with the process, but give the kernel a
        # beat so the pinned port is free again before we rebind it.
        for _ in range(20):
            if not _port_in_use(spec.port):
                break
            time.sleep(0.25)

    if not spec.run_args:
        # Recorded without `run` args (a proxy's endpoint, the gateway, or a
        # legacy entry): relaunch the resolved server command, on the current
        # bind address.
        cmd = backends.with_bind_host(spec.cmd, spec.backend, config_mod.get_bind_host())
        rec = proc.start(name=spec.name, cmd=cmd, port=spec.port,
                         model_path=spec.model_path, backend=spec.backend,
                         env=spec.env, group=spec.group, restart=spec.restart,
                         restart_max=spec.restart_max, owner=spec.owner,
                         dedicated=spec.dedicated, llama_bin=spec.llama_bin,
                         tool_schemas=spec.tool_schemas)
        click.echo(f"Started {rec.name}  pid={rec.pid}  port={rec.port}")
        return rec

    # Re-issue `llmctl run` with the remembered args; overrides come last so
    # they win, and `run` re-records the merged set in the manifest.
    args = spec.run_cmd()[1:] + list(overrides)
    click.echo(f"Re-running: llmctl run {shlex.join(args)}")
    sub = run.make_context("llmctl run", args, parent=ctx)
    with sub:
        run.invoke(sub)
    return proc.find(name)


# ---------------------------------------- decision and OCR endpoints --
# A proxy (backends.PROXIES) in front of a model, with one API for every model
# of its kind. `run` starts it with the model; it stops, pauses and resumes
# with it.

def _backend_port(cmd: list[str]) -> int | None:
    """The model port an endpoint's command points at."""
    if "--backend" not in cmd[:-1]:
        return None
    return urllib.parse.urlsplit(cmd[cmd.index("--backend") + 1]).port


def _proxy_attached_to(port: int) -> list[proc.RunningProcess]:
    return [p for p in proc.list_running()
            if p.backend in backends.PROXIES and _backend_port(p.cmd) == port]


def _engines_of(kind: str) -> str:
    engines = backends.PROXIES[kind].engines
    return "llama-server" if engines == (LLAMA,) else ", ".join(
        "llama-server" if e == LLAMA else e for e in engines)


def _endpoint_kind(rec: proc.RunningProcess) -> str | None:
    """The kind of endpoint a running model is for, if any."""
    from llm_runner import labels as labels_mod
    if rec.backend in backends.PROXIES[backends.DECIDE].engines \
            and backends.is_decision_model(Path(rec.model_path)):
        return backends.DECIDE
    if rec.backend in backends.PROXIES[backends.OCR].engines and "ocr" in labels_mod.of_launch(
            rec.name, rec.backend, rec.model_path, rec.cmd):
        return backends.OCR
    return None


def _endpoint_profile(kind: str, binary: str, rec: proc.RunningProcess) -> str | None:
    """The proxy's profile for a running model; None when it has none."""
    paths = [rec.model_path]
    if kind == backends.OCR:
        # A checkpoint folder's own name may not say which model it is.
        paths += [str(Path(rec.model_path).with_name(rec.name))]
    for path in paths:
        res = subprocess.run([binary, "detect", path], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return None


def _endpoint_concurrency(kind: str, rec: proc.RunningProcess) -> int:
    """Calls in flight to the model: its slots."""
    flags = ("--parallel",) if kind == backends.DECIDE else \
        ("--parallel", "--max-num-seqs", "--max-running-requests")
    for flag in flags:
        if flag in rec.cmd[:-1] and rec.cmd[rec.cmd.index(flag) + 1].isdigit():
            n = int(rec.cmd[rec.cmd.index(flag) + 1])
            return n if kind == backends.DECIDE else min(n, 8)
    return 1 if rec.backend == LLAMA else 4


def _launch_endpoint(kind: str, target: proc.RunningProcess, *, binary: str, port: int,
                     profile: str, concurrency: int | None = None, cache: str | None = None,
                     args: list[str] | tuple = (), by: str | None = None
                     ) -> proc.RunningProcess:
    """Start ``target``'s endpoint (the caller checked the port is free)."""
    px = backends.PROXIES[kind]
    cmd = [binary, "serve", "--backend", config_mod.local_url(target.port),
           "--host", config_mod.get_bind_host(), "--port", str(port), "--profile", profile,
           "--concurrency", str(concurrency or _endpoint_concurrency(kind, target))]
    if kind == backends.DECIDE:
        cmd += ["--cache", cache or "off"]
    rec = proc.start(name=target.name + px.suffix, cmd=[*cmd, *args], port=port,
                     model_path=target.model_path, backend=kind, owner=target.owner,
                     dedicated=getattr(target, "dedicated", False),
                     group=",".join(g + px.suffix for g in registry.split_groups(
                         registry.group_of(target.name, target.backend, target.model_path,
                                           target.group))))
    if by:
        proc.record_event(rec.name, "started", f"by {by}, with {target.name}; pid {rec.pid} "
                          f"port {rec.port}", pid=rec.pid, port=rec.port, by=by,
                          log=rec.log_file, owner=rec.owner)
    click.echo(f"Started {rec.name}  pid={rec.pid}  port={rec.port}  profile={profile}")
    click.echo(f"Endpoint: POST {config_mod.local_url(rec.port)}{px.path}  "
               f"(→ {target.name} :{target.port})")
    click.echo(f"Contract: llmctl {kind} spec {target.name}   "
               f"or GET {config_mod.local_url(rec.port)}/v1/spec")
    click.echo(f"Logs:     llmctl logs {rec.name}")
    return rec


def _auto_endpoint(target: proc.RunningProcess, *, wait: bool,
                   by: str = "run") -> proc.RunningProcess | None:
    """`run`'s last step: the endpoint of a decision or OCR model, with the
    settings it had last. Anything in the way of it (no proxy installed, no
    profile for the model) is said, and never fails the model's start."""
    from llm_runner import apply as apply_mod
    try:
        kind = _endpoint_kind(target)
        if kind is None:
            return None
        px = backends.PROXIES[kind]
        name = target.name + px.suffix
        attached = next((p for p in _proxy_attached_to(target.port) if p.backend == kind), None)
        if attached is not None:
            return attached
        spec = proc.autostart_find(name)
        if by == "resume" and spec is not None and spec.paused:
            return None                     # `resume` starts it next
        binary = backends.find(kind)
        if binary is None:
            click.echo(f"note: no {px.what}: {backends.missing_hint(kind)}", err=True)
            return None
        # One that ran before keeps its port and settings; a live one here
        # points at a port the model has left.
        had = apply_mod.endpoint_settings(spec.cmd) if spec and spec.backend == kind else {}
        profile = had.get("profile") or _endpoint_profile(kind, binary, target)
        if profile is None:
            click.echo(f"note: no {px.what}: {px.command} has no profile for "
                       f"{Path(target.model_path).name} (`llmctl {kind} profiles`).", err=True)
            return None
        if proc.find(name) is not None:
            proc.stop(name, keep_autostart=True)
        port = had.get("port")
        if port is None or port in _claimed_ports(name) or _port_in_use(port):
            port = _next_free_port(8090, name)
        rec = _launch_endpoint(kind, target, binary=binary, port=port, profile=str(profile),
                               concurrency=had.get("concurrency"), cache=had.get("cache"),
                               args=had.get("args") or (), by=by)
        if wait and not _wait_healthy(rec, timeout=300):
            click.echo(f"warning: {rec.name} is not up yet; see `llmctl logs {rec.name}`.",
                       err=True)
        return rec
    except (click.ClickException, OSError) as e:
        why = e.format_message() if isinstance(e, click.ClickException) else str(e)
        click.echo(f"warning: the model's endpoint did not start: {why}", err=True)
        return None


class _EndpointGroup(click.Group):
    """`llmctl decide MODEL` is shorthand for `llmctl decide start MODEL`."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args or (args[0] not in self.commands and args[0] not in ("--help", "-h")):
            args = ["start", *args]
        return super().parse_args(ctx, args)


@cli.group(cls=_EndpointGroup)
def decide() -> None:
    """Serve a decision model's /v1/systemone API next to its llama-server.

    `llmctl run` starts it with the model; this starts it on its own, or
    again with other settings.

    \b
      llmctl run rune-26b-a4b-v3-iq4_xs-dyn      # the model and its endpoint
      llmctl decide spec rune-26b-a4b-v3-iq4_xs-dyn   # how it answers
      llmctl decide rune-26b-a4b-v3-iq4_xs-dyn --port 8095   # move the endpoint

    The endpoint is systemone-proxy (packages/model-proxy): it rebuilds
    the model vendor's exact prompt, reads the option-letter probabilities
    from llama-server and answers in one format for every supported model.
    """


@cli.group(cls=_EndpointGroup)
def ocr() -> None:
    """Serve an OCR model's /v1/ocr API: documents in, markdown and blocks out.

    `llmctl run` starts it with the model; this starts it on its own, or
    again with other settings.

    \b
      llmctl run unlimited-ocr-2-q8_0            # the model and its endpoint
      llmctl ocr spec                            # how it answers
      llmctl ocr unlimited-ocr-2-q8_0 --port 8095    # move the endpoint

    The endpoint is ocr-proxy (packages/model-proxy): it renders PDFs to
    pages, sends each model the prompt it was trained on and turns what it
    writes into one format (blocks and markdown) for every supported model.
    """


def _endpoint_target(kind: str, identifier: str | None) -> proc.RunningProcess:
    """The running model ``decide start``/``ocr start`` is about."""
    px = backends.PROXIES[kind]
    if identifier is None:
        fits = [p for p in proc.list_running() if _endpoint_kind(p) == kind]
        if not fits:
            column = "DECISION column" if kind == backends.DECIDE else "`ocr` label"
            raise click.UsageError(f"No running {'decision' if kind == backends.DECIDE else 'OCR'}"
                                   " model. `llmctl run <model>` first "
                                   f"(`llmctl list` shows them: {column}).")
        return fits[0] if len(fits) == 1 else _pick_instance_interactively(fits)
    target = proc.find(identifier)
    if target is None:
        raise click.UsageError(f"No running model matches '{identifier}'. "
                               f"`llmctl run {identifier}` first.")
    if target.backend not in px.engines:
        raise click.UsageError(f"'{target.name}' runs on {target.backend}; `llmctl {kind}` "
                               f"needs a {_engines_of(kind)} instance.")
    return target


def _endpoint_start(kind: str, identifier: str | None, *, port: int | None,
                    profile: str | None, concurrency: int | None, cache: str | None,
                    extra: tuple[str, ...], wait: bool) -> None:
    """`llmctl decide start` and `llmctl ocr start`."""
    from llm_runner import apply as apply_mod
    px = backends.PROXIES[kind]
    target = _endpoint_target(kind, identifier)
    binary = _require_backend(kind)
    name = target.name + px.suffix
    asked = {"port": port, "profile": profile, "concurrency": concurrency, "cache": cache,
             "args": [tok for chunk in extra for tok in shlex.split(chunk)] or None}
    asked = {k: v for k, v in asked.items() if v is not None}
    live = proc.find(name)
    settings = asked
    if live is not None:
        # `run` started it already: the same settings leave it, others move it.
        settings = {**apply_mod.endpoint_settings(live.cmd), **asked}
        why = apply_mod.endpoint_differs(settings, live.cmd, target.port)
        if not why:
            click.echo(f"{name} is already running on port {live.port}.")
            if wait and not _wait_healthy(live, timeout=300):
                raise SystemExit(1)
            return
        settings["port"] = asked.get("port", live.port)
    if settings.get("port") and (live is None or settings["port"] != live.port):
        owner = _claimed_ports(name).get(settings["port"])
        if owner or _port_in_use(settings["port"]):
            raise click.UsageError(f"Port {settings['port']} is already in use"
                                   + (f" (by {owner})." if owner else "."))
    profile = settings.get("profile") or _endpoint_profile(kind, binary, target)
    if profile is None:
        known = subprocess.run([binary, "profiles"], capture_output=True, text=True).stdout
        raise click.UsageError(f"{px.command} has no profile for {Path(target.model_path).name}."
                               f"\nSupported models:\n{known.rstrip()}")
    if live is not None:
        proc.stop(name)
        click.echo(f"Stopped {name}  pid={live.pid}  port={live.port}  ({why})")
        for _ in range(20):
            if not _port_in_use(settings["port"]):
                break
            time.sleep(0.25)
    rec = _launch_endpoint(kind, target, binary=binary,
                           port=settings.get("port") or _next_free_port(8090, name),
                           profile=str(profile), concurrency=settings.get("concurrency"),
                           cache=settings.get("cache"), args=settings.get("args") or ())
    _ensure_gateway()
    if wait and not _wait_healthy(rec, timeout=300):
        raise SystemExit(1)


def _endpoint_options(kind: str):
    """The options `decide start` and `ocr start` share."""
    px = backends.PROXIES[kind]
    detected = "the GGUF" if px.engines == (LLAMA,) else "the model"

    def wrap(f):
        for opt in reversed((
            click.option("--port", "-p", type=int, default=None,
                         help=f"Port for the {px.what} (default: first free from 8090)."),
            click.option("--profile", default=None, help=f"Force a {px.command} profile "
                         f"(default: detected from {detected})."),
            click.option("--concurrency", type=click.IntRange(min=1), default=None,
                         help="Backend calls in flight (default: the model's --parallel)."),
            click.option("--wait/--no-wait", "wait", default=True, show_default=True,
                         help="Wait until the endpoint is up."),
            click.option("--extra", "-X", "extra", multiple=True,
                         help=f"Extra argument(s) for `{px.command} serve`."),
        )):
            f = opt(f)
        return f
    return wrap


@decide.command("start")
@click.argument("identifier", required=False)
@_endpoint_options(backends.DECIDE)
@click.option("--cache", type=click.Choice(["off", "request"]), default=None,
              help="llama-server prompt-cache reuse: off (the default), or within one "
                   "request only.")
def decide_start(identifier: str | None, port: int | None, profile: str | None,
                 concurrency: int | None, wait: bool, extra: tuple[str, ...],
                 cache: str | None) -> None:
    """Start the decision endpoint for a running llama-server model (NAME or PID).

    One that already runs is left alone, or restarted with the options given.
    """
    _endpoint_start(backends.DECIDE, identifier, port=port, profile=profile, cache=cache,
                    concurrency=concurrency, extra=extra, wait=wait)


@ocr.command("start")
@click.argument("identifier", required=False)
@_endpoint_options(backends.OCR)
def ocr_start(identifier: str | None, port: int | None, profile: str | None,
              concurrency: int | None, wait: bool, extra: tuple[str, ...]) -> None:
    """Start the OCR endpoint for a running OCR model (NAME or PID).

    One that already runs is left alone, or restarted with the options given.
    """
    _endpoint_start(backends.OCR, identifier, port=port, profile=profile, cache=None,
                    concurrency=concurrency, extra=extra, wait=wait)


ENDPOINT_STARTS = {backends.DECIDE: decide_start, backends.OCR: ocr_start}


def _endpoint_spec(kind: str, flag: str, target: str | None, as_json: bool) -> None:
    binary = _require_backend(kind)
    args = [binary, "spec"]
    if target:
        live = proc.find(target)
        specs = {} if live else discover_models()
        if live:
            args += [flag, live.model_path]
        elif _key(target, specs):
            args += [flag, str(specs[_key(target, specs)].model_path)]
        else:
            args += ["--profile", target]
    if as_json:
        args.append("--json")
    raise SystemExit(subprocess.run(args).returncode)


@decide.command("spec")
@click.argument("target", required=False)
@click.option("--json", "as_json", is_flag=True, help="Machine-readable JSON.")
def decide_spec(target: str | None, as_json: bool) -> None:
    """Print the request/response contract a client should implement.

    TARGET is a running instance, a model key from `llmctl list`, or a profile
    id from `llmctl decide profiles`. Without TARGET: the common contract only.
    """
    _endpoint_spec(backends.DECIDE, "--gguf", target, as_json)


@ocr.command("spec")
@click.argument("target", required=False)
@click.option("--json", "as_json", is_flag=True, help="Machine-readable JSON.")
def ocr_spec(target: str | None, as_json: bool) -> None:
    """Print the request/response contract a client should implement.

    TARGET is a running instance, a model key from `llmctl list`, or a profile
    id from `llmctl ocr profiles`. Without TARGET: the common contract only.
    """
    _endpoint_spec(backends.OCR, "--model", target, as_json)


@decide.command("calibrate")
@click.argument("target", required=False)
@click.option("--examples", required=True, type=click.Path(exists=True, dir_okay=False,
                                                           path_type=Path),
              help="Labelled examples, JSON Lines: {state, questions?, answers}.")
@click.option("--questions", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="A JSON object {id: question} for lines without their own.")
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path),
              help="The calibration file to write (an existing one is updated).")
@click.option("--name", help="The calibration's name (default: the file's).")
@click.option("--gateway", "gateway_url", metavar="URL",
              help="The gateway to run through (default: this machine's).")
@click.option("--concurrency", type=int, default=1, show_default=True,
              help="Requests in flight per model.")
def decide_calibrate(target: str | None, examples: Path, questions: Path | None, output: Path,
                     name: str | None, gateway_url: str | None, concurrency: int) -> None:
    """Fit a calibration for decision models from labelled examples.

    TARGET is a decision endpoint, group or label as the gateway knows it
    (e.g. `decide`): every copy in the cluster is run, once per distinct
    model. Send the file as `calibration` with your /v1/systemone requests:
    every calibrated model then answers with probabilities fitted to your
    data, so the same threshold works on each. See the client guide.
    """
    binary = _require_backend(backends.DECIDE)
    if gateway_url is None:
        port = config_mod.get_gateway_port()
        if port is None:
            raise click.UsageError("the gateway is off here; pass --gateway URL")
        gateway_url = config_mod.local_url(port)
    args = [binary, "calibrate", gateway_url, *([target] if target else []),
            "--examples", str(examples), "-o", str(output), "--concurrency", str(concurrency)]
    if questions:
        args += ["--questions", str(questions)]
    if name:
        args += ["--name", name]
    raise SystemExit(subprocess.run(args).returncode)


@decide.command("profiles")
def decide_profiles() -> None:
    """List the decision models systemone-proxy supports."""
    binary = _require_backend(backends.DECIDE)
    raise SystemExit(subprocess.run([binary, "profiles"]).returncode)


@ocr.command("profiles")
def ocr_profiles() -> None:
    """List the OCR models ocr-proxy supports."""
    binary = _require_backend(backends.OCR)
    raise SystemExit(subprocess.run([binary, "profiles"]).returncode)


def _models_running() -> list[proc.RunningProcess]:
    """Running instances other than the gateway (what pickers offer)."""
    return [p for p in proc.list_running() if p.backend != GATEWAY]


def _only_model(running: list[proc.RunningProcess]) -> proc.RunningProcess | None:
    """The one running model: alone, or with just its own endpoint."""
    models = [p for p in running if p.backend not in backends.PROXIES]
    if len(running) == 1:
        return running[0]
    if len(models) == 1 and all(_backend_port(p.cmd) == models[0].port for p in running
                                if p.backend in backends.PROXIES):
        return models[0]
    return None


def _gateway_record() -> proc.RunningProcess | None:
    return next((p for p in proc.list_running() if p.backend == GATEWAY), None)


def _gateway_url(port: int) -> str:
    host = config_mod.get_bind_host()
    if host in ("0.0.0.0", "::"):
        host = socket.gethostname()
    elif ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/v1"


def _start_gateway(port: int) -> proc.RunningProcess:
    cmd = [sys.executable, "-m", "llm_runner", "gateway", "serve", "--port", str(port),
           "--host", config_mod.get_bind_host()]
    return proc.start(name="gateway", cmd=cmd, port=port, model_path="", backend=GATEWAY)


def _ensure_gateway() -> None:
    """Start the gateway if it's enabled and not up yet. Never fails a launch."""
    port = config_mod.get_gateway_port()
    if port is None or _gateway_record():
        return
    if _port_in_use(port):
        click.echo(f"note: gateway not started, port {port} is taken "
                   "(`llmctl config gateway PORT` to move it).", err=True)
        return
    rec = _start_gateway(port)
    click.echo(f"Gateway: {_gateway_url(rec.port)}  (all running models; pid={rec.pid})")


def _restart_gateway() -> None:
    """Apply changed cluster settings: restart a running gateway, start one
    that is now wanted, stop one that no longer is."""
    gw = _gateway_record()
    wanted = bool(_models_running()) or config_mod.get_cluster().enabled
    if gw and not wanted:
        proc.stop(str(gw.pid))
        click.echo(f"Stopped gateway  pid={gw.pid}  port={gw.port}")
    elif gw:
        _bounce_gateway(gw)
    elif wanted:
        _ensure_gateway()


def _bounce_gateway(gw: proc.RunningProcess) -> proc.RunningProcess:
    """Stop ``gw`` and start it again on its port, on the installed llmctl."""
    proc.stop(str(gw.pid))
    for _ in range(20):
        if not _port_in_use(gw.port):
            break
        time.sleep(0.25)
    rec = _start_gateway(gw.port)
    click.echo(f"Restarted gateway  pid={rec.pid}  port={rec.port}")
    return rec


def _wait_cluster(timeout: float = 12.0) -> dict | None:
    """The gateway's cluster status once its first heartbeat is in."""
    gw = _gateway_record()
    if gw is None:
        return None
    deadline = time.time() + timeout
    status = None
    while time.time() < deadline:
        try:
            status = _gateway_get(gw.port, "/cluster/v1/status")
            if status["registry_ok"] or status["error"]:
                return status
        except click.ClickException:
            pass
        time.sleep(0.5)
    return status


@cli.group(invoke_without_command=True)
@click.pass_context
def gateway(ctx: click.Context) -> None:
    """One port (default 9000) for every running model.

    \b
      GET  /v1/models                     the running models (+ an `llmctl` block)
      POST /v1/chat/completions ...       routed by the body's "model"
      POST /v1/systemone                  routed to a decision endpoint the same way
      POST /v1/ocr                        routed to an OCR endpoint the same way
      ANY  /m/<name>/<path>               any path of that model (/completion, /props, ...)

    "model" may be an exact name or a unique prefix; with one model running it
    may be left out. It starts with the first `llmctl run`, stops with the
    last `llmctl stop`, and comes back with autostart. `llmctl config gateway
    --off` disables that.

    In a cluster (`llmctl registry`), it lists and routes to the models of
    every node, `model@node` pins one, and it stays up with no local models.
    """
    if ctx.invoked_subcommand is not None:
        return
    gw = _gateway_record()
    if gw is None:
        port = config_mod.get_gateway_port()
        click.echo("Gateway not running" + (" (turned off: `llmctl config gateway 9000`)"
                                             if port is None else
                                             f"; it starts with the next model on port {port}."))
        return
    click.echo(f"Gateway: {_gateway_url(gw.port)}  pid={gw.pid}")
    for p in _models_running():
        click.echo(f"  {p.name:<36}  {p.backend:<8} :{p.port}")
    _echo_cluster_line(_gateway_get(gw.port, "/cluster/v1/status"))


@gateway.command("start")
@click.option("--port", "-p", type=click.IntRange(1, 65535), default=None,
              help="Port (default: `llmctl config gateway`, 9000).")
def gateway_start(port: int | None) -> None:
    """Start the gateway now (it normally starts with the first model)."""
    gw = _gateway_record()
    if gw:
        raise click.UsageError(f"The gateway is already running on port {gw.port}.")
    port = port or config_mod.get_gateway_port() or config_mod.DEFAULT_GATEWAY_PORT
    if _port_in_use(port):
        raise click.UsageError(f"Port {port} is already in use.")
    rec = _start_gateway(port)
    click.echo(f"Gateway: {_gateway_url(rec.port)}  pid={rec.pid}")


@gateway.command("restart")
def gateway_restart() -> None:
    """Restart a running gateway on its port, so it runs the installed llmctl
    (install.sh does this). Does nothing when no gateway is running."""
    gw = _gateway_record()
    if gw is None:
        click.echo("Gateway not running; nothing to restart.")
        return
    rec = _bounce_gateway(gw)
    for _ in range(40):
        try:
            with urllib.request.urlopen(config_mod.local_url(rec.port, "/healthz"), timeout=1):
                return
        except (OSError, ValueError):
            time.sleep(0.25)
    raise click.ClickException(f"The gateway did not come back on port {rec.port}; "
                               f"see `llmctl logs gateway`.")


@gateway.command("stop")
def gateway_stop() -> None:
    """Stop the gateway (the next `llmctl run` starts it again)."""
    gw = _gateway_record()
    if gw is None:
        raise click.UsageError("The gateway is not running.")
    proc.stop(str(gw.pid))
    click.echo(f"Stopped gateway  pid={gw.pid}  port={gw.port}")
    if config_mod.get_cluster().enabled:
        click.echo("note: this machine is out of the cluster until the gateway is back "
                   "(`llmctl gateway start`, the next `llmctl run`, or a restore).", err=True)


@gateway.command("serve", hidden=True)
@click.option("--port", "-p", type=int, default=config_mod.DEFAULT_GATEWAY_PORT)
@click.option("--host", default="0.0.0.0")
def gateway_serve(port: int, host: str) -> None:
    """Run the gateway in the foreground (what `start` launches)."""
    from llm_runner import gateway as gw_mod
    gw_mod.serve(port, host)


def _networks(values: tuple[str, ...], flag: str) -> list[str]:
    from llm_runner import auth
    try:
        return [str(auth.parse_network(v)) for v in values]
    except ValueError as e:
        raise click.BadOptionUsage(flag, f"{flag}: {e}") from None


@gateway.command("auth")
@click.argument("state", required=False, type=click.Choice(["on", "off"]))
@click.option("--local", "local", multiple=True, metavar="CIDR",
              help="A network whose callers need no key (repeat; replaces the list).")
@click.option("--local-default", is_flag=True, help="Back to the default local networks.")
@click.option("--proxy", "proxies", multiple=True, metavar="ADDR",
              help="A reverse proxy's address or network (repeat; replaces the list): "
                   "its requests are judged by the address it forwards, and count as "
                   "outside without one.")
@click.option("--no-proxy", is_flag=True, help="Forget the --proxy list.")
def gateway_auth(state: str | None, local: tuple[str, ...], local_default: bool,
                 proxies: tuple[str, ...], no_proxy: bool) -> None:
    """Require an API key from callers outside the local networks.

    \b
      llmctl gateway key add laptop        # prints the key, once
      llmctl gateway auth on

    With auth on, a call from outside sends `Authorization: Bearer <key>` (what
    OpenAI clients send for their api_key) or `X-Api-Key: <key>`; without
    one it gets 401. Callers on a local network (default: loopback, the
    private ranges, Tailscale's 100.64.0.0/10, IPv6 ULA and link-local) need
    none. Loopback and a single bind address (`llmctl config bind`) are
    always local: llmctl's own calls come from them. A request that a proxy on a local network forwards is judged by
    the client address in its X-Forwarded-For, so a reverse proxy in front
    of the gateway (nginx, Caddy, Traefik) does not make the internet local.
    Health checks (/health, /healthz, /readyz), cluster hops and the
    registry (which check the cluster token) need no key. Changes apply at
    once, no restart. With no arguments, print the settings.
    """
    from llm_runner import auth
    values: dict = {}
    if state is not None:
        values["gateway_auth"] = auth.ON if state == "on" else None
    if local:
        values["gateway_local_networks"] = _networks(local, "--local")
    if local_default:
        values["gateway_local_networks"] = None
    if proxies:
        values["gateway_proxies"] = _networks(proxies, "--proxy")
    if no_proxy:
        values["gateway_proxies"] = None
    if values:
        config_mod.update(**values)
    policy = auth.policy_from(config_mod.load())
    click.echo(f"Auth:     {policy.mode}" + ("  (every caller is let in)"
                                             if policy.mode == auth.OFF else
                                             "  (outside callers need a key)"))
    click.echo("Local:    " + ", ".join(map(str, policy.local)) + "  (+ loopback"
               + "".join(f", {ip}" for ip in policy.own) + ")")
    click.echo("Proxies:  " + (", ".join(map(str, policy.proxies)) or
                               "(none listed; any local peer's X-Forwarded-For is used)"))
    click.echo("Keys:     " + (", ".join(sorted(policy.keys)) or "(none)"))
    if policy.mode == auth.ON and not policy.keys:
        click.echo("warning: no keys yet, so every outside call is refused "
                   "(`llmctl gateway key add NAME`).", err=True)


@gateway.group("key", invoke_without_command=True)
@click.pass_context
def gateway_key(ctx: click.Context) -> None:
    """API keys for callers from outside (see `llmctl gateway auth`)."""
    if ctx.invoked_subcommand is None:
        from llm_runner import control
        keys = config_mod.load().get("gateway_keys") or {}
        ctl = set(control.settings()["keys"])
        click.echo("\n".join(k + ("  (control)" if k in ctl else "") for k in sorted(keys))
                   or "No keys (`llmctl gateway key add NAME`).")
        if config_mod.get_upstream_key():
            click.echo("This gateway's own key for the registry: set (`key set --clear`).")


@gateway_key.command("add")
@click.argument("name")
@click.option("--control", "control_scope", is_flag=True,
              help="Also let it run llmctl commands here remotely (`llmctl --node`), "
                   "once `llmctl gateway control on`.")
def gateway_key_add(name: str, control_scope: bool) -> None:
    """Make a key called NAME and print it. Only its hash is kept, so copy it now."""
    from llm_runner import auth
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise click.UsageError("A key name is letters, digits, '.', '_' and '-'.")
    keys = dict(config_mod.load().get("gateway_keys") or {})
    if name in keys:
        raise click.UsageError(f"There is already a key called {name} "
                               f"(`llmctl gateway key rm {name}` first).")
    key = auth.new_key()
    keys[name] = auth.hash_key(key)
    config_mod.update(gateway_keys=keys)
    if control_scope:
        from llm_runner import control
        config_mod.update(gateway_control_keys=sorted({*control.settings()["keys"], name}))
    click.echo(key)
    click.echo(f"Key {name} added{' (control)' if control_scope else ''}; it is not "
               "shown again.", err=True)
    if control_scope and not config_mod.load().get("remote_control"):
        click.echo("note: remote control is off, so the key can't use it yet "
                   "(`llmctl gateway control on`).", err=True)
    if config_mod.load().get("gateway_auth") != auth.ON:
        click.echo("note: auth is off, so no one needs it yet (`llmctl gateway auth on`).",
                   err=True)


@gateway_key.command("set")
@click.argument("key", required=False)
@click.option("--clear", is_flag=True, help="Forget the key.")
def gateway_key_set(key: str | None, clear: bool) -> None:
    """Give this gateway a key for the registry's gateway (from its `key add`).

    A node that can't reach another node at its LAN address (a laptop away
    from home) sends that node's calls through the registry's gateway, e.g.
    https://llmctl.example.net, as an ordinary client call. This is the key
    it sends, so clients of this machine's gateway need none. With no KEY,
    it is asked for (and not echoed).
    """
    if clear:
        config_mod.update(gateway_upstream_key=None)
        click.echo("Key cleared.")
        return
    if key is None:
        key = click.prompt("Key", hide_input=True).strip()
    if not key:
        raise click.UsageError("The key is empty.")
    config_mod.update(gateway_upstream_key=key)
    click.echo("Key set; relayed calls carry it from now on.")
    c = config_mod.get_cluster()
    if not c.registry_url:
        click.echo("note: this machine reports to no registry, so it has nothing to relay "
                   "through yet (`llmctl registry set URL`).", err=True)


@gateway_key.command("rm")
@click.argument("name")
def gateway_key_rm(name: str) -> None:
    """Revoke the key called NAME (at once, no restart)."""
    from llm_runner import control
    keys = dict(config_mod.load().get("gateway_keys") or {})
    if keys.pop(name, None) is None:
        raise click.UsageError(f"No key called {name}.")
    ctl = [k for k in control.settings()["keys"] if k != name]
    config_mod.update(gateway_keys=keys or None, gateway_control_keys=ctl or None)
    click.echo(f"Key {name} revoked.")


@gateway.group("control", invoke_without_command=True)
@click.pass_context
def gateway_control(ctx: click.Context) -> None:
    """Let other nodes (and control keys) run llmctl commands here.

    \b
      llmctl gateway control on            # accept remote control
      llmctl gateway control allow rtx     # from rtx's gateway and CLI
      llmctl gateway key add ops --control # or from a client with this key

    Then, on rtx: `llmctl run --node orin`, `llmctl ps --node orin`, … Every
    command that manages models works, menus and pickers included; set-up
    commands (config, gateway, registry, setup, import) and the run options
    -X, -E, --ft and --image don't. A node must call from the address the
    registry has for it. Changes apply at once, no restart. With no
    subcommand, print the settings.
    """
    if ctx.invoked_subcommand is None:
        _show_control()


def _show_control() -> None:
    from llm_runner import control
    s = control.settings()
    click.echo(f"Remote control: {'on' if s['on'] else 'off'}")
    click.echo("Nodes allowed:  " + (", ".join(s["nodes"]) or "(none)"))
    click.echo("Control keys:   " + (", ".join(s["keys"]) or "(none)"))
    if s["on"] and not s["nodes"] and not s["keys"]:
        click.echo("note: no node or key may use it yet (`llmctl gateway control allow "
                   "NODE`, or `llmctl gateway key add NAME --control`).", err=True)


@gateway_control.command("on")
def gateway_control_on() -> None:
    """Accept remote control from the allowed nodes and control keys."""
    config_mod.update(remote_control=True)
    _show_control()


@gateway_control.command("off")
def gateway_control_off() -> None:
    """Refuse all remote control (the allow list and keys are kept)."""
    config_mod.update(remote_control=None)
    _show_control()


@gateway_control.command("allow")
@click.argument("nodes", nargs=-1, required=True)
def gateway_control_allow(nodes: tuple[str, ...]) -> None:
    """Let NODES (by their cluster name) control this machine."""
    from llm_runner import control
    for n in nodes:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", n):
            raise click.UsageError(f"{n!r} isn't a node name.")
    config_mod.update(remote_control_from=sorted({*control.settings()["nodes"], *nodes}))
    _show_control()


@gateway_control.command("deny")
@click.argument("nodes", nargs=-1, required=True)
def gateway_control_deny(nodes: tuple[str, ...]) -> None:
    """Take NODES off the allow list."""
    from llm_runner import control
    left = [n for n in control.settings()["nodes"] if n not in nodes]
    config_mod.update(remote_control_from=left or None)
    _show_control()


@gateway.command("metrics-token")
@click.option("--clear", is_flag=True,
              help="Forget it: scrapes then need an API key, like other calls.")
def gateway_metrics_token(clear: bool) -> None:
    """Make a scrape-only token for /metrics, /metrics/sd and
    /metrics/backends/*, and print it. Only its hash is kept.

    A monitoring host with it can scrape but can't run models. Like API
    keys it's needed only from outside the local networks, with auth on;
    while none is set, scrapes need an API key. A new token replaces the
    old one.
    """
    from llm_runner import auth
    if clear:
        config_mod.update(gateway_metrics_token=None)
        click.echo("Metrics token cleared; scrapes need an API key when auth asks for one.")
        return
    token = auth.new_key()
    config_mod.update(gateway_metrics_token=auth.hash_key(token))
    click.echo(token)
    click.echo("Metrics token set (it replaces any earlier one and is not shown again). "
               "vmagent: `bearer_token_file` in the scrape and http_sd configs.", err=True)


@cli.group(invoke_without_command=True)
@click.pass_context
def node(ctx: click.Context) -> None:
    """This machine's name and priority in the cluster."""
    if ctx.invoked_subcommand is not None:
        return
    c = config_mod.get_cluster()
    click.echo(f"Name:      {c.node_name}")
    click.echo(f"Priority:  {c.node_priority}  (lower wins when several nodes run a model)")
    click.echo(f"Advertise: {c.node_advertise or '(address the registry sees)'}")
    click.echo(f"Spill:     {'on' if c.spill else 'off'}  (calls to a busy model go to a free "
               "copy elsewhere)")
    d = _drain().get()
    click.echo("Drained:   " + (f"since {dt.datetime.fromtimestamp(d['since']):%Y-%m-%d %H:%M}"
                                + (f" ({d['reason']})" if d.get("reason") else "")
                                + "  (`llmctl node undrain`)" if d else "no"))


def _drain() -> sets_mod.Drain:
    return sets_mod.Drain(proc.STATE_FILE.with_name("drained.json"))


@node.command("drain")
@click.option("--within", type=click.FloatRange(min=0), default=sets_mod.DRAIN_WITHIN,
              show_default=True, metavar="SECONDS",
              help="How long other nodes get to take over this node's set models; then "
                   "they're stopped here anyway.")
@click.option("--now", is_flag=True, help="Stop this node's set models at once (--within 0).")
@click.option("--reason", default=None, help="Shown in `llmctl node` and the registry.")
@click.pass_context
def node_drain(ctx: click.Context, within: float, now: bool, reason: str | None) -> None:
    """Take this machine out of the sets, e.g. to free its GPU for other work.

    Sets start nothing here until `llmctl node undrain`. The models here that
    serve a set's role are handed over: the registry starts each role on
    another node (or takes over its pin running there), and lets go of the
    copy here once the new one is ready, after its open requests. Whatever
    still serves a set here after --within is stopped anyway, even with
    nowhere else to go (the set shows as degraded). Models outside sets, and
    the gateway, keep running."""
    within = 0.0 if now else within
    _drain().set(within, reason)
    serving = _serving().load()
    name = config_mod.get_cluster().node_name
    if within == 0:
        for launch in serving:
            _serving().forget(launch)
            ctx.invoke(stop, identifier=launch, timeout=10.0)
        click.echo(f"{name} is drained: sets place nothing here until `llmctl node undrain`.")
        return
    if serving:
        click.echo(f"{name} is drained: {', '.join(serving)} move to other nodes; what's "
                   f"still here in {within:.0f} s is stopped anyway.")
    else:
        click.echo(f"{name} is drained: sets place nothing here until `llmctl node undrain`.")
    if not _gateway_record():
        click.echo("note: the gateway isn't running here, so nothing is handed over or "
                   "stopped on time (`llmctl gateway start`).", err=True)


@node.command("undrain")
def node_undrain() -> None:
    """Let the sets use this machine again: roles that ran here come back
    when there's room (at the registry's next pass, within seconds)."""
    name = config_mod.get_cluster().node_name
    if _drain().clear():
        click.echo(f"{name} takes set models again.")
    else:
        click.echo(f"{name} wasn't drained.")


@node.command("set")
@click.option("--name", default=None, help="Node name (default: the hostname).")
@click.option("--priority", type=int, default=None,
              help="Lower is preferred: e.g. 0 for the fast workstation, 1 for the Orin.")
@click.option("--advertise", default=None,
              help="URL other nodes use to reach this gateway, e.g. http://orin.ts.net:9000 "
                   "(default: the address the registry sees).")
@click.option("--no-advertise", is_flag=True, help="Forget --advertise.")
@click.option("--spill", type=click.Choice(["on", "off"]), default=None,
              help="on (default): a call for a model whose slots are all busy goes to a "
                   "copy with a free slot, if any; off: always the preferred copy.")
def node_set(name: str | None, priority: int | None, advertise: str | None,
             no_advertise: bool, spill: str | None) -> None:
    """Set this machine's name, priority, advertised URL or spill policy."""
    if name is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise click.UsageError("A node name is letters, digits, '.', '_' and '-'.")
    values: dict = {}
    if name is not None:
        values["node_name"] = name
    if priority is not None:
        values["node_priority"] = priority
    if advertise is not None:
        values["node_advertise"] = _normalize_url(advertise)
    if no_advertise:
        values["node_advertise"] = None
    if spill is not None:
        values["node_spill"] = None if spill == "on" else False
    if not values:
        raise click.UsageError("Nothing to set (--name, --priority, --advertise, --spill).")
    config_mod.update(**values)
    c = config_mod.get_cluster()
    click.echo(f"node {c.node_name}  priority={c.node_priority}"
               + (f"  advertise={c.node_advertise}" if c.node_advertise else "")
               + ("" if c.spill else "  spill=off"))
    if _gateway_record():
        _restart_gateway()


def _require_gateway_on() -> None:
    if config_mod.get_gateway_port() is None:
        raise click.UsageError("The gateway is turned off; a cluster needs it "
                               "(`llmctl config gateway 9000`).")


def _normalize_url(url: str) -> str:
    """A gateway URL from what was typed. A bare host (``lab``, ``lab:9001``)
    is a gateway on the LAN: http, port 9000 unless given. A full URL means
    what it says, so ``https://llmctl.example.net`` is port 443, behind a
    proxy."""
    url = url.strip().rstrip("/")
    if "://" in url:
        return url
    parts = urllib.parse.urlsplit("http://" + url)
    if parts.port is None:
        return f"http://{parts.netloc}:{config_mod.DEFAULT_GATEWAY_PORT}{parts.path}"
    return "http://" + url


@cli.group("registry", invoke_without_command=True)
@click.pass_context
def registry_group(ctx: click.Context) -> None:
    """Join machines into one cluster: every gateway lists and routes to the
    models of all of them.

    \b
      lab$  llmctl registry serve                 # the always-on box; prints a token
      rtx$  llmctl node set --name rtx --priority 0
      rtx$  llmctl registry set lab --token T     # lab:9000
      orin$ llmctl node set --name orin --priority 1
      orin$ llmctl registry set lab --token T
      any$  llmctl ps --all

    Nodes send the registry a heartbeat every 5 s; one silent for 15 s is
    dropped. With no subcommand, show the cluster as this machine sees it.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(registry_status)


@registry_group.command("serve")
@click.option("--token", default=None, help="Cluster token (default: keep the current one, "
                                            "or generate one).")
@click.option("--off", is_flag=True, help="Stop being the registry.")
def registry_serve(token: str | None, off: bool) -> None:
    """Make this machine's gateway the registry (it stays up, models or not)."""
    if off:
        config_mod.update(registry_serve=None)
        click.echo("This machine is no longer the registry.")
        _restart_gateway()
        return
    _require_gateway_on()
    import secrets
    token = token or config_mod.get_cluster().token or secrets.token_urlsafe(18)
    config_mod.update(registry_serve=True, cluster_token=token)
    _restart_gateway()
    gw = _gateway_record()
    port = gw.port if gw else config_mod.get_gateway_port()
    from llm_runner.gateway import lan_ip
    click.echo(f"Registry on http://{lan_ip()}:{port}  (node {config_mod.get_cluster().node_name})")
    click.echo("Join the other machines with:")
    click.echo(f"  llmctl registry set {lan_ip()}:{port} --token {token}")
    click.echo("Keep it up across reboots: `llmctl autostart install` (once).")


@registry_group.command("set")
@click.argument("url")
@click.option("--token", default=None, help="The cluster token (`llmctl registry token` on "
                                            "the registry).")
def registry_set(url: str, token: str | None) -> None:
    """Report to the registry at URL: a host (port 9000), host:port, or a full
    URL such as https://llmctl.example.net for a registry behind a proxy."""
    _require_gateway_on()
    url = _normalize_url(url)
    token = token or config_mod.get_cluster().token
    if not token:
        raise click.UsageError("--token is required (`llmctl registry token` on the registry).")
    req = urllib.request.Request(f"{url}/registry/v1/nodes",
                                 headers={"X-Llmctl-Token": token})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            nodes = json.loads(r.read())["nodes"]
        click.echo(f"Registry {url}: reachable, {len(nodes)} node(s) "
                   f"({', '.join(n['node'] for n in nodes) or 'none yet'}).")
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise click.UsageError(f"{url} refused the token.") from None
        if e.code == 404:
            raise click.UsageError(f"{url} is a gateway but not the registry "
                                   "(`llmctl registry serve` there).") from None
        raise click.ClickException(f"{url}: HTTP {e.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        click.echo(f"warning: {url} not reachable now ({e}); saved anyway, the gateway "
                   "keeps trying.", err=True)
    config_mod.update(registry_url=url, cluster_token=token)
    _restart_gateway()
    status = _wait_cluster()
    if status:
        _echo_cluster_line(status)


@registry_group.command("clear")
def registry_clear() -> None:
    """Leave the cluster (this machine's models stay up, local only)."""
    c = config_mod.get_cluster()
    config_mod.update(registry_url=None,
                      cluster_token=c.token if c.registry_serve else None)
    click.echo("Left the cluster.")
    _restart_gateway()


@registry_group.command("token")
def registry_token() -> None:
    """Print the cluster token (to join another machine)."""
    token = config_mod.get_cluster().token
    if not token:
        raise click.UsageError("No token set (`llmctl registry serve` or `registry set`).")
    click.echo(token)


@registry_group.command("status")
def registry_status() -> None:
    """The cluster as this machine's gateway sees it."""
    c = config_mod.get_cluster()
    if not c.enabled:
        click.echo("Not in a cluster. `llmctl registry set URL --token T` to join one, "
                   "or `llmctl registry serve` to host it.")
        return
    gw = _gateway_record()
    if gw is None:
        raise click.UsageError("The gateway is not running (`llmctl gateway start`).")
    status = _gateway_get(gw.port, "/cluster/v1/status")
    _echo_cluster_line(status)
    if status.get("registry_serve"):
        click.echo("This machine is the registry.")
    click.echo(f"\n  {'NODE':<14} {'PRIO':<5} {'VERSION':<9} {'SEEN':<7} {'URL':<28} MODELS")
    rows = [{"node": status["node"] + " (here)", "priority": status["priority"],
             "drained": status.get("drained"),
             "version": status["version"], "age": 0, "url": status.get("node_url") or "",
             "models": status["local_models"]}] + status["nodes"]
    for n in sorted(rows, key=lambda r: (r["priority"], r["node"])):
        if n.get("drained"):
            n = {**n, "node": n["node"] + " (drained)"}
        if n.get("reachable") is False:
            n = {**n, "url": n["url"] + " (no answer)"}
        click.echo(f"  {n['node']:<14} {n['priority']:<5} {n['version']:<9} "
                   f"{str(n['age']) + 's':<7} {n['url']:<28} {', '.join(n['models']) or '-'}")

# -------------------------------------------------------------------- sets --

def _serving() -> sets_mod.Serving:
    return sets_mod.Serving(proc.STATE_FILE.with_name("set-roles.json"))


def _registry_base() -> str:
    c = config_mod.get_cluster()
    if c.registry_url:
        return c.registry_url.rstrip("/")
    if c.registry_serve:
        gw = _gateway_record()
        if gw is None:
            raise click.UsageError("The gateway is not running (`llmctl gateway start`).")
        return config_mod.local_url(gw.port)
    raise click.UsageError("Sets live on the cluster's registry, and this machine is in no "
                           "cluster (`llmctl registry set URL --token T`).")


def _sets_call(req: dict, timeout: float = 30) -> dict:
    """``POST /registry/v1/sets`` on the registry: the sets, after ``req``."""
    c = config_mod.get_cluster()
    url = _registry_base() + sets_mod.REGISTRY_PATH
    r = urllib.request.Request(url, data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json",
                                        "X-Llmctl-Token": c.token or ""})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = f"HTTP {e.code}"
        if e.code == 404:
            msg = f"the registry at {url} doesn't know sets (llmctl before 1.48?)"
        raise click.ClickException(msg) from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise click.ClickException(f"the registry at {url} isn't answering: {e}") from None


def _echo_lines(view: dict) -> None:
    for line in view.get("message") or []:
        click.echo(line)


def _role_where(r: dict, drained: set[str] = frozenset()) -> list[str]:
    """Where a role runs, a line per copy."""
    if r["off"]:
        return ["held off"]
    if r["node"] is None:
        return ["not running"]
    return [f"{_copy_at(c)} ({c['launch']}, {c['status']}"
            + (", by hand" if c.get("manual") else "")
            + (", drained: moving)" if c["node"] in drained else ")")
            for c in r.get("where") or [r]]     # a registry before 1.53 gives the first only


def _copy_at(c: dict) -> str:
    """``ws``, or ``big:1`` for a model on some of a machine's GPUs."""
    return c["node"] + (":" + "+".join(map(str, c["gpus"])) if c.get("gpus") else "")


def _role_brief(r: dict) -> str:
    n = r.get("instances", 1)
    if r["off"] or not r["node"]:
        return f"{r['role']} ({'off' if r['off'] else '-'})"
    if n < 2:
        return f"{r['role']}@{r['node']}"
    where = r["where"]
    ready = sum(c["status"] == "ready" for c in where)
    return f"{r['role']} {ready}/{n} ({', '.join(_copy_at(c) for c in where)})"


def _print_sets(view: dict) -> None:
    sets = view.get("sets") or {}
    if not sets:
        click.echo("No sets. `llmctl set new NAME` makes one from what's running.")
        return
    w = max(4, max(len(n) for n in sets))
    click.echo(f"{'SET':<{w}}  {'STATE':<9} ROLES")
    for name, st in sets.items():
        roles = ", ".join(map(_role_brief, st["roles"]))
        click.echo(f"{name:<{w}}  {st['state']:<9} {roles}")


@cli.group("set", invoke_without_command=True)
@click.pass_context
def set_group(ctx: click.Context) -> None:
    """Sets: models that run together, across the cluster.

    \b
      llmctl set new notes                  # pick from what runs in the cluster
      llmctl set start notes                # start what notes needs where it fits
      llmctl set stop notes                 # stop what no other set needs
      llmctl set ls | show notes
      llmctl set scale notes 2              # two copies of each role, on a GPU each
      llmctl set add notes ocr | rm notes ocr | delete notes

    A set is a list of roles. A role is the name clients call, with the pin
    that serves it on each node that can (`llmctl role`). Two sets that list
    the same role share one running copy. `set start` puts each role that
    isn't running yet, biggest first, on the first node by priority that has
    its pin and the memory for it, and never stops anything to make room.
    The registry keeps the sets; these commands work from any node.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(set_ls)


@set_group.command("ls")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable JSON.")
def set_ls(as_json: bool) -> None:
    """The sets: running, starting, degraded (a role runs nowhere) or stopped."""
    view = _sets_call({"op": "status"})
    if as_json:
        click.echo(json.dumps({"sets": view["sets"], "roles": view["roles"]}, indent=2))
        return
    _print_sets(view)


@set_group.command("show")
@click.argument("name")
def set_show(name: str) -> None:
    """Where each of NAME's roles runs, and the pins it can run as."""
    view = _sets_call({"op": "status"})
    st = (view.get("sets") or {}).get(name)
    if st is None:
        raise click.UsageError(f"No set {name}. `llmctl set ls` lists them.")
    click.echo(f"{name}: {st['state']}")
    drained = {n["node"] for n in view.get("nodes") or [] if n.get("drained")}
    if drained:
        click.echo(f"drained: {', '.join(sorted(drained))} (no set models there)")
    rows = []
    for r in st["roles"]:
        n = r.get("instances", 1)
        name_n = r["role"] + (f" x{n}" if n > 1 else "")
        pins = ", ".join(f"{p['node']}:{p['pin']}" for p in r["pins"])
        for i, where in enumerate(_role_where(r, drained)):
            rows.append(("" if i else name_n, where, "" if i else pins))
    w0 = max(4, max(len(r[0]) for r in rows))
    w1 = max(5, max(len(r[1]) for r in rows))
    click.echo(f"  {'ROLE':<{w0}}  {'WHERE':<{w1}}  PINS")
    for role, where, pins in rows:
        click.echo(f"  {role:<{w0}}  {where:<{w1}}  {pins}".rstrip())
    for r in st["roles"]:
        if r.get("why"):
            have = f"{r['copies']} of {r['instances']} copies: " if r["node"] else ""
            click.echo(f"{r['role']}: {have}{r['why']}")
    if any(r.get("manual") for r in st["roles"]):
        click.echo(f"\"by hand\": you started it, so it keeps running when the set lets it "
                   f"go. `llmctl set own {name}` hands it to the set.")


@set_group.command("new")
@click.argument("name")
@click.argument("roles", nargs=-1)
@click.option("--replace", is_flag=True, help="Replace the set of that name.")
def set_new(name: str, roles: tuple[str, ...], replace: bool) -> None:
    """Make set NAME from ROLES (`llmctl role ls`), or, with none, pick what
    runs in the cluster: each pick becomes a role (pinned first if it isn't
    yet), with the same model's pins on other nodes as its fallbacks."""
    if not roles:
        if not _interactive():
            raise click.UsageError("Name its roles (`llmctl set new NAME ROLE…`), or run it "
                                   "in a terminal to pick from what's running.")
        roles = tuple(_pick_roles())
    view = _sets_call({"op": "set-new", "set": name, "roles": list(roles), "replace": replace})
    _echo_lines(view)
    if _interactive() and _asked(_questionary().confirm(f"Start {name} now?", default=True)):
        _echo_lines(_sets_call({"op": "start", "set": name}, timeout=1800))


def _pick_roles() -> list[str]:
    """`set new`'s questions: launches across the cluster, then a role for each."""
    q = _questionary()
    view = _sets_call({"op": "status"})
    nodes = view["nodes"]
    choices = []
    for n in nodes:
        as_pin = {p["launch"]: p for p in n.get("pins") or [] if p.get("launch")}
        for m in n.get("models") or []:
            info = m.get("llmctl") or {}
            if info.get("backend") == GATEWAY:
                continue
            pin = as_pin.get(m["id"])
            label = (f"{n['node']:<8} {m['id']:<40} " +
                     (f"pin {pin['name']}" if pin else "not pinned") +
                     (f", serves {', '.join(info['roles'])}" if info.get("roles") else ""))
            choices.append(q.Choice(label, (n, m, pin)))
    if not choices:
        raise click.ClickException("Nothing runs in the cluster to make a set from.")
    picked = _asked(q.checkbox("Which models are in the set?", choices=choices))
    if not picked:
        raise click.Abort()
    names = []
    for node, m, pin in picked:
        info = m.get("llmctl") or {}
        if info.get("roles"):
            role = sorted(info["roles"])[0]
            click.echo(f"{m['id']} on {node['node']} already serves {role}: the set uses it.")
            names.append(role)
            continue
        if pin is None:
            pname = _asked(q.text(f"{m['id']} on {node['node']} isn't pinned. Pin it as:",
                                  default=m["id"]))
            _echo_lines(_sets_call({"op": "pin", "node": node["node"], "launch": m["id"],
                                    "name": pname}, timeout=120))
            pin = {"name": pname, "group": info.get("group") or ""}
        roles = view["roles"]
        mine = next((r for r, v in roles.items()
                     if {"node": node["node"], "pin": pin["name"]} in v["pins"]), None)
        if mine:
            click.echo(f"{node['node']}:{pin['name']} is role {mine} already.")
            names.append(mine)
            continue
        while True:
            role = _asked(q.text(f"Role name for {node['node']}:{pin['name']} (what clients "
                                 "call):", default=info.get("group") or pin["name"]))
            if role not in roles:
                pins = [f"{node['node']}:{pin['name']}"]
                break
            if any(p["node"] == node["node"] for p in roles[role]["pins"]):
                click.echo(f"Role {role} has a pin on {node['node']} already; pick another name.")
                continue
            if _asked(q.confirm(f"Role {role} exists; add {node['node']}:{pin['name']} to it?",
                                default=True)):
                pins = [f"{p['node']}:{p['pin']}" for p in roles[role]["pins"]] + \
                    [f"{node['node']}:{pin['name']}"]
                break
        group = pin.get("group") or info.get("group")
        taken = {p.split(":")[0] for p in pins}
        others = [q.Choice(f"{n['node']}:{p['name']}  ({p['model']})",
                           f"{n['node']}:{p['name']}", checked=True)
                  for n in nodes if n["node"] not in taken
                  for p in n.get("pins") or [] if group and p.get("group") == group]
        if others:
            pins += _asked(q.checkbox(f"Fallbacks for {role} on other nodes:", choices=others))
        view = _sets_call({"op": "role-put", "role": role, "pins": pins})
        names.append(role)
    return list(dict.fromkeys(names))


@set_group.command("start")
@click.argument("name")
@click.option("--wait", is_flag=True, help="Wait until every role is ready (or runs nowhere).")
def set_start(name: str, wait: bool) -> None:
    """Start what set NAME needs: each role not running yet goes, biggest
    first, to the first node by priority with its pin and room for it. A
    role that runs already (for another set, or started by hand) is used as
    it is. Roles held off come back."""
    view = _sets_call({"op": "start", "set": name}, timeout=1800)
    _echo_lines(view)
    deadline = time.monotonic() + 1800
    while wait and view["sets"][name]["state"] == "starting" and time.monotonic() < deadline:
        time.sleep(5)
        view = _sets_call({"op": "status"})
    st = view["sets"][name]
    click.echo(f"{name}: {st['state']}")
    if st["state"] == "degraded":
        raise SystemExit(1)


@set_group.command("scale")
@click.argument("name")
@click.argument("copies", type=click.IntRange(1, sets_mod.MAX_INSTANCES))
@click.argument("per_role", nargs=-1, metavar="[ROLE=N]...")
def set_scale(name: str, copies: int, per_role: tuple[str, ...]) -> None:
    """Run COPIES of each of set NAME's roles (ROLE=N: another number of that
    one), each on a GPU of its own, on the pins the role has.

    \b
      llmctl set scale notes 2          # two of each
      llmctl set scale notes 2 ocr=1    # but one ocr
      llmctl set scale notes 1          # back to one

    Clients keep calling the role: a call goes to a copy that is free. Extra
    copies start where there's room, after every role has its first; with too
    little room the set runs with fewer, and one gives way when another role
    runs nowhere. Sets that share a role share its copies: the largest number
    counts. Kept until changed, through `set stop` too.
    """
    per = {}
    for item in per_role:
        role, sep, n = item.partition("=")
        if not sep or not role or not n.isdigit():
            raise click.UsageError(f"{item!r}: give ROLE=N, e.g. ocr=1.")
        per[role] = int(n)
    view = _sets_call({"op": "scale", "set": name, "instances": copies, "per_role": per},
                      timeout=1800)
    _echo_lines(view)


@set_group.command("stop")
@click.argument("name")
def set_stop(name: str) -> None:
    """Stop set NAME: its roles are let go, and a model stops once no running
    set needs it, after its open requests. Models started by hand keep running,
    unless handed to the set (`llmctl set own`)."""
    _echo_lines(_sets_call({"op": "stop", "set": name}, timeout=120))


@set_group.command("own")
@click.argument("name")
@click.argument("roles", nargs=-1)
def set_own(name: str, roles: tuple[str, ...]) -> None:
    """Hand set NAME the models it took over from you (started by hand), for
    ROLES or all its roles: from now on they stop when the set lets them go,
    like the ones it started. `llmctl set show` marks the others "by hand"."""
    _echo_lines(_sets_call({"op": "own", "set": name, "roles": list(roles)}, timeout=60))


@set_group.command("add")
@click.argument("name")
@click.argument("roles", nargs=-1, required=True)
def set_add(name: str, roles: tuple[str, ...]) -> None:
    """Add ROLES to set NAME (started at once if the set runs)."""
    _echo_lines(_sets_call({"op": "set-add", "set": name, "roles": list(roles)}, timeout=1800))


@set_group.command("rm")
@click.argument("name")
@click.argument("roles", nargs=-1, required=True)
def set_rm(name: str, roles: tuple[str, ...]) -> None:
    """Take ROLES out of set NAME (let go at once if the set runs)."""
    _echo_lines(_sets_call({"op": "set-rm", "set": name, "roles": list(roles)}, timeout=120))


@set_group.command("delete")
@click.argument("name")
def set_delete(name: str) -> None:
    """Delete set NAME (stop it first). Its roles stay (`llmctl role rm`)."""
    _echo_lines(_sets_call({"op": "set-delete", "set": name}))


@cli.group("role", invoke_without_command=True)
@click.pass_context
def role_group(ctx: click.Context) -> None:
    """Roles: the names a set's clients call, with a pin per node.

    \b
      llmctl role put chat ws:aio orin:qwen4-strata
      llmctl role ls
      llmctl role rm chat

    A launch that serves a role answers to the role's name as one more group,
    so clients call `chat` wherever it runs. The order of the nodes doesn't
    matter: a set starts a role on the first node by priority with room.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(role_ls)


@role_group.command("ls")
def role_ls() -> None:
    """Every role, its pins and the sets it's in."""
    view = _sets_call({"op": "status"})
    roles = view.get("roles") or {}
    if not roles:
        click.echo("No roles. `llmctl role put ROLE NODE:PIN…`, or `llmctl set new`.")
        return
    used: dict[str, list[str]] = {}
    for s, st in (view.get("sets") or {}).items():
        for r in st["roles"]:
            used.setdefault(r["role"], []).append(s)
    w = max(4, max(len(r) for r in roles))
    click.echo(f"{'ROLE':<{w}}  {'SETS':<16} PINS")
    for r, v in roles.items():
        click.echo(f"{r:<{w}}  {','.join(used.get(r, [])) or '-':<16} "
                   + ", ".join(f"{p['node']}:{p['pin']}" for p in v["pins"]))


@role_group.command("put")
@click.argument("role")
@click.argument("pins", nargs=-1, required=True, metavar="NODE:PIN...")
def role_put(role: str, pins: tuple[str, ...]) -> None:
    """Make ROLE, or change its pins: one NODE:PIN per node that can serve it."""
    _echo_lines(_sets_call({"op": "role-put", "role": role, "pins": list(pins)}, timeout=1800))


@role_group.command("rm")
@click.argument("role")
def role_rm(role: str) -> None:
    """Remove ROLE (no set may list it)."""
    _echo_lines(_sets_call({"op": "role-rm", "role": role}))


def _stood_aside(roles: list[str]) -> None:
    """Tell the registry the roles stopped here by hand: its loop runs them on
    another node, and not here again until the pin is started here by someone
    or `set start`. Best effort: the stop goes ahead without it."""
    try:
        _sets_call({"op": "aside", "node": config_mod.get_cluster().node_name,
                    "roles": roles}, timeout=5)
    except (click.ClickException, click.UsageError) as e:
        click.echo(f"note: couldn't tell the registry ({e.message}); `llmctl set start` "
                   "places the roles again.", err=True)


def _let_sets_go(name: str, verb: str) -> None:
    """Before `stop` or `pause` of NAME: if it serves sets' roles, ask what's
    meant. Away from a terminal (gpuq's standby standing aside): stop it here,
    and the registry's loop runs its roles on another node."""
    serving = _serving()
    entry = serving.of(name)
    if not entry:
        return
    sets, roles = sets_mod.sets_of(entry), sorted(entry["roles"])
    rl, sl = ", ".join(roles), ", ".join(sets)
    plural = "s" if len(sets) > 1 else ""
    desc = f"{name} serves {rl} for set{plural} {sl}."
    if not _interactive():
        click.echo(f"{desc} It {verb}s here; the sets run {rl} on another node.", err=True)
        serving.forget(name)
        _stood_aside(roles)
        return
    q = _questionary()
    choice = _asked(q.select(desc, choices=[
        q.Choice(f"{verb} it here; the sets run {rl} on another node", "here"),
        q.Choice(f"{verb} it, and hold {rl} off in {sl} until `llmctl set start`", "off"),
        q.Choice(f"stop set{plural} {sl}", "sets"),
        q.Choice("cancel", "cancel")]))
    if choice == "cancel":
        raise click.Abort()
    # Forgotten first, so the registry letting the roles go doesn't stop it too.
    serving.forget(name)
    if choice == "here":
        _stood_aside(roles)
        return
    try:
        for s in sets:
            if choice == "off":
                _echo_lines(_sets_call({"op": "off", "set": s, "roles": [
                    r for r, ss in entry["roles"].items() if s in ss]}, timeout=120))
            elif choice == "sets":
                _echo_lines(_sets_call({"op": "stop", "set": s}, timeout=120))
    except click.ClickException:
        for r, ss in entry["roles"].items():
            for s in ss:
                serving.add(name, r, s, manual=entry["manual"])
        raise



@cli.group()
def autostart() -> None:
    """Restart the last-running models on boot via a systemd user service."""


def _fmt_run_line(s: proc.LaunchSpec) -> str:
    """The `llmctl run …` line that reproduces a manifest entry, or a hint for
    entries recorded before run args were tracked."""
    if s.backend in backends.PROXIES:
        model = s.name.removesuffix(backends.PROXIES[s.backend].suffix)
        return f"llmctl {s.backend} {model} --port {s.port}"
    if s.backend == GATEWAY:
        return f"llmctl gateway start --port {s.port}"
    if s.run_args:
        return f"llmctl {shlex.join(s.run_cmd())}"
    return "(run args not recorded — `llmctl run` it again with your flags to capture them)"


@autostart.command("list")
def autostart_list_cmd() -> None:
    """Show the models that `restore` would bring back."""
    specs = proc.autostart_list()
    if not specs:
        click.echo("(autostart manifest empty — start a model to populate it)")
        return
    for s in specs:
        click.echo(f"{s.name:<24}  port={s.port}  backend={s.backend}  {s.model_path}"
                   + ("  (paused)" if s.paused else ""))
        click.echo(f"{'':<24}  {_fmt_run_line(s)}")


@autostart.command("sync")
def autostart_sync_cmd() -> None:
    """Make the manifest mirror the currently running models.

    Drops entries for models that aren't running (crashed, failed to load,
    killed without `llmctl stop`) and adds any running model that's missing.
    """
    kept, dropped = proc.autostart_sync()
    for s in dropped:
        click.echo(f"- {s.name:<24}  port={s.port}  (not running, removed)")
    for s in kept:
        click.echo(f"  {s.name:<24}  port={s.port}")
        click.echo(f"  {'':<24}  {_fmt_run_line(s)}")
    if not kept:
        click.echo("(nothing running — manifest is now empty)")


@autostart.command("install")
def autostart_install() -> None:
    """Install + enable the systemd user service that runs `llmctl restore`."""
    unit_dir = _systemd_user_dir()
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_path = unit_dir / SERVICE_NAME
    unit_path.write_text(_build_unit())
    click.echo(f"Wrote {unit_path}  (baked in the current PATH / LD_LIBRARY_PATH)")

    # daemon-reload + enable are required; linger lets it run without an active
    # login session (so it actually fires on a headless boot).
    for cmd, required in (
        (["systemctl", "--user", "daemon-reload"], True),
        (["systemctl", "--user", "enable", SERVICE_NAME], True),
        (["loginctl", "enable-linger", getpass.getuser()], False),
    ):
        try:
            subprocess.run(cmd, check=True)
            click.echo(f"  ✓ {' '.join(cmd)}")
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            lvl = "error" if required else "note"
            click.echo(f"  {lvl}: `{' '.join(cmd)}` failed ({e}) — run it manually.",
                       err=True)
            if cmd[0] == "loginctl":
                # Enabling linger for yourself needs polkit auth, which SSH
                # sessions usually lack; root can always do it.
                click.echo("        Without linger the service only runs after you "
                           "log in. To start it at boot, run:\n"
                           f"          sudo loginctl enable-linger {getpass.getuser()}",
                           err=True)
    click.echo("\nInstalled. Test it now without rebooting:\n"
               f"  systemctl --user start {SERVICE_NAME} && llmctl ps")


@autostart.command("uninstall")
def autostart_uninstall() -> None:
    """Disable + remove the systemd user service (manifest is left intact)."""
    unit_path = _systemd_user_dir() / SERVICE_NAME
    subprocess.run(["systemctl", "--user", "disable", SERVICE_NAME], check=False)
    if unit_path.exists():
        unit_path.unlink()
        click.echo(f"Removed {unit_path}")
    else:
        click.echo("(no unit file installed)")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)


@autostart.command("status")
def autostart_status() -> None:
    """Show the service state and what would be restored."""
    unit_path = _systemd_user_dir() / SERVICE_NAME
    click.echo(f"Unit: {unit_path}"
               + ("" if unit_path.exists() else "  (not installed)"))
    specs = proc.autostart_list()
    click.echo(f"Manifest: {len(specs)} model(s)")
    for s in specs:
        click.echo(f"  {s.name:<24}  port={s.port}")
        click.echo(f"  {'':<24}  {_fmt_run_line(s)}")
    if unit_path.exists():
        subprocess.run(["systemctl", "--user", "status", SERVICE_NAME,
                        "--no-pager"], check=False)


def _fmt_size(n: int | None) -> str:
    if n is None:
        return "?"
    val = float(n)
    for unit in ("B", "K", "M", "G", "T"):
        if val < 1024:
            return f"{val:>6.1f}{unit}"
        val /= 1024
    return f"{val:>6.1f}P"


def _pick_instance_interactively(
        running: list[proc.RunningProcess], paused: list[proc.LaunchSpec] = (),
) -> proc.RunningProcess | proc.LaunchSpec:
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError(
            "questionary not installed. Pass an IDENTIFIER (name or PID) explicitly."
        ) from e
    name_w = max(len(p.name) for p in [*running, *paused])
    choices = [
        questionary.Choice(
            title=f"{p.name:<{name_w}}  pid={p.pid:<6}  port={p.port}",
            value=p,
        )
        for p in running
    ] + [
        questionary.Choice(title=f"{s.name:<{name_w}}  {'paused':<10}  port={s.port}", value=s)
        for s in paused
    ]
    selected = questionary.select(
        "Select a model:" if paused else "Select a running instance:",
        choices=choices,
        use_shortcuts=False,
    ).ask()
    if selected is None:
        raise click.Abort()
    return selected


def _pick_instances_interactively(running: list[proc.RunningProcess]
                                  ) -> list[proc.RunningProcess]:
    """Tick one or more running instances: space selects, Enter confirms."""
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError(
            "questionary not installed. Pass the NAMEs (or PIDs) explicitly."
        ) from e
    name_w = max(len(p.name) for p in running)
    choices = [questionary.Choice(title=f"{p.name:<{name_w}}  {p.backend:<7}  port={p.port}",
                                  value=p)
               for p in running]
    selected = questionary.checkbox(
        "Select the models to test:",
        choices=choices,
        instruction="(space selects, a toggles all, Enter confirms)",
        validate=lambda picked: bool(picked) or "select at least one with space",
    ).ask()
    if not selected:
        raise click.Abort()
    return selected


def _pick_chat_model_interactively(models: list):
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError(
            "questionary not installed. Pass a NAME explicitly."
        ) from e
    name_w = max(len(m.id) for m in models)
    node_w = max(len(m.node) for m in models)
    choices = [
        questionary.Choice(
            title=f"{m.id:<{name_w}}  {m.node:<{node_w}}  {m.backend:<7}  {m.kind:<5}"
                  + (f"  owner={m.owner}" if m.owner else "")
                  + (f"  ({m.status})" if m.status != "ready" else ""),
            value=m,
        )
        for m in models
    ]
    selected = questionary.select(
        "Select a model to chat with:",
        choices=choices,
        use_shortcuts=False,
    ).ask()
    if selected is None:
        raise click.Abort()
    return selected


def _pick_paused_interactively(paused: list[proc.LaunchSpec]) -> proc.LaunchSpec:
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError(
            "questionary not installed. Pass a NAME explicitly."
        ) from e
    name_w = max(len(s.name) for s in paused)
    choices = [
        questionary.Choice(
            title=f"{s.name:<{name_w}}  port={s.port:<6}  backend={s.backend}",
            value=s,
        )
        for s in paused
    ]
    selected = questionary.select(
        "Select a paused model:",
        choices=choices,
        use_shortcuts=False,
    ).ask()
    if selected is None:
        raise click.Abort()
    return selected


def _model_title(key: str, spec: ModelSpec, key_w: int) -> str:
    return (f"{key:<{key_w}}  {spec.backend:<5}  "
            f"{_fmt_size(spec.size).strip():>8}  "
            f"{'[vision]' if spec.has_vision else '        '}  "
            f"{'[mtp]' if spec.has_draft else '     '}  "
            f"{'[decision]' if spec.decision else ''}")


def _pick_model_interactively(specs: dict[str, ModelSpec],
                              prompt: str = "Select a model to run:") -> str:
    try:
        import questionary
    except ImportError as e:
        raise click.UsageError(
            "questionary not installed. Pass a MODEL key explicitly, or reinstall."
        ) from e
    key_w = max(len(k) for k in specs)
    choices = [questionary.Choice(title=_model_title(key, spec, key_w), value=key)
               for key, spec in specs.items()]
    selected = questionary.select(
        prompt,
        choices=choices,
        use_shortcuts=False,
    ).ask()
    if selected is None:
        raise click.Abort()
    return selected


def _pick_model_or_pin_interactively(specs: dict[str, ModelSpec], pins: dict[str, dict]
                                     ) -> tuple[str | None, dict | None]:
    """The picker of a bare ``llmctl run``: ``(model key, None)`` or ``(None, pin)``."""
    if not pins:
        return _pick_model_interactively(specs), None
    import questionary
    key_w = max(len(x) for x in [*specs, *pins])
    choices = [questionary.Separator("Pins")]
    choices += [questionary.Choice(
        f"{name:<{key_w}}  {p['model']}: {_pin_settings(p)}", value=("pin", name))
        for name, p in pins.items()]
    choices.append(questionary.Separator("Models"))
    choices += [questionary.Choice(_model_title(k, s, key_w), value=("model", k))
                for k, s in specs.items()]
    selected = questionary.select("Select a model to run:", choices=choices,
                                  use_shortcuts=False).ask()
    if selected is None:
        raise click.Abort()
    kind, name = selected
    return (None, pins[name]) if kind == "pin" else (name, None)


def _derive_subdir(repo_id: str) -> str:
    name = repo_id.split("/")[-1]
    name = re.sub(r"[-_.]?gguf$", "", name, flags=re.IGNORECASE)
    return name.lower()


# Provenance sidecar: records which HF repo (and files) a model folder came
# from, so `llmctl update` can re-check it without the user retyping the repo.
_SOURCE_FILE = ".llmctl-source.json"


def _read_source(folder: Path) -> dict:
    p = folder / _SOURCE_FILE
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_source(folder: Path, repo_id: str, rfilenames: list[str],
                  fmt: str = "gguf") -> None:
    data = _read_source(folder)
    files = sorted(set(data.get("files", [])) | set(rfilenames))
    (folder / _SOURCE_FILE).write_text(
        json.dumps({"repo_id": repo_id, "format": fmt, "files": files}, indent=2)
        + "\n")


# Repo files a vllm checkpoint snapshot never needs. When safetensors are
# present the legacy PyTorch pickles are skipped too (see _snapshot_hf).
_HF_IGNORE_ALWAYS = ("*.gguf", "*.msgpack", "*.h5", "*.ot", "*.onnx", "onnx/*",
                     "original/*", "consolidated*", ".gitattributes")
_HF_IGNORE_IF_SAFETENSORS = ("*.bin", "*.pt", "*.pth")
_HF_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


def _snapshot_hf(repo_id: str, info, target_dir: Path, *, revalidate: bool) -> None:
    """Pull a Hugging Face checkpoint (safetensors + config/tokenizer) into
    ``target_dir`` for vllm. ``snapshot_download`` is incremental: files whose
    etag already matches are skipped, so re-running doubles as `update`."""
    from huggingface_hub import snapshot_download

    names = [s.rfilename for s in info.siblings]
    ignore = list(_HF_IGNORE_ALWAYS)
    if any(n.endswith(".safetensors") for n in names):
        ignore += _HF_IGNORE_IF_SAFETENSORS
    elif not any(n.endswith(_HF_IGNORE_IF_SAFETENSORS) for n in names):
        raise click.UsageError(
            f"{repo_id} has no safetensors or PyTorch weights — nothing vllm "
            "can serve.")

    from fnmatch import fnmatch
    wanted = [s for s in info.siblings
              if not any(fnmatch(s.rfilename, pat) for pat in ignore)]
    # A diffusers pipeline (FLUX.1, ...) loads each component from its
    # subfolder; weights at the top are single-file copies for other tools
    # (ComfyUI's flux1-dev.safetensors, ae.safetensors): ~24 GB never read.
    diffusers = "model_index.json" in names
    if diffusers:
        wanted = [s for s in wanted
                  if "/" in s.rfilename or not s.rfilename.endswith(_HF_WEIGHT_SUFFIXES)]
    total = sum(getattr(s, "size", None) or 0 for s in wanted)
    target_dir.mkdir(parents=True, exist_ok=True)
    kind = "vLLM-Omni / diffusers pipeline" if diffusers else "vllm / Hugging Face checkpoint"
    click.echo(f"Target: {target_dir}  ({kind})")
    verb = "Revalidating" if revalidate else "Downloading"
    click.echo(f"  ↓ {verb} {len(wanted)} files ({_fmt_size(total).strip()}) "
               f"from {repo_id} ...")
    try:
        # Diffusers: exact names, as a pattern can't say "only at the top".
        snapshot_download(repo_id=repo_id, local_dir=str(target_dir),
                          **({"allow_patterns": [s.rfilename for s in wanted]} if diffusers
                             else {"ignore_patterns": ignore}))
    except Exception as e:
        raise click.UsageError(
            f"Download failed: {e}\n(Gated repo? Accept the license on "
            "huggingface.co and run `hf auth login` or set $HF_TOKEN.)") from e
    _write_source(target_dir, repo_id, [s.rfilename for s in wanted], fmt="hf")

    click.echo(f"\nFiles now in {target_dir}:")
    for p in sorted(target_dir.iterdir()):
        if p.is_file() and p.name not in (_SOURCE_FILE, labels_mod.FILE):
            click.echo(f"  {p.name}  ({_fmt_size(p.stat().st_size)})")
        elif diffusers and p.is_dir() and not p.name.startswith("."):
            # A pipeline's components: one folder each.
            click.echo(f"  {p.name}/  ({_fmt_size(backends.hf_dir_size(p))})")
    if not (backends.is_hf_model_dir(target_dir) or backends.is_diffusers_dir(target_dir)):
        click.echo("warning: folder doesn't look like a servable checkpoint "
                   "(no config.json + weights, nor model_index.json + components).",
                   err=True)


def _download_onnx(repo_id: str, info, target: Path, filename: str | None, *,
                   revalidate: bool) -> None:
    """A repo of ONNX exports (onnx-community's, ...) as a CV model: one
    graph (picked like a GGUF quant, or --file), its external data, and the
    repo's top-level JSON and docs. A model.toml names the graph and records
    the repo, revision and licence; when the graph's height and width are
    dynamic, it also gets TensorRT build shapes at the preprocessor's size."""
    from huggingface_hub import hf_hub_download
    sizes = {s.rfilename: getattr(s, "size", None) for s in info.siblings}
    graphs = sorted(n for n in sizes if n.endswith(".onnx"))
    meta = cv._read_toml(target / cv.MODEL_TOML) if (target / cv.MODEL_TOML).is_file() else {}
    chosen = filename or meta.get("onnx")
    if chosen is None:
        if len(graphs) == 1:
            chosen = graphs[0]
        else:
            try:
                import questionary
            except ImportError as e:
                raise click.UsageError("questionary not installed; pass --file "
                                       "<path of the .onnx in the repo>.") from e
            chosen = questionary.select(
                f"Select an ONNX graph from {repo_id}:",
                choices=[questionary.Choice(title=f"{_fmt_size(sizes[n])}  {n}", value=n)
                         for n in graphs], use_shortcuts=False).ask()
            if chosen is None:
                raise click.Abort()
    if chosen not in sizes:
        raise click.UsageError(f"{chosen} is not in {repo_id}. Graphs: {', '.join(graphs)}")
    wanted = [chosen] + [n for n in sizes if n != chosen and n.startswith(chosen)
                         and not n.endswith(".onnx")]
    wanted += [n for n in sizes if "/" not in n and (n.endswith(".json") or n.startswith(
        ("README", "LICENSE", "LICENCE")))]
    total = sum(sizes[n] or 0 for n in wanted)
    target.mkdir(parents=True, exist_ok=True)
    click.echo(f"Target: {target}  (CV model, ONNX)")
    click.echo(f"  ↓ {'Revalidating' if revalidate else 'Downloading'} {len(wanted)} files "
               f"({_fmt_size(total).strip()}) from {repo_id} ...")
    try:
        for n in wanted:
            hf_hub_download(repo_id=repo_id, filename=n, local_dir=str(target))
    except Exception as e:
        raise click.UsageError(f"Download failed: {e}") from None
    if not meta:
        card = info.card_data or {}
        license_ = card.get("license") if hasattr(card, "get") else None
        fields = {"onnx": chosen, "task": info.pipeline_tag, "license": license_,
                  "source": repo_id, "revision": info.sha}
        text = "".join(f"{k} = {json.dumps(v)}\n" for k, v in fields.items() if v)
        shapes = _preprocessor_shapes(target, chosen)
        if shapes:
            text += "\n[tensorrt]\n" + "".join(f'{k} = "{v}"\n' for k, v in shapes.items())
        (target / cv.MODEL_TOML).write_text(
            "# Written by `llmctl download`; edit freely (llmctl update keeps it).\n" + text)
    _write_source(target, repo_id, wanted, fmt="onnx")
    try:
        m = cv.load(target)
        ins, outs = m.io()
        click.echo("  inputs:  " + ", ".join(f"{t.name} {t.datatype}{list(t.shape)}" for t in ins))
        click.echo("  outputs: " + ", ".join(f"{t.name} {t.datatype}{list(t.shape)}" for t in outs))
    except cv.CVError as e:
        click.echo(f"warning: {e}", err=True)


def _preprocessor_shapes(folder: Path, graph: str) -> dict[str, str] | None:
    """TensorRT build shapes for an NCHW graph whose height and width are
    dynamic, at the size its preprocessor_config.json resizes to."""
    try:
        ins, _ = cv.onnx_io(folder / graph)
        pre = json.loads((folder / "preprocessor_config.json").read_text())
    except (cv.CVError, OSError, ValueError):
        return None
    size = pre.get("size") if isinstance(pre, dict) else None
    if not ins or len(ins[0].shape) != 4 or ins[0].shape[1] != 3 or \
            -1 not in ins[0].shape[2:] or not isinstance(size, dict):
        return None
    h, w = size.get("height"), size.get("width")
    if not (isinstance(h, int) and isinstance(w, int)):
        return None
    b = cv.DEFAULT_MAX_BATCH if ins[0].shape[0] == -1 else ins[0].shape[0]
    return {"min": f"1x3x{h}x{w}" if ins[0].shape[0] == -1 else f"{b}x3x{h}x{w}",
            "opt": f"{b}x3x{h}x{w}", "max": f"{b}x3x{h}x{w}"}


def _gguf_kind(name: str) -> str:
    if "mmproj" in name.lower():
        return "mmproj"
    if registry.is_engram_file(name):
        return "engram"
    return "draft" if registry._looks_like_draft(Path(name).stem) else "quant"


def _gguf_files(rfilenames: list[str]) -> dict[str, str]:
    """``{repo path: name it is saved as}`` for the GGUFs llama-server can load.

    Some repos (Unsloth's Inkling 2) put their own layout at the root and the
    layout mainline llama.cpp reads under a ``Mainline_Support/`` folder, as
    ``.gguf_file`` so tools don't mix the two up. Where a repo has such mainline
    copies of a kind (quants, drafters, projectors), only they are offered for
    it, saved as ``.gguf``. imatrix files are never offered."""
    plain = {f: Path(f).name for f in rfilenames if f.endswith(".gguf")}
    mainline = {f: Path(f).name[:-len("_file")] for f in rfilenames
                if f.endswith(".gguf_file") and "mainline" in f.lower()}
    kinds = {_gguf_kind(n) for n in mainline.values()}
    files = {**{f: n for f, n in plain.items() if _gguf_kind(n) not in kinds}, **mainline}
    # Engram tables (Qwen4) keep their own name: `run --engram` finds them.
    files.update({f: Path(f).name for f in rfilenames if registry.is_engram_file(Path(f).name)})
    return {f: n for f, n in files.items() if "imatrix" not in n.lower()}


def _split_sets(names: list[str]) -> dict[str, list[str]]:
    """``{first file: every file of its set}`` for the quants in ``names``; a
    single-file quant is its own set. A set's later files aren't keys."""
    sets: dict[str, list[str]] = {}
    for f in names:
        part = registry.split_part(Path(f).stem)
        if part is None:
            sets[f] = [f]
        elif part[1] == 1:
            base, _, n = part
            rest = [Path(f).with_name(f"{base}-{i:05d}-of-{n:05d}.gguf").as_posix()
                    for i in range(1, n + 1)]
            sets[f] = [x for x in rest if x in names]
    return sets


def _fetch_generation_config(info, repo_id: str, target_dir: Path) -> None:
    """Save the model's recommended sampling beside the GGUF: the
    generation_config.json of the repo it was quantized from (the card's
    ``base_model``), else of this repo. `run` passes it to llama-server."""
    from huggingface_hub import hf_hub_download
    card = getattr(info, "card_data", None)
    base = card.get("base_model") if card is not None else None
    bases = [base] if isinstance(base, str) else list(base or [])
    for repo in [*bases[:1], repo_id]:
        try:
            got = Path(hf_hub_download(repo_id=repo, filename=registry.GENERATION_CONFIG,
                                       local_dir=str(target_dir)))
        except Exception:       # none there, gated, offline: the defaults stand
            continue
        if registry.generation_config(got):
            click.echo(f"  ✓ sampling from {repo}: {registry.sampling_summary(got)}")
        return


# A model folder's subfolder per format: every variant of one model under one
# folder, which is then their group.
_FORMAT_DIRS = {"gguf": "gguf", "checkpoint": "checkpoint", "cv": "cv"}


# A bundle's or an import's format → the subfolder it goes to.
_FORMAT_KIND = {"gguf": "gguf", "hf": "checkpoint", "cv": "cv"}


def _check_into(into: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", into):
        raise click.BadParameter("a model folder's name: letters, digits, '.', '_', '-'",
                                 param_hint="--into")


def _holds_format(folder: Path, kind: str) -> bool:
    """``folder`` has a model of this format right in it, not in a subfolder."""
    if kind == "gguf":
        return any(folder.glob("*.gguf"))
    checkpoint = backends.is_diffusers_dir(folder) or backends.is_hf_model_dir(folder)
    return checkpoint if kind == "checkpoint" else not checkpoint and cv.is_cv_dir(folder)


def _download_dir(repo_id: str, subdir: str | None, into: str | None, kind: str) -> Path:
    """Where a download goes: ``--subdir`` as given, else the format's subfolder
    of the model folder (``--into``, or the repo's name).

    Without either flag a model already lying right in its folder (the layout
    before 1.51) keeps it: a new quant belongs beside the projector and drafter
    it shares. So does a download of that time that was interrupted."""
    if subdir:
        return MODELS_DIR / subdir
    folder = MODELS_DIR / (into or _derive_subdir(repo_id))
    sub = folder / _FORMAT_DIRS[kind]
    if into or not folder.is_dir():
        return sub
    flat = _holds_format(folder, kind)
    if flat and _read_source(folder).get("repo_id") == repo_id:
        return folder
    if sub.is_dir():
        return sub
    unfinished = (folder / ".cache" / "huggingface").is_dir() and not any(
        _holds_format(folder, k) for k in _FORMAT_DIRS)
    return folder if flat or unfinished else sub


def _run_download(repo_id: str, filename: str | None, no_mmproj: bool,
                  no_draft: bool, subdir: str | None, *, revalidate: bool = False,
                  target_dir: Path | None = None, hf: bool = False,
                  into: str | None = None) -> Path:
    """Shared core for `download` (revalidate=False) and `update` (=True).

    Repos holding GGUFs go through the quant picker; anything else (or
    ``hf=True``) is snapshotted whole as a vllm checkpoint.

    With ``revalidate`` the "already present" short-circuit is skipped and every
    selected file is re-checked against the remote (``hf_hub_download`` only
    re-pulls blobs whose commit/etag changed).
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as e:
        raise click.UsageError(
            "huggingface_hub not installed. Re-run ./install.sh to pick up new deps."
        ) from e

    api = HfApi()
    try:
        info = api.model_info(repo_id, files_metadata=True)
    except Exception as e:
        raise click.UsageError(f"Failed to fetch repo info for '{repo_id}': {e}") from e

    local_names = _gguf_files([s.rfilename for s in info.siblings])
    siblings = {s.rfilename: s for s in info.siblings if s.rfilename in local_names}
    names = [s.rfilename for s in info.siblings]
    if not hf and not siblings and any(n.endswith(".onnx") for n in names) and \
            not any(n.endswith(_HF_WEIGHT_SUFFIXES) for n in names):
        target_dir = target_dir or _download_dir(repo_id, subdir, into, "cv")
        _download_onnx(repo_id, info, target_dir, filename, revalidate=revalidate)
        return target_dir
    if hf or not siblings:
        if filename:
            raise click.UsageError("--file only applies to GGUF repos; a Hugging "
                                   "Face checkpoint is downloaded whole.")
        if not siblings:
            click.echo(f"No .gguf files in {repo_id} — treating it as a Hugging "
                       "Face checkpoint for vllm.")
        target_dir = target_dir or _download_dir(repo_id, subdir, into, "checkpoint")
        _snapshot_hf(repo_id, info, target_dir, revalidate=revalidate)
        return target_dir

    mmproj_names = sorted(f for f in siblings if _gguf_kind(local_names[f]) == "mmproj")
    # Drafters may live in an MTP/ subdir (rfilename keeps the path), so match
    # on the local name, not the full rfilename.
    draft_names = sorted(f for f in siblings if _gguf_kind(local_names[f]) == "draft")
    engram_names = sorted(f for f in siblings if _gguf_kind(local_names[f]) == "engram")
    companions = set(mmproj_names) | set(draft_names) | set(engram_names)
    sets = _split_sets(sorted(f for f in siblings if f not in companions))
    quant_names = sorted(sets)

    def set_size(name: str) -> int | None:
        sizes = [getattr(siblings[f], "size", None) for f in sets.get(name, [name])]
        return sum(sizes) if all(x is not None for x in sizes) else None

    def set_title(name: str) -> str:
        files = sets.get(name, [name])
        label = local_names[name]
        if len(files) > 1:
            label = f"{registry.split_part(Path(label).stem)[0]}  ({len(files)} files)"
        return f"{_fmt_size(set_size(name))}  {label}"
    if not quant_names:
        raise click.UsageError(f"No quant .gguf files (non-mmproj) found in {repo_id}.")

    if filename is None:
        try:
            import questionary
        except ImportError as e:
            raise click.UsageError(
                "questionary not installed. Re-run ./install.sh, or pass --file <name>."
            ) from e
        choices = [questionary.Choice(title=set_title(name), value=name)
                   for name in quant_names]
        selected = questionary.select(
            f"Select a quant from {repo_id}:",
            choices=choices,
            use_shortcuts=False,
        ).ask()
        if selected is None:
            raise click.Abort()
    else:
        # The repo path, or the name the file is saved as.
        by_local = {v: k for k, v in local_names.items()}
        if filename not in siblings and filename not in by_local:
            # A quant's name alone (UD-IQ4_XS), when it picks out one quant.
            hits = [q for q in quant_names if re.search(
                rf"(^|[-_/.]){re.escape(filename.lower())}([-_/.]|$)", q.lower())]
            if len(hits) == 1:
                filename = hits[0]
        if filename not in siblings and filename not in by_local:
            raise click.UsageError(
                f"'{filename}' not found in {repo_id}. Available .gguf files:\n  "
                + "\n  ".join(sorted(local_names.values()))
            )
        selected = filename if filename in siblings else by_local[filename]
        # Any file of a split set means the set.
        selected = next((first for first, files in sets.items() if selected in files),
                        selected)

    # `--file <mmproj> --subdir <folder>` fetches only a vision projector into
    # an existing model folder (e.g. a base model's mmproj for a fine-tune whose
    # GGUF repo ships none): no companion prompts, and the folder keeps
    # recording the repo its quant came from.
    companion_only = selected in mmproj_names or selected in engram_names
    if companion_only:
        no_mmproj = no_draft = True

    chosen_mmproj: str | None = None
    if mmproj_names and not no_mmproj:
        if len(mmproj_names) == 1:
            chosen_mmproj = mmproj_names[0]
        else:
            try:
                import questionary
                mm_choices = [
                    questionary.Choice(
                        title=f"{_fmt_size(getattr(siblings[name], 'size', None))}  "
                              f"{local_names[name]}",
                        value=name,
                    )
                    for name in mmproj_names
                ] + [questionary.Choice(title="(skip)", value=None)]
                chosen_mmproj = questionary.select(
                    "Select vision projector (mmproj):",
                    choices=mm_choices,
                    use_shortcuts=False,
                ).ask()
            except ImportError:
                chosen_mmproj = mmproj_names[0]

    chosen_draft: str | None = None
    if draft_names and not no_draft:
        if len(draft_names) == 1:
            chosen_draft = draft_names[0]
        else:
            try:
                import questionary
                d_choices = [
                    questionary.Choice(
                        title=f"{_fmt_size(getattr(siblings[name], 'size', None))}  "
                              f"{local_names[name]}",
                        value=name,
                    )
                    for name in draft_names
                ] + [questionary.Choice(title="(skip)", value=None)]
                chosen_draft = questionary.select(
                    "Select speculative/MTP drafter:",
                    choices=d_choices,
                    use_shortcuts=False,
                ).ask()
            except ImportError:
                chosen_draft = draft_names[0]

    if target_dir is None:
        target_dir = _download_dir(repo_id, subdir, into, "gguf")
    target_dir.mkdir(parents=True, exist_ok=True)
    click.echo(f"Target: {target_dir}")

    to_download = list(sets.get(selected, [selected]))
    to_download += [chosen_mmproj] if chosen_mmproj else []
    to_download += [chosen_draft] if chosen_draft else []
    for f in to_download:
        # Flatten any repo subdir (e.g. MTP/foo.gguf) so companions land beside
        # the base model where discovery's sibling-attach logic finds them, and
        # name a mainline `.gguf_file` back to `.gguf`.
        dest = target_dir / local_names[f]
        before = dest.stat().st_size if dest.exists() else None
        if before and not revalidate:
            click.echo(f"  ✓ already present: {dest.name}")
            continue
        verb = "checking" if revalidate else "downloading"
        click.echo(f"  ↓ {verb} {f} ({_fmt_size(getattr(siblings[f], 'size', None))}) ...")
        # Put a moved file back where hf_hub_download keeps it, so a recheck
        # compares it with the remote instead of pulling it again.
        at = target_dir / f
        if before and at != dest:
            at.parent.mkdir(parents=True, exist_ok=True)
            dest.replace(at)
        local = Path(hf_hub_download(
            repo_id=repo_id,
            filename=f,
            local_dir=str(target_dir),
        ))
        if local != dest:
            local.replace(dest)
            with contextlib.suppress(OSError):
                local.parent.rmdir()  # drop the now-empty subdir if any
        # Size is a cheap staleness proxy: a requant almost always changes it.
        after = dest.stat().st_size
        status = ("downloaded" if before is None
                  else "updated" if after != before else "up to date")
        click.echo(f"    {status}: {dest.name}")

    if not (companion_only and _read_source(target_dir).get("repo_id") not in (None, repo_id)):
        _write_source(target_dir, repo_id, to_download)
        _fetch_generation_config(info, repo_id, target_dir)

    click.echo(f"\nFiles now in {target_dir}:")
    for p in sorted(target_dir.iterdir()):
        if p.is_file() and p.name not in (_SOURCE_FILE, labels_mod.FILE):
            click.echo(f"  {p.name}  ({_fmt_size(p.stat().st_size)})")
    return target_dir


@cli.command()
@click.argument("repo_id")
@click.option("--file", "filename", default=None,
              help="Skip the interactive picker and download this exact file (a GGUF "
                   "quant, or an ONNX graph's path in the repo).")
@click.option("--no-mmproj", is_flag=True,
              help="Don't download the vision projector (mmproj) alongside the quant.")
@click.option("--no-draft", is_flag=True,
              help="Don't download the speculative/MTP drafter alongside the quant.")
@click.option("--subdir", default=None,
              help=f"Put the files right in this folder under {MODELS_DIR} (default: a "
                   "folder named after the repo, with a subfolder for the format).")
@click.option("--hf", is_flag=True,
              help="Fetch the repo as a Hugging Face checkpoint for vllm "
                   "(safetensors + config) even if it also has GGUFs. "
                   "Repos without GGUFs are snapshotted this way automatically.")
@click.option("--label", "with_labels", multiple=True, metavar="LABEL",
              help="Give the model this label besides the detected ones, without the "
                   "checklist (repeatable).")
@click.option("--into", "into", default=None, metavar="MODEL-FOLDER",
              help="The model folder, instead of one named after the repo. The files go "
                   "to its subfolder for their format: gguf/, checkpoint/ (vllm, decider, "
                   "diffusers) or cv/. Every variant in one model folder shares its "
                   "group, e.g. --into inkling-2-mini.")
def download(repo_id: str, filename: str | None, no_mmproj: bool, no_draft: bool,
             subdir: str | None, hf: bool, with_labels: tuple[str, ...],
             into: str | None) -> None:
    """Download a model from a Hugging Face REPO_ID into MODELS_DIR.

    GGUF repos: pick a quant (served by llama-server).
    Checkpoint repos (safetensors): snapshot the whole repo (served by vllm).
    ONNX repos (e.g. onnx-community's): pick one graph, a CV model (served by
    ONNX Runtime, or Triton with `run --backend triton`).

    The files go to a folder named after the repo, in a subfolder for their
    format: gguf/, checkpoint/ or cv/. A model that already lies right in its
    folder stays there, and new files of that format join it.

    Examples:

      llmctl download unsloth/gemma-4-E4B-it-GGUF

      llmctl download Qwen/Qwen3-8B            # → vllm

      # a base model's vision projector into a fine-tune's folder
      llmctl download unsloth/Qwen3.5-4B-GGUF --file mmproj-F16.gguf --subdir h2o-lightning-4b

    Records the source repo so `llmctl update` can re-check it later. A new
    model's labels (chat, vision, ...; `llmctl label`) are then ticked in a
    checklist, the detected ones already ticked; --label, or no terminal,
    skips it.
    """
    _require_online("download")
    extra = [labels_mod.check_name(x) for x in with_labels]
    if into is not None:
        if subdir:
            raise click.UsageError("--into and --subdir both pick the folder; use one.")
        _check_into(into)
    folder = _run_download(repo_id, filename, no_mmproj, no_draft, subdir, hf=hf, into=into)
    _label_download(folder, extra)


def _label_download(folder: Path, extra: list[str]) -> None:
    """Labels for what a download brought: the checklist once per folder
    (skipped when its labels were already set), or ``extra`` on top of the
    detected ones."""
    specs = discover_models()
    here = {k: s for k, s in specs.items()
            if s.model_path == folder or s.model_path.parent == folder}
    if not here:
        return
    key, spec = next(iter(here.items()))
    if extra:
        for s in {labels_mod.sidecar(s.model_path): s for s in here.values()}.values():
            labels_mod.set_labels(s, [*labels_mod.of_spec(s), *extra])
    elif labels_mod.edits(spec.model_path) is None and _interactive():
        picked = _ask_labels(f"Labels for {', '.join(here)}:", labels_mod.of_spec(spec),
                             labels_mod.detect_spec(spec), _in_use(specs))
        if picked is None:
            click.echo("Labels left as detected.")
        else:
            labels_mod.set_labels(spec, picked)
    for k, s in here.items():
        click.echo(f"Labels of {k}: {', '.join(labels_mod.of_spec(s)) or '(none)'}")


def _resolve_update_target(target: str | None) -> tuple[str, Path | None, str | None]:
    """Resolve an `update` TARGET to (repo_id, model_folder, known_filename);
    no folder for a repo that isn't on disk yet.

    TARGET may be a model key (repo read from its provenance sidecar), a repo id
    (owner/name), or None (pick from models that have a recorded source).
    """
    specs = discover_models()
    updatable: dict[str, tuple[str, Path, str | None]] = {}
    installed: set[str] = set()
    for key, spec in specs.items():
        # GGUF: the folder holding the file. vllm: the checkpoint dir itself,
        # which is re-snapshotted whole (no single file to name).
        folder = spec.model_path if spec.model_path.is_dir() else spec.model_path.parent
        if _read_source(folder).get("source") == "install":
            installed.add(key)
            continue
        repo = _read_source(folder).get("repo_id")
        if repo:
            known = None if spec.model_path.is_dir() else spec.model_path.name
            updatable[key] = (repo, folder, known)

    if target is None:
        if not updatable:
            raise click.UsageError(
                "No downloaded model has a recorded source repo (provenance is "
                "written on new downloads). Run `llmctl update <repo_id>` instead.")
        key = _pick_model_interactively({k: specs[k] for k in updatable})
        return updatable[key]
    if target in updatable:
        return updatable[target]
    if target in installed:
        raise click.UsageError(
            f"'{target}' was installed from a bundle; there's no repo to re-check. "
            "Install the new version side by side (`llmctl install <bundle> --name …`).")
    if target in specs:
        raise click.UsageError(
            f"No source repo recorded for '{target}' (downloaded before provenance "
            f"tracking, or placed manually). Run `llmctl update <repo_id>` to point "
            f"at its Hugging Face repo.")
    if "/" in target:
        # Where this repo was downloaded to, else where a download would go.
        folder = MODELS_DIR / _derive_subdir(target)
        for d in (folder, *(folder / sub for sub in _FORMAT_DIRS.values())):
            if _read_source(d).get("repo_id") == target:
                return target, d, None
        return target, None, None
    raise click.BadArgumentUsage(
        f"'{target}' is not a known model key or a repo id (owner/name).")


@cli.command()
@click.argument("target", required=False)
@click.option("--file", "filename", default=None,
              help="Revalidate this exact file instead of the picker / recorded quant.")
@click.option("--no-mmproj", is_flag=True, help="Skip the vision projector (mmproj).")
@click.option("--no-draft", is_flag=True, help="Skip the speculative/MTP drafter.")
def update(target: str | None, filename: str | None, no_mmproj: bool,
           no_draft: bool) -> None:
    """Re-check a downloaded model's HF repo and pull any changed/added files.

    TARGET is a model key (uses the repo recorded at download time) or a repo id
    (owner/name). With no TARGET, pick from models that have a recorded source.
    Re-validates against the remote and re-downloads only what changed — handy
    when a repo fixes a quant or adds an `mtp-` drafter after you first pulled.
    """
    _require_online("update")
    repo_id, target_dir, known_file = _resolve_update_target(target)
    if filename is None:
        filename = known_file  # may be None for a repo-id target → show picker
    click.echo(f"Updating from {repo_id}")
    hf = target_dir is not None and _read_source(target_dir).get("format") == "hf"
    _run_download(repo_id, filename, no_mmproj, no_draft, subdir=None,
                  revalidate=True, target_dir=target_dir, hf=hf)


# ------------------------------------------------------------- apply --

def _key(model: str, specs: dict) -> str | None:
    """A model name as a key: the key itself, or a directory model's name
    before 1.24 (said once on stderr)."""
    key, note = registry.resolve_key(model, specs)
    if note:
        click.echo(note, err=True)
    return key


def _model_key(model: str, specs: dict) -> str | None:
    """A serving file's ``model``: a model key, or a model folder under
    MODELS_DIR (its top folder, or the folder holding the files) when it
    holds exactly one model."""
    key = _key(model, specs)
    if key is not None:
        return key
    base = MODELS_DIR.resolve()

    def folders(s) -> set[str]:
        own = s.model_path if s.model_path.is_dir() else s.model_path.parent
        names = {own.name}
        try:
            names.add(own.resolve().relative_to(base).parts[0])
        except (ValueError, IndexError):
            pass
        return names
    hits = [k for k, s in specs.items() if model in folders(s)]
    return hits[0] if len(hits) == 1 else None


def _same_runtime(recorded: dict | None, desired: dict) -> bool:
    host = {"kind": containers.HOST, "gpus": "all"}

    def asked(rt: dict | None) -> dict:
        rt = dict(proc.chosen_runtime(rt) or host)
        choice = rt.pop("gpu_choice", None)
        return {**rt, "gpus": choice} if choice else rt     # not the cards it came to
    return asked(recorded) == asked(desired)


def _plan_apply(entries: list, prune: bool) -> tuple[list, list[str]]:
    """What `apply` would do: one Action per entry (plus stops with --prune)."""
    from llm_runner import apply as apply_mod
    specs = discover_models()
    problems: list[str] = []
    live = proc.list_running()
    running = {p.name: p for p in live if p.backend in backends.BACKENDS}
    proxies = {p.name: p for p in live if p.backend in backends.PROXIES}
    autostart = {s.name: s for s in proc.autostart_list()}
    wanted = {e.name for e in entries}
    actions: list = []
    stopping = set(running) - wanted if prune else set()
    for e in entries:
        key = _model_key(e.model, specs)
        if key is None:
            problems.append(f"{e.where}: models.{e.name}.model {e.model!r} is not a model "
                            f"key or folder under {MODELS_DIR}")
            continue
        argv = e.run_argv(key)
        try:
            ctx = run.make_context("run", list(argv))
            backend = ctx.params["backend"]
            if backend == "auto":
                backend = specs[key].backend
            desired_rt = _resolve_runtime(backend, ctx.params["runtime_kind"],
                                          ctx.params["image"], ctx.params["allow_tag"],
                                          ctx.params["gpu"], ctx.params["dns"])
        except click.ClickException as err:
            problems.append(f"{e.where}: models.{e.name}: {err.format_message()}")
            continue
        desired = [key, *_run_option_args(ctx)]
        rec, spec = running.get(e.name), autostart.get(e.name)
        if rec is None:
            action, why = "start", "not running"
        elif spec is None:
            action, why = "restart", "running without a launch record"
        elif spec.port != e.port or rec.port != e.port:
            action, why = "restart", f"port {rec.port} -> {e.port}"
        elif apply_mod.without_owner(spec.run_args) != apply_mod.without_owner(desired):
            action, why = "restart", apply_mod.diff_args(spec.run_args, desired)
        elif not _same_runtime(rec.runtime, desired_rt):
            action, why = "restart", "runtime or image changed"
        else:
            action, why = "unchanged", ""
        if action != "unchanged":
            other = next((p for p in running.values() if p.port == e.port
                          and p.name != e.name and p.name not in stopping), None)
            if other is not None:
                problems.append(f"{e.where}: port {e.port} is in use by running model "
                                f"{other.name!r} (stop it, or apply with --prune)")
                continue
        actions.append(apply_mod.Action(e.name, action, e.port, why, argv))
        for kind in e.endpoints:
            if backend not in backends.PROXIES[kind].engines:
                problems.append(f"{e.where}: models.{e.name}.{kind} needs a "
                                f"{_engines_of(kind)} model, not {backend}")
                continue
            actions.append(_plan_endpoint(e, kind, action, proxies, live, stopping, problems))
    for name in sorted(stopping):
        actions.append(apply_mod.Action(name, "stop", running[name].port,
                                        "not in the serving files (--prune)"))
        for d in _proxy_attached_to(running[name].port):
            actions.append(apply_mod.Action(d.name, "stop", d.port,
                                            f"its model {name} is pruned"))
    return actions, problems


def _plan_endpoint(e, kind: str, model_action: str, proxies: dict, live: list,
                   stopping: set, problems: list[str]):
    """The action for entry ``e``'s ``decide:`` or ``ocr:`` endpoint, which
    follows its model."""
    from llm_runner import apply as apply_mod
    name, port = e.endpoint_name(kind), e.endpoints[kind]["port"]
    rec = proxies.get(name)
    if rec is None:
        action, why = "start", "not running"
    elif model_action != "unchanged":
        action, why = "restart", f"{e.name}: {model_action}"
    elif rec.port != port:
        action, why = "restart", f"port {rec.port} -> {port}"
    elif why := apply_mod.endpoint_differs(e.endpoints[kind], rec.cmd, e.port):
        action = "restart"
    else:
        action, why = "unchanged", ""
    if action != "unchanged":
        other = next((p for p in live if p.port == port and p.name != name
                      and p.name not in stopping), None)
        if other is not None:
            problems.append(f"{e.where}: models.{e.name}.{kind} port {port} is in use by "
                            f"{other.name!r}")
    return apply_mod.Action(name, action, port, why, e.endpoint_argv(kind), kind=kind)


@cli.command("apply")
@click.argument("files", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, default=False,
              help="Show what would start, restart and stop; change nothing.")
@click.option("--prune", is_flag=True, default=False,
              help="Also stop running models that no file lists.")
@click.option("--wait/--no-wait", "wait", default=True, show_default=True,
              help="Wait for each started model to answer /health before the next.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print one JSON result on stdout; progress goes to stderr.")
def apply_cmd(files: tuple[Path, ...], dry_run: bool, prune: bool, wait: bool,
              as_json: bool) -> None:
    """Make the running models match serving FILES (YAML).

    Each entry under `models:` is started as `llmctl run` would start it. An
    entry already running with the same arguments is left alone; a changed one
    is restarted; a missing one is started. Nothing else is stopped unless
    --prune. Several files merge (a bundle's fragment plus a host file). See
    the README for the keys.

    \b
    Exit codes: 0 done (or nothing to do), 3 invalid files, 1 a start failed.
    """
    from llm_runner import apply as apply_mod
    try:
        entries = apply_mod.load(list(files))
        actions, problems = _plan_apply(entries, prune)
        if problems:
            raise apply_mod.ApplyError(problems)
    except apply_mod.ApplyError as e:
        if as_json:
            click.echo(json.dumps({"ok": False, "error": "invalid", "problems": e.problems},
                                  indent=2))
        else:
            for p in e.problems:
                click.echo(f"error: {p}", err=True)
        sys.exit(e.exit_code)

    say = (lambda m: click.echo(m, err=True)) if as_json else click.echo
    for a in actions:
        say(f"{a.action:<10} {a.name:<28} port {a.port}" + (f"  ({a.reason})" if a.reason else ""))
    failed = False
    if not dry_run:
        out = sys.stderr if as_json else sys.stdout
        for a in [a for a in actions if a.action in ("stop", "restart")]:
            # A restart is planned: held, so callers get 503 (not 404) until
            # the new instance is up, and kept in autostart meanwhile.
            planned = a.action == "restart"
            if planned and (old := proc.find(a.name)) is not None:
                proc.hold(a.name, f"llmctl apply: {a.reason}", group=old.group)
            rec = proc.stop(a.name, keep_autostart=planned)
            if rec is not None:
                proc.record_event(a.name, "stopped", f"by apply, {a.action}: {a.reason}; "
                                  f"pid {rec.pid}", pid=rec.pid, port=rec.port, by="apply",
                                  reason=f"{a.action}: {a.reason}")
        for a in [a for a in actions if a.action in ("start", "restart")]:
            say(f"\n==> {shlex.join(a.command)}")
            if a.kind in backends.PROXIES and any(
                    m.name == a.name.removesuffix(backends.PROXIES[a.kind].suffix)
                    and m.action == "error" for m in actions):
                a.action, a.reason, failed = "error", "its model did not start", True
                say(f"error: {a.name}: {a.reason}")
                continue
            cmd, prog = (run, "llmctl run") if a.kind == "run" else \
                (ENDPOINT_STARTS[a.kind], f"llmctl {a.kind} start")
            # An endpoint the file asks for is started by its own action below.
            pinned = any(m.kind != "run" and m.name == a.name + backends.PROXIES[m.kind].suffix
                         for m in actions)
            try:
                with contextlib.redirect_stdout(out):
                    cmd.main(args=[*a.argv, "--wait" if wait else "--no-wait"],
                             prog_name=prog, standalone_mode=False,
                             obj={"by": "apply", "reason": f"{a.action}: {a.reason}",
                                  "endpoint": not pinned})
            except SystemExit as ex:
                if ex.code:
                    a.action, a.reason, failed = "error", "did not become healthy", True
            except click.ClickException as ex:
                a.action, a.reason, failed = "error", ex.format_message(), True
            except Exception as ex:          # one bad entry never stops the rest
                a.action, a.reason, failed = "error", str(ex), True
            finally:
                proc.release(a.name)
            if a.action == "error":
                say(f"error: {a.name}: {a.reason}")
    if as_json:
        click.echo(json.dumps({"ok": not failed, "dry_run": dry_run,
                               "actions": [a.to_json() for a in actions]}, indent=2))
    elif not dry_run:
        changed = sum(a.action in ("start", "restart", "stop") for a in actions)
        click.echo(f"\n{changed} change(s), {sum(a.action == 'unchanged' for a in actions)} "
                   "unchanged" + (", with errors" if failed else "") + ".")
    if failed:
        sys.exit(1)


# ------------------------------------------------------------ bundles --

def _bundle_fail(e: bundle.BundleError, as_json: bool) -> None:
    """Report a bundle error and exit with its documented code."""
    if as_json:
        click.echo(json.dumps(e.to_json(), indent=2))
    else:
        click.echo(f"error: {e}", err=True)
        for m in e.details.get("mismatches", []):
            what = ("missing" if m.get("missing") else
                    f"size {m['actual_size']} != {m['expected_size']}" if "actual_size" in m
                    else f"sha256 {m.get('actual')} != {m['expected']}")
            click.echo(f"  {m['path']}: {what}", err=True)
    sys.exit(e.exit_code)


def _progress(as_json: bool):
    """Progress on stderr: big files by name, the rest every few seconds."""
    last = [0.0]

    def show(i: int, n: int, f) -> None:
        big = getattr(f, "size", 0) >= 256 << 20
        if big or time.time() - last[0] >= 5 or i == n - 1:
            last[0] = time.time()
            click.echo(f"  [{i + 1}/{n}] {getattr(f, 'path', f)}", err=True)
    return show if sys.stderr.isatty() or as_json else None


def _expected_cache_rule(caches: list[dict]) -> str:
    """The rule a vllm start with today's config would match, for the report."""
    rt = containers.runtime_from_config(VLLM, config_mod.load())
    docker = rt["kind"] == containers.DOCKER
    digest = containers.pinned_digest(rt.get("image") or "") if docker else None
    ver = None if docker else containers.engine_version(VLLM)
    _, rule = containers.match_cache(caches, kind="vllm", digest=digest, engine_ver=ver,
                                     arch=containers.gpu_arch(0))
    return rule


@cli.command("setup")
@click.argument("backend", required=False,
                type=click.Choice(list(engines_mod.SETUP_BACKENDS)))
@click.option("--runtime", "runtime_kind", type=click.Choice([containers.HOST, containers.DOCKER]),
              default=None, help="docker: the backend's container image instead of a host "
                                 "install (triton is always docker).")
@click.option("--upgrade", is_flag=True,
              help="Install the tested version over another one (or reinstall it).")
@click.option("--cpu", is_flag=True, help="onnx: the CPU build even on a GPU host.")
@click.option("--index-url", default=None, metavar="URL",
              help="onnx on a Jetson: the index with the onnxruntime-gpu wheel for its "
                   "JetPack (third-party; PyPI's build is CPU only there).")
@click.option("--find-links", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=None, help="Install from wheels in this folder, offline.")
@click.option("--archive", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Load the image from this archive (`llmctl images save`) "
                                 "instead of pulling it.")
@click.option("--dir", "into", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="strata: unpack the release under this folder (default "
                   "~/.local/share/llm-runner/strata; remembered).")
@click.option("--dry-run", is_flag=True, help="Show the plan and stop.")
@click.option("--yes", "-y", is_flag=True, help="Don't ask before running it.")
def setup_cmd(backend: str | None, runtime_kind: str | None, upgrade: bool, cpu: bool,
              index_url: str | None, find_links: Path | None, archive: Path | None,
              into: Path | None, dry_run: bool, yes: bool) -> None:
    """Show what each backend has on this host, or install what BACKEND needs.

    With no BACKEND: one row per backend, with the version found and the one
    this llmctl was tested with. With one, a plan to get it there, run after
    you confirm:

    \b
      vllm, sglang   a uv tool at the tested version (engines.json)
      omni, onnx     a venv under ~/.venvs (onnx: the GPU build when this
                     host has an NVIDIA GPU, else CPU)
      triton         the image pinned in images.json (NGC's iGPU build on
                     a Jetson), pulled by digest or loaded with --archive
      --runtime docker  the same for vllm, sglang and llama, and their
                     runtime setting
      strata         the release pinned in engines.json (JetBrains' fork),
                     its archives checked against their SHA-256 and
                     unpacked under --dir
      llama, decider checked only: build or clone them (README, Install)

    On a Jetson Orin with JetPack 6, vllm and omni take the versions tested
    there and NVIDIA's CUDA 13 libraries, and vllm's image is built on the spot.
    Nothing outside your home changes, and a GPU check runs at the end.

    A different installed version is left alone unless --upgrade.
    """
    from llm_runner import images
    cfg = config_mod.load()
    if backend is None:
        rows = engines_mod.status(proc.STATE_DIR, cfg)
        click.echo(f"{'BACKEND':<8} {'STATE':<9} {'VERSION':<20} {'TESTED':<8} WHERE")
        for r in rows:
            click.echo(f"{r.backend:<8} {r.state:<9} {(r.version or '-'):<20} "
                       f"{(r.tested or '-'):<8} {r.where or '-'}"
                       + (f"   [{r.note}]" if r.note else ""))
        return
    docker = backend == TRITON or runtime_kind == containers.DOCKER
    if runtime_kind == containers.HOST and backend == TRITON:
        raise click.UsageError("triton runs in a container only.")
    if docker and backend not in containers.CONTAINER_BACKENDS:
        raise click.UsageError(f"{backend} has no container image.")
    if backend in (LLAMA, DECIDER) and not docker:
        row = next(r for r in engines_mod.status(proc.STATE_DIR, cfg) if r.backend == backend)
        click.echo(f"{backend}: {row.state}" + (f" at {row.where}" if row.where else "")
                   + (f" ({row.version})" if row.version else ""))
        click.echo("llmctl doesn't install it: " + (
            "build llama.cpp (README, Install step 2), or `llmctl setup llama "
            "--runtime docker` for its image." if backend == LLAMA else
            "clone and set up decider (README, Install step 4)."))
        return
    if into is not None and backend != STRATA:
        raise click.UsageError("--dir is for strata.")
    if (find_links or archive) is None and not dry_run:
        _require_online("setup")
    if backend == STRATA and into is not None and not dry_run:
        config_mod.set_path_setting("strata_home", into)
    try:
        steps = (engines_mod.plan_release(backend, upgrade=upgrade, find_links=find_links,
                                          into=into) if backend == STRATA else
                 engines_mod.plan_image(backend, proc.STATE_DIR, cfg, archive=archive,
                                        set_runtime=backend != TRITON,
                                        upgrade=upgrade) if docker else
                 engines_mod.plan_engine(backend, upgrade=upgrade, cpu=cpu,
                                         index_url=index_url, find_links=find_links))
    except engines_mod.SetupError as e:
        raise click.UsageError(str(e)) from None
    if backend == ONNX and backends.is_jetson() and not index_url and not cpu and not docker:
        click.echo("note: on a Jetson PyPI's onnxruntime is CPU only. For CUDA, pass "
                   "--index-url with the index that has the onnxruntime-gpu wheel for this "
                   "JetPack (a third-party index).", err=True)
    if not steps:
        click.echo(f"{backend}: already set up; nothing to do.")
        return
    click.echo(f"To set up {backend}:")
    for n, s in enumerate(steps, 1):
        click.echo(f"  {n}. {s.what}")
        if s.argv:
            click.echo(f"     $ {shlex.join(s.argv)}")
    if dry_run:
        return
    if not yes and not click.confirm("Run it?", default=True):
        raise click.Abort()
    for s in steps:
        click.echo(f"==> {s.what}")
        if s.argv:
            if subprocess.run(s.argv).returncode != 0:
                raise click.ClickException(f"failed: {shlex.join(s.argv)}")
        elif s.archive is not None:
            try:
                result = images.load(s.archive, proc.STATE_DIR)
            except (bundle.BundleError, images.BadArchive) as e:
                raise click.ClickException(str(e)) from None
            click.echo(f"loaded {result.get('ref')} as {result.get('image_id', '')[:19]}")
        elif s.call is not None:
            try:
                s.call()
            except engines_mod.SetupError as e:
                raise click.ClickException(str(e)) from None
        elif s.config:
            runtimes = dict(config_mod.load().get("runtime") or {})
            runtimes.update(s.config["runtime"])
            config_mod.update(runtime=runtimes)
    _setup_verify(backend, docker)


def _setup_verify(backend: str, docker: bool) -> None:
    """After a setup: the backend's status row, and for onnx what ONNX
    Runtime can run on."""
    cfg = config_mod.load()
    row = (engines_mod.image_status(backend, proc.STATE_DIR,
                                    containers.runtime_from_config(backend, cfg))
           if docker else next(r for r in engines_mod.status(proc.STATE_DIR, cfg)
                               if r.backend == backend))
    click.echo(f"{backend}: {row.state}" + (f", {row.version}" if row.version else "")
               + (f" at {row.where}" if row.where else ""))
    if backend == ONNX and not docker and row.where:
        version, providers = engines_mod.check_onnx(row.where)
        if version is None:
            raise click.ClickException(f"{row.where} can't import onnxruntime and numpy.")
        click.echo(f"onnxruntime {version}: {', '.join(providers)}")
        if "CUDAExecutionProvider" not in providers and engines_mod.backends_gpu():
            click.echo("warning: this host has a GPU, but ONNX Runtime will run on CPU.",
                       err=True)
    if row.state not in ("ok", "found"):
        raise click.ClickException(f"{backend} is still {row.state}.")
    if "orin" in (engines_mod.pins().get(backend) or {}) and backends.is_orin_jetpack6():
        configured = containers.runtime_from_config(backend, cfg)
        try:
            ran = engines_mod.check_gpu(backend, proc.STATE_DIR,
                                        image=configured.get("image") if docker else None)
        except engines_mod.SetupError as e:
            raise click.ClickException(str(e)) from None
        click.echo(f"GPU check passed: {ran}")


def _card_front_matter(folder: Path) -> tuple[Path | None, dict]:
    """A model card's YAML front matter (``license``, ``base_model``,
    ``model_version``, ...) from the first ``*.md`` in ``folder`` that has one."""
    import yaml
    for card in sorted(folder.glob("*.md")):
        try:
            text = card.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        m = re.match(r"---\s*\n(.*?)\n---\s*(\n|$)", text, re.S)
        if not m:
            continue
        try:
            data = yaml.safe_load(m.group(1))
        except yaml.YAMLError:
            continue
        if isinstance(data, dict):
            return card, data
    return None, {}


def _import_plan(source: Path, name: str, onnx: Path | None) -> tuple[str, dict[str, Path]]:
    """``(format, {path in the new folder: source file})`` for ``import``."""
    if source.suffix == ".onnx" or onnx is not None or \
            (source.is_dir() and cv.is_cv_dir(source) and not backends.is_hf_model_dir(source)):
        return "cv", cv.import_files(source, onnx)
    if source.is_file() and source.suffix == ".gguf":
        # Named after the import, so its key is NAME; mmproj files come along.
        files = {f"{name}.gguf": source}
        for p in sorted(source.parent.glob("*.gguf")):
            if "mmproj" in p.name.lower():
                files[p.name] = p
        return "gguf", files
    if source.is_dir() and (backends.is_hf_model_dir(source) or
                            backends.is_diffusers_dir(source)):
        files = {str(p.relative_to(source)): p for p in sorted(source.rglob("*"))
                 if p.is_file() and not any(part.startswith(".")
                                            for part in p.relative_to(source).parts)}
        return "hf", files
    raise click.UsageError(
        f"{source} is not a model llmctl serves: an ONNX graph (a CV model folder or "
        "an .onnx file), a GGUF file, or a checkpoint or diffusers folder.")


@cli.command("import")
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("--name", default=None,
              help="Folder and key under MODELS_DIR (default: SOURCE's name). Keep "
                   "versions side by side, e.g. --name ext1-1.1.0.")
@click.option("--license", "license_", default=None,
              help="SPDX id of the weights' licence, or 'other'. Required unless a "
                   "model card in SOURCE states one.")
@click.option("--version", "version", default=None,
              help="Release version (CV: Triton's model_version parameter).")
@click.option("--base-model", default=None, help="The model it was fine-tuned from.")
@click.option("--task", default=None, help="CV task, e.g. detection.")
@click.option("--onnx", "onnx_file", default=None,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The ONNX graph to serve, when SOURCE holds several.")
@click.option("--into", "into", default=None, metavar="MODEL-FOLDER",
              help="Put it in this model folder, in a subfolder for its format (gguf/, "
                   "checkpoint/ or cv/), next to the model's other variants; they share "
                   "the folder's group.")
@click.option("--replace", is_flag=True, default=False,
              help="Replace an existing model of that name (refused while it's served).")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print one JSON result on stdout.")
def import_cmd(source: Path, name: str | None, license_: str | None, version: str | None,
               base_model: str | None, task: str | None, onnx_file: Path | None,
               into: str | None, replace: bool, as_json: bool) -> None:
    """Import a fine-tune from a local folder or file into MODELS_DIR.

    SOURCE is a CV model (a folder with an ONNX graph, and M0's spec.toml,
    config.pbtxt and model card when it has them, or one .onnx file), a
    GGUF file, or a Hugging Face checkpoint or diffusers folder. The files
    are copied (SOURCE is left as it is), a CV model into Triton's layout
    (1/model.onnx). The licence, version, base model and where it came from
    are recorded; `llmctl list` shows the licence, and a CV model's
    model.toml carries them for its Triton config.

    \b
      llmctl import ~/train/ext1/build/frames --name ext1 --version 1.0.0 \\
          --license Apache-2.0 --base-model rfdetr-medium
    """
    source = source.expanduser().resolve()
    folder = source if source.is_dir() else source.parent
    card, front = _card_front_matter(folder)
    license_ = license_ or front.get("license")
    if not license_:
        raise click.UsageError("No licence: pass --license SPDX (or 'other'). Every "
                               "imported model records the licence of its weights.")
    version = version or (str(front["model_version"]) if front.get("model_version") else None)
    base_model = base_model or front.get("base_model")
    name = name or (source.stem if source.is_file() else source.name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise click.UsageError(f"'{name}' isn't a usable name: letters, digits, '.', '_' "
                               "and '-'; pass --name.")
    try:
        fmt, files = _import_plan(source, name, onnx_file)
    except cv.CVError as e:
        raise click.UsageError(str(e)) from None
    if card is not None and fmt == "cv":
        files.setdefault(card.name, card)
    target = MODELS_DIR / name
    if into is not None:
        _check_into(into)
        target = MODELS_DIR / into / _FORMAT_DIRS[_FORMAT_KIND[fmt]]
    if target.exists():
        if not replace:
            raise click.UsageError(f"{target} exists; pass --replace, or import this "
                                   "version under another --name.")
        served = [p.name for p in proc.list_running()
                  if p.model_path and Path(p.model_path).is_relative_to(target)]
        if served:
            raise click.UsageError(f"{target} is served by {', '.join(served)}; stop it first.")
    tmp = MODELS_DIR / f".import-{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    total = 0
    try:
        for rel, src in files.items():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            total += dst.stat().st_size
        record = {"source": "import", "origin": str(source), "format": fmt,
                  "license": license_, "revision": version, "base_model": base_model,
                  "imported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if fmt == "cv":
            onnx_dst = tmp / cv.VERSION_DIR / "model.onnx"
            meta = {k: v for k, v in (("task", task), ("version", version),
                                      ("license", license_), ("base_model", base_model),
                                      ("source", str(source))) if v}
            if onnx_dst.is_file():
                record["onnx_sha256"] = meta["onnx_sha256"] = cv.sha256(onnx_dst)
            (tmp / cv.MODEL_TOML).write_text(
                "# Written by `llmctl import`; llmctl's fields (spec.toml stays as shipped).\n"
                + "".join(f"{k} = {json.dumps(v)}\n" for k, v in meta.items()))
            cv.load(tmp)            # it must serve as imported
        (tmp / _SOURCE_FILE).write_text(json.dumps(
            {k: v for k, v in record.items() if v is not None}, indent=2) + "\n")
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, target)
    except (OSError, cv.CVError) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise click.UsageError(f"import failed: {e}") from None
    key = next((k for k, s in discover_models().items()
                if (s.model_path if s.model_path.is_dir() else s.model_path.parent) == target),
               name)
    result = {"name": key, "folder": str(target), "format": fmt, "license": license_,
              "version": version, "base_model": base_model, "files": len(files),
              "bytes": total}
    if as_json:
        click.echo(json.dumps(result, indent=2))
        return
    click.echo(f"Imported {source} as {key} ({fmt}, {len(files)} files, "
               f"{_fmt_size(total).strip()}, licence {license_}"
               + (f", version {version}" if version else "") + f") into {target}")
    click.echo(f"Run it: llmctl run {key}"
               + (" (or --backend triton)" if fmt == "cv" else ""))


@cli.command("install")
@click.argument("source")
@click.option("--name", default=None,
              help="Folder under MODELS_DIR (default: the manifest's name). Install "
                   "versions side by side, e.g. --name qwen3.5-9b-2026.10.1.")
@click.option("--into", "into", default=None, metavar="MODEL-FOLDER",
              help="Put it in this model folder, in a subfolder for its format (gguf/, "
                   "checkpoint/ or cv/), next to the model's other variants; they share "
                   "the folder's group.")
@click.option("--replace", is_flag=True, default=False,
              help="Replace an existing folder of that name (refused while it's served).")
@click.option("--plain-http", is_flag=True, default=False,
              help="oci:// only: talk HTTP to the registry (a local zot without TLS).")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print one JSON result on stdout; messages go to stderr.")
def install_cmd(source: str, name: str | None, into: str | None, replace: bool,
                plain_http: bool, as_json: bool) -> None:
    """Install a model bundle into MODELS_DIR, verifying every file.

    SOURCE is a bundle directory (holding llmctl-manifest.json) or
    oci://registry/repo@sha256:… (pulled with the `oras` CLI). Every listed
    file's size and sha256 must match the manifest, or nothing is installed.
    Works offline.

    \b
    Exit codes: 0 installed, 3 bad manifest, 4 checksum mismatch,
    5 name conflict, 6 source unreachable, 1 anything else.
    """
    served = {p.model_path for p in proc.list_running()}
    tmp: Path | None = None
    try:
        if source.startswith("oci://"):
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=".pull-", dir=MODELS_DIR))
            if not as_json:
                click.echo(f"Pulling {source} ...", err=True)
            src_dir = bundle.pull_oci(source.removeprefix("oci://"), tmp,
                                      plain_http=plain_http)
            move = True
        else:
            src_dir = Path(source).expanduser()
            if not src_dir.is_dir():
                raise bundle.BadManifest(f"{source} is not a directory or an oci:// ref")
            move = False
        models_dir = MODELS_DIR
        if into is not None:
            # The bundle goes to <into>/<format folder>; --name doesn't apply.
            _check_into(into)
            if name:
                raise click.UsageError("--into names the folder; --name doesn't apply with it.")
            fmt = bundle.load_manifest(src_dir).model["format"]
            models_dir, name = MODELS_DIR / into, _FORMAT_DIRS[_FORMAT_KIND[fmt]]
            models_dir.mkdir(parents=True, exist_ok=True)
        result = bundle.install(src_dir, models_dir, name=name, replace=replace,
                                served=served, move=move, progress=_progress(as_json))
    except bundle.BundleError as e:
        _bundle_fail(e, as_json)
        return
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    result["cache"] = ({"shipped": True, "seeded": False,
                        "expected_rule": _expected_cache_rule(result["caches"]),
                        "note": "seeded into the model's writable cache on its first start"}
                       if result["caches"] else {"shipped": False, "seeded": False})
    if as_json:
        click.echo(json.dumps(result, indent=2))
        return
    m = result["model"]
    click.echo(f"Installed {result['name']}: {m['id']} @ {m['revision']} ({m['license']})")
    click.echo(f"  {result['files_verified']} files verified, "
               f"{_fmt_size(result['bytes']).strip()}, manifest sha256 "
               f"{result['manifest_sha256']}")
    click.echo(f"  {result['path']}")
    if result["caches"]:
        click.echo(f"  ships a compile cache (with today's config: "
                   f"{result['cache']['expected_rule']} match)")


def _model_folder(target: str) -> Path:
    p = Path(target).expanduser()
    if p.is_dir():
        return p.resolve()
    specs = discover_models()
    if target in specs:
        mp = specs[target].model_path
        return mp if mp.is_dir() else mp.parent
    if (MODELS_DIR / target).is_dir():
        return MODELS_DIR / target
    raise click.BadArgumentUsage(f"'{target}' is not a model key or folder.")


@cli.command("verify")
@click.argument("model")
@click.option("--json", "as_json", is_flag=True, default=False)
def verify_cmd(model: str, as_json: bool) -> None:
    """Re-hash an installed model against the checksums recorded at install.

    Exit codes: 0 all match, 3 not installed from a bundle, 4 mismatch."""
    folder = _model_folder(model)
    try:
        result = bundle.verify(folder)
    except bundle.BundleError as e:
        _bundle_fail(e, as_json)
        return
    if as_json:
        click.echo(json.dumps(result, indent=2))
    else:
        click.echo(f"OK: {result['files_verified']} files in {folder} match "
                   f"(manifest sha256 {result['manifest_sha256']}).")


@cli.command("manifest")
@click.argument("folder", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--id", "model_id", default=None,
              help="Upstream model id (default: the repo recorded at download).")
@click.option("--revision", default=None,
              help="Upstream revision, e.g. the commit (default: recorded, else 'unknown').")
@click.option("--license", "license_", required=True, help="SPDX id, or 'other'.")
@click.option("--license-file", default=None, help="The licence file in FOLDER, if any.")
@click.option("--name", default=None, help="Default install name (default: FOLDER's name).")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Where to write it (default: FOLDER/llmctl-manifest.json).")
def manifest_cmd(folder: Path, model_id: str | None, revision: str | None,
                 license_: str, license_file: str | None, name: str | None,
                 output: Path | None) -> None:
    """Write an llmctl-manifest.json for FOLDER, making it a bundle.

    Hashes every file (llmctl's own files and hidden top-level entries
    excepted). Cache subtrees written by `llmctl cache export` are listed
    under `caches`."""
    src = _read_source(folder)
    model_id = model_id or src.get("repo_id")
    if not model_id:
        raise click.UsageError("No recorded source repo; pass --id.")
    fmt = "hf" if backends.is_hf_model_dir(folder) else "gguf"
    try:
        data = bundle.build_manifest(
            folder, name=name or folder.name, model_id=model_id,
            revision=revision or src.get("revision") or "unknown", license=license_,
            fmt=fmt, license_file=license_file, progress=_progress(False))
    except bundle.BundleError as e:
        _bundle_fail(e, False)
        return
    out = output or folder / bundle.MANIFEST_FILE
    out.write_text(json.dumps(data, indent=2) + "\n")
    click.echo(f"Wrote {out}: {len(data['files'])} files"
               + (f", {len(data['caches'])} cache(s)" if data.get("caches") else ""))


@cli.group("cache")
def cache_group() -> None:
    """Per-model compile caches (vLLM torch.compile, Triton, FlashInfer)."""


@cache_group.command("export")
@click.argument("name")
@click.argument("bundle_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--path", "path_in_bundle", default="cache/vllm", show_default=True,
              help="Where in BUNDLE_DIR the cache goes (its manifest `caches.path`).")
@click.option("--from", "from_dir", type=click.Path(exists=True, file_okay=False,
                                                     path_type=Path), default=None,
              help="The cache dir to export, when NAME has several.")
@click.option("--json", "as_json", is_flag=True, default=False)
def cache_export(name: str, bundle_dir: Path, path_in_bundle: str,
                 from_dir: Path | None, as_json: bool) -> None:
    """Copy model NAME's warm compile cache into BUNDLE_DIR.

    Start NAME once (in the image the bundle targets) so it compiles, then
    export. `llmctl manifest` lists the exported subtree under `caches`.

    \b
    Exit codes: 0 exported, 3 bad --path, 1 no cache / not empty."""
    try:
        path_in_bundle = bundle.safe_relpath(path_in_bundle, "--path")
    except bundle.BundleError as e:
        _bundle_fail(e, as_json)
        return
    if from_dir is None:
        running = proc.find(name)
        cache = (running.runtime or {}).get("cache_dir") if running else None
        if cache:
            from_dir = Path(cache)
        else:
            dirs = containers.find_cache_dirs(proc.STATE_DIR, name)
            if len(dirs) != 1:
                msg = (f"no compile cache for '{name}'" if not dirs else
                       f"'{name}' has {len(dirs)} caches; pick one with --from: "
                       + ", ".join(map(str, dirs)))
                _bundle_fail(bundle.BundleError(msg), as_json)
                return
            from_dir = dirs[0]
    out = bundle_dir / path_in_bundle
    try:
        entry = containers.export_cache(from_dir, out, path_in_bundle=path_in_bundle)
    except containers.ContainerError as e:
        _bundle_fail(bundle.BundleError(str(e)), as_json)
        return
    files = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    result = {"ok": True, "name": name, "from": str(from_dir), "path": str(out),
              "files": files, "bytes": size, "cache": entry}
    if as_json:
        click.echo(json.dumps(result, indent=2))
    else:
        click.echo(f"Exported {files} files ({_fmt_size(size).strip()}) from {from_dir}\n"
                   f"  to {out}\n  manifest entry: {json.dumps(entry)}")


# Non-model leftovers a download leaves in a model folder: the provenance
# sidecar and huggingface_hub's local_dir cache. A folder holding nothing else
# once its models are gone is removed too.
_FOLDER_LEFTOVERS = {_SOURCE_FILE, bundle.INSTALLED_MANIFEST, ".cache"}


def _model_family(model_path: Path) -> Path | None:
    """The model folder right under MODELS_DIR that holds ``model_path``
    (None when it sits in MODELS_DIR itself or outside it)."""
    base = MODELS_DIR.resolve()
    try:
        rel = Path(model_path).resolve().relative_to(base)
    except ValueError:
        return None
    return base / rel.parts[0] if len(rel.parts) > 1 else None


def _removal_plan(spec: ModelSpec) -> list[Path]:
    """Paths to delete for ``spec``: the checkpoint dir (vllm), or the GGUF
    plus companions (mmproj / drafter) when no other base GGUF in its folder
    still uses them — and the folder itself once nothing else is left."""
    if spec.model_path.is_dir():
        return [spec.model_path]
    folder = spec.model_path.parent
    paths = registry.split_files(spec.model_path)
    siblings = [s for s in discover_models().values()
                if s.model_path.parent == folder and s.model_path != spec.model_path
                and not s.model_path.is_dir()]
    if not siblings:
        paths += [p for p in (spec.mmproj_path, spec.draft_path) if p]
        rest = {e.name for e in folder.iterdir()} - {p.name for p in paths}
        if folder != MODELS_DIR and rest <= _FOLDER_LEFTOVERS:
            return [folder]
    return paths


# ------------------------------------------------------------- sync --

_SYNC_STATE = {sync_mod.NEW: "not here", sync_mod.MORE: "files missing here",
               sync_mod.SAME: "here", sync_mod.DIFFERS: "differs here",
               sync_mod.INCOMPLETE: "unfinished there"}


def _sync_source(node: str | None, ask: str = "Copy models from:") -> sync_mod.Source:
    """The other node's gateway. Only a node of the cluster, never a URL: the
    cluster token goes along."""
    from llm_runner import control
    cl = config_mod.get_cluster()
    if not cl.token:
        raise click.UsageError("This machine is in no cluster, so there is no node to copy "
                               "from (`llmctl registry set URL`).")
    if node is None:
        others = [n for n in _cluster_nodes() if n.get("node") not in (None, cl.node_name)]
        if not others or not _interactive():
            raise click.UsageError("Name the node to copy from: " + (
                ", ".join(n["node"] for n in others) or "no other node is up") + ".")
        q = _questionary()
        node = _asked(q.select(ask, choices=[
            q.Choice(title=f"{n['node']:<14} llmctl {n.get('version') or '?'}", value=n["node"])
            for n in others]))
    if "/" in node:
        raise click.UsageError("NODE is a node's name (`llmctl registry status`), not a URL.")
    if control.is_self(node):
        raise click.UsageError(f"{node} is this machine; name the node to copy from.")
    try:
        url, version = control.node_url(node)
    except LookupError as e:
        raise click.ClickException(str(e)) from None
    return sync_mod.Source(node, url, cl.token, version)


def _cluster_nodes() -> list[dict]:
    """The cluster's nodes, as this machine's gateway knows them."""
    url = config_mod.local_url(config_mod.get_gateway_port() or 9000, "/cluster/v1/status")
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return [n for n in json.loads(r.read()).get("nodes") or [] if isinstance(n, dict)]
    except (OSError, ValueError):
        return []


def _sync_plans(source: sync_mod.Source, specs: dict) -> dict[str, sync_mod.Plan]:
    """Every model there, compared with what's here. Files of the same size
    are compared by content too, so a model trained again counts as changed."""
    theirs = source.models()
    plans = {m["key"]: sync_mod.plan(m, specs, MODELS_DIR) for m in theirs}
    alike = [k for k, p in plans.items() if k in specs or p.state == sync_mod.SAME]
    if alike:
        for m in source.models(alike):
            if m["key"] in alike:
                plans[m["key"]] = sync_mod.plan(m, specs, MODELS_DIR)
    return plans


def _sync_pick(names: tuple[str, ...], plans: dict[str, sync_mod.Plan], node: str) -> list[str]:
    from fnmatch import fnmatch
    out: list[str] = []
    for name in names:
        low = name.lower()
        # A key, a pattern, or a model folder's name (all its variants).
        hits = [low] if low in plans else [k for k in plans if fnmatch(k, low)] or [
            k for k, p in plans.items() if p.model["folder"].split("/")[0].lower() == low]
        if not hits:
            raise click.BadArgumentUsage(f"{node} has no model '{name}'. It has:\n  "
                                         + "\n  ".join(plans or ["(none)"]))
        out += [k for k in hits if k not in out]
    return out


def _sync_line(p: sync_mod.Plan, width: int, replace: bool) -> str:
    size = p.size(replace or p.state == sync_mod.DIFFERS)
    what = ", ".join(f["path"] for f in (p.changed or p.missing)[:2]) \
        if p.state in (sync_mod.MORE, sync_mod.DIFFERS) else ""
    return (f"{p.key:<{width}}  {p.model.get('backend') or '':<7}  "
            f"{_fmt_size(size).strip() if size else '-':>8}  {_SYNC_STATE[p.state]}"
            + (f" ({what}{', …' if len(p.changed or p.missing) > 2 else ''})" if what else ""))


class _SyncProgress:
    """One line that moves in a terminal; a line per tenth otherwise."""

    def __init__(self, key: str, total: int):
        self.key, self.total, self.done = key, total, 0
        self.tty = sys.stderr.isatty()
        self.t0, self.got, self.shown, self.last = time.monotonic(), 0, 0.0, 0

    def __call__(self, path: str, n: int) -> None:
        if self.done == 0 and self.got == 0:
            self.t0 = time.monotonic()
        self.done += n
        if n <= sync_mod.FRAME:             # a resumed file's start isn't speed
            self.got += n
        now = time.monotonic()
        tenth = self.done * 10 // self.total if self.total else 10
        if self.tty and (now - self.shown > 0.2 or self.done >= self.total):
            self.shown = now
            rate = self.got / max(now - self.t0, 0.001)
            left = (self.total - self.done) / rate if rate else 0
            line = (f"  {self.done * 100 // max(self.total, 1):>3}%  "
                    f"{_fmt_size(self.done).strip()} of {_fmt_size(self.total).strip()}  "
                    f"{_fmt_size(int(rate)).strip()}/s  {int(left) // 60}:{int(left) % 60:02} left"
                    f"  {path.rsplit('/', 1)[-1]}")
            click.echo("\r\x1b[K" + line[:shutil.get_terminal_size().columns - 1],
                       nl=False, err=True)
        elif not self.tty and tenth > self.last:
            self.last = tenth
            click.echo(f"  {tenth * 10}%  {_fmt_size(self.done).strip()}", err=True)

    def end(self) -> None:
        if self.tty:
            click.echo("\r\x1b[K", nl=False, err=True)


@cli.command("sync")
@click.argument("node", metavar="[NODE]", required=False)
@click.argument("models", metavar="[MODEL]...", nargs=-1)
@click.option("--all", "everything", is_flag=True,
              help="Every model of that node that isn't here, or misses files here.")
@click.option("--replace", is_flag=True,
              help="Also copy a model that is here but differs, over this machine's files.")
@click.option("--dry-run", "-n", is_flag=True,
              help="Show how the node's models compare with this machine's, and copy nothing.")
@click.option("--yes", "-y", is_flag=True, help="Don't ask before copying with --all.")
def sync_cmd(node: str | None, models: tuple[str, ...], everything: bool, replace: bool,
             dry_run: bool, yes: bool) -> None:
    """Copy models from another NODE of the cluster to this machine.

    MODEL is a model key there (`llmctl list --node NODE`), a pattern
    ('bge-*') or a model folder's name for all its variants. Without one, tick
    them in a list of what this machine lacks.

    A model comes with its projector, drafter, labels and recorded source, in
    the same folder as there. Files already here are not copied again, and
    nothing is deleted. One that differs here is left alone without --replace.

    Files travel from gateway to gateway with the cluster token: no SSH and no
    Hugging Face. An interrupted copy goes on where it stopped when you run
    the command again, and a model shows up here once all of it has arrived.

    Examples:

      llmctl sync orin                          # tick models in a list

      llmctl sync ws qwen4-35b-a3b-ud-iq4_xs

      llmctl sync ws --all --dry-run

      llmctl sync ws 'bge-*' --node orin        # from ws to orin
    """
    if everything and models:
        raise click.UsageError("Name models or use --all, not both.")
    source = _sync_source(node)
    node = source.node
    specs = discover_models()
    try:
        plans = _sync_plans(source, specs)
        picked = _sync_pick(models, plans, node) if models else list(plans)
        if not plans:
            click.echo(f"{node} has no models on disk.")
            return
        width = max(len(k) for k in picked)
        order = [sync_mod.NEW, sync_mod.MORE, sync_mod.DIFFERS, sync_mod.INCOMPLETE,
                 sync_mod.SAME]
        wanted = [k for k in picked if plans[k].files(replace)
                  and plans[k].state != sync_mod.INCOMPLETE
                  and (replace or plans[k].state != sync_mod.DIFFERS)]
        if dry_run or not (models or everything or _interactive()):
            click.echo(f"{'MODEL ON ' + node.upper():<{width}}  BACKEND   TO COPY  HERE")
            for k in sorted(picked, key=lambda k: (order.index(plans[k].state), k)):
                click.echo(_sync_line(plans[k], width, replace))
            if not dry_run:
                raise click.UsageError("Name the models to copy, or use --all.")
            return
        if not models and not everything:
            offer = [k for k in picked if plans[k].state in order[:3]]
            if not offer:
                click.echo(f"This machine has every model {node} has.")
                return
            offer.sort(key=lambda k: (order.index(plans[k].state), k))
            q = _questionary()
            wanted = _asked(q.checkbox(
                f"Copy from {node} (space to tick, enter to copy):",
                choices=[q.Choice(title=_sync_line(plans[k], width, replace), value=k)
                         for k in offer]))
            if not wanted:
                click.echo("Nothing ticked.")
                return
            changed = [k for k in wanted if plans[k].state == sync_mod.DIFFERS]
            if changed and not replace:
                if not _asked(q.confirm(f"{', '.join(changed)}: replace this machine's files?",
                                        default=False)):
                    wanted = [k for k in wanted if k not in changed]
                replace = True
        skipped = [k for k in picked if k not in wanted] if models or everything else []
        for k in skipped:
            p = plans[k]
            if p.state == sync_mod.DIFFERS:
                click.echo(f"{k} differs here ({', '.join(f['path'] for f in p.changed[:3])}); "
                           "left alone, --replace copies it over.")
            elif p.state == sync_mod.INCOMPLETE:
                click.echo(f"{k} is an unfinished download on {node}; skipped.")
            elif models:
                click.echo(f"{k} is already here.")
        if not wanted:
            if everything:
                click.echo("Nothing to copy.")
            blocked = [k for k in skipped if plans[k].state != sync_mod.SAME]
            if models and blocked:
                raise SystemExit(1)
            return
        _sync_copy(source, [plans[k] for k in wanted], replace,
                   ask=everything and not yes and _interactive())
    except sync_mod.SyncError as e:
        raise click.ClickException(str(e)) from None
    finally:
        source.close()


def _sync_copy(source: sync_mod.Source, plans: list[sync_mod.Plan], replace: bool, *,
               ask: bool) -> None:
    total = sum(p.size(replace) for p in plans)
    staged = sum(sync_mod.staged_bytes(MODELS_DIR, p, replace) for p in plans)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(MODELS_DIR).free
    click.echo(f"{len(plans)} model{'s' if len(plans) > 1 else ''} from {source.node}, "
               f"{_fmt_size(total).strip()}"
               + (f" ({_fmt_size(staged).strip()} already copied)" if staged else "")
               + f", to {MODELS_DIR} ({_fmt_size(free).strip()} free)")
    # A little left over: a full disk breaks more than this copy.
    if total - staged > free - (1 << 30):
        raise click.ClickException("Not enough room there. Pick fewer models, or free some "
                                   "space (`llmctl rm`).")
    if ask:
        for p in plans:
            click.echo(f"  {_fmt_size(p.size(replace)).strip():>8}  {p.key}")
        if not click.confirm("Copy them?", default=True):
            raise click.Abort()
    failed = []
    for p in plans:
        click.echo(f"{p.key} ({_fmt_size(p.size(replace)).strip()}) → {p.folder}")
        bar = _SyncProgress(p.key, p.size(replace))
        t0 = time.monotonic()
        try:
            sync_mod.copy(source, p, MODELS_DIR, replace=replace, progress=bar)
        except (sync_mod.SyncError, OSError) as e:
            bar.end()
            failed.append(p.key)
            click.echo(f"  failed: {e}", err=True)
            continue
        except KeyboardInterrupt:
            bar.end()
            click.echo("Stopped. What arrived is kept: the same command goes on from there.",
                       err=True)
            raise SystemExit(130) from None
        bar.end()
        secs = time.monotonic() - t0
        click.echo(f"  ✓ in {int(secs) // 60}:{int(secs) % 60:02}"
                   + (f", {_fmt_size(int(bar.got / secs)).strip()}/s" if secs > 1 else ""))
        if p.changed and replace:
            if p.extra:
                click.echo(f"  note: {source.node} hasn't got {', '.join(p.extra[:3])}"
                           f"{', …' if len(p.extra) > 3 else ''}, still in the folder here.")
            old = {p.folder.resolve(), *((p.folder / f["path"]).resolve() for f in p.changed)}
            up = [r.name for r in proc.list_running()
                  if r.model_path and Path(r.model_path).resolve() in old]
            if up:
                click.echo(f"  note: {', '.join(up)} runs on the old files until `llmctl "
                           "restart`.")
    if failed:
        raise click.ClickException(f"Not copied: {', '.join(failed)}. What arrived is kept: "
                                   "the same command goes on from there.")


# -------------------------------------------------------------------- clone --

def launches_report() -> list[dict]:
    """What is up on this machine and its pins, for ``llmctl clone`` on another
    node (:mod:`llm_runner.clone`): the options of each, and what they mean here."""
    import platform

    from llm_runner import gpu, supervisor
    specs, up, pins, states = discover_models(), _launches(), _pins(), supervisor.read_states()
    serving = _serving()
    pids = [live.pid for _, live, _ in up.values() if live]
    vram = gpu.tree_mib(pids, gpu.process_mib()) if pids else {}

    def entry(name: str, backend: str, args: list[str]) -> dict:
        key = args[0] if args and not args[0].startswith("-") else None
        spec = specs.get(registry.resolve_key(key, specs)[0] or "") if key else None
        out = {"name": name, "backend": backend, "args": args, "arch": platform.machine(),
               "model": spec.key if spec else None, "settings": _pin_settings(
                   {"args": args, "backend": backend})}
        if spec is not None:
            folder = spec.model_path if spec.model_path.is_dir() else spec.model_path.parent
            drafter = backends.strata_drafter(spec.model_path) if backend == STRATA \
                else spec.draft_path
            out |= {"folders": list(dict.fromkeys([str(folder), str(folder.resolve())])),
                    "drafter": str(drafter) if drafter else None}
        pairs = dict(_pin_options(args, backend)[1])
        choice = pairs.get("--llama-bin")
        if backend == LLAMA and choice and pairs.get("--runtime") != containers.DOCKER:
            try:
                version = llama_builds.version(llama_builds.chosen(choice))
            except llama_builds.BuildError:
                version = None
            named = choice in llama_builds.builds()
            out["build"] = {"name": choice if named else None, "version": version,
                            "default": named and choice == llama_builds.default()}
        if backend == STRATA and (choice := pairs.get("--strata-build")):
            try:
                version = backends.strata_version(strata_builds.resolve(choice))
            except strata_builds.BuildError:
                version = None
            out["strata_build"] = {"name": choice, "version": version}
        if "--group" in pairs:
            out["groups"] = [g for g in registry.split_groups(pairs["--group"])
                             if g.lower() != "none"]
        elif spec is not None:
            out["groups"] = [g for g in [registry.default_group(spec.model_path)]
                             if g and g != name]
        return out

    found, seen = [], set()
    for name, (spec, live, args) in up.items():
        try:
            e = entry(name, spec.backend, args)
        except click.ClickException:
            continue
        pin = _pin_of(args, pins)
        seen.add(pin)
        e |= {"pin": pin, "state": _launch_state(spec, live, states),
              "dedicated": spec.dedicated, "vram_mib": vram.get(live.pid) if live else None}
        e["groups"] = list(dict.fromkeys([*e.get("groups", []), *serving.roles(name)]))
        if e.get("build"):
            e["build"]["own"] = spec.llama_bin is not None
        proxies = _proxy_attached_to(spec.port) if live else []
        if proxies:
            e["endpoint"] = {"name": proxies[0].name, "options": _endpoint_options(proxies[0])}
        found.append(e)
    for p in pins:
        if p["name"] in seen:
            continue
        try:
            e = entry(p["model"], p["backend"], p["args"])
        except click.ClickException:
            continue
        if e["model"] or not p["args"] or p["args"][0].startswith("-"):
            found.append(e | {"pin": p["name"], "state": None, "dedicated": False,
                              "vram_mib": p.get("vram_mib")})
    return found


def _endpoint_options(rec: proc.RunningProcess) -> str:
    """A decision or OCR endpoint's own options, without where it listens and
    what it stands in front of."""
    words, out = list(rec.cmd[2:]), []
    while words:
        w = words.pop(0)
        if w in ("--backend", "--host", "--port"):
            words[:1] = []
        else:
            out.append(w)
    return shlex.join(out)


def _clone_pick(entries: list[dict], name: str | None, node: str) -> dict:
    def line(e: dict, w: int) -> str:
        what = e["pin"] or e["name"]
        return (f"{what:<{w}}  {e.get('state') or 'pin, not up':<12} "
                + (f"{e['name']}, " if e["pin"] else "") + str(e.get("settings") or ""))
    if not entries:
        raise click.ClickException(f"Nothing runs on {node}, and it has no pins.")
    width = max(len(e["pin"] or e["name"]) for e in entries)
    hits = clone_mod.pick(entries, name) if name else entries
    if name and not hits:
        raise click.BadArgumentUsage(f"{node} runs no '{name}' and has no pin called so. "
                                     "It has:\n  " + "\n  ".join(line(e, width) for e in entries))
    if name and len(hits) > 1:          # how it runs now says more than a pin
        hits = [e for e in hits if e.get("state")] or hits
    if name and len(hits) == 1:
        return hits[0]
    if not _interactive():
        raise click.UsageError(("Name one of them" if name else f"Name what to clone from {node}")
                               + ":\n  " + "\n  ".join(line(e, width) for e in hits))
    q = _questionary()
    return _asked(q.select(f"Run like on {node}:", choices=[
        q.Choice(title=line(e, width)[:shutil.get_terminal_size().columns - 4], value=e)
        for e in hits]))


def _clone_model(source: sync_mod.Source, key: str, specs: dict, replace: bool) -> sync_mod.Plan:
    """What it takes to have that model here; refuses what can't be copied."""
    def listed(sampled: list[str]) -> sync_mod.Plan:
        m = next((m for m in source.models(sampled) if m["key"] == key), None)
        if m is None:
            raise click.ClickException(f"{source.node} can't hand out {key}: it isn't in its "
                                       "models folder.")
        return sync_mod.plan(m, specs, MODELS_DIR)
    p = listed([])
    if p.state != sync_mod.NEW:
        p = listed([key])               # by content: a model trained again isn't the same
    if p.state == sync_mod.INCOMPLETE:
        raise click.ClickException(f"{key} is an unfinished download on {source.node}.")
    if p.state == sync_mod.DIFFERS and not replace:
        raise click.ClickException(
            f"This machine has another {key}: {', '.join(f['path'] for f in p.changed[:3])} "
            f"differs from {source.node}'s. --replace copies {source.node}'s over it.")
    return p


def _clone_first(node: str, names: list[str]) -> str:
    """Who gets the calls to those names, this machine or ``node``."""
    mine = config_mod.get_cluster().node_priority
    theirs = next((n.get("priority") for n in _cluster_nodes() if n.get("node") == node), None)
    what = ", ".join(names)
    if theirs is None or theirs == mine:
        return what
    return f"{what} (calls come here before {node}: priority {mine}, {node} {theirs})" \
        if mine < theirs else \
        f"{what} ({node} still gets the calls first: priority {theirs}, here {mine})"


@cli.command("clone", context_settings={"ignore_unknown_options": True})
@click.argument("node", metavar="[NODE]", required=False)
@click.argument("model", metavar="[MODEL]", required=False)
@click.argument("overrides", metavar="[RUN OPTIONS]...", nargs=-1, type=click.UNPROCESSED)
@click.option("--pin", "pin_name", metavar="NAME", default=None,
              help="Pin it here as NAME once it's up.")
@click.option("--replace", is_flag=True,
              help="Copy the model even over one of that name here that differs.")
# No -n for it: `-np 2`, as llama-server has it, would read as -n and -p 2.
@click.option("--dry-run", is_flag=True, help="Show what it would do, and do nothing.")
@click.option("--yes", "-y", is_flag=True, help="Don't ask before copying and starting.")
@click.pass_context
def clone_cmd(ctx: click.Context, node: str | None, model: str | None,
              overrides: tuple[str, ...], pin_name: str | None, replace: bool, dry_run: bool,
              yes: bool) -> None:
    """Start a model here the way another NODE of the cluster runs it.

    MODEL is what runs there, by its name or its pin's, or a pin that isn't up.
    Without it, or without NODE, you pick from a list. The model is copied
    first if it isn't here (as `llmctl sync` does). The other node's copy keeps
    running, and nothing keeps the two alike afterwards.

    It gets the same options, and the names it answers to there, the roles it
    serves in a set included, so calls to those names can come here too. The
    port, the cards and the engine are this machine's. `run` options typed
    after MODEL win over the other node's.

    Examples:

      llmctl clone                               # pick a node, then a model

      llmctl clone orin reranker

      llmctl clone ws coding -c 131072 --dry-run

      llmctl clone orin embedder --node laptop      # start it on laptop
    """
    import platform

    from llm_runner import gpu
    typed = click.core.ParameterSource.COMMANDLINE
    if node and node.startswith("-"):           # only options typed
        node, model, overrides = None, None, tuple(
            w for w in (node, model, *overrides) if w is not None)
    elif model and model.startswith("-"):
        model, overrides = None, (model, *overrides)
    if overrides:
        over = run.make_context("run", ["-", *overrides])
        for name in ("profile", "menu", "as_json", "estimate", "ft_path"):
            if over.get_parameter_source(name) == typed:
                raise click.UsageError("clone doesn't take "
                                       + next(p for p in run.params if p.name == name).opts[-1]
                                       + "; start it with `llmctl run`.")
        again, forced = over.params["again"], over.params["force"]
    else:
        again = forced = False
    if pin_name and (problem := _pin_name_problem(pin_name, _pins(), replace=False)):
        raise click.UsageError(problem)
    source = _sync_source(node, "Run a model like:")
    node, me = source.node, config_mod.get_cluster().node_name
    try:
        e = _clone_pick(source.launches(), model, node)
        if not e.get("model"):
            raise click.ClickException(f"{node} runs {e['name']} from a file outside its models "
                                       "folder (--ft); only a model in it can be cloned.")
        try:
            pairs = _pin_options(e["args"], e["backend"])[1]
        except click.ClickException as err:
            raise click.ClickException(
                f"This llmctl ({__version__}) can't read {node}'s options: {err.format_message()} "
                f"{node} runs {source.version or 'another version'}.") from None
        if os.environ.get("LLMCTL_REMOTE"):
            # What a remote caller may not type can't come in from a node either.
            from llm_runner import control
            opts = {p.name: p.opts[0] for p in run.params if p.name in control.FORBIDDEN}
            bad = [f for f, _ in pairs if f in opts.values()]
            if bad:
                raise click.ClickException(
                    f"{node} starts it with {', '.join(dict.fromkeys(bad))}, which can't be used "
                    f"remotely. Run `llmctl clone {node} {e['pin'] or e['name']}` on {me} itself.")
        specs = discover_models()
        p = _clone_model(source, e["model"], specs, replace)
        name = (over.params["ft_name"] if overrides else None) or dict(pairs).get("--name") \
            or p.key
        if (live := proc.find(name)) and not again and not dry_run:
            raise click.ClickException(
                f"{name} already runs here, on port {live.port}. Stop it first (`llmctl stop "
                f"{name}`), or start another copy beside it with --again.")
        builds, default = {}, None
        if e["backend"] == LLAMA:
            for n, path in llama_builds.builds().items():
                builds[n] = llama_builds.version(path)
            default = llama_builds.version(llama_builds.resolve(None, None))
        elif e["backend"] == STRATA:
            builds = {n: backends.strata_version(path) for n, path in strata_builds.builds().items()}
        # An option typed here settles its own question.
        given = {opt.opts[0] for opt in run.params if overrides
                 and over.get_parameter_source(opt.name) == typed}
        for one, other in (("--no-draft", "--draft"), ("--draft", "--no-draft")):
            if one in given:
                given = given | {other}
                break
        entry = {**e, "build": None, "strata_build": None} \
            if given & {"--llama-bin", "--strata-build"} else e
        engine = e["backend"]
        if p.model["main"]:
            opts = {f: v for f, v in pairs if f not in given} | (
                dict(_run_option_pairs(over)) if overrides else {})
            skip = [f for f in p.missing if clone_mod.unused(f["path"], engine, opts)
                    # A model that was here keeps the labels this machine gave it.
                    or (p.state != sync_mod.NEW and f["path"].endswith(
                        (labels_mod.FILE, bundle.SOURCE_FILE)))]
            p.missing = [f for f in p.missing if f not in skip]
            p.model = {**p.model, "files": [f for f in p.model["files"] if f not in skip]}
        main = p.folder / p.model["main"] if p.model["main"] else p.folder
        plan = clone_mod.adapt(
            entry, [(f, v) for f, v in pairs if f not in given or f in ("--extra", "--env")],
            node=node, folder=p.folder, copied={f["path"] for f in p.model["files"]},
            specs=specs, builds=builds, default_build=default, arch=platform.machine(),
            default_group=registry.default_group(main))
        if "--runtime" not in plan.args and "--image" not in plan.args and not given & {
                "--runtime", "--image", "--backend"}:
            here = (llama_builds.resolve(None, None) if engine == LLAMA else None) \
                or backends.find(engine)
            if here is None:
                plan.problems.append(backends.missing_hint(engine))

        size = p.size(replace)
        need = e.get("vram_mib") if engine in (LLAMA, LITERT, ONNX, DECIDER) else None
        free = [g.free_mib for g in gpu.gpus() if g.free_mib is not None]
        click.echo(f"{e['pin'] or e['name']}, as on {node}:")
        rows = [("Model", f"{p.key}, " + (f"copied from {node} ({_fmt_size(size).strip()})"
                                          if size else "already here")),
                ("Options", shlex.join([*plan.args, *overrides]) or "(defaults)"),
                ("Names", _clone_first(node, [name, *(
                    [] if "--dedicated" in plan.args else
                    [g for g in e.get("groups") or [] if g != name])]))]
        if "--dedicated" in plan.args:
            rows[2] = ("Names", f"{name}@{me} only (dedicated, as on {node})")
        if engine == STRATA:
            rows.append(("Memory", "Strata fits itself to what it finds free"
                         + (f" ({sum(free) / 1024:.1f} GiB now)" if free else "")))
        elif free:
            rows.append(("Memory", (f"{need / 1024:.1f} GiB on {node}'s GPU, " if need else "")
                         + f"{sum(free) / 1024:.1f} GiB free here"))
        for what, text in rows:
            click.echo(f"  {what:<8} {text}")
        for note in plan.notes:
            click.echo(f"  note: {note}")
        for problem in plan.problems:
            click.echo(f"  ✗ {problem}", err=True)
        if plan.problems:
            raise SystemExit(1)
        short = bool(need and free and need > sum(free))
        if short:
            click.echo(f"  ⚠ It took {(need - sum(free)) / 1024:.1f} GiB more on {node} than is "
                       "free here; a smaller context or fewer slots may fit.", err=True)
        if dry_run:
            return
        menu, asked = False, _interactive() and not yes
        if asked:
            q = _questionary()
            go = "Copy it and start" if size else "Start"
            order = [q.Choice(go, value="go"), q.Choice("Change settings first", value="menu"),
                     q.Choice("Cancel", value="no")]
            answer = _asked(q.select(f"Start it on {me}?", choices=order,
                                     default=order[1] if short else order[0]))
            if answer == "no":
                return
            menu = answer == "menu"
        elif short and not {o.name for o in run.params if o.opts[0] in given} - {
                "model", "wait", "port", "owner", "group_name", "ft_name", "dedicated", "again"}:
            raise click.ClickException("Not started, and nothing copied. Give `run` options that "
                                       "make it smaller (-c, --np), or --force.")
        if size:
            _sync_copy(source, [p], replace, ask=False)
    except sync_mod.SyncError as err:
        raise click.ClickException(str(err)) from None
    finally:
        source.close()

    found = next((k for k, s in discover_models().items()
                  if s.model_path.resolve() == main.resolve()), None)
    if found is None:
        raise click.ClickException(f"{p.key} was copied to {p.folder}, but isn't found there.")
    while True:
        sub = run.make_context("run", [found, *plan.args, *overrides], parent=ctx)
        sub.params["menu"], sub.params["wait"] = menu, True
        if overrides and over.get_parameter_source("wait") == typed:
            sub.params["wait"] = over.params["wait"]
        if menu:
            sub.params["profile"] = "default"       # not this machine's last run of it
        ctx.obj = {**(ctx.obj or {}), "by": "clone", "reason": f"as on {node}"}
        try:
            with sub:
                run.invoke(sub)
            break
        except _WontFit as err:
            if not asked or forced:
                raise
            click.echo(f"{err.format_message()}\n", err=True)
            if not click.confirm("Change its settings?", default=True):
                raise click.Abort() from None
            menu = True
    rec = proc.find(name) if not again else \
        max((r for r in proc.list_running() if proc.base_name(r.name) == name),
            key=lambda r: r.started_at, default=None)
    if rec is None:
        return
    theirs = (e.get("endpoint") or {}).get("options")
    mine = next((_endpoint_options(x) for x in _proxy_attached_to(rec.port)), None)
    if theirs is not None and theirs != mine:
        click.echo(f"note: its endpoint runs with {theirs or 'the defaults'} on {node}, "
                   + (f"and with {mine or 'the defaults'} here." if mine is not None else
                      "and hasn't started here."))
    if asked and not pin_name and click.confirm("Pin it here, to start it again by name?",
                                                default=True):
        free_name = e["pin"] if e["pin"] and not _pin_name_problem(
            e["pin"], _pins(), replace=False) else None
        while True:
            pin_name = click.prompt("Name", default=free_name)
            problem = _pin_name_problem(pin_name, _pins(), replace=False)
            if not problem:
                break
            click.echo(problem, err=True)
    if pin_name:
        _pin_launch(pin_name, rec.name)


@cli.command("rm")
@click.argument("model", required=False)
@click.option("--yes", "-y", is_flag=True, help="Don't ask for confirmation.")
def rm(model: str | None, yes: bool) -> None:
    """Delete a downloaded MODEL from disk.

    GGUF: removes the file, plus its mmproj / drafter (and the folder) when no
    other quant in the folder still uses them. vllm: removes the checkpoint
    directory. Refuses while the model is running, and drops it from the
    autostart manifest. With no MODEL, pick one interactively.
    """
    specs = discover_models()
    if not specs:
        raise click.UsageError("No models found on disk.")
    if not model:
        model = _pick_model_interactively(specs, "Select a model to delete:")
    model = _key(model, specs) or model
    if model not in specs:
        available = "\n  ".join(specs)
        raise click.BadArgumentUsage(
            f"Unknown model '{model}'. Available:\n  {available}")
    spec = specs[model]
    paths = _removal_plan(spec)
    # Anything running from what would be deleted: this model, or (deleting a
    # folder) another one inside it.
    gone = [p.resolve() for p in paths]
    running = [p for p in proc.list_running() if p.model_path and any(
        Path(p.model_path).resolve() == g or Path(p.model_path).resolve().is_relative_to(g)
        for g in gone)]
    if running:
        names = ", ".join(f"{p.name} (pid {p.pid})" for p in running)
        raise click.UsageError(f"'{model}' is running: {names}. `llmctl stop` it first.")

    base = MODELS_DIR.resolve()
    for p in paths:
        # Never reach outside the models dir (e.g. through a symlinked folder).
        if p.resolve() == base or not p.resolve().is_relative_to(base):
            raise click.ClickException(f"Refusing to delete {p}: outside {base}.")

    total = 0
    for p in paths:
        size = (backends.hf_dir_size(p) if p.is_dir() else p.stat().st_size)
        total += size
        click.echo(f"  {_fmt_size(size).strip():>8}  {p}{'/' if p.is_dir() else ''}")
    if not yes and not click.confirm(
            f"Delete {model} ({_fmt_size(total).strip()})?", default=False):
        raise click.Abort()

    for p in paths:
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    # The model folder (inkling-2-mini/ around gguf/, checkpoint/) once its
    # last variant is gone.
    family = _model_family(spec.model_path)
    if family is not None and family.is_dir() and \
            {e.name for e in family.iterdir()} <= _FOLDER_LEFTOVERS:
        shutil.rmtree(family)
        click.echo(f"Removed the empty model folder {family}/")
    for s in proc.autostart_list():
        if Path(s.model_path).resolve() == spec.model_path.resolve():
            proc.autostart_remove(s.name)
            click.echo(f"Removed {s.name} from the autostart manifest.")
    click.echo(f"Deleted {model}.")
    orphans = [p["name"] for p in _pins() if p["model"] == model]
    if orphans:
        click.echo(f"Still pinned: {', '.join(orphans)} (`llmctl unpin NAME` removes a pin).")


def _document_node_option() -> None:
    """Every command that may run remotely shows --node in its --help."""
    from llm_runner import control
    for path in control.ALLOWED:
        cmd: click.Command | None = cli
        for name in path:
            cmd = cmd.commands.get(name) if isinstance(cmd, click.Group) else None
        if cmd is not None and not any(p.name == "node" for p in cmd.params):
            _node_option(cmd)


from llm_runner.evals.commands import eval_cmd, evals_cmd  # noqa: E402

cli.add_command(eval_cmd)
cli.add_command(evals_cmd)
_document_node_option()


if __name__ == "__main__":
    cli()
