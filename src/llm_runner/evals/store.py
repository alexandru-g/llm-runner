"""Eval results on this node: ``<state>/evals/results.jsonl`` (one line per
run, appended) and ``<state>/evals/runs/<id>.jsonl`` (one line per item).

A result belongs to what was measured, as two fingerprints:

- ``quality``: the weights, the engine (llama.cpp build or container image),
  and the launch settings that change answers (reasoning, effort, sampling,
  KV quant, chat template). Proficiency scores hold while it matches.
- ``speed``: quality plus the node, its GPUs and every other launch setting
  (drafter, slots, layers on the GPU...) but the context size, which doesn't
  change how fast the eval's prompts run (1.36). Speeds hold while it matches.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

from llm_runner import backends
from llm_runner import process as proc


def evals_dir() -> Path:
    return proc.STATE_DIR / "evals"


def results_file() -> Path:
    return evals_dir() / "results.jsonl"


def items_file(run_id: str) -> Path:
    return evals_dir() / "runs" / f"{run_id}.jsonl"


# ---------------------------------------------------------- fingerprints --

# Flags whose value changes what a model answers (the rest only how fast).
QUALITY_FLAGS = {
    "--reasoning", "--reasoning-budget", "--reasoning-effort", "--reasoning-format",
    "--temp", "--top-p", "--top-k", "--min-p", "--repeat-penalty", "--presence-penalty",
    "--cache-type-k", "--cache-type-v", "--kv-cache-dtype", "--chat-template",
    "--chat-template-file", "--chat-template-kwargs", "--default-chat-template-kwargs",
    "--jinja", "--override-kv", "--quantization", "--dtype", "--reasoning-parser",
    "--tool-call-parser", "--generation-config", "--override-generation-config",
    # decision and OCR endpoints: which profile reads the model, and prompt reuse
    "--profile", "--cache",
    # Strata: its KV cache format (int8 by its GPU preset)
    "--kv-cache",
}
# Flags that are about where it listens or what it's called, not how it runs.
IGNORED_FLAGS = {"--port", "--host", "--served-model-name", "--alias", "--log-file",
                 "--metrics", "--slots", "--no-webui", "--api-key", "--no-api-key",
                 "--prepare-dir"}
# The context size: a standby often runs with more than it was evaluated at
# (Qwen4 on ws: 64k served, 32k evaluated), and decode speed on the eval's
# prompts doesn't follow it. A bigger context that pushes layers off the GPU
# shows in the layer flags, which still count.
CONTEXT_FLAGS = {"--ctx-size", "-c", "--max-model-len", "--context-length"}


def _flags(cmd: list[str]) -> list[tuple[str, str]]:
    """``(flag, value)`` pairs of a command, the model path dropped."""
    out, i = [], 1
    while i < len(cmd):
        a = cmd[i]
        if a.startswith("-"):
            flag, eq, val = a.partition("=")
            if not eq and i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                val, i = cmd[i + 1], i + 1
            out.append((flag, val))
        i += 1
    return out


def _model_id(model_path: str) -> dict:
    """Size and mtime of the weights: a changed file is a different model."""
    p = Path(model_path)
    try:
        if p.is_dir():
            files = [f for f in p.iterdir() if f.suffix in (".safetensors", ".json", ".jinja")]
            return {"bytes": sum(f.stat().st_size for f in files),
                    "mtime": max((int(f.stat().st_mtime) for f in files), default=0)}
        st = p.stat()
        return {"bytes": st.st_size, "mtime": int(st.st_mtime)}
    except OSError:
        return {}


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def engine_of(backend: str, runtime: dict | None, pid: int | None, cmd: list[str]) -> str:
    """What runs the weights: the llama.cpp build, or the container image."""
    rt = runtime or {}
    if rt.get("kind") == "docker":
        return f"{backend} {rt.get('image', '')}@{rt.get('digest') or '?'}"
    if backend == "llama":
        from llm_runner import llama_builds
        return f"llama {llama_builds.label(llama_builds.running(pid)) or (cmd[0] if cmd else '?')}"
    if backend == "strata":
        # the release's script, Python and binaries all come with its build id
        script = next((a for a in cmd if a.endswith("strata_server.py")), "")
        return f"strata {backends.strata_version(script) or script or '?'}"
    if backend == "decide":
        return f"decide {_proxy_version(cmd[0] if cmd else '')} on {_behind(cmd)}"
    return f"{backend} {cmd[0] if cmd else '?'}"


def _proxy_version(binary: str) -> str:
    """systemone-proxy's version: its arithmetic and prompts are part of what
    answers. Cached by the binary's path and mtime."""
    try:
        mtime = Path(binary).stat().st_mtime_ns
    except OSError:
        return binary or "?"
    return _version_of(binary, mtime)


@functools.cache
def _version_of(binary: str, mtime: int) -> str:
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip().split()[-1] if out.returncode == 0 and out.stdout.strip() \
            else binary
    except (OSError, subprocess.SubprocessError):
        return binary


def _behind(cmd: list[str]) -> str:
    """The engine of the model a decision endpoint reads (its --backend), so
    a new llama.cpp build behind it makes a result stale."""
    from urllib.parse import urlsplit
    url = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--backend"), "")
    try:
        port = urlsplit(url).port
    except ValueError:
        port = None
    model = next((p for p in proc.list_running() if port and p.port == port), None)
    if model is None:
        return url or "?"
    return engine_of(model.backend, model.runtime, model.pid, list(model.cmd))


def fingerprint(rec: proc.RunningProcess, engine: str, node: str, gpus: list[str]) -> dict:
    return fingerprint_of(list(rec.cmd), rec.model_path, rec.backend, engine, node, gpus)


def fingerprint_of(cmd: list[str], model_path: str, backend: str, engine: str, node: str,
                   gpus: list[str]) -> dict:
    flags = [(f, v) for f, v in _flags(cmd) if f not in IGNORED_FLAGS]
    quality = {"model": model_path, **_model_id(model_path), "backend": backend,
               "engine": engine, "flags": sorted(x for x in flags if x[0] in QUALITY_FLAGS)}
    speed = {"quality": _hash(quality), "node": node, "gpus": gpus, "flags": sorted(flags)}
    any_ctx = {**speed, "flags": sorted(x for x in flags if x[0] not in CONTEXT_FLAGS)}
    return {"quality": _hash(quality), "speed": _hash(speed),
            "speed_any_context": _hash(any_ctx), "engine": engine,
            "model_path": model_path, "backend": backend, "node": node, "gpus": gpus,
            "settings": [f"{f}={v}" if v else f for f, v in flags if f in QUALITY_FLAGS]}


def _with_context(cmd: list[str], context: int) -> list[str]:
    """``cmd`` with its context size set to ``context`` (where it has one)."""
    out, i = [], 0
    while i < len(cmd):
        a = cmd[i]
        flag, eq, _ = a.partition("=")
        if flag in CONTEXT_FLAGS and eq:
            out.append(f"{flag}={context}")
        elif a in CONTEXT_FLAGS and i + 1 < len(cmd):
            out += [a, str(context)]
            i += 1
        else:
            out.append(a)
        i += 1
    return out


def same_speed(cmd: list[str], model_path: str, backend: str, was: dict,
               context: int | None = None) -> bool:
    """Whether a model running ``cmd`` runs as fast as when ``was`` (a result's
    fingerprint) was measured: the same speed fingerprint, its context size
    aside. Results from before 1.36 have no context-free fingerprint; for them
    the command is tried at the context they were measured at."""
    def fp(c):
        return fingerprint_of(c, model_path, backend, was.get("engine", ""),
                              was.get("node", ""), was.get("gpus", []))
    now = fp(cmd)
    if now["speed"] == was.get("speed"):
        return True
    if was.get("speed_any_context"):
        return now["speed_any_context"] == was["speed_any_context"]
    return bool(context) and fp(_with_context(cmd, context))["speed"] == was.get("speed")


# ----------------------------------------------------------------- scores --

def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a pass rate (Wilson), sound for small n."""
    if n == 0:
        return 0.0, 1.0
    p = passed / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------ files --

def _append(path: Path, line: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def save_item(run_id: str, item: dict) -> None:
    _append(items_file(run_id), item)


def save_result(result: dict) -> None:
    _append(results_file(), result)


def results() -> list[dict]:
    """Every run on this node, oldest first."""
    try:
        lines = results_file().read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("id"):
            out.append(r)
    return out


def run_items(run_id: str) -> list[dict]:
    try:
        return [json.loads(x) for x in items_file(run_id).read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


def find_run(prefix: str) -> dict | None:
    hits = [r for r in results() if r["id"].startswith(prefix)]
    return hits[-1] if hits else None
