"""Disk-discovered model specs.

Models live under ``MODELS_DIR``. Override with the ``LLM_RUNNER_MODELS_DIR``
env var to point at an existing collection (e.g. /fast/ml/models), or persist
a choice with ``llmctl config models-dir <path>`` (env var still wins).

A "model" is either

* any ``*.gguf`` file under ``MODELS_DIR`` that is not an ``mmproj-*`` vision
  projector — served by ``llama-server`` (``backend="llama"``), or
* any directory under ``MODELS_DIR`` holding a Hugging Face checkpoint
  (``config.json`` + safetensors/bin weights) — served by ``vllm``
  (``backend="vllm"``), or by ``decider.serve`` when the directory also
  carries ``decider_config.json`` (``backend="decider"``), or
* any directory holding a diffusers pipeline (``model_index.json`` + a
  subfolder of weights per component, e.g. FLUX.1) — served by vLLM-Omni
  (``backend="omni"``) for image generation, or
* any directory holding a computer-vision model (an ONNX graph in Triton's
  layout, see :mod:`llm_runner.cv`) — served by ONNX Runtime
  (``backend="onnx"``) or Triton (``backend="triton"``).

The friendly key for a GGUF is its filename stem, lowercased; for an HF dir
it is the directory name, lowercased. If two models share a key (across
subfolders) the key is prefixed with the parent directory name to
disambiguate.

If the model's folder also contains a file matching ``*mmproj*.gguf``, it is
attached as the vision projector automatically.

Likewise, a sibling GGUF whose name marks it as a speculative-decoding drafter
(an MTP / "assistant" / draft head — see ``_DRAFT_NAME_HINTS``) is attached as
the base model's draft model instead of being listed as a model in its own
right. ``run`` then wires it up as ``--model-draft`` for faster generation.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from llm_runner import backends


def _resolve_models_dir() -> Path:
    env = os.environ.get("LLM_RUNNER_MODELS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    from llm_runner import config
    configured = config.get_models_dir()
    if configured:
        return configured
    repo_local = Path(__file__).resolve().parents[2] / "models"
    if repo_local.exists():
        return repo_local
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "llm-runner" / "models"


MODELS_DIR = _resolve_models_dir()


def strata_cache() -> Path:
    """Where Strata's prepared models go (``llmctl config strata-cache``):
    by default a hidden folder in the models dir, which discovery skips."""
    from llm_runner import config
    return config.get_path_setting("strata_cache") or (MODELS_DIR / ".strata-prepared")


# Substrings (matched against the lowercased filename stem) that mark a GGUF as
# a speculative-decoding drafter — an MTP / "assistant" / draft head that pairs
# with a base model rather than serving on its own. Such files are attached to
# their sibling base model (like an mmproj) instead of listed as standalone
# models. Canonical Gemma-4 MTP names match (`*-MTP.gguf`, `mtp-*.gguf`); the
# `-assistant` / `-draft` / `-eagle` variants cover other drafter conventions,
# and `dspark-*.gguf` is a DSpark block drafter (Inkling 2's, Unsloth's naming).
_DRAFT_NAME_HINTS = ("-mtp", "mtp-", "_mtp", "-assistant", "-draft", "-eagle",
                     "dspark-", "-dspark", "dflash-", "-dflash", "dflash2-", "-dflash2")


def _looks_like_draft(stem: str) -> bool:
    low = stem.lower()
    return any(hint in low for hint in _DRAFT_NAME_HINTS)


# A GGUF split into several files (llama.cpp's gguf-split): `x-00001-of-00003.gguf`
# and so on. llama-server takes the first and finds the rest beside it; llmctl
# lists the set as one model, keyed without the suffix (1.33).
_SPLIT = re.compile(r"^(?P<base>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})$")


def split_part(stem: str) -> tuple[str, int, int] | None:
    """``(base stem, index, count)`` of a split GGUF's file, else None."""
    m = _SPLIT.match(stem)
    if not m or not 1 <= int(m["i"]) <= int(m["n"]):
        return None
    return m["base"], int(m["i"]), int(m["n"])


def split_files(path: Path) -> list[Path]:
    """Every file of the set ``path`` belongs to that is on disk, first to
    last (just ``[path]`` for a single-file GGUF)."""
    part = split_part(path.stem)
    if part is None:
        return [path]
    base, _, n = part
    files = [path.with_name(f"{base}-{i:05d}-of-{n:05d}{path.suffix}") for i in range(1, n + 1)]
    return [f for f in files if f.exists()]


def is_engram_file(name: str) -> bool:
    """A standalone engram table (Qwen4's ``…-engram-Q8_0.gguf_file``): a
    model's swappable part (`run --engram`), not a model of its own."""
    low = name.lower()
    return "engram" in re.split(r"[-_.]+", low) and low.endswith((".gguf", ".gguf_file"))


def gguf_size(path: Path) -> int:
    """Bytes of a GGUF on disk, every file of a split one."""
    return sum(f.stat().st_size for f in split_files(path))


# `run --draft builtin`: draft with the checkpoint's own MTP layers (vllm).
BUILTIN_DRAFT = "builtin"


def builtin_drafter(model_path: Path) -> str | None:
    """vLLM's speculative method for the drafter a checkpoint carries itself:
    ``dspark`` for Inkling 2's block drafter (``mtp_config`` with the weights in
    ``mtp.safetensors``), ``mtp`` for MTP layers (Qwen3.5's
    ``mtp_num_hidden_layers``, DeepSeek/GLM's ``num_nextn_predict_layers``,
    Granite Docling V2's ``num_mtp_layers``).
    For a GGUF, ``mtp`` when it declares MTP layers
    (``<arch>.nextn_predict_layers``, Qwen4), which llama-server loads for
    ``--spec-type draft-mtp``. None without one."""
    if model_path.is_file() and model_path.suffix == ".gguf":
        meta = backends.gguf_metadata(model_path, lambda k: k == "general.architecture"
                                      or k.endswith(".nextn_predict_layers"))
        n = meta.get(f"{meta.get('general.architecture')}.nextn_predict_layers")
        return "mtp" if isinstance(n, int) and n > 0 else None
    if not model_path.is_dir():
        return None
    try:
        cfg = json.loads((model_path / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    if cfg.get("model_type") in ("inkling2", "inkling2_loop") and cfg.get("mtp_config"):
        return "dspark"
    for d in (cfg, cfg.get("text_config"), cfg.get("mtp_config")):
        if isinstance(d, dict) and any(
                isinstance(d.get(k), int) and d[k] > 0
                for k in ("mtp_num_hidden_layers", "num_nextn_predict_layers",
                          "num_mtp_layers")):
            return "mtp"
    return None


def draft_spec_type(draft: Path) -> str:
    """llama-server's ``--spec-type`` for a drafter file: a DSpark block
    drafter needs ``draft-dspark``, a DFlash(-2) one ``draft-dflash`` (Unsloth's
    ``dflash-*.gguf``); MTP heads and the rest take ``draft-mtp``."""
    name = draft.name.lower()
    return "draft-dspark" if "dspark" in name else \
        "draft-dflash" if "dflash" in name else "draft-mtp"


# The model's recommended sampling, as its original (safetensors) repo ships
# it. `download` saves that repo's generation_config.json beside the GGUF;
# GGUF repos rarely carry one, and the GGUF header rarely has general.sampling.
GENERATION_CONFIG = "generation_config.json"
# llama-server flag per generation_config key, and the neutral value a key the
# file leaves out gets (as vLLM reads it): only what the model asks for applies.
_SAMPLING_FLAGS = (("temperature", "--temp", 1.0), ("top_p", "--top-p", 1.0),
                   ("top_k", "--top-k", 0), ("min_p", "--min-p", 0.0))


def generation_config(model_path: Path) -> dict:
    """The sampling keys of the generation_config.json beside a GGUF (or in a
    checkpoint dir); {} when there is none or it sets no sampling."""
    folder = model_path if model_path.is_dir() else model_path.parent
    try:
        data = json.loads((folder / GENERATION_CONFIG).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, _, _ in _SAMPLING_FLAGS:
        v = data.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v
    return out


def sampling_args(model_path: Path, skip: list[str] = ()) -> list[str]:
    """llama-server default-sampling flags from the model's generation config
    (none when it has no config). A flag already in ``skip`` (-X) is left to it."""
    found = generation_config(model_path)
    if not found:
        return []
    args: list[str] = []
    for key, flag, neutral in _SAMPLING_FLAGS:
        if flag in skip:
            continue
        v = found.get(key, neutral)
        if key == "top_k":
            v = max(int(v), 0)          # HF's "off" can be -1 or 0; llama's is 0
        args += [flag, f"{v:g}" if isinstance(v, float) else str(v)]
    return args


def sampling_summary(model_path: Path) -> str:
    """``temp 1, top-p 0.95, top-k 64, min-p 0`` for the menu."""
    a = sampling_args(model_path)
    names = {"--temp": "temp", "--top-p": "top-p", "--top-k": "top-k", "--min-p": "min-p"}
    parts = []
    for flag, value in zip(a[::2], a[1::2]):
        parts.append(f"{names[flag]} {'off' if flag == '--top-k' and value == '0' else value}")
    return ", ".join(parts)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_path: Path  # GGUF file (llama) or checkpoint directory (vllm)
    mmproj_path: Path | None
    size: int
    draft_path: Path | None = None
    backend: str = backends.LLAMA
    # HF checkpoints declare vision in config.json rather than via an mmproj.
    hf_vision: bool = False
    # Calibrated decision model (e.g. Quyet): needs its own prompt + letter
    # readout client; plain chat output is meaningless.
    decision: bool = False

    @property
    def has_vision(self) -> bool:
        return self.mmproj_path is not None or self.hf_vision

    @property
    def has_draft(self) -> bool:
        return self.draft_path is not None


# Substrings that mark a GGUF as an embedding model, so `run` can default to
# --embeddings without an explicit flag. Matched case-insensitively against the
# model's filename stem. Override either way with --embeddings/--no-embeddings.
# Whole name tokens (split on - _ . and spaces) that mark an embedding model,
# and token prefixes ("embedding", "embeddinggemma"). Substrings would misfire:
# "gte" is in "imgtest", "e5" in many version strings.
_EMBEDDING_NAME_TOKENS = frozenset({"bge", "e5", "gte", "minilm"})
_EMBEDDING_NAME_PREFIXES = ("embed",)
# config.json architectures that generate text; such a folder is never
# started as an embedding model, whatever its name says.
_GENERATIVE_ARCH = re.compile(r"For(CausalLM|ConditionalGeneration|ImageTextToText)$")


def looks_like_embedding_model(name: str, path: Path | None = None) -> bool:
    """Guess embedding mode from a model's name (a reranker's too: it runs in
    llama-server's embeddings mode), unless ``path`` (an HF folder) declares a
    text-generating architecture."""
    if path is not None and path.is_dir():
        try:
            archs = json.loads((path / "config.json").read_text()).get("architectures") or []
        except (OSError, ValueError, AttributeError):
            archs = []
        if any(_GENERATIVE_ARCH.search(str(a)) for a in archs):
            return False
    tokens = _name_tokens(name)
    return looks_like_reranker(name) or any(
        t in _EMBEDDING_NAME_TOKENS or t.startswith(_EMBEDDING_NAME_PREFIXES) for t in tokens)


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[-_.\s]+", name.lower()) if t]


def looks_like_reranker(name: str) -> bool:
    """A reranker by its name (bge-reranker-v2-m3, Qwen3-Reranker-0.6B, jina-reranker).
    llama-server serves /v1/rerank only in embeddings mode with rank pooling
    (`--reranking`); with cls pooling it answers 501."""
    return any(t.startswith("rerank") for t in _name_tokens(name))


def _find_mmproj(folder: Path) -> Path | None:
    matches = sorted(f for f in folder.glob("*.gguf") if "mmproj" in f.name.lower())
    return matches[0] if matches else None


def _find_draft(folder: Path) -> Path | None:
    matches = sorted(
        f for f in folder.glob("*.gguf")
        if "mmproj" not in f.name.lower() and _looks_like_draft(f.stem)
    )
    return matches[0] if matches else None


def _find_hf_dirs(base: Path) -> list[Path]:
    """Checkpoint directories under ``base`` (outermost only — a nested
    ``vision_tower/config.json`` inside a checkpoint is not its own model),
    and diffusers pipelines, whose ``transformer/``, ``vae/``, ... each look
    like a checkpoint but are components of the one model, and CV model
    folders (the folder holding ``1/model.onnx``, not ``1/``)."""
    from llm_runner import cv
    # One walk for every marker; hidden folders (.cache/, an install still
    # being verified) are skipped.
    by_name: dict[str, list[Path]] = {}
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in files:
            key = "*.onnx" if f.endswith(".onnx") else f
            by_name.setdefault(key, []).append(Path(root) / f)
    found: list[Path] = []

    def is_cv(d: Path) -> bool:
        return cv.is_cv_dir(d) and not backends.is_hf_model_dir(d)
    for marker, is_model in (("model_index.json", backends.is_diffusers_dir),
                             (cv.MODEL_TOML, is_cv), (cv.SPEC_TOML, is_cv),
                             (cv.CONFIG_PBTXT, is_cv), ("*.onnx", is_cv),
                             ("config.json", backends.is_hf_model_dir)):
        for f in sorted(by_name.get(marker, [])):
            d = f.parent
            if marker == "*.onnx" and d.name in (cv.VERSION_DIR, "onnx") and d != base:
                d = d.parent
            if d == base or any(d.is_relative_to(x) for x in found):
                continue
            if is_model(d):
                found.append(d)
    return sorted(found)


def discover_models(models_dir: Path | None = None) -> dict[str, ModelSpec]:
    """Walk MODELS_DIR and return {key: ModelSpec} for every GGUF (minus
    companions), every HF checkpoint directory and every ``.litertlm`` file."""
    base = models_dir or MODELS_DIR
    if not base.exists():
        return {}

    candidates: list[Path] = [
        p for p in sorted(base.rglob("*.gguf"))
        if "mmproj" not in p.name.lower() and not _looks_like_draft(p.stem)
        # Not in an install that's still being verified (.install-*), etc.
        and not any(part.startswith(".") for part in p.relative_to(base).parts[:-1])
        # A split GGUF is its first file; the others come with it.
        and (split_part(p.stem) or ("", 1, 1))[1] == 1 and not is_engram_file(p.name)
    ]
    hf_dirs = _find_hf_dirs(base)
    # LiteRT-LM's single-file models (the litert backend).
    candidates += [p for p in sorted(base.rglob("*" + backends.LITERT_SUFFIX))
                   if not any(part.startswith(".") for part in p.relative_to(base).parts[:-1])]

    # Group by preferred key so collisions can be disambiguated by parent.
    by_key: dict[str, list[Path]] = {}
    for p in candidates:
        by_key.setdefault((split_part(p.stem) or (p.stem,))[0].lower(), []).append(p)
    for d in hf_dirs:
        by_key.setdefault(dir_key(d, base), []).append(d)

    specs: dict[str, ModelSpec] = {}
    for stem, paths in by_key.items():
        for p in paths:
            key = stem if len(paths) == 1 else f"{_owner(p, base)}/{stem}"
            if p.is_dir():
                backend = backends.infer_backend(p)
                cv_model = backend == backends.ONNX
                specs[key] = ModelSpec(
                    key=key,
                    model_path=p,
                    mmproj_path=None,
                    size=backends.hf_dir_size(p),
                    backend=backend,
                    hf_vision=not cv_model and backends.hf_has_vision(p),
                    decision=not cv_model and backends.is_decision_model(p),
                )
            elif p.suffix == backends.LITERT_SUFFIX:
                specs[key] = ModelSpec(
                    key=key,
                    model_path=p,
                    mmproj_path=None,
                    size=p.stat().st_size,
                    backend=backends.LITERT,
                    hf_vision=backends.litert_has_vision(p),
                )
            else:
                specs[key] = ModelSpec(
                    key=key,
                    model_path=p,
                    mmproj_path=_find_mmproj(p.parent),
                    size=gguf_size(p),
                    draft_path=_find_draft(p.parent),
                    decision=backends.is_decision_model(p),
                )
    return dict(sorted(specs.items()))


def _owner(p: Path, base: Path) -> str:
    """What tells two same-named models apart: the model folder holding the
    file (``qwen3.5-4b`` for ``qwen3.5-4b/gguf/x.gguf``, not ``gguf``)."""
    try:
        rel = p.resolve().relative_to(base.resolve()).parts
    except ValueError:
        return p.parent.name.lower()
    return (rel[0] if len(rel) > 1 else p.parent.name).lower()


def dir_key(d: Path, base: Path) -> str:
    """A directory model's key: its folder's name, or for one inside a model
    folder (``inkling-2-mini/checkpoint``) the path joined by '-'
    (``inkling-2-mini-checkpoint``), so every model's ``checkpoint/`` differs."""
    try:
        rel = d.resolve().relative_to(base.resolve())
    except ValueError:
        return d.name.lower()
    return "-".join(part.lower() for part in rel.parts) or d.name.lower()


def default_group(model_path: Path, models_dir: Path | None = None) -> str:
    """The group a model joins by default: the top folder under MODELS_DIR,
    which by the layout convention holds the variants of one model, as files
    (``gemma-4-26b-a4b-it/…-Q4_K_M.gguf``, ``…-Q8_0.gguf``) or as one subfolder
    per format (``inkling-2-mini/gguf/…``, ``inkling-2-mini/checkpoint/``,
    ``…/cv/``). "" for a model right in MODELS_DIR: a GGUF there has no
    folder, and a top-level directory model's name is its key."""
    base = (models_dir or MODELS_DIR).resolve()
    path = Path(model_path).resolve()
    if not path.is_relative_to(base) or path == base:
        return ""
    rel = path.relative_to(base).parts
    if len(rel) < 2:
        return ""
    return rel[0].lower()


def legacy_keys(specs: dict) -> dict[str, str]:
    """``{old name: key}`` for directory models inside a model folder, so the
    old names keep working: their folder's own name, the key before 1.24
    (``hf-text`` is now ``winnow-12b-hf-text``), and the model folder's name,
    the key of a download before 1.51 (``qwen3-8b`` is now
    ``qwen3-8b-checkpoint``), when it's the only model in there."""
    out: dict[str, list[str]] = {}
    folders: dict[str, list[str]] = {}
    for key, spec in specs.items():
        if top := default_group(spec.model_path):
            folders.setdefault(top, []).append(key)
    for top, keys in folders.items():
        if len(keys) == 1 and specs[keys[0]].model_path.is_dir():
            out[top] = keys
    for key, spec in specs.items():
        if spec.model_path.is_dir() and key != spec.model_path.name.lower():
            names = out.setdefault(spec.model_path.name.lower(), [])
            if key not in names:
                names.append(key)
    return {old: keys[0] for old, keys in out.items() if len(keys) == 1 and old not in specs}


def resolve_key(name: str, specs: dict) -> tuple[str | None, str | None]:
    """``(key, note)`` for a model name: a key as is, an old name with a note."""
    if name in specs:
        return name, None
    new = legacy_keys(specs).get(name.lower())
    if new:
        return new, f"note: '{name}' is now '{new}' (the model folder is part of its name)"
    return None, None


def split_groups(group: str | None) -> list[str]:
    """The names in a recorded group: ``run --group a --group b`` records
    ``"a,b"`` (a comma is not allowed in a name), the first being the one
    shown and the one older llmctl routes by."""
    return [g for g in (group or "").split(",") if g]


def group_of(name: str, backend: str, model_path: str, group: str | None) -> str:
    """An instance's group: the recorded one, else (launched before groups
    were recorded) the default its launch would have given it."""
    if group is not None:
        return group
    if not model_path or backend not in (backends.LLAMA, *backends.PROXIES):
        return ""
    base = default_group(Path(model_path))
    if backend in backends.PROXIES:
        return f"{base}{backends.PROXIES[backend].suffix}" if base else ""
    return "" if base == name else base
