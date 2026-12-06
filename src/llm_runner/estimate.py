"""How much GPU memory a llama launch will take, before starting it (1.23).

`llmctl run MODEL … --estimate` resolves the launch as `run` would (profile,
menu, defaults) and adds up, from the exact llama-server command:

* the weights on the GPU (a share of them with ``--n-gpu-layers`` below all),
* the vision projector (unless off, or kept on the CPU), and the drafter,
* the KV cache, from the GGUF's own layout: per layer, KV heads × (key + value
  length) per token, for the whole context on full-attention layers and only
  the sliding window (per slot, plus one micro-batch) on sliding ones,
* a sparse-attention indexer's key cache (Qwen4: one key row per
  full-attention layer and token, 1.36),
* a drafter's per-token cost (a DFlash/DSpark drafter's own KV and the target
  hidden states it reads). A model's own MTP layers (``--spec-type draft-mtp``)
  run in a draft context of their own: their weights, KV and indexer cache for
  the whole context, and a compute buffer. Without MTP they aren't loaded.
* a compute buffer, plus the attention mask that grows with the context,
* what the first big image adds (``first_image``): Qwen-VL and Kimi projectors
  warm up on a smaller image than the largest they take, so the encoder's
  buffer grows on the first big one; counted so a launch that would run out
  there doesn't look like it fits.

The per-token drafter cost and the compute buffer are calibrated against
servers measured on an RTX 4090 (2026-11-28): Inkling 2 Mini with its DSpark
drafter at 32k and 143k, Gemma 4 31B at 32k. Expect about ±3%. The MTP draft
context, the mask and the first image are from Qwen4-35B-A3B (2026-12-06):
llama.cpp's buffer report on the CPU, and the 4090 at 64k-96k.
"""
from __future__ import annotations

import functools
import re
from pathlib import Path

from llm_runner import backends

# A compute buffer (graph scratch, outputs) and the CUDA context's own share.
COMPUTE_MIB = 900
# An MTP draft context's compute buffer, beside its attention mask (Qwen4 on
# the 4090: 228 MiB at 64k, 100 + 2 masks).
MTP_COMPUTE_MIB = 100
# Projectors that warm up on fewer image tokens than they take (llama.cpp
# mtmd-model.cpp, b12977): {projector: (max tokens, warmup tokens)}. The
# others warm up at their largest image.
_WARM_SMALL = {"qwen2vl_merger": (4096, 46 * 46), "qwen25vl_merger": (4096, 46 * 46),
               "qwen3vl_merger": (4096, 46 * 46), "ling3vl": (4096, 46 * 46),
               "kimivl": (1024, 256), "kimik31": (4096, 46 * 46)}
# The encoder's buffer per extra image patch, in f32 values per unit of
# (feed-forward + 3 × embedding): Qwen4's projector took 540 MiB more for
# 7,920 more patches (1152 / 4304).
_IMAGE_F32_PER_UNIT = 2.3
# Bytes per KV element by --cache-type (q8_0: 34 bytes per 32, q4_0: 18 per 32).
_KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32,
             "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}
MIB = 1 << 20


def _flag(cmd: list[str], *names: str) -> str | None:
    for i, a in enumerate(cmd[:-1]):
        if a in names:
            return cmd[i + 1]
    return None


def _per_layer(value, n: int) -> list:
    if isinstance(value, list):
        return (value + [value[-1]] * n)[:n] if value else [0] * n
    return [value] * n


def layout(path: Path) -> dict | None:
    """The attention layout a GGUF declares (None if it isn't one)."""
    meta = backends.gguf_metadata(path, lambda k: k == "general.architecture" or any(
        k.endswith(s) for s in (".block_count", ".embedding_length", ".attention.head_count",
                                ".attention.head_count_kv", ".attention.key_length",
                                ".attention.value_length", ".attention.key_length_swa",
                                ".attention.value_length_swa", ".attention.sliding_window",
                                ".attention.sliding_window_pattern",
                                ".attention.shared_kv_layers", ".target_layers",
                                ".attention.recurrent_layers", ".full_attention_interval",
                                ".ssm.conv_kernel", ".ssm.state_size", ".ssm.group_count",
                                ".ssm.inner_size", ".nextn_predict_layers",
                                ".attention.indexer.key_length",
                                ".attention.compress_ratios")))
    arch = meta.get("general.architecture")
    if not arch:
        return None

    def get(key, default=None):
        return meta.get(f"{arch}.{key}", default)
    n = get("block_count")
    if not isinstance(n, int) or n <= 0:
        return None
    heads = _per_layer(get("attention.head_count", 0), n)
    embd = get("embedding_length") or 0
    head_dim = (embd // heads[0]) if heads[0] else 0
    k_full = get("attention.key_length") or head_dim
    v_full = get("attention.value_length") or k_full
    window = get("attention.sliding_window")
    pattern = get("attention.sliding_window_pattern")
    if isinstance(pattern, list):
        swa = _per_layer(pattern, n)
    elif isinstance(pattern, int) and pattern > 0 and window:
        swa = [(i + 1) % pattern != 0 for i in range(n)]
    else:
        swa = [False] * n          # no pattern: every layer attends to the whole context
    kv_heads = _per_layer(get("attention.head_count_kv", heads[0]), n)
    # A hybrid (Qwen3.5/3.6, Qwen4): its linear-attention layers keep a small
    # fixed state instead of a KV cache. The GGUF flags them, or says every
    # Nth layer is a full-attention one.
    recurrent = get("attention.recurrent_layers")
    interval = get("full_attention_interval")
    if isinstance(recurrent, list) and len(recurrent) == n:
        rec = [bool(x) for x in recurrent]
    elif isinstance(interval, int) and interval > 1 and get("ssm.state_size"):
        rec = [(i + 1) % interval != 0 for i in range(n)]
    else:
        rec = [False] * n
    kv_heads = [0 if r else h for h, r in zip(kv_heads, rec)]
    inner, state = get("ssm.inner_size") or 0, get("ssm.state_size") or 0
    groups, conv = get("ssm.group_count") or 1, get("ssm.conv_kernel") or 0
    # f32 per sequence: the recurrent state, and the convolution's last tokens.
    state_bytes = 4 * (inner * state + max(conv - 1, 0) * (inner + 2 * groups * state))
    # Sparse attention (Qwen4): an indexer caches one key row per token on
    # each full-attention layer; Qwen4's k-pool keeps the pooled key beside it.
    idx = get("attention.indexer.key_length") or 0
    ratios = get("attention.compress_ratios")
    if idx and arch == "qwen4exp" and isinstance(ratios, list) and any(ratios):
        idx *= 2
    nextn = get("nextn_predict_layers")
    return {"arch": arch, "layers": n, "embd": embd, "kv_heads": kv_heads,
            "nextn": nextn if isinstance(nextn, int) and 0 < nextn < n else 0,
            "indexer_k": idx,
            "recurrent_layers": sum(rec), "recurrent_state": state_bytes * sum(rec),
            "k": k_full, "v": v_full,
            "k_swa": get("attention.key_length_swa") or k_full,
            "v_swa": get("attention.value_length_swa") or v_full,
            "window": window or 0, "swa": [bool(x) for x in swa],
            "shared_kv": bool(get("attention.shared_kv_layers")),
            "target_layers": get("target_layers") or []}


def kv_bytes(lay: dict, ctx: int, slots: int, ubatch: int, k_type: str, v_type: str,
             mtp: bool = False) -> dict:
    """KV cache bytes: full-attention layers hold the whole context (all
    slots share it); sliding ones a window per slot plus one micro-batch.
    A sparse-attention indexer adds a key row per token on full layers. The
    MTP layers (the last ``nextn``) get theirs only with ``mtp``, in the
    draft context (``"mtp"``)."""
    kb, vb = _KV_BYTES.get(k_type, 2.0), _KV_BYTES.get(v_type, 2.0)
    swa_tokens = min(ctx, -(-(lay["window"] * slots + ubatch) // 256) * 256)
    full = swa = indexer = draft = 0.0
    full_layers = 0
    first_mtp = lay["layers"] - lay.get("nextn", 0)
    for i, (heads, sliding) in enumerate(zip(lay["kv_heads"], lay["swa"])):
        if not heads:
            continue                                    # a recurrent/SSM layer
        if sliding:
            size = heads * (lay["k_swa"] * kb + lay["v_swa"] * vb) * swa_tokens
        else:
            size = (heads * (lay["k"] * kb + lay["v"] * vb) + lay.get("indexer_k", 0) * kb) * ctx
        if i >= first_mtp:
            draft += size if mtp else 0
        elif sliding:
            swa += size
        else:
            idx = lay.get("indexer_k", 0) * kb * ctx
            full += size - idx
            indexer += idx
            full_layers += 1
    return {"full": full, "sliding": swa, "indexer": indexer, "mtp": draft,
            "full_layers": full_layers,
            "sliding_layers": sum(1 for i, (h, s) in enumerate(zip(lay["kv_heads"], lay["swa"]))
                                  if h and s and i < first_mtp)}


def llama(cmd: list[str]) -> dict:
    """The estimate for a llama-server command (llmctl's own, as `run` builds it)."""
    model = Path(_flag(cmd, "--model", "-m") or "")
    ctx = int(_flag(cmd, "--ctx-size", "-c") or 4096)
    par = _flag(cmd, "--parallel", "-np")
    slots = int(par) if par and par.lstrip("-").isdigit() and int(par) > 0 else 4
    ubatch = int(_flag(cmd, "--ubatch-size", "-ub") or 512)
    k_type = _flag(cmd, "--cache-type-k", "-ctk") or "f16"
    v_type = _flag(cmd, "--cache-type-v", "-ctv") or "f16"
    ngl = _flag(cmd, "--n-gpu-layers", "-ngl", "--gpu-layers")
    mmproj = _flag(cmd, "--mmproj")
    draft = _flag(cmd, "--spec-draft-model", "--model-draft", "-md")
    # The model's own MTP layers as the drafter (`run --draft builtin`, 1.33).
    mtp = not draft and _flag(cmd, "--spec-type") == "draft-mtp"
    out: dict = {"context": ctx, "slots": slots, "kv_type": k_type if k_type == v_type
                 else f"{k_type}/{v_type}", "parts": {}, "notes": []}
    lay = layout(model) if model.is_file() else None
    files = [f for f in model_files(cmd) if f.is_file()] if model.is_file() else []
    total = sum(f.stat().st_size for f in files)
    if lay and lay["nextn"] and not mtp:
        # Without MTP, llama.cpp doesn't load the MTP layers' weights.
        first = lay["layers"] - lay["nextn"]
        total -= sum(size for name, size in tensors(files).items()
                     if (m := re.match(r"blk\.(\d+)\.", name)) and int(m.group(1)) >= first)
    weights = total
    share = 1.0
    if files and engram_in_ram(cmd) and (eb := engram_bytes(files)):
        weights -= eb
        out["notes"].append(f"the per-layer embedding table (engram) in system RAM "
                            f"({eb / (1 << 30):.1f} GiB)")
    if lay and ngl and ngl.isdigit() and int(ngl) < lay["layers"] + 1:
        share = int(ngl) / (lay["layers"] + 1)
        out["notes"].append(f"{ngl} of {lay['layers'] + 1} layers on the GPU")
    per = experts(model) if model.is_file() else ()
    n_cpu = cpu_moe_layers(cmd, len(per)) if per else 0
    if n_cpu:
        moved = sum(per[:n_cpu])
        weights -= moved
        out["notes"].append(f"the experts of {n_cpu} of {len(per)} layers in system RAM "
                            f"({moved / (1 << 30):.1f} GiB)")
    out["parts"]["weights"] = weights * share
    if mmproj and "--no-mmproj-offload" not in cmd and Path(mmproj).is_file():
        out["parts"]["projector"] = Path(mmproj).stat().st_size
        first = first_image_bytes(Path(mmproj), _flag(cmd, "--image-max-tokens"))
        if first:
            out["parts"]["first_image"] = first
            out["notes"].append(f"the first big image needs {first / MIB:,.0f} MiB more "
                                "(the image encoder warms up on a smaller one)")
    # The attention mask: a row per context token for each micro-batch (f16).
    mask = ctx * ubatch * 2
    if lay:
        kv = kv_bytes(lay, ctx, slots, ubatch, k_type, v_type, mtp=mtp)
        out["parts"]["kv_cache"] = (kv["full"] + kv["sliding"]) * share
        if kv["indexer"]:
            out["parts"]["indexer_cache"] = kv["indexer"] * share
        if mtp and lay["nextn"]:
            out["parts"]["mtp_context"] = kv["mtp"] + MTP_COMPUTE_MIB * MIB + 2 * mask
        if lay["recurrent_state"]:
            out["parts"]["recurrent_state"] = lay["recurrent_state"] * slots * share
        out["layout"] = {"arch": lay["arch"], "layers": lay["layers"],
                         "full_attention_layers": kv["full_layers"],
                         "sliding_layers": kv["sliding_layers"], "window": lay["window"],
                         **({"recurrent_layers": lay["recurrent_layers"]}
                            if lay["recurrent_layers"] else {})}
    else:
        out["notes"].append("no GGUF layout: the KV cache isn't counted")
    if draft and Path(draft).is_file():
        out["parts"]["drafter"] = Path(draft).stat().st_size
        dlay = layout(Path(draft))
        if dlay and not dlay["shared_kv"]:
            dkv = kv_bytes(dlay, ctx, 1, ubatch, k_type, v_type)
            extra = dkv["full"] + dkv["sliding"]
            # A DFlash/DSpark drafter also keeps the target's hidden states from
            # the layers it reads, for every token (f16; calibrated: one fewer).
            if dlay["target_layers"] and lay:
                extra += (len(dlay["target_layers"]) - 1) * lay["embd"] * 2 * ctx
            out["parts"]["drafter_context"] = extra
    out["parts"]["compute"] = COMPUTE_MIB * MIB + mask
    out["mib"] = round(sum(out["parts"].values()) / MIB)
    out["parts"] = {k: round(v / MIB) for k, v in out["parts"].items()}
    if model.is_file() and out["parts"]["weights"] < round(total / MIB):
        # Weights left in system RAM (--n-gpu-layers below all, --cpu-moe, an engram).
        out["cpu_mib"] = round(total / MIB) - out["parts"]["weights"]
    return out


# llama.cpp's --n-cpu-moe N keeps these tensors of blocks 0..N-1 in system RAM.
_EXPERTS = re.compile(r"blk\.(\d+)\.ffn_(up|down|gate|gate_up)_(ch|)exps")
# What `--cpu-moe auto` leaves free on the GPU beyond the estimate.
AUTO_MARGIN_MIB = 512


# A per-layer token embedding table: Qwen4's engram (n-gram embeddings),
# Gemma's PLE. One big lookup table read a few rows per token; llama.cpp keeps
# it with the input layer in system RAM (and, over 4 GiB, reads it from disk on
# demand), so it takes no GPU memory unless an -ot sends it there (1.33).
ENGRAM_TENSOR = "per_layer_token_embd"


def first_image_bytes(mmproj: Path, max_tokens: str | None = None) -> int:
    """What the image encoder adds on the first image bigger than its warmup
    one (0 for projectors that warm up at their largest)."""
    meta = backends.gguf_metadata(mmproj, lambda k: k.startswith("clip."))
    kind = meta.get("clip.projector_type") or meta.get("clip.vision.projector_type")
    if kind not in _WARM_SMALL:
        return 0
    most, warm = _WARM_SMALL[kind]
    patch = meta.get("clip.vision.patch_size") or 14
    merge = meta.get("clip.vision.spatial_merge_size") or 2
    pixels = meta.get("clip.vision.image_max_pixels")
    if isinstance(pixels, int) and pixels > 0:
        most = pixels // (patch * patch * merge * merge)
    if max_tokens and max_tokens.isdigit():
        most = int(max_tokens)
    unit = (meta.get("clip.vision.feed_forward_length") or 0) + \
        3 * (meta.get("clip.vision.embedding_length") or 0)
    return int(max(0, most - warm) * merge * merge * _IMAGE_F32_PER_UNIT * unit * 4)


def model_files(cmd: list[str]) -> list[Path]:
    """The GGUF files a llama-server command loads: the model, then the files
    of its split set, or the ones ``--ple``/``--shard`` names instead."""
    from llm_runner.registry import split_files
    model = Path(_flag(cmd, "--model", "-m") or "")
    extra = [Path(x) for i, a in enumerate(cmd[:-1]) if a in ("--ple", "--shard")
             for x in cmd[i + 1].split(",") if x]
    return [model, *extra] if extra else split_files(model)


@functools.lru_cache(maxsize=32)
def _tensors(files: tuple[str, ...], mtimes: tuple[float, ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in files:
        out.update(backends.gguf_tensors(Path(f)))
    return out


def tensors(files: list[Path]) -> dict[str, int]:
    """``{tensor: bytes}`` over every file of a (split) GGUF."""
    try:
        return _tensors(tuple(str(f) for f in files), tuple(f.stat().st_mtime for f in files))
    except OSError:
        return {}



def engram_bytes(files: list[Path]) -> int:
    """Bytes of the engram table in these files (0 without one)."""
    return sum(size for name, size in tensors(files).items() if name.startswith(ENGRAM_TENSOR))


def engram_in_ram(cmd: list[str]) -> bool:
    """Whether the command leaves the engram in system RAM: always, unless an
    ``-ot``/``--override-tensor`` puts it on a GPU."""
    for i, a in enumerate(cmd[:-1]):
        if a in ("-ot", "--override-tensor"):
            for rule in cmd[i + 1].split(","):
                pattern, _, where = rule.partition("=")
                if ENGRAM_TENSOR in pattern and where.upper() != "CPU":
                    return False
    return True


@functools.lru_cache(maxsize=32)
def _experts(path: str, mtime: float) -> tuple[int, ...]:
    tensors = tensors_of_split(Path(path))
    per: dict[int, int] = {}
    for name, size in tensors.items():
        m = _EXPERTS.match(name)
        if m:
            per[int(m.group(1))] = per.get(int(m.group(1)), 0) + size
    return tuple(per.get(i, 0) for i in range(max(per) + 1)) if per else ()


def tensors_of_split(path: Path) -> dict[str, int]:
    from llm_runner.registry import split_files
    return tensors(split_files(path))


def experts(path: Path) -> tuple[int, ...]:
    """Bytes of MoE expert weights in each block, by block index (1.29); empty
    for a dense model (or no GGUF)."""
    try:
        return _experts(str(path), path.stat().st_mtime)
    except OSError:
        return ()


def cpu_moe_layers(cmd: list[str], n_layers: int) -> int:
    """How many blocks' experts a llama-server command keeps in RAM."""
    if "--cpu-moe" in cmd or "-cmoe" in cmd:
        return n_layers
    n = _flag(cmd, "--n-cpu-moe", "-ncmoe")
    return min(int(n), n_layers) if n and n.isdigit() else 0


def pick_cpu_moe(cmd: list[str], free_mib: int) -> int | None:
    """``--cpu-moe auto``: the fewest blocks whose experts must go to RAM for
    the launch (``cmd`` without any) to fit ``free_mib`` with
    :data:`AUTO_MARGIN_MIB` to spare. None if even all of them aren't enough."""
    model = Path(_flag(cmd, "--model", "-m") or "")
    per = experts(model)
    need = llama(cmd)["mib"] + AUTO_MARGIN_MIB
    moved = 0
    for n in range(len(per) + 1):
        if need - moved / MIB <= free_mib:
            return n
        if n < len(per):
            moved += per[n]
    return None


def placement(cmd: list[str]) -> dict | None:
    """How much of a llama model's weights its command puts on the GPU (1.29):
    ``{"gpu_pct", "cpu_mib"}``; None without the GGUF.

    llmctl always passes ``--n-gpu-layers`` and ``--ctx-size``, and llama.cpp's
    ``--fit`` moves nothing when they're set (it aborts on a user-set layer
    count), so the command says it exactly: ``--n-gpu-layers`` below all
    layers, ``--n-cpu-moe``/``--cpu-moe`` for MoE experts."""
    try:
        total = sum(f.stat().st_size for f in model_files(cmd))
    except OSError:
        return None
    if total <= 0:
        return None
    cpu = llama(cmd).get("cpu_mib", 0)
    return {"gpu_pct": 100 if not cpu else min(99, int(100 - 100 * cpu * MIB / total)),
            "cpu_mib": cpu}


def placement_text(p: dict | None) -> str:
    """``ps``'s GPU column: 100%, 35%, or - (not a host llama model)."""
    return "-" if p is None else f"{p['gpu_pct']}%"


def fits(mib: int, runtime: dict | None) -> dict:
    """Against this machine's GPUs: their free memory (``None`` if unknown)."""
    from llm_runner import gpu
    seen = gpu.visible(gpu.gpus(), (runtime or {}).get("gpus"))
    free = [g.free_mib for g in seen if g.free_mib is not None]
    total = [g.total_mib for g in seen if g.total_mib is not None]
    return {"gpus": [g.as_dict() for g in seen],
            "free_mib": sum(free) if free else None,
            "total_mib": sum(total) if total else None,
            "fits_now": (mib <= sum(free)) if free else None,
            "fits_empty": (mib <= sum(total)) if total else None}
