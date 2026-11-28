"""How much GPU memory a llama launch will take, before starting it (1.23).

`llmctl run MODEL … --estimate` resolves the launch as `run` would (profile,
menu, defaults) and adds up, from the exact llama-server command:

* the weights on the GPU (a share of them with ``--n-gpu-layers`` below all),
* the vision projector (unless off, or kept on the CPU), and the drafter,
* the KV cache, from the GGUF's own layout: per layer, KV heads × (key + value
  length) per token, for the whole context on full-attention layers and only
  the sliding window (per slot, plus one micro-batch) on sliding ones,
* a drafter's per-token cost (a DFlash/DSpark drafter's own KV and the target
  hidden states it reads; an MTP drafter shares the target's cache),
* a compute buffer.

The per-token drafter cost and the compute buffer are calibrated against
servers measured on an RTX 4090 (2026-11-28): Inkling 2 Mini with its DSpark
drafter at 32k and 143k, Gemma 4 31B at 32k. Expect about ±3%.
"""
from __future__ import annotations

from pathlib import Path

from llm_runner import backends

# A compute buffer (graph scratch, outputs) and the CUDA context's own share.
COMPUTE_MIB = 900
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
                                ".attention.shared_kv_layers", ".target_layers")))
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
    return {"arch": arch, "layers": n, "embd": embd, "kv_heads": _per_layer(
                get("attention.head_count_kv", heads[0]), n),
            "k": k_full, "v": v_full,
            "k_swa": get("attention.key_length_swa") or k_full,
            "v_swa": get("attention.value_length_swa") or v_full,
            "window": window or 0, "swa": [bool(x) for x in swa],
            "shared_kv": bool(get("attention.shared_kv_layers")),
            "target_layers": get("target_layers") or []}


def kv_bytes(lay: dict, ctx: int, slots: int, ubatch: int, k_type: str, v_type: str) -> dict:
    """KV cache bytes: full-attention layers hold the whole context (all
    slots share it); sliding ones a window per slot plus one micro-batch."""
    kb, vb = _KV_BYTES.get(k_type, 2.0), _KV_BYTES.get(v_type, 2.0)
    swa_tokens = min(ctx, -(-(lay["window"] * slots + ubatch) // 256) * 256)
    full = swa = 0.0
    full_layers = 0
    for heads, sliding in zip(lay["kv_heads"], lay["swa"]):
        if not heads:
            continue                                    # a recurrent/SSM layer
        if sliding:
            swa += heads * (lay["k_swa"] * kb + lay["v_swa"] * vb) * swa_tokens
        else:
            full += heads * (lay["k"] * kb + lay["v"] * vb) * ctx
            full_layers += 1
    return {"full": full, "sliding": swa, "full_layers": full_layers,
            "sliding_layers": sum(1 for h, s in zip(lay["kv_heads"], lay["swa"]) if h and s)}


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
    out: dict = {"context": ctx, "slots": slots, "kv_type": k_type if k_type == v_type
                 else f"{k_type}/{v_type}", "parts": {}, "notes": []}
    lay = layout(model) if model.is_file() else None
    weights = model.stat().st_size if model.is_file() else 0
    share = 1.0
    if lay and ngl and ngl.isdigit() and int(ngl) < lay["layers"] + 1:
        share = int(ngl) / (lay["layers"] + 1)
        out["notes"].append(f"{ngl} of {lay['layers'] + 1} layers on the GPU")
    out["parts"]["weights"] = weights * share
    if mmproj and "--no-mmproj-offload" not in cmd and Path(mmproj).is_file():
        out["parts"]["projector"] = Path(mmproj).stat().st_size
    if lay:
        kv = kv_bytes(lay, ctx, slots, ubatch, k_type, v_type)
        out["parts"]["kv_cache"] = (kv["full"] + kv["sliding"]) * share
        out["layout"] = {"arch": lay["arch"], "layers": lay["layers"],
                         "full_attention_layers": kv["full_layers"],
                         "sliding_layers": kv["sliding_layers"], "window": lay["window"]}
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
    out["parts"]["compute"] = COMPUTE_MIB * MIB
    out["mib"] = round(sum(out["parts"].values()) / MIB)
    out["parts"] = {k: round(v / MIB) for k, v in out["parts"].items()}
    return out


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
