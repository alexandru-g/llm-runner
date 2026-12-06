"""`llmctl run … --estimate` (1.23): GPU memory from the GGUF's layout,
without starting anything."""
from __future__ import annotations

import json
import struct

import pytest
from click.testing import CliRunner

from llm_runner import cli, control, estimate, gpu
from llm_runner import process as proc

from test_deck_json import gguf  # noqa: F401  (fixture)
from test_apply import host  # noqa: F401  (fixture)

MIB = 1 << 20


def _kv(key: str, value) -> bytes:
    k = key.encode()
    out = struct.pack("<Q", len(k)) + k
    if isinstance(value, bool):
        return out + struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return out + struct.pack("<II", 4, value)
    if isinstance(value, str):
        v = value.encode()
        return out + struct.pack("<IQ", 8, len(v)) + v
    if isinstance(value, list) and isinstance(value[0], bool):
        return out + struct.pack("<IIQ", 9, 7, len(value)) + b"".join(
            struct.pack("<?", x) for x in value)
    return out + struct.pack("<IIQ", 9, 4, len(value)) + b"".join(
        struct.pack("<I", x) for x in value)


def write_gguf(path, arch, meta: dict, size_mib: int = 64):
    kvs = [_kv("general.architecture", arch)] + [_kv(f"{arch}.{k}", v) for k, v in meta.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
        f.truncate(size_mib * MIB)
    return path


# 6 layers: 2 full (KV heads 2, key/value 128), 4 sliding (KV heads 4, 64, window 1024).
SWA_MODEL = {"block_count": 6, "embedding_length": 1024, "attention.head_count": 8,
             "attention.head_count_kv": [4, 4, 2, 4, 4, 2],
             "attention.key_length": 128, "attention.value_length": 128,
             "attention.key_length_swa": 64, "attention.value_length_swa": 64,
             "attention.sliding_window": 1024,
             "attention.sliding_window_pattern": [True, True, False, True, True, False]}


def test_layout_and_kv_math(tmp_path):
    m = write_gguf(tmp_path / "m.gguf", "toy", SWA_MODEL)
    lay = estimate.layout(m)
    assert lay["swa"] == [True, True, False, True, True, False] and lay["k"] == 128
    kv = estimate.kv_bytes(lay, ctx=32768, slots=1, ubatch=512, k_type="f16", v_type="f16")
    assert kv["full"] == 2 * 2 * (128 + 128) * 2 * 32768               # 2 layers × 2 heads
    assert kv["sliding"] == 4 * 4 * (64 + 64) * 2 * 1536                # window + ubatch
    four = estimate.kv_bytes(lay, ctx=32768, slots=4, ubatch=512, k_type="q8_0", v_type="q8_0")
    assert four["full"] == pytest.approx(kv["full"] * 34 / 64)          # q8_0, same context
    assert four["sliding"] == pytest.approx(4 * 4 * 128 * 34 / 32 * (4 * 1024 + 512))


def test_a_model_without_a_window_keeps_the_whole_context(tmp_path):
    plain = write_gguf(tmp_path / "p.gguf", "llama", {"block_count": 4, "embedding_length": 512,
                                                       "attention.head_count": 8,
                                                       "attention.head_count_kv": 2})
    lay = estimate.layout(plain)
    assert lay["swa"] == [False] * 4 and lay["k"] == 64                 # 512 / 8 heads
    kv = estimate.kv_bytes(lay, ctx=4096, slots=4, ubatch=512, k_type="f16", v_type="f16")
    assert kv["full"] == 4 * 2 * 128 * 2 * 4096 and kv["sliding"] == 0


def test_the_whole_launch(tmp_path):
    m = write_gguf(tmp_path / "m.gguf", "toy", SWA_MODEL, size_mib=1000)
    proj = write_gguf(tmp_path / "mmproj.gguf", "clip", {"block_count": 1}, size_mib=100)
    draft = write_gguf(tmp_path / "draft.gguf", "dflash", {
        "block_count": 1, "embedding_length": 1024, "attention.head_count": 8,
        "attention.head_count_kv": 2, "attention.key_length": 128,
        "attention.value_length": 128, "target_layers": [1, 3, 5]}, size_mib=50)
    cmd = ["llama-server", "--model", str(m), "--n-gpu-layers", "999", "--ctx-size", "65536",
           "--parallel", "1", "--mmproj", str(proj), "--model-draft", str(draft)]
    e = estimate.llama(cmd)
    assert e["parts"]["weights"] == 1000 and e["parts"]["projector"] == 100
    assert e["parts"]["drafter"] == 50
    # the compute buffer, and the attention mask (64k × 512 × f16 = 64 MiB)
    assert e["parts"]["compute"] == estimate.COMPUTE_MIB + 64
    # The drafter's own full-context KV, plus 2 of its 3 target layers' f16 states.
    dctx = 2 * 256 * 2 * 65536 + 2 * 1024 * 2 * 65536
    assert e["parts"]["drafter_context"] == round(dctx / MIB)
    assert e["layout"]["full_attention_layers"] == 2 and e["slots"] == 1
    assert estimate.llama(cmd + ["--no-mmproj-offload"])["parts"].get("projector") is None
    half = estimate.llama(["llama-server", "--model", str(m), "--n-gpu-layers", "3",
                           "--ctx-size", "4096"])
    assert half["parts"]["weights"] == round(1000 * 3 / 7) and half["notes"]


def test_mtp_drafters_share_the_target_cache(tmp_path):
    m = write_gguf(tmp_path / "m.gguf", "toy", SWA_MODEL)
    mtp = write_gguf(tmp_path / "mtp.gguf", "toy-assistant", {
        **SWA_MODEL, "block_count": 2, "attention.shared_kv_layers": 2}, size_mib=40)
    e = estimate.llama(["llama-server", "--model", str(m), "--ctx-size", "8192",
                        "--model-draft", str(mtp)])
    assert e["parts"]["drafter"] == 40 and "drafter_context" not in e["parts"]


def test_run_estimate_starts_nothing(gguf, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gpu, "gpus", lambda: [gpu.GPU(0, "Test GPU", 24576, 20000)])
    r = CliRunner().invoke(cli.cli, ["run", "big-q4", "--no-menu", "--estimate", "--json",
                                     "--ctx-size", "8192"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["name"] == "big-q4" and out["backend"] == "llama" and out["context"] == 8192
    assert out["parts"]["weights"] == 4096 and out["parts"]["projector"] == 1024
    assert out["fits_now"] is True and out["free_mib"] == 20000
    assert proc.list_running() == [] and proc.autostart_list() == []
    text = CliRunner().invoke(cli.cli, ["run", "big-q4", "--no-menu", "--estimate"]).output
    assert "GiB of GPU memory" in text and "fits now" in text


def test_hf_engines_take_their_share(host, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gpu, "gpus", lambda: [gpu.GPU(0, "Test GPU", 20000, 19000)])
    r = CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--estimate", "--json",
                                     "--gpu-mem", "0.5"])
    out = json.loads(r.stdout)
    assert out["mib"] == 10000 and out["backend"] == "vllm" and proc.list_running() == []


def test_estimate_runs_remotely():
    control.check_argv(["run", "inkling", "--profile", "last", "--estimate", "--json"])



# 1.36: Qwen4's layout. 5 blocks: 3 linear-attention, 1 full, and the MTP
# layer (nextn) last; a sparse-attention indexer with a pooled key.
QWEN4 = {"block_count": 5, "embedding_length": 1024, "attention.head_count": 8,
         "attention.head_count_kv": 2, "attention.key_length": 256,
         "attention.value_length": 256, "nextn_predict_layers": 1,
         "attention.recurrent_layers": [True, True, True, False, False],
         "attention.indexer.key_length": 128, "attention.compress_ratios": [0, 0, 0, 4, 0]}


def test_the_indexer_and_the_mtp_layer(tmp_path):
    lay = estimate.layout(write_gguf(tmp_path / "q.gguf", "qwen4exp", QWEN4))
    assert lay["nextn"] == 1 and lay["indexer_k"] == 256          # key | pooled key
    kv = estimate.kv_bytes(lay, ctx=65536, slots=1, ubatch=512, k_type="f16", v_type="f16")
    # One full layer in the main context (the MTP one isn't), and its indexer.
    assert kv["full"] == 2 * (256 + 256) * 2 * 65536 and kv["full_layers"] == 1
    assert kv["indexer"] == 256 * 2 * 65536 and kv["mtp"] == 0
    # With MTP, the draft context holds the MTP layer's KV and indexer.
    on = estimate.kv_bytes(lay, 65536, 1, 512, "f16", "f16", mtp=True)
    assert on["mtp"] == kv["full"] + kv["indexer"] and on["full"] == kv["full"]
    # As measured (Qwen4-35B-A3B, llama.cpp b12977): 1,280 + 320 + 128 + 32 MiB
    # per 64k for 10 full layers; here 1 layer: 128 + 32 + 128 + 32.
    assert (on["full"], on["indexer"], on["mtp"]) == (128 * MIB, 32 * MIB, 160 * MIB)


def test_mtp_layers_count_only_with_mtp(tmp_path):
    from test_split_engram import write_gguf as with_tensors
    m = with_tensors(tmp_path / "q4.gguf", [("blk.3.attn_q.weight", 300),
                                            ("blk.4.nextn.eh_proj.weight", 40),
                                            ("blk.4.attn_q.weight", 10)],
                     arch="qwen4exp", **QWEN4 | {"block_count": 5})
    base = ["llama-server", "--model", str(m), "--n-gpu-layers", "999", "--ctx-size", "65536",
            "--parallel", "1"]
    off = estimate.llama(base)
    assert off["parts"]["weights"] == 300 and "mtp_context" not in off["parts"]
    assert "cpu_mib" not in off                    # unloaded, not in system RAM
    on = estimate.llama(base + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
    assert on["parts"]["weights"] == 350
    # The MTP layer's KV and indexer, its compute buffer, and its mask.
    assert on["parts"]["mtp_context"] == 160 + estimate.MTP_COMPUTE_MIB + 128
    assert on["parts"]["indexer_cache"] == 32 and on["parts"]["kv_cache"] == 128


def _clip(path, meta: dict, size_mib: int = 100):
    kvs = [_kv("general.architecture", "clip")] + [_kv(k, v) for k, v in meta.items()]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
        f.truncate(size_mib * MIB)
    return path


def test_the_first_big_image(tmp_path):
    vision = {"clip.vision.embedding_length": 1152, "clip.vision.feed_forward_length": 4304,
              "clip.vision.patch_size": 16, "clip.vision.spatial_merge_size": 2}
    qwen = _clip(tmp_path / "q.gguf", {"clip.projector_type": "qwen3vl_merger", **vision})
    # Qwen4's projector: 540 MiB more on the first image past the warmup's
    # 2,116 tokens (measured on the 4090, 2026-12-06).
    assert round(estimate.first_image_bytes(qwen) / MIB) == 539
    assert estimate.first_image_bytes(qwen, "2116") == 0           # --image-max-tokens
    gemma = _clip(tmp_path / "g.gguf", {"clip.vision.projector_type": "gemma4v", **vision})
    assert estimate.first_image_bytes(gemma) == 0                   # warms up at its largest
    m = write_gguf(tmp_path / "m.gguf", "toy", SWA_MODEL, size_mib=1000)
    cmd = ["llama-server", "--model", str(m), "--ctx-size", "4096", "--mmproj", str(qwen)]
    e = estimate.llama(cmd)
    assert e["parts"]["first_image"] == 539 and any("first big image" in n for n in e["notes"])
    assert "first_image" not in estimate.llama(cmd + ["--no-mmproj-offload"])["parts"]
