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
    assert e["parts"]["drafter"] == 50 and e["parts"]["compute"] == estimate.COMPUTE_MIB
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

