"""Split GGUFs and engram tables (1.33): a split set is one model (listed,
sized, estimated, removed and downloaded as one), and an engram table
(Qwen4's per-layer token embeddings) stays in system RAM, swappable with
`run --engram`."""
from __future__ import annotations

import struct

import click
import pytest

from llm_runner import cli, estimate, registry

from test_estimate import _kv

MIB = 1 << 20


def _tensor(name: str, offset: int) -> bytes:
    n = name.encode()
    return struct.pack("<Q", len(n)) + n + struct.pack("<I", 1) + struct.pack("<Q", 1) + \
        struct.pack("<IQ", 0, offset)


def write_gguf(path, tensors: list[tuple[str, int]], arch: str | None = "toy",
               template: str | None = None, **extra):
    """A sparse GGUF whose tensor index says ``tensors`` (name, MiB), with
    ``template`` as its chat template."""
    kvs = [_kv("general.architecture", arch), _kv(f"{arch}.block_count", 2),
           _kv(f"{arch}.embedding_length", 1024), _kv(f"{arch}.attention.head_count", 8),
           _kv(f"{arch}.attention.head_count_kv", 8),
           *(_kv(f"{arch}.{k}", v) for k, v in extra.items())] if arch else []
    if template:
        kvs.append(_kv("tokenizer.chat_template", template))
    infos, offset = [], 0
    for name, mib in tensors:
        infos.append(_tensor(name, offset))
        offset += mib * MIB
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + \
        b"".join(infos)
    data = -(-len(header) // 32) * 32
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.truncate(data + offset)
    return path


@pytest.fixture
def qwen4(tmp_path):
    """A model folder like Unsloth's Qwen4: a quant in two files (the engram
    in the second), a projector, and two standalone engram tables."""
    d = tmp_path / "models" / "qwen4-35b-a3b" / "gguf"
    first = write_gguf(d / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                       [("token_embd.weight", 50), ("blk.0.attn_q.weight", 100),
                        ("blk.0.ffn_up_exps.weight", 300), ("blk.1.ffn_up_exps.weight", 300)])
    write_gguf(d / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
               [("per_layer_token_embd.weight", 500)], arch=None)
    write_gguf(d / "mmproj-F16.gguf", [("v.patch_embd.weight", 40)])
    write_gguf(d / "Qwen4-35B-A3B-engram-Q8_0.gguf_file",
               [("per_layer_token_embd.weight", 900)], arch=None)
    write_gguf(d / "engram" / "Qwen4-35B-A3B-engram-Q5_1.gguf_file",
               [("per_layer_token_embd.weight", 700)], arch=None)
    return first


def _cmd(path, *extra):
    return ["llama-server", "--model", str(path), "--n-gpu-layers", "999",
            "--ctx-size", "4096", "--parallel", "1", *extra]


def test_split_names():
    assert registry.split_part("x-UD-IQ4_XS-00001-of-00002") == ("x-UD-IQ4_XS", 1, 2)
    assert registry.split_part("x-00003-of-00002") is None
    assert registry.split_part("gemma-4-12b-q4_k_m") is None
    assert registry.is_engram_file("Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    assert not registry.is_engram_file("engramatic-7b.gguf")


def test_a_split_set_is_one_model(qwen4):
    specs = registry.discover_models(qwen4.parents[2])
    assert list(specs) == ["qwen4-35b-a3b-ud-iq4_xs"]
    spec = specs["qwen4-35b-a3b-ud-iq4_xs"]
    assert spec.model_path == qwen4 and spec.mmproj_path.name == "mmproj-F16.gguf"
    files = registry.split_files(qwen4)
    assert [f.name[-20:] for f in files] == ["A3B-UD-IQ4_XS-00001-of-00002.gguf"[-20:],
                                             "A3B-UD-IQ4_XS-00002-of-00002.gguf"[-20:]]
    assert spec.size == sum(f.stat().st_size for f in files)


def test_removing_it_takes_every_file(qwen4, monkeypatch):
    monkeypatch.setattr(cli, "MODELS_DIR", qwen4.parents[2])
    monkeypatch.setattr(cli, "discover_models", lambda: registry.discover_models(qwen4.parents[2]))
    spec = registry.discover_models(qwen4.parents[2])["qwen4-35b-a3b-ud-iq4_xs"]
    plan = cli._removal_plan(spec)
    assert set(registry.split_files(qwen4)) <= set(plan) or plan == [qwen4.parents[1]]


def test_the_engram_stays_off_the_gpu(qwen4):
    out = estimate.llama(_cmd(qwen4))
    assert out["parts"]["weights"] == 750                   # 50 + 100 + 2 × 300
    assert out["cpu_mib"] == 500
    assert any("engram" in n and "0.5 GiB" in n for n in out["notes"])
    # Sent to the GPU on purpose: it counts.
    on_gpu = estimate.llama(_cmd(qwen4, "-ot", "per_layer_token_embd=CUDA0"))
    assert on_gpu["parts"]["weights"] == 1250 and "cpu_mib" not in on_gpu
    # A swapped table replaces the quant's own.
    q8 = qwen4.parent / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    swapped = estimate.llama(_cmd(qwen4, "--ple", str(q8)))
    assert swapped["parts"]["weights"] == 750 and swapped["cpu_mib"] == 900
    assert estimate.placement(_cmd(qwen4))["cpu_mib"] == 500
    # Experts are read from every file of the set.
    assert estimate.experts(qwen4) == (300 * MIB, 300 * MIB)


def test_run_engram_finds_the_table(qwen4):
    assert cli._engram_file("q8_0", qwen4).name == "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    assert cli._engram_file("Q5_1", qwen4).name == "Qwen4-35B-A3B-engram-Q5_1.gguf_file"
    assert cli._engram_file(str(qwen4.parent / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"),
                            qwen4).is_file()
    with pytest.raises(click.BadOptionUsage, match="matches several"):
        cli._engram_file("engram", qwen4)
    with pytest.raises(click.BadOptionUsage, match="there: Qwen4-35B-A3B-engram"):
        cli._engram_file("bf16", qwen4)
    plain = write_gguf(qwen4.parent.parent / "other" / "dense.gguf", [("token_embd.weight", 10)])
    with pytest.raises(click.BadOptionUsage, match="has no engram"):
        cli._engram_file("q8_0", plain)


def test_download_offers_a_split_quant_once():
    repo = ["UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00003.gguf",
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00003.gguf",
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00003-of-00003.gguf",
            "mmproj-F16.gguf", "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
            "imatrix_unsloth.gguf_file", "engram/README.md"]
    names = cli._gguf_files(repo)
    assert names["engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"] == \
        "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    assert "imatrix_unsloth.gguf_file" not in names
    assert cli._gguf_kind("Qwen4-35B-A3B-engram-Q8_0.gguf_file") == "engram"
    quants = [f for f in names if cli._gguf_kind(names[f]) == "quant"]
    sets = cli._split_sets(sorted(quants))
    assert sorted(sets) == [repo[0], repo[2]]
    assert sets[repo[2]] == repo[2:5]


def test_a_gguf_with_mtp_layers_drafts_with_them(tmp_path):
    own = write_gguf(tmp_path / "q4.gguf", [("token_embd.weight", 10)], nextn_predict_layers=1)
    plain = write_gguf(tmp_path / "p.gguf", [("token_embd.weight", 10)])
    assert registry.builtin_drafter(own) == "mtp" and registry.builtin_drafter(plain) is None
    assert cli._builtin_draft(own, "llama", None) == (own, "draft-mtp")
    with pytest.raises(click.UsageError, match="no MTP layers in the GGUF"):
        cli._builtin_draft(plain, "llama", None)
    cmd = cli._build_llama_cmd(own, None, 8080, 4096, None, draft_path=own,
                               spec_type="draft-mtp", spec_n_max=2)
    assert "--model-draft" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "2"


def test_a_big_engram_goes_to_ram_when_it_fits(tmp_path, monkeypatch):
    from llm_runner import backends, gpu
    first = write_gguf(tmp_path / "m-00001-of-00002.gguf", [("token_embd.weight", 10)])
    write_gguf(tmp_path / "m-00002-of-00002.gguf", [("per_layer_token_embd.weight", 5000)],
               arch=None)
    cmd = _cmd(first)
    monkeypatch.setattr(gpu, "is_jetson", lambda: False)
    monkeypatch.setattr(backends, "_system_memory_mib", lambda: (60000, 128000))
    assert cli._engram_residency("auto", cmd, []) == ["--lazy-mode", "off"]
    monkeypatch.setattr(backends, "_system_memory_mib", lambda: (20000, 128000))
    assert cli._engram_residency("auto", cmd, []) == ["--lazy-mode", "on"]
    assert cli._engram_residency("ram", cmd, []) == ["--lazy-mode", "off"]
    monkeypatch.setattr(backends, "_system_memory_mib", lambda: (60000, 64000))
    monkeypatch.setattr(gpu, "is_jetson", lambda: True)
    assert cli._engram_residency("auto", cmd, []) == ["--lazy-mode", "on"]
    assert cli._engram_residency("ram", cmd, ["--lazy-mode", "auto"]) == []
    small = write_gguf(tmp_path / "s.gguf", [("per_layer_token_embd.weight", 100)])
    assert cli._engram_residency("ram", _cmd(small), []) == []        # under 4 GiB: as is
