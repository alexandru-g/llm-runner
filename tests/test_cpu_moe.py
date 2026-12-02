"""`run --cpu-moe N|auto` (1.29): MoE expert weights in system RAM, sized from
the GGUF's own tensor index; the menu row; and ps's GPU column."""
from __future__ import annotations

import json
import struct

import pytest
from click.testing import CliRunner

from llm_runner import apply as apply_mod
from llm_runner import backends, cli, estimate, gpu, launch, registry
from llm_runner import process as proc
from llm_runner.registry import ModelSpec

from test_apply import _write, host  # noqa: F401  (fixture)
from test_estimate import _kv
from test_launch import state  # noqa: F401  (fixture)

MIB = 1 << 20
LAYERS = 4
EXPERTS_MIB = 300          # per layer, in three tensors of 100
DENSE_MIB = 50             # per layer: attention etc.
EMBD_MIB = 100


def _tensor(name: str, offset: int) -> bytes:
    n = name.encode()
    return struct.pack("<Q", len(n)) + n + struct.pack("<I", 1) + struct.pack("<Q", 1) + \
        struct.pack("<IQ", 0, offset)


def write_moe(path, layers=LAYERS, experts=True):
    """A GGUF with a real tensor index: token_embd, then per layer an attention
    tensor and (MoE) three expert tensors. Sparse: only the header is written."""
    tensors = [("token_embd.weight", EMBD_MIB)]
    for i in range(layers):
        tensors.append((f"blk.{i}.attn_q.weight", DENSE_MIB))
        if experts:
            tensors += [(f"blk.{i}.ffn_{w}_exps.weight", EXPERTS_MIB // 3)
                        for w in ("gate", "up", "down")]
    kvs = [_kv("general.architecture", "toy"), _kv("toy.block_count", layers),
           _kv("toy.embedding_length", 1024), _kv("toy.attention.head_count", 8),
           _kv("toy.attention.head_count_kv", 8)]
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


def _cmd(path, *extra):
    return ["llama-server", "--model", str(path), "--n-gpu-layers", "999",
            "--ctx-size", "4096", "--parallel", "1", *extra]


# ------------------------------------------------------------------ sizes --

def test_the_tensor_index_gives_each_layers_experts(tmp_path):
    m = write_moe(tmp_path / "moe.gguf")
    sizes = backends.gguf_tensors(m)
    assert sizes["token_embd.weight"] == EMBD_MIB * MIB
    assert sizes["blk.3.ffn_down_exps.weight"] == 100 * MIB         # the last one too
    assert estimate.experts(m) == (EXPERTS_MIB * MIB,) * LAYERS
    assert estimate.experts(write_moe(tmp_path / "dense.gguf", experts=False)) == ()
    assert estimate.experts(tmp_path / "missing.gguf") == ()


def test_the_estimate_leaves_experts_in_ram_out(tmp_path):
    m = write_moe(tmp_path / "moe.gguf")
    full = estimate.llama(_cmd(m))
    assert "cpu_mib" not in full
    two = estimate.llama(_cmd(m, "--n-cpu-moe", "2"))
    assert full["parts"]["weights"] - two["parts"]["weights"] == 2 * EXPERTS_MIB
    assert two["cpu_mib"] == 2 * EXPERTS_MIB and "2 of 4 layers in system RAM" in two["notes"][0]
    assert estimate.llama(_cmd(m, "--cpu-moe"))["cpu_mib"] == LAYERS * EXPERTS_MIB
    assert estimate.llama(_cmd(m, "--n-cpu-moe", "99"))["cpu_mib"] == LAYERS * EXPERTS_MIB


def test_auto_picks_the_fewest_layers_that_fit(tmp_path):
    m = write_moe(tmp_path / "moe.gguf")
    need = estimate.llama(_cmd(m))["mib"] + estimate.AUTO_MARGIN_MIB
    assert estimate.pick_cpu_moe(_cmd(m), need) == 0
    assert estimate.pick_cpu_moe(_cmd(m), need - 1) == 1
    assert estimate.pick_cpu_moe(_cmd(m), need - EXPERTS_MIB - 1) == 2
    assert estimate.pick_cpu_moe(_cmd(m), need - LAYERS * EXPERTS_MIB) == LAYERS
    assert estimate.pick_cpu_moe(_cmd(m), need - LAYERS * EXPERTS_MIB - 1) is None


def test_placement_comes_from_the_command(tmp_path):
    m = write_moe(tmp_path / "moe.gguf")
    total = EMBD_MIB + LAYERS * (DENSE_MIB + EXPERTS_MIB)       # 1500
    assert estimate.placement(_cmd(m)) == {"gpu_pct": 100, "cpu_mib": 0}
    p = estimate.placement(_cmd(m, "--n-cpu-moe", "3"))
    assert p == {"gpu_pct": int(100 - 100 * 900 / total), "cpu_mib": 900}
    assert estimate.placement_text(p) == "40%" and estimate.placement_text(None) == "-"
    assert estimate.placement(_cmd(tmp_path / "gone.gguf")) is None


# -------------------------------------------------------------------- run --

@pytest.fixture
def moe(host, monkeypatch):  # noqa: F811
    write_moe(registry.MODELS_DIR / "toy-moe" / "toy-moe-Q4.gguf")
    write_moe(registry.MODELS_DIR / "toy-dense" / "toy-dense-Q4.gguf", experts=False)
    monkeypatch.setattr(backends, "find_llama_server", lambda: "/usr/bin/llama-server")
    monkeypatch.setattr(cli, "_require_backend", lambda backend: "/usr/bin/llama-server")
    return host


def _free(monkeypatch, mib, unified=False):
    monkeypatch.setattr(gpu, "gpus", lambda: [gpu.GPU(0, "Test GPU", 24576, mib, unified)])


def _run(model, *args):
    return CliRunner().invoke(cli.cli, ["run", model, "--no-menu", "--port", "8150",
                                        "--ctx-size", "4096", "--n-parallel", "1", *args])


def _need(*extra):
    path = registry.MODELS_DIR / "toy-moe" / "toy-moe-Q4.gguf"
    return estimate.llama(_cmd(path, *extra))["mib"] + estimate.AUTO_MARGIN_MIB


def test_run_auto_keeps_what_doesnt_fit_in_ram(moe, monkeypatch):
    _free(monkeypatch, _need() - EXPERTS_MIB - 1)           # two layers' experts too many
    r = _run("toy-moe-q4", "--cpu-moe", "auto")
    assert r.exit_code == 0, r.output
    assert "the first 2 of 4 layers' experts in system RAM" in r.output
    rec = proc.find("toy-moe-q4")
    assert rec.cmd[rec.cmd.index("--n-cpu-moe") + 1] == "2"
    # A rerun picks again for the memory it finds then.
    run_args = proc.autostart_find("toy-moe-q4").run_args
    assert run_args[run_args.index("--cpu-moe") + 1] == "auto"
    out = CliRunner().invoke(cli.cli, ["ps"]).output
    assert " 60% " in out and "the rest are in system RAM" in out
    [m] = json.loads(CliRunner().invoke(cli.cli, ["ps", "--json"]).stdout)["models"]
    assert m["placement"] == {"gpu_pct": 60, "cpu_mib": 600}


def test_run_auto_that_fits_moves_nothing(moe, monkeypatch):
    _free(monkeypatch, 20000)
    r = _run("toy-moe-q4", "--cpu-moe", "auto")
    assert r.exit_code == 0 and "every expert stays on the GPU" in r.output
    assert "--n-cpu-moe" not in proc.find("toy-moe-q4").cmd
    assert " 100% " in CliRunner().invoke(cli.cli, ["ps"]).output


def test_run_auto_on_shared_memory_moves_nothing(moe, monkeypatch):
    _free(monkeypatch, 100, unified=True)
    r = _run("toy-moe-q4", "--cpu-moe", "auto", "--force")
    assert r.exit_code == 0 and "shares its memory" in r.output
    assert "--n-cpu-moe" not in proc.find("toy-moe-q4").cmd


def test_run_auto_that_cannot_fit_says_so(moe, monkeypatch):
    _free(monkeypatch, 100)
    r = _run("toy-moe-q4", "--cpu-moe", "auto")
    assert r.exit_code == 1 and "won't fit even with every expert in system RAM" in r.output
    assert proc.find("toy-moe-q4") is None


def test_a_number_and_the_fit_check(moe, monkeypatch):
    _free(monkeypatch, 1000)                     # 1.5 GB of weights: refused as is
    r = _run("toy-moe-q4")
    assert r.exit_code == 1 and "--cpu-moe auto" in r.output
    r = _run("toy-moe-q4", "--cpu-moe", "3", "--name", "three")
    assert r.exit_code == 0, r.output             # 600 MiB left on the GPU
    assert proc.find("three").cmd[-2:] == ["--n-cpu-moe", "3"]


def test_bad_uses(moe, monkeypatch):
    _free(monkeypatch, 20000)
    assert "a number of layers, or auto" in _run("toy-moe-q4", "--cpu-moe", "most").output
    r = _run("toy-dense-q4", "--cpu-moe", "2")
    assert r.exit_code == 2 and "isn't a mixture-of-experts model" in r.output
    r = _run("toy-moe-q4", "--cpu-moe", "2", "-X", "--n-cpu-moe 3")
    assert r.exit_code == 2 and "use one" in r.output


def test_estimate_shows_the_pick(moe, monkeypatch):
    _free(monkeypatch, _need() - 1)
    r = CliRunner().invoke(cli.cli, ["run", "toy-moe-q4", "--no-menu", "--ctx-size", "4096",
                                     "--n-parallel", "1", "--cpu-moe", "auto", "--estimate",
                                     "--json"])
    out = json.loads(r.stdout)
    assert out["cpu_mib"] == EXPERTS_MIB and "--cpu-moe" in out["run_args"]


# ------------------------------------------------------------ menu, apply --

def test_the_menu_row_only_for_moe_models(state, tmp_path):  # noqa: F811
    m = write_moe(tmp_path / "models" / "toy-moe" / "toy-moe.gguf")
    t = launch.Target(ModelSpec("toy-moe", m, None, 0), "llama")
    vals = launch._cpu_moe_values(t)
    assert [v for v, _ in vals] == [None, "auto", "1", "2", "3", "4"]
    assert "0.9 GiB of experts left on the GPU" in vals[2][1]
    row = next(s for s in launch.SETTINGS if s.param == "cpu_moe")
    assert row.applies(t) and row.custom
    dense = write_moe(tmp_path / "models" / "d" / "d.gguf", experts=False)
    assert not row.applies(launch.Target(ModelSpec("d", dense, None, 0), "llama"))
    assert "cpu_moe" in launch.KEEP                # a profile doesn't drop it


def test_a_bundle_takes_a_number_or_auto(tmp_path):
    for value, want in (("18", "18"), ("auto", "auto")):
        [e] = apply_mod.load([_write(tmp_path, "a.yaml",
                                     f"models:\n  q:\n    model: m\n    port: 1\n"
                                     f"    cpu_moe: {value}\n")])
        argv = e.run_argv("m")
        assert argv[argv.index("--cpu-moe") + 1] == want
