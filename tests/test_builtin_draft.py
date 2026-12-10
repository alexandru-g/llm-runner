"""`run --draft builtin` (1.31): vllm drafts with the checkpoint's own MTP
layers (Qwen3.5's, DeepSeek/GLM's) or Inkling 2's DSpark block drafter."""
from __future__ import annotations

import json

from click.testing import CliRunner

from llm_runner import cli, launch, registry
from llm_runner import process as proc

from test_apply import host  # noqa: F401  (fixture)


def _config(folder, cfg):
    (folder / "config.json").write_text(json.dumps(cfg))
    return folder


def test_detection(tmp_path):
    def kind(cfg):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        return registry.builtin_drafter(_config(d, cfg))
    assert kind({"model_type": "inkling2_loop", "mtp_config": {"block_size": 8}}) == "dspark"
    assert kind({"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}) == "mtp"
    assert kind({"model_type": "x", "text_config": {"num_nextn_predict_layers": 1}}) == "mtp"
    assert kind({"model_type": "inkling_mm_model",
                 "mtp_config": {"num_nextn_predict_layers": 2}}) == "mtp"
    assert kind({"model_type": "granite_docling", "text_config": {"num_mtp_layers": 3}}) == "mtp"
    assert kind({"model_type": "qwen3", "num_nextn_predict_layers": 0}) is None
    assert kind({"model_type": "qwen3"}) is None
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"")
    assert registry.builtin_drafter(gguf) is None


def _spec_config(name):
    cmd = proc.find(name).cmd
    return json.loads(cmd[cmd.index("--speculative-config") + 1])


def _run(*args):
    return CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--port", "8190", *args])


def test_mtp_layers_draft_from_the_target(host):  # noqa: F811
    _config(registry.MODELS_DIR / "qwen3-v1", {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1})
    r = _run("--draft", "builtin", "--spec-n-max", "2")
    assert r.exit_code == 0, r.output
    assert "the checkpoint's own (mtp" in r.output
    assert _spec_config("qwen3-v1") == {"method": "mtp", "num_speculative_tokens": 2}
    assert "--draft builtin" in " ".join(proc.autostart_find("qwen3-v1").run_cmd())


def test_inkling2_drafts_with_dspark_from_its_folder(host):  # noqa: F811
    folder = _config(registry.MODELS_DIR / "qwen3-v1",
                     {"model_type": "inkling2_loop", "mtp_config": {"block_size": 8}})
    r = _run("--draft", "builtin")
    assert r.exit_code == 0, r.output
    # vLLM takes only the drafter's own block size (7 for Inkling 2 Mini).
    assert _spec_config("qwen3-v1") == {"method": "dspark", "model": str(folder)}
    assert "dspark, the drafter's block size" in r.output


def test_refusals(host):  # noqa: F811
    r = _run("--draft", "builtin")                              # plain Qwen3
    assert r.exit_code == 2 and "no drafter of its own" in r.output
    _config(registry.MODELS_DIR / "qwen3-v1", {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1})
    r = _run("--draft", "builtin", "--backend", "sglang")
    assert r.exit_code == 2 and "on vllm" in r.output
    r = _run("--draft", "builtin", "--spec-type", "eagle")
    assert r.exit_code == 2 and "drop --spec-type" in r.output
    r = _run("--draft", "builtin", "--no-draft")
    assert r.exit_code == 0 and "--speculative-config" not in proc.find("qwen3-v1").cmd
    assert proc.find("qwen3-v1") is not None


def test_the_menu_row(host):  # noqa: F811
    _config(registry.MODELS_DIR / "qwen3-v1", {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1})
    specs = registry.discover_models(registry.MODELS_DIR)
    row = next(s for s in launch.SETTINGS if s.param == "draft_spec")
    t = launch.Target(specs["qwen3-v1"], "vllm")
    assert row.applies(t)
    assert [v for v, _ in row.values(t)] == [None, "builtin"]
    assert "own (mtp)" in row.values(t)[1][1]
    assert not row.applies(launch.Target(specs["qwen3-v1"], "sglang"))
    assert not row.applies(launch.Target(specs["qwen3-v2"], "vllm"))
