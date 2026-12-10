"""vLLM flags a model's card asks for, by config.json model_type (1.39):
Granite Docling V2 keeps its DocLang special tokens."""
from __future__ import annotations

import json

from llm_runner import backends

from test_apply import host  # noqa: F401  (fixture)

_DOCLING = ["--override-generation-config", '{"skip_special_tokens":false}',
            "--limit-mm-per-prompt", '{"image":1}',
            "--max-num-batched-tokens", "16384"]


def _ckpt(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return tmp_path


def test_granite_docling_gets_its_cards_flags(tmp_path):
    assert backends.vllm_model_flags(_ckpt(tmp_path, "granite_docling")) == _DOCLING


def test_other_models_get_none(tmp_path):
    assert backends.vllm_model_flags(_ckpt(tmp_path, "qwen3")) == []
    assert backends.vllm_model_flags(tmp_path / "missing") == []
    (tmp_path / "config.json").write_text("[1]")
    assert backends.vllm_model_flags(tmp_path) == []


def test_a_flag_given_with_x_wins(tmp_path):
    m = _ckpt(tmp_path, "granite_docling")
    assert backends.vllm_model_flags(m, ["--max-num-batched-tokens=8192",
                                         "--limit-mm-per-prompt.image", "2"]) == _DOCLING[:2]
    assert backends.vllm_model_flags(m, ["--override-generation-config", "{}"]) == _DOCLING[2:]


def test_run_adds_them_and_x_replaces_one(host):  # noqa: F811
    from click.testing import CliRunner
    from llm_runner import cli, registry
    from llm_runner import process as proc
    _ckpt(registry.MODELS_DIR / "qwen3-v1", "granite_docling")
    r = CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--port", "8191",
                                     "-X", "--max-num-batched-tokens 8192"])
    assert r.exit_code == 0, r.output
    assert "Model flags: --override-generation-config" in r.output
    cmd = proc.find("qwen3-v1").cmd
    assert json.loads(cmd[cmd.index("--override-generation-config") + 1]) == \
        {"skip_special_tokens": False}
    assert cmd.count("--max-num-batched-tokens") == 1
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "8192"
    # restart replays the recorded command line, which doesn't repeat them
    assert "--override-generation-config" not in " ".join(
        proc.autostart_find("qwen3-v1").run_cmd())
