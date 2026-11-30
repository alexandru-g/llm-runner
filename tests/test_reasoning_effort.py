"""`run --reasoning-effort` and the launch menu's Reasoning effort row (1.25),
for models whose chat template takes an effort level (Inkling)."""
from __future__ import annotations

from click.testing import CliRunner

from llm_runner import apply as apply_mod
from llm_runner import cli, launch, registry
from llm_runner import process as proc

from test_apply import _write, host  # noqa: F401  (fixture)
from test_labels import _gguf
from test_launch import _ctx

EFFORT_TEMPLATE = ("{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}"
                   "{% if enable_thinking %}<think>{% endif %}")


def test_the_flag_reaches_llama_server(host):  # noqa: F811
    _gguf(registry.MODELS_DIR / "ink" / "gguf" / "Ink-Q4.gguf", EFFORT_TEMPLATE)
    r = CliRunner().invoke(cli.cli, ["run", "ink-q4", "--no-menu", "--port", "8180",
                                     "--reasoning-effort", "medium"])
    assert r.exit_code == 0, r.output
    cmd = proc.find("ink-q4").cmd
    assert cmd[cmd.index("--reasoning-effort") + 1] == "medium"
    assert "--reasoning-effort medium" in " ".join(proc.autostart_find("ink-q4").run_cmd())
    r = CliRunner().invoke(cli.cli, ["run", "ink-q4", "--no-menu", "--port", "8181",
                                     "--name", "x", "--no-reasoning", "--reasoning-effort", "low"])
    assert r.exit_code != 0 and "Drop one" in r.output


def test_no_flag_leaves_the_template_default():
    cmd = cli._build_llama_cmd(registry.MODELS_DIR / "m.gguf", None, 8000, 4096, None)
    assert "--reasoning-effort" not in cmd
    cmd = cli._build_llama_cmd(registry.MODELS_DIR / "m.gguf", None, 8000, 4096, None,
                               reasoning_effort="xhigh")
    assert cmd[cmd.index("--reasoning-effort") + 1] == "xhigh"


def test_the_menu_offers_effort_only_where_the_template_takes_it(host):  # noqa: F811
    _gguf(registry.MODELS_DIR / "ink" / "Ink-Q4.gguf", EFFORT_TEMPLATE)
    _gguf(registry.MODELS_DIR / "plain" / "Plain-Q4.gguf", "{% if tools %}{% endif %}")
    specs = registry.discover_models(registry.MODELS_DIR)

    def rows(key):
        return [s.param for s in launch._Menu(_ctx(), launch.Target(specs[key], "llama")).settings]
    assert "reasoning_effort" in rows("ink-q4")
    assert "reasoning_effort" not in rows("plain-q4")
    [row] = [s for s in launch._Menu(_ctx(), launch.Target(specs["ink-q4"], "llama")).settings
             if s.param == "reasoning_effort"]
    values = [v for v, _ in row.values(launch.Target(specs["ink-q4"], "llama"))]
    assert values[0] is None and values[1:] == ["none", "minimal", "low", "medium", "high",
                                                "xhigh", "max"]


def test_serving_files_take_it(tmp_path):
    [e] = apply_mod.load([_write(tmp_path, "a.yaml", "models:\n  q:\n    model: m\n"
                                                     "    port: 1\n    reasoning_effort: low\n")])
    argv = e.run_argv("m")
    assert argv[argv.index("--reasoning-effort") + 1] == "low"
