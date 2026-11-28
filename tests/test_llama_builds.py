"""Which llama.cpp build a llama model runs (1.21): named builds, a default
per machine, `run --llama-bin`, and the build in `llmctl ps`."""
from __future__ import annotations

import json
import os

import pytest
from click.testing import CliRunner

from llm_runner import apply as apply_mod
from llm_runner import cli, control, llama_builds
from llm_runner import process as proc

from test_apply import _write, host  # noqa: F401  (fixture)
from test_deck_json import gguf  # noqa: F401  (fixture)

REAL_VERSION = llama_builds.version          # conftest stubs it for every test


def _fake(tmp_path, name, build, unsloth=False):
    d = tmp_path / name / "build" / "bin"
    d.mkdir(parents=True)
    exe = d / "llama-server"
    tail = " (Compiled by the Unsloth team)" if unsloth else ""
    exe.write_text(f"#!/bin/sh\necho 'version: 1.1.0-dev (build {build}, commit abc)'\n"
                   f"echo 'built with GNU 16 for Linux x86_64{tail}'\n")
    exe.chmod(0o755)
    return exe


@pytest.fixture
def two(tmp_path, monkeypatch):
    monkeypatch.setattr(llama_builds, "version", REAL_VERSION)
    return _fake(tmp_path, "main", 12818), _fake(tmp_path, "fork", 12776, unsloth=True)


@pytest.fixture
def scripted(monkeypatch):
    """With the fake host, Popen starts `sleep`: read the fake build's version
    from its script instead of running it."""
    def version(binary):
        try:
            text = open(binary).read()
        except (OSError, UnicodeDecodeError):
            return None
        m = llama_builds._VERSION.search(text)
        return f"b{m.group(1)}" + (" unsloth" if "Unsloth" in text else "") if m else None
    monkeypatch.setattr(llama_builds, "version", version)


def test_versions_and_the_ways_to_name_a_build(two, tmp_path):
    main, fork = two
    assert llama_builds.version(main) == "b12818"
    assert llama_builds.version(fork) == "b12776 unsloth"
    for given in (main, main.parent, main.parent.parent, main.parent.parent.parent):
        assert llama_builds.binary_in(given) == main.resolve()
    with pytest.raises(llama_builds.BuildError):
        llama_builds.binary_in(tmp_path)


def test_resolve_order(two, monkeypatch):
    main, fork = two
    monkeypatch.setattr(llama_builds, "on_path", lambda: "/usr/bin/llama-server")
    assert llama_builds.resolve(None, None) == "/usr/bin/llama-server"     # PATH
    llama_builds.add("mainline", main)
    llama_builds.add("unsloth", fork)
    llama_builds.set_default("mainline")
    assert llama_builds.resolve(None, None) == str(main.resolve())          # the default
    assert llama_builds.resolve(None, {"PATH": str(fork.parent)}) == str(fork.resolve())
    assert llama_builds.resolve("unsloth", {"PATH": "/nowhere"}) == str(fork.resolve())
    assert llama_builds.resolve(str(fork.parent), None) == str(fork.resolve())   # a path
    with pytest.raises(llama_builds.BuildError, match="No llama.cpp build 'nope'"):
        llama_builds.resolve("nope", None)


def test_the_llama_commands(two):
    main, fork = two
    r = CliRunner()
    out = r.invoke(cli.cli, ["llama", "add", "mainline", str(main.parent.parent)]).output
    assert "mainline: b12818" in out
    r.invoke(cli.cli, ["llama", "add", "unsloth", str(fork), "--default"])
    assert llama_builds.default() == "unsloth"
    listing = r.invoke(cli.cli, ["llama"]).output
    assert "* unsloth" in listing and "b12776 unsloth" in listing and "  mainline" in listing
    assert "unsloth" in r.invoke(cli.cli, ["llama", "default"]).output
    r.invoke(cli.cli, ["llama", "rm", "unsloth"])
    assert llama_builds.default() is None and list(llama_builds.builds()) == ["mainline"]
    assert r.invoke(cli.cli, ["llama", "add", "x", "/nonexistent"]).exit_code == 2


def test_a_launch_runs_its_build_and_keeps_its_choice(gguf, two, scripted):  # noqa: F811
    main, fork = two
    llama_builds.add("mainline", main)
    llama_builds.add("unsloth", fork)
    llama_builds.set_default("mainline")
    r = CliRunner().invoke(cli.cli, ["run", "big-q4", "--no-menu", "--port", "8160",
                                     "--llama-bin", "unsloth"])
    assert r.exit_code == 0, r.output
    assert gguf[-1][0] == str(fork.resolve())
    spec = proc.autostart_find("big-q4")
    assert spec.llama_bin == "unsloth" and spec.cmd[0] == "llama-server"   # bare: resolved per start
    assert "--llama-bin unsloth" in " ".join(spec.run_cmd())
    log = open(proc.find("big-q4").log_file).read()
    assert f"llmctl: llama-server {fork.resolve()} (b12776 unsloth)" in log


def test_without_a_choice_a_model_follows_the_default(gguf, two, scripted):  # noqa: F811
    main, fork = two
    llama_builds.add("mainline", main)
    llama_builds.add("unsloth", fork)
    llama_builds.set_default("mainline")
    assert CliRunner().invoke(cli.cli, ["run", "big-q4", "--no-menu", "--port",
                                        "8161"]).exit_code == 0
    assert gguf[-1][0] == str(main.resolve())
    assert proc.autostart_find("big-q4").llama_bin is None
    assert "llama_bin" not in json.loads(proc.AUTOSTART_FILE.read_text())[0]
    llama_builds.set_default("unsloth")
    [m] = json.loads(CliRunner().invoke(cli.cli, ["ps", "--json"]).stdout)["models"]
    # (The test's model is a `sleep`, so its own build is unknown.)
    assert m["build_on_restart"] == "b12776 unsloth (unsloth)" and m["llama_bin"] is None
    out = CliRunner().invoke(cli.cli, ["ps"]).output
    assert "→ b12776 unsloth (unsloth)" in out and "a restart moves it" in out


def test_choices_that_dont_apply(gguf, two, scripted):  # noqa: F811
    r = CliRunner()
    res = r.invoke(cli.cli, ["run", "big-q4", "--no-menu", "--llama-bin", "nope"])
    assert res.exit_code == 2 and "No llama.cpp build 'nope'" in res.output
    res = r.invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--llama-bin", str(two[0])])
    assert res.exit_code != 0 and "doesn't apply to vllm" in res.output


def test_remotely_only_registered_names(two):
    llama_builds.add("unsloth", two[1])
    control.check_argv(["run", "big-q4", "--llama-bin", "unsloth"])
    control.check_argv(["llama", "list"])
    with pytest.raises(control.Refused, match="not a path"):
        control.check_argv(["run", "big-q4", "--llama-bin", str(two[1])])
    for cmd in (["llama", "add", "x", "/tmp"], ["llama", "default", "x"]):
        with pytest.raises(control.Refused):
            control.check_argv(cmd)


def test_serving_files_take_it(tmp_path):
    [e] = apply_mod.load([_write(tmp_path, "a.yaml", "models:\n  q:\n    model: m\n"
                                                     "    port: 1\n    llama_bin: unsloth\n")])
    argv = e.run_argv("m")
    assert argv[argv.index("--llama-bin") + 1] == "unsloth"


def test_version_hides_the_gpu(two, monkeypatch):
    seen = {}
    real_run = llama_builds.subprocess.run

    def run(argv, **kw):
        seen.update(kw["env"])
        return real_run(argv, **kw)
    monkeypatch.setattr(llama_builds.subprocess, "run", run)
    llama_builds._versions.clear()
    llama_builds.version(two[0])
    assert seen["CUDA_VISIBLE_DEVICES"] == "" and os.environ.get("CUDA_VISIBLE_DEVICES") != ""


def test_the_launch_menu_offers_the_builds(two):
    from llm_runner import launch

    from test_launch import _ctx, _spec
    target = launch.Target(_spec(two[0].parent.parent.parent), "llama")
    assert "llama_bin" not in [s.param for s in launch._Menu(_ctx(), target).settings]
    llama_builds.add("mainline", two[0])
    llama_builds.add("unsloth", two[1])
    llama_builds.set_default("mainline")
    [row] = [s for s in launch._Menu(_ctx(), target).settings if s.param == "llama_bin"]
    assert [v for v, _ in row.values(target)] == [None, "mainline", "unsloth"]
    assert row.values(target)[0][1] == "default (b12818 (mainline))"
