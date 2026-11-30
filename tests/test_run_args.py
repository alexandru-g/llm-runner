"""`run_args` in `ps --json` and `run --json` (1.26): the `llmctl run` argv
a model was started with, to start it again the same way (gpuq standby jobs),
and `run --estimate --profile …` leaving the "last" choices alone."""
from __future__ import annotations

import json

from click.testing import CliRunner

from llm_runner import cli, launch
from llm_runner import process as proc

from test_apply import host  # noqa: F401  (fixture)
from test_deck_json import gguf  # noqa: F401  (fixture)


def _ps():
    return json.loads(CliRunner().invoke(cli.cli, ["ps", "--json"]).stdout)["models"]


def test_ps_and_run_json_carry_the_launch(gguf):  # noqa: F811
    r = CliRunner().invoke(cli.cli, ["run", "big-q4", "--no-menu", "--port", "8190", "--json",
                                     "-c", "16384", "--no-vision", "--owner", "A1"])
    assert r.exit_code == 0, r.output
    started = json.loads(r.stdout)
    want = ["big-q4", "--ctx-size", "16384", "--owner", "A1", "--no-vision"]
    assert sorted(started["run_args"]) == sorted(want) and "--port" not in started["run_args"]
    [row] = [m for m in _ps() if m["name"] == "big-q4"]
    assert row["run_args"] == started["run_args"] and row["port"] == 8190
    # Starting it again from run_args gives the same launch.
    proc.stop("big-q4")
    proc.autostart_remove("big-q4")
    r = CliRunner().invoke(cli.cli, ["run", *row["run_args"], "--no-menu", "--port", "8191"])
    assert r.exit_code == 0, r.output
    assert proc.find("big-q4").cmd[proc.find("big-q4").cmd.index("--ctx-size") + 1] == "16384"


def test_paused_models_keep_their_run_args(gguf):  # noqa: F811
    CliRunner().invoke(cli.cli, ["run", "big-q4", "--no-menu", "--port", "8192", "-c", "8192"])
    CliRunner().invoke(cli.cli, ["pause", "big-q4"])
    [row] = [m for m in _ps() if m["name"] == "big-q4"]
    assert row["state"] == "paused" and "--ctx-size" in row["run_args"]


def test_estimate_with_a_profile_saves_no_choices(gguf, monkeypatch):  # noqa: F811
    saved = []
    monkeypatch.setattr(launch, "_save_choices", lambda key, chosen: saved.append(key))
    r = CliRunner().invoke(cli.cli, ["run", "big-q4", "--profile", "lean", "--estimate"])
    assert r.exit_code == 0, r.output
    assert saved == []
    r = CliRunner().invoke(cli.cli, ["run", "big-q4", "--profile", "lean", "--no-menu",
                                     "--port", "8193"])
    assert r.exit_code == 0 and saved == ["big-q4"]        # a real start still remembers


def test_estimate_json_has_the_resolved_launch(gguf):  # noqa: F811
    """llm-deck queues a standby from the estimate: the profile's flags, not
    `--profile last`, so a later change to "last" can't change the restart."""
    r = CliRunner().invoke(cli.cli, ["run", "big-q4", "--profile", "lean", "--estimate",
                                     "--json"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["run_args"][0] == "big-q4" and "--profile" not in out["run_args"]
    assert "--estimate" not in out["run_args"] and "--json" not in out["run_args"]
    assert out["binary"] and out["binary"].endswith("llama-server")
    r = CliRunner().invoke(cli.cli, ["run", *out["run_args"], "--no-menu", "--port", "8194",
                                     "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["run_args"] == out["run_args"]
