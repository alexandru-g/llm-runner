"""Pins (`llmctl pin`): a running model's launch kept by name, started with
`llmctl run NAME`, and first in `llmctl list`."""
from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from llm_runner import cli, control, gpu, llama_builds, pins
from llm_runner import process as proc

from test_apply import host  # noqa: F401  (fixture)
from test_deck_json import gguf  # noqa: F401  (fixture)


def _cli(*args, code=0):
    r = CliRunner().invoke(cli.cli, list(args))
    assert r.exit_code == code, r.output
    return r


def _start(*args):
    return _cli("run", "big-q4", "--no-menu", *args)


def _list():
    return json.loads(_cli("list", "--json").stdout)


def _stop():
    _cli("stop", "big-q4")


@pytest.fixture
def tuned(gguf):  # noqa: F811
    """big-q4 up with options no profile can hold, the way gpuq starts one."""
    _start("--port", "8201", "-c", "81920", "--spec-n-max", "2", "-X", "--special",
           "--owner", "gpuq-9 x", "--dedicated", "--gpu-mem", "0.98")
    return gguf


def test_pin_keeps_the_options_but_not_whose_run_it_was(tuned):
    r = _cli("pin", "big-q4", "fast")
    assert "Pinned 'fast': big-q4, 80k, --special, drafts 2" in r.output
    [p] = pins.load()
    assert p["model"] == "big-q4" and p["backend"] == "llama"
    assert p["args"] == ["big-q4", "--ctx-size", "81920", "--extra", "--special",
                         "--spec-draft-n-max", "2"]


def test_running_a_pin_starts_it_as_pinned(tuned):
    _cli("pin", "big-q4", "fast")
    was = proc.find("big-q4").cmd
    _stop()
    out = json.loads(_cli("run", "fast", "--no-menu", "--json", "--port", "8202").stdout)
    assert out["name"] == "big-q4" and out["port"] == 8202
    now = proc.find("big-q4")
    assert [x for x in now.cmd if x != "8202"] == [x for x in was if x != "8201"]
    assert now.owner is None and now.dedicated is False


def test_options_typed_with_a_pin_win_for_that_start(tuned):
    _cli("pin", "big-q4", "fast")
    _stop()
    _cli("run", "fast", "-c", "4096", "--owner", "me", "-X", "--verbose")
    rec = proc.find("big-q4")
    assert rec.cmd[rec.cmd.index("--ctx-size") + 1] == "4096" and rec.owner == "me"
    assert "--special" in rec.cmd and "--verbose" in rec.cmd        # -X adds up
    assert "81920" in pins.find("fast")["args"]
    assert _list()["pins"][0]["state"] is None                      # not as pinned


def test_a_pin_of_a_running_model_is_refused(tuned):
    _cli("pin", "big-q4", "fast")
    r = _cli("run", "fast", code=1)
    assert "already running on port 8201, as 'fast'." in r.output
    _stop()
    _start("--port", "8203")
    r = _cli("run", "fast", code=1)
    assert "but not as 'fast'. Stop it first: llmctl stop big-q4" in r.output
    assert proc.find("big-q4").port == 8203                         # left alone


def test_estimate_works_while_it_runs(tuned):
    _cli("pin", "big-q4", "fast")
    out = json.loads(_cli("run", "fast", "--estimate", "--json").stdout)
    assert out["run_args"] == pins.find("fast")["args"]


def test_a_pin_takes_no_profile_or_menu(tuned):
    _cli("pin", "big-q4", "fast")
    assert "without --profile" in _cli("run", "fast", "--profile", "last", code=2).output
    assert "without --menu" in _cli("run", "fast", "--menu", code=2).output


def test_list_has_the_pins_first(tuned, monkeypatch):
    pid = proc.find("big-q4").pid
    monkeypatch.setattr(gpu, "process_mib", lambda: {pid: 6100})
    _cli("pin", "big-q4", "fast")
    _stop()
    _start("--port", "8204", "--no-vision")
    _cli("pin", "big-q4", "text")
    d = _list()
    assert "fast" not in [m["key"] for m in d["models"]]            # only models
    fast, text = d["pins"]
    assert (fast["name"], fast["vram_mib"], fast["on_disk"]) == ("fast", 6100, True)
    assert fast["state"] is None and fast["model_state"] == "running"
    assert text["state"] == "running" and text["settings"] == "no vision"
    out = _cli("list").output
    assert out.index("PIN ") < out.index("fast") < out.index("text") < out.index("KEY ")
    assert "running, changed" in out and "6.0G" in out
    [row] = json.loads(_cli("ps", "--json").stdout)["models"]
    assert row["pin"] == "text"


def test_list_by_label_filters_the_pins(tuned):
    _cli("pin", "big-q4", "fast")
    assert json.loads(_cli("list", "--json", "--label", "embed").stdout)["pins"] == []
    assert len(json.loads(_cli("list", "--json", "--label", "vision").stdout)["pins"]) == 1


def test_a_default_build_is_pinned_by_name(gguf, tmp_path, monkeypatch):  # noqa: F811
    exe = tmp_path / "b1" / "llama-server"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\nexec sleep 60\n")
    exe.chmod(0o755)
    monkeypatch.setattr(llama_builds, "resolve", lambda choice, env: str(exe))
    monkeypatch.setattr(llama_builds, "builds", lambda: {"b1": str(exe)})
    _start("--port", "8205")
    _cli("pin", "big-q4", "fast")
    assert pins.find("fast")["args"] == ["big-q4", "--llama-bin", "b1"]
    assert _list()["pins"][0]["state"] == "running"     # typed or defaulted: the same launch


def test_paused_models_can_be_pinned(tuned):
    _cli("pause", "big-q4")
    _cli("pin", "big-q4", "fast")
    assert _list()["pins"][0]["state"] == "paused"


def test_names_a_pin_cannot_have(tuned):
    assert "is a model" in _cli("pin", "big-q4", "big-q4", code=2).output
    assert "is a label" in _cli("pin", "big-q4", "vision", code=2).output
    assert "letters, digits" in _cli("pin", "big-q4", "a b", code=2).output
    assert "Name the pin" in _cli("pin", "big-q4", code=2).output
    assert "isn't running" in _cli("pin", "nope", "x", code=2).output


def test_pinning_again_needs_replace_and_keeps_the_place(tuned):
    _cli("pin", "big-q4", "a")
    _cli("pin", "big-q4", "b")
    assert "already a pin 'a'" in _cli("pin", "big-q4", "a", code=2).output
    _stop()
    _start("--port", "8206", "-c", "2048")
    assert "Updated 'a'" in _cli("pin", "big-q4", "a", "--replace").output
    assert [p["name"] for p in pins.load()] == ["a", "b"]
    assert "2048" in pins.find("a")["args"]


def test_unpin(tuned):
    _cli("pin", "big-q4", "fast")
    _cli("unpin", "fast")
    assert pins.load() == [] and proc.find("big-q4")
    assert "No pin 'fast'" in _cli("unpin", "fast", code=2).output
    assert _cli("pin").output.startswith("No pins.")


def test_a_pin_outlives_its_model_file(tuned):
    _cli("pin", "big-q4", "fast")
    _stop()
    assert "Still pinned: fast" in _cli("rm", "big-q4", "--yes").output
    assert "not on disk" in _cli("pin").output
    (cli.MODELS_DIR / "other").mkdir()
    (cli.MODELS_DIR / "other" / "other-Q4.gguf").write_bytes(b"GGUF")
    assert "isn't on disk any more" in _cli("run", "fast", code=2).output


def test_a_broken_pins_file_is_never_overwritten(tuned):
    pins.path().write_text("{oops")
    assert "isn't a list of pins" in _cli("pin", "big-q4", "fast", code=1).output
    assert pins.path().read_text() == "{oops"
    assert _list()["pins"] == []


def test_rename_and_move(tuned):
    for n in "abc":
        _cli("pin", "big-q4", n)
    pins.move("c", -1)
    pins.move("a", -1)                      # already first
    pins.rename("b", "z")
    assert [p["name"] for p in pins.load()] == ["a", "c", "z"]
    with pytest.raises(pins.PinError):
        pins.rename("a", "z")


def test_a_remote_caller_may_pin_and_run_pins(tuned):
    assert control.check_argv(["pin", "big-q4", "fast"]) == ("pin",)
    assert control.check_argv(["unpin", "fast"]) == ("unpin",)
    with pytest.raises(control.Refused):        # still can't add options of its own
        control.check_argv(["run", "fast", "-X", "--special"])


@pytest.fixture
def twin(tuned):
    """big-q4's finetune: the same size, under another key; and a small one."""
    from llm_runner import registry
    for key, gib in (("twin", 4), ("small", 1)):
        (registry.MODELS_DIR / key).mkdir()
        with open(registry.MODELS_DIR / key / f"{key}-Q4.gguf", "wb") as f:
            f.truncate(gib * 1024 ** 3)
    return tuned


def test_clone_a_pin_for_another_model(twin, monkeypatch):
    pid = proc.find("big-q4").pid
    monkeypatch.setattr(gpu, "process_mib", lambda: {pid: 6100})
    _cli("pin", "big-q4", "fast")
    r = _cli("pin", "twin-q4", "fast-2", "--like", "fast")
    assert "Pinned 'fast-2': twin-q4, 80k, --special, drafts 2 (as 'fast')" in r.output
    _cli("pin", "small-q4", "fast-3", "--like", "fast")
    fast, two, three = pins.load()
    assert two["model"] == "twin-q4" and two["args"] == ["twin-q4", *fast["args"][1:]]
    assert (two["vram_mib"], three["vram_mib"]) == (6100, None)     # as large: about as much
    _cli("run", "fast-2", "--no-menu")                              # another model: big-q4 stays
    assert "81920" in proc.find("twin-q4").cmd and proc.find("big-q4")
    assert _list()["pins"][1]["state"] == "running"


def test_what_cannot_be_cloned(twin):
    _cli("pin", "big-q4", "fast")
    assert "No pin 'nope'" in _cli("pin", "twin-q4", "x", "--like", "nope", code=2).output
    assert "Unknown model" in _cli("pin", "nope", "x", "--like", "fast", code=2).output
    assert "already a pin" in _cli("pin", "twin-q4", "fast", "--like", "fast", code=2).output
    vllm = next(m["key"] for m in _list()["models"] if m["backend"] == "vllm")
    assert "runs on llama" in _cli("pin", vllm, "x", "--like", "fast", code=2).output
    assert [p["name"] for p in pins.load()] == ["fast"]


class _Answers:
    """Stands in for questionary's prompts: answers each in turn (checking a
    picked value was offered), and keeps what was shown."""

    def __init__(self, monkeypatch, *answers):
        import questionary
        self.answers, self.shown = list(answers), []
        for kind in ("select", "text", "confirm"):
            monkeypatch.setattr(questionary, kind, self._prompt(kind))
        monkeypatch.setattr(cli, "_interactive", lambda: True)

    def _prompt(self, kind):
        def ask(message, choices=None, validate=None, **kw):
            answer = self.answers.pop(0)
            self.shown.append((message, [str(getattr(c, "title", c)) for c in choices or []]))
            if kind == "select":
                assert answer in [c.value for c in choices], (answer, self.shown[-1])
            if kind == "text":
                assert validate(answer) is True, validate(answer)
            return type("Q", (), {"ask": lambda _: answer})()
        return ask


def test_menu_pins_what_runs(tuned, monkeypatch):
    a = _Answers(monkeypatch, ("new", "big-q4"), "fast", ("done", ""))
    _cli("pin")
    assert pins.find("fast") and not a.answers
    assert any("＋ big-q4" in t and "80k" in t for t in a.shown[0][1])
    assert any("(pinned as 'fast')" in t for t in a.shown[-1][1])


def test_menu_renames_moves_and_unpins(tuned, monkeypatch):
    for n in "ab":
        _cli("pin", "big-q4", n)
    a = _Answers(monkeypatch, ("pin", "b"), -1, "rename", "c", ("pin", "a"), "unpin", True,
                 ("done", ""))
    _cli("pin")
    assert [p["name"] for p in pins.load()] == ["c"] and not a.answers
    # It's up: nothing to start, and nothing changed to update to.
    assert not any("Start" in t or "Update" in t for t in a.shown[1][1])


def test_menu_updates_a_pin_to_how_the_model_runs(tuned, monkeypatch):
    _cli("pin", "big-q4", "fast")
    _stop()
    _start("--port", "8207", "-c", "2048")
    _Answers(monkeypatch, ("pin", "fast"), "update", ("done", ""))
    _cli("pin")
    assert "2048" in pins.find("fast")["args"]


def test_menu_starts_a_pin(tuned, monkeypatch):
    _cli("pin", "big-q4", "fast")
    _stop()
    _Answers(monkeypatch, ("pin", "fast"), "start")
    _cli("pin")
    assert "81920" in proc.find("big-q4").cmd


def test_menu_clones_a_pin(twin, monkeypatch):
    _cli("pin", "big-q4", "fast")
    a = _Answers(monkeypatch, ("pin", "fast"), "clone", "twin-q4", "fast-2", ("done", ""))
    _cli("pin")
    assert pins.find("fast-2")["model"] == "twin-q4" and not a.answers
    offered = " ".join(a.shown[2][1])
    assert "twin-q4" in offered and "big-q4" not in offered


def test_menu_with_nothing_to_show(gguf, monkeypatch):  # noqa: F811
    _Answers(monkeypatch)
    assert "nothing is pinned" in _cli("pin").output


def test_replacing_from_the_menu_asks(tuned, monkeypatch):
    _cli("pin", "big-q4", "fast")
    was = pins.find("fast")
    _Answers(monkeypatch, "fast", False)
    _cli("pin", "big-q4", code=1)
    assert pins.find("fast") == was


def test_the_run_picker_offers_pins(tuned, monkeypatch):
    _cli("pin", "big-q4", "fast")
    _stop()
    a = _Answers(monkeypatch, ("pin", "fast"))
    _cli("run")
    assert "81920" in proc.find("big-q4").cmd
    titles = a.shown[0][1]
    assert "Pins" in titles[0] and titles[1].startswith("fast") and "Models" in titles[2]
    assert titles[3].startswith("big-q4")


def test_unpin_picks(tuned, monkeypatch):
    _cli("pin", "big-q4", "fast")
    _Answers(monkeypatch, "fast")
    _cli("unpin")
    assert pins.load() == []


# ------------------------------------------------- a pin's name as the model's --

def test_a_paused_pin_stops_and_resumes_by_its_name(tuned):
    _cli("pin", "big-q4", "fast")
    assert "Paused big-q4" in _cli("pause", "fast").output
    assert "already paused" in _cli("pause", "fast").output
    _cli("resume", "fast")
    assert proc.find("big-q4")
    _cli("pause", "fast")
    assert "Removed big-q4 from autostart (it was paused" in _cli("stop", "fast").output
    assert proc.paused_list() == [] and pins.find("fast")       # the pin stays


def test_a_running_pin_by_its_name(tuned):
    _cli("pin", "big-q4", "fast")
    assert "Name:    big-q4" in _cli("show", "fast").output
    _cli("restart", "fast")
    assert "Stopped big-q4" in _cli("stop", "fast").output and proc.find("big-q4") is None
    assert "isn't up (`llmctl run fast`" in _cli("stop", "fast", code=2).output


def test_a_pin_never_stops_its_model_when_that_runs_otherwise(tuned):
    _cli("pin", "big-q4", "fast")
    _stop()
    _start("--port", "8203", "-c", "4096")
    r = _cli("stop", "fast", code=2)
    assert "big-q4 is, with other settings" in r.output and proc.find("big-q4")
    _cli("stop", "nosuch", code=2)


def test_bare_stop_offers_paused_models_in_a_terminal_only(tuned, monkeypatch):
    offered = []

    def pick(running, paused=()):
        offered.append(([p.name for p in running], [s.name for s in paused]))
        return paused[0]
    monkeypatch.setattr(cli, "_pick_instance_interactively", pick)
    _start("--port", "8204", "--again")
    _cli("pause", "big-q4")
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    assert "it was paused" in _cli("stop").output
    assert offered == [(["big-q4~2"], ["big-q4"])] and proc.find("big-q4~2")
    _cli("pause", "big-q4~2")
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    assert "No running models" in _cli("stop", code=2).output
    assert [s.name for s in proc.paused_list()] == ["big-q4~2"]
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    assert "Removed big-q4~2" in _cli("stop").output and len(offered) == 1     # the only one
