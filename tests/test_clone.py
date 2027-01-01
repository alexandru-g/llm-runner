"""`llmctl clone`: a model started here the way another node runs it."""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from llm_runner import cli, clone, control, gpu, llama_builds, pins, registry, sets, sync
from llm_runner import config as config_mod
from llm_runner import gateway as gw
from llm_runner import process as proc
from llm_runner.config import Cluster

from test_apply import host  # noqa: F401  (fixture)
from test_deck_json import gguf  # noqa: F401  (fixture)

TOKEN = "t0k"
HEAD = b"GGUF" + b"\3\0\0\0" + bytes(16)


def _cli(*args, code=0, **kw):
    r = CliRunner().invoke(cli.cli, list(args), **kw)
    assert r.exit_code == code, r.output
    return r


def _clone(*args, code=0, **kw):
    return _cli("clone", *args, "--no-wait", code=code, **kw)


def _entry(**kw):
    return {"name": "toy-q4", "model": "toy-q4", "backend": "llama", "args": ["toy-q4"],
            "arch": None, "settings": "", "groups": ["toy"], "pin": None, "state": "ready",
            "dedicated": False, "vram_mib": None, **kw}


@pytest.fixture
def big(gguf, tmp_path, monkeypatch):  # noqa: F811
    """Node `big`, with toy-q4 on disk and ``entries`` as what it runs; this
    machine, `small`, has big-q4 only."""
    there = tmp_path / "there" / "toy"
    there.mkdir(parents=True)
    (there / "toy-Q4.gguf").write_bytes(HEAD + os.urandom(3000))
    state = tmp_path / "big" / "running.json"
    state.parent.mkdir()
    state.write_text("[]")
    g = gw.Gateway(gw.LocalModels(state), Cluster("big", 6, None, None, TOKEN, True))
    g.shelf = sync.Shelf(lambda: there.parent)
    entries = [_entry()]
    g.launches = lambda: entries
    server = gw.make_server(0, "127.0.0.1", g)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    config_mod.update(node_name="small", node_priority=5, cluster_token=TOKEN)
    monkeypatch.setattr(control, "node_url", lambda name: (url, "1.55.0"))
    monkeypatch.setattr(cli, "_cluster_nodes", lambda: [{"node": "big", "priority": 6}])
    monkeypatch.setattr(gpu, "gpus", lambda: [gpu.GPU(0, "Test", 24576, 8000, False)])
    yield entries
    server.shutdown()


def _args():
    return proc.autostart_find("toy-q4").run_args


def test_copies_the_model_and_starts_it_alike(big):
    big[0] |= {"args": ["toy-q4", "--ctx-size", "4096", "--pooling", "rank"],
               "groups": ["toy", "rerank"], "pin": "reranker"}
    r = _clone("big", "reranker")
    assert (registry.MODELS_DIR / "toy" / "toy-Q4.gguf").stat().st_size == 3024
    rec = proc.find("toy-q4")
    assert rec.cmd[rec.cmd.index("--ctx-size") + 1] == "4096"
    assert rec.group == "toy,rerank"                        # the set's role too
    assert "calls come here before big: priority 5, big 6" in r.output
    _cli("stop", "toy-q4")
    assert "already here" in _clone("big", "toy-q4").output  # no second copy of the files
    assert "already runs here" in _clone("big", "toy-q4", code=1).output


def test_only_the_files_the_launch_reads(big, tmp_path):
    there = tmp_path / "there" / "toy"
    for name in ("mmproj-F16.gguf", "mtp-toy.gguf"):
        (there / name).write_bytes(HEAD)
    _clone("big", "toy-q4", "--no-draft", "--no-vision")
    assert [x.name for x in (registry.MODELS_DIR / "toy").iterdir()] == ["toy-Q4.gguf"]
    _cli("stop", "toy-q4")
    _clone("big", "toy-q4")
    assert len(list((registry.MODELS_DIR / "toy").iterdir())) == 3
    _cli("stop", "toy-q4")
    (there / ".llmctl-labels.json").write_text('{"add": ["notes"], "remove": []}')
    assert "already here" in _clone("big", "toy-q4").output     # its labels are its own
    used = lambda *a: not clone.unused(*a)  # noqa: E731
    assert used(".dflash2/config.json", "strata", {}) and not used(".dflash2/x", "llama", {})
    assert not used("mtp-toy.gguf", "strata", {}) and used("mtp-toy.gguf", "llama", {})
    assert not used("mtp-toy.gguf", "llama", {"--draft": "builtin"})
    assert used("toy-Q4.gguf", "strata", {"--no-vision": None})


def test_dry_run_does_nothing(big):
    r = _clone("big", "toy-q4", "--dry-run")
    assert "copied from big" in r.output
    assert not (registry.MODELS_DIR / "toy").exists() and proc.find("toy-q4") is None


def test_options_typed_here_win_and_pin(big):
    big[0]["args"] += ["--ctx-size", "4096", "--no-vision"]
    assert "No such option" in _clone("big", "toy-q4", "-np", "2", code=2).output
    _clone("big", "toy-q4", "-c", "2048", "--np", "2", "--pin", "mine")
    assert sorted(_args()) == sorted(["toy-q4", "--ctx-size", "2048", "--no-vision",
                                      "--n-parallel", "2"])
    assert pins.find("mine")["model"] == "toy-q4"
    assert "clone doesn't take --json" in _clone("big", "toy-q4", "--json", code=2).output
    assert "already a pin" in _clone("big", "toy-q4", "--pin", "mine", code=2).output


def test_names_what_it_has(big):
    big.append(_entry(pin="tiny", state=None, args=["toy-q4", "-c", "1024"]))
    assert "tiny" in _clone("big", "nosuch", code=2).output
    assert "Name what to clone" in _clone("big", code=2).output
    _clone("big", "toy-q4")                                 # the one that runs, not the pin
    assert "1024" not in _args()
    _cli("stop", "toy-q4")
    _clone("big", "tiny")
    assert "1024" in _args()


def test_an_own_build_is_asked_for_before_copying(big, monkeypatch):
    big[0]["build"] = {"name": "ocr", "version": "b12977", "default": False, "own": True}
    r = _clone("big", "toy-q4", code=1)
    assert "build of its own, ocr (b12977)" in r.output
    assert not (registry.MODELS_DIR / "toy").exists()
    have = {"mine": "b1", "ocr": "b2"}
    monkeypatch.setattr(llama_builds, "builds", lambda: have)
    monkeypatch.setattr(llama_builds, "version", lambda b: str(b))
    monkeypatch.setattr(llama_builds, "resolve", lambda *a: "/usr/bin/llama-server")
    monkeypatch.setattr(llama_builds, "running", lambda pid: None)
    _clone("big", "toy-q4")
    assert _args()[-2:] == ["--llama-bin", "ocr"]


def test_too_big_isnt_started_or_copied(big):
    big[0]["vram_mib"] = 9000
    r = _clone("big", "toy-q4", code=1)
    assert "nothing copied" in r.output and not (registry.MODELS_DIR / "toy").exists()
    _clone("big", "toy-q4", "-c", "1024")                   # told how to make it fit


def test_another_model_of_that_name_is_left_alone(big):
    mine = registry.MODELS_DIR / "toy"
    mine.mkdir()
    (mine / "toy-Q4.gguf").write_bytes(HEAD + b"mine")
    assert "another toy-q4" in _clone("big", "toy-q4", code=1).output
    assert (mine / "toy-Q4.gguf").read_bytes() == HEAD + b"mine"
    _clone("big", "toy-q4", "--replace")
    assert (mine / "toy-Q4.gguf").stat().st_size == 3024


def test_a_remote_caller_gets_no_free_options(big, monkeypatch):
    big[0]["args"] += ["--extra", "--special"]
    monkeypatch.setenv("LLMCTL_REMOTE", "node lab")
    r = _clone("big", "toy-q4", code=1)
    assert "--extra, which can't be used remotely" in r.output and proc.find("toy-q4") is None
    monkeypatch.delenv("LLMCTL_REMOTE")
    _clone("big", "toy-q4")
    assert "--special" in proc.find("toy-q4").cmd


class _Q:
    """questionary with its answers ready: the title of a choice, in order."""

    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    def Choice(self, title, value=None):
        return (title, value)

    def select(self, text, choices, default=None):
        want = self.answers.pop(0)
        self.seen.append((text, [t for t, _ in choices], default and default[0]))
        value = next(v for t, v in choices if want in t)
        return SimpleNamespace(ask=lambda: value)


def test_in_a_terminal_it_asks(big, monkeypatch):
    q = _Q("toy-q4", "Cancel")
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_questionary", lambda: q)
    _clone("big")
    assert q.seen[0][0] == "Run like on big:" and q.seen[1][2] == "Copy it and start"
    assert not (registry.MODELS_DIR / "toy").exists()
    q.answers = ["Copy it and start"]
    big[0]["pin"] = "tiny"
    r = _clone("big", "tiny", input="y\n\n")                 # pinned under its name there
    assert pins.find("tiny") and "Pinned 'tiny'" in r.output
    _cli("stop", "tiny")
    big[0]["vram_mib"] = 9000
    q.answers = ["Cancel"]
    _clone("big", "tiny")
    assert q.seen[-1][1][0] == "Start" and q.seen[-1][2] == "Change settings first"


def test_what_doesnt_fit_opens_the_settings(big, monkeypatch):
    q, menus = _Q("Copy it and start"), []
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_questionary", lambda: q)

    def invoke(ctx):
        menus.append((ctx.params["menu"], ctx.params["profile"]))
        if len(menus) == 1:
            raise cli._WontFit("won't fit")
    monkeypatch.setattr(cli.run, "invoke", invoke)
    _clone("big", "toy-q4", input="y\n")
    assert menus == [(False, None), (True, "default")]


@pytest.mark.parametrize("argv", [
    ["clone", "big", "m", "-X", "--x"], ["clone", "big", "m", "--llama-bin", "/tmp/x"],
    ["clone", "big", "-E", "A=b"], ["clone", "-X", "--x"],
    ["restart", "m", "-X", "--x"], ["restart", "m", "--llama-bin", "/tmp/x"],
    ["restart", "m", "-E", "LD_PRELOAD=/tmp/x"], ["restart", "m", "--image", "x"]])
def test_run_options_of_clone_and_restart_are_checked_remotely(argv):
    with pytest.raises(control.Refused) as e:
        control.check_argv(argv)
    assert e.value.code in ("option_not_allowed", "invalid_command")


def test_clone_and_restart_run_remotely():
    for argv in (["clone"], ["clone", "big", "m", "-c", "4096", "--pin", "x", "-y"],
                 ["restart"], ["restart", "m"], ["restart", "m", "--n-parallel", "8"]):
        assert control.check_argv(argv) == (argv[0],)


def test_only_the_cluster_and_newer_gateways(big, monkeypatch):
    url = control.node_url("big")[0]
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(url + clone.LAUNCHES_PATH)
    assert e.value.code == 401
    monkeypatch.setattr(gw, "clone", SimpleNamespace(LAUNCHES_PATH="/other"))   # as 1.54
    r = _clone("big", "toy-q4", code=1)
    assert "needs llmctl 1.55 or later" in r.output


# --------------------------------------------------------------- the report --

def test_the_report_says_how_things_run(gguf):  # noqa: F811
    _cli("run", "big-q4", "--no-menu", "--port", "8201", "-c", "8192", "--owner", "me",
         "--dedicated")
    _cli("pin", "big-q4", "fast")
    _cli("stop", "big-q4")
    _cli("run", "big-q4", "--no-menu", "--port", "8201", "-c", "4096")
    sets.Serving(proc.STATE_FILE.with_name("set-roles.json")).add("big-q4", "notes", "s")
    up, pin = json.loads(json.dumps(cli.launches_report()))
    assert (up["model"], up["state"] is not None, up["pin"]) == ("big-q4", True, None)
    assert up["groups"] == ["big", "notes"] and up["drafter"].endswith("mtp-big.gguf")
    assert up["args"][:3] == ["big-q4", "--ctx-size", "4096"]
    assert (pin["pin"], pin["state"], pin["groups"]) == ("fast", None, ["big"])
    assert "me" not in pin["args"] and all(clone.sound(e) for e in (up, pin))


# ---------------------------------------------------------------- the options --

def _adapt(tmp_path, pairs, copied=(), specs=(), builds=None, default="b2", **entry):
    return clone.adapt(
        _entry(folders=["/there/toy"], **entry), pairs, node="big", folder=tmp_path / "toy",
        copied=set(copied), specs=dict.fromkeys(specs), builds=builds or {},
        default_build=default, arch="x86_64", default_group="toy")


def test_paths_move_with_the_model(tmp_path):
    a = _adapt(tmp_path, [("--draft", "/there/toy/.dflash2"),
                          ("--extra", "--chat-template-file=/there/toy/t.jinja --jinja")],
               copied=[".dflash2/config.json", "t.jinja"])
    here = tmp_path / "toy"
    assert a.args == ["--draft", f"{here}/.dflash2",
                      "--extra", f"--chat-template-file={here}/t.jinja --jinja"]
    assert not a.problems
    assert _adapt(tmp_path, [("--draft", "/there/toy/d.gguf")], drafter="/there/toy/d.gguf").args \
        == []                                                  # found by itself
    own = tmp_path / "own.jinja"
    own.write_text("x")
    a = _adapt(tmp_path, [("--extra", f"-f {own}")])
    assert not a.problems and "this machine's own" in a.notes[0]


@pytest.mark.parametrize("pair", [("--draft", "/there/other/.dflash2"), ("--draft", "small-q4"),
                                  ("--extra", "-f /there/toy/notcopied"),
                                  ("--engram", "/nowhere/e.gguf")])
def test_what_isnt_here_is_a_problem(tmp_path, pair):
    assert len(_adapt(tmp_path, [pair]).problems) == 1


def test_hardware_is_this_machines(tmp_path):
    a = _adapt(tmp_path, [("--gpu", "3"), ("--gpu-mem", "0.5"), ("--image", "x@sha256:1")],
               arch="aarch64", backend="vllm")
    assert a.args == ["--runtime", "docker"] and len(a.notes) == 2
    assert _adapt(tmp_path, [("--gpu", "0,2")]).args == ["--gpu", "2x"]
    assert _adapt(tmp_path, [("--gpu", "2x")]).args == ["--gpu", "2x"]
    assert _adapt(tmp_path, [("--draft", "builtin"), ("--no-vision", None)]).args \
        == ["--draft", "builtin", "--no-vision"]


def test_builds(tmp_path):
    def of(name, version="b1", **kw):
        return _adapt(tmp_path, [("--llama-bin", "x")], builds={"ocr": "b1", "b7": "b7"},
                      build={"name": name, "version": version, **kw})
    assert of("ocr").args == ["--llama-bin", "ocr"]
    assert of("b1").args == [] and "b2 here, b1 on big" in of("b1").notes[0]   # never `ocr`
    assert of("unsloth-b7", "b7").args == ["--llama-bin", "b7"]
    assert of("b2", "b2").notes == []                       # the default is that one
    assert of("ocr2").problems and not of("house", default=True).problems
    assert of(None, own=True).problems and not of(None).problems


def test_groups(tmp_path):
    def of(*groups, **kw):
        return _adapt(tmp_path, [("--group", "x")], groups=list(groups), **kw).args
    assert of("toy") == [] and of() == ["--group", "none"]
    assert of("toy", "embed") == ["--group", "toy,embed"]
    assert of("toy", dedicated=True) == ["--dedicated"]


def test_special_builds():
    assert [n for n in ("ocr", "b12977", "unsloth-b13171", "mainline", "b12977-ocr", "schemafix")
            if clone.special_build(n)] == ["ocr", "b12977-ocr", "schemafix"]
