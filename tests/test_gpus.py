"""Machines with several GPUs (docs/scaling.md, step 1): which cards a launch
gets, the same model twice, how calls reach both copies, and placing sets'
roles per card. No GPU is used: the cards are made up."""
from __future__ import annotations

import json
import os
import subprocess
import time

import pytest
from click.testing import CliRunner

from llm_runner import backends, cli, containers, gpu
from llm_runner import gateway as gw
from llm_runner import process as proc
from llm_runner import sets as sm
from llm_runner.cluster import Instance, Unroutable, pick, routing_maps
from llm_runner.config import Cluster

from test_apply import host  # noqa: F401  (fixture)
from test_deck_json import gguf  # noqa: F401  (fixture: a 4 GiB model)
from test_sets import _data, _defs, _m

GIB = 1024


def _cards(monkeypatch, *free, total=24576):
    monkeypatch.setattr(gpu, "gpus", lambda: [
        gpu.GPU(i, "Test GPU", total, int(f)) for i, f in enumerate(free)])


def _run(*args, model="big-q4"):
    return CliRunner().invoke(cli.cli, ["run", model, "--no-menu", *args])


# ----------------------------------------------------------------- choosing --

def test_choose():
    free = {0: 24000, 1: 10000, 2: 16000}
    assert gpu.choose(free, 8000) == [1]                   # the fullest that will do
    assert gpu.choose(free, 8000, fill=True) == [0]        # it takes all it finds
    assert gpu.choose(free, 30000) == [0, 2]               # the fewest, emptiest first
    assert gpu.choose(free, 45000) == [0, 1, 2]
    assert gpu.choose(free, 49000) is None                 # what a split costs counts
    assert gpu.choose(free, 30000, split=False) is None
    assert gpu.choose(free, 8000, count=2) == [0, 2]
    assert gpu.choose(free, 8000, count=4) is None
    # Equal parts: the fullest card sets the limit, and never three cards.
    assert gpu.choose(free, 31000, equal=True) == [0, 2]
    assert gpu.choose(free, 34000, equal=True) is None
    assert gpu.choose({}, 1) is None


def test_gpu_values():
    assert containers.parse_gpus("auto") == "auto" and containers.parse_gpus("2X") == "2x"
    assert containers.parse_gpus("all") == "all" and containers.parse_gpus("1,0") == "1,0"
    for bad in ("0x", "x2", "2x,1", "-1"):
        with pytest.raises(ValueError):
            containers.parse_gpus(bad)
    assert gpu.count_of("2x") == 2 and gpu.count_of("2") is None and gpu.count_of(None) is None


# ------------------------------------------------------------------- run --

def test_one_gpu_records_what_it_always_did(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 20000)
    r = _run("--port", "8130")
    assert r.exit_code == 0, r.output
    assert proc.find("big-q4").runtime["gpus"] == "all"
    assert "gpu_choice" not in proc.find("big-q4").runtime and "GPU:" not in r.output


def test_a_model_that_fits_one_card_gets_one(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 20000, 9000)
    r = _run("--port", "8130")
    assert r.exit_code == 0 and "GPU: 1 of 2" in r.output, r.output
    spec = proc.autostart_find("big-q4")
    assert spec.runtime == {"kind": "host", "gpus": "1", "gpu_choice": "auto"}
    assert "--gpu" not in spec.run_args and "--on-cards" not in spec.run_args


def test_a_big_model_gets_the_fewest_cards_it_needs(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 3000, 5000, 5200, 1000)
    assert _run("--port", "8130").exit_code == 0
    assert proc.find("big-q4").runtime["gpus"] == "1,2"


def test_named_cards_are_checked_and_kept(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 20000, 20000)
    assert "no GPU 2 here" in _run("--gpu", "0,2").output
    assert "2 GPU(s)" in _run("--gpu", "3x").output
    assert _run("--gpu", "0,1", "--port", "8130").exit_code == 0
    assert proc.autostart_find("big-q4").runtime == {"kind": "host", "gpus": "0,1"}
    assert "--gpu" in proc.autostart_find("big-q4").run_args


def test_two_in_a_row_dont_share_a_card(gguf, monkeypatch):  # noqa: F811
    """The first hasn't taken its memory yet when the second one looks."""
    _cards(monkeypatch, 9000, 9500)
    monkeypatch.setattr(gpu, "process_mib", lambda: {})
    assert _run("--port", "8130").exit_code == 0
    assert _run("--port", "8131", "--again").exit_code == 0
    assert [p.runtime["gpus"] for p in proc.list_running()] == ["0", "1"]


def test_a_named_card_counts_for_the_next_launch_too(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 9000, 9500)
    monkeypatch.setattr(gpu, "process_mib", lambda: {})
    assert _run("--port", "8130", "--gpu", "0").exit_code == 0
    assert _run("--port", "8131", "--again").exit_code == 0
    assert proc.find("big-q4~2").runtime["gpus"] == "1"


def test_weights_are_counted_once(tmp_path):
    def put(name, mib):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        with open(tmp_path / name, "wb") as f:
            f.truncate(mib << 20)
    put("original/consolidated.00.pth", 70)
    assert cli._weights_mib(tmp_path) == 70
    put("vae/part.safetensors", 5)
    put("unet/part.safetensors", 40)
    assert cli._weights_mib(tmp_path) == 45
    put("model-1.safetensors", 60)
    put("consolidated.safetensors", 60)
    assert cli._weights_mib(tmp_path) == 60


def test_llamas_own_card_flags_and_the_environment_win(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 20000, 20000)
    assert _run("--port", "8130", "-X", "--tensor-split 3,1").exit_code == 0
    assert proc.find("big-q4").runtime["gpus"] == "all"
    proc.stop("big-q4")
    assert _run("--port", "8130", "-E", "CUDA_VISIBLE_DEVICES=1").exit_code == 0
    assert proc.find("big-q4").runtime["gpus"] == "all"


def test_the_registrys_cards_are_used_and_not_kept(gguf, monkeypatch):  # noqa: F811
    _cards(monkeypatch, 20000, 9000)
    assert _run("--port", "8130", "--on-cards", "0").exit_code == 0
    spec = proc.autostart_find("big-q4")
    assert spec.runtime["gpus"] == "0" and spec.runtime["gpu_choice"] == "auto"
    assert "--on-cards" not in spec.run_args


def test_apply_compares_what_was_asked_not_the_card_it_got():
    auto = {"kind": "host", "gpus": "all", "gpu_choice": "auto"}
    assert cli._same_runtime({"kind": "host", "gpus": "1", "gpu_choice": "auto"}, auto)
    assert not cli._same_runtime({"kind": "host", "gpus": "1"}, auto)
    assert cli._same_runtime(None, {"kind": "host", "gpus": "all"})


def test_cuda_counts_as_nvidia_smi_does(tmp_path, monkeypatch):
    seen = {}

    class Popen:
        pid = os.getpid()

        def __init__(self, argv, env=None, **kw):
            seen.update(env)
    monkeypatch.setattr(subprocess, "Popen", Popen)
    proc.start(name="m", cmd=["true"], port=1, model_path="m",
               runtime={"kind": "host", "gpus": "1"})
    assert seen["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and seen["CUDA_VISIBLE_DEVICES"] == "1"


# ----------------------------------------------------------- vllm, sglang --

@pytest.fixture
def ckpt(tmp_path, monkeypatch):
    started = {}
    monkeypatch.setattr(proc, "start", lambda **kw: started.update(kw) or proc.RunningProcess(
        name=kw["name"], pid=1, port=kw["port"], started_at=0, model_path=kw["model_path"],
        log_file="l", cmd=kw["cmd"], backend=kw["backend"], runtime=kw["runtime"]))
    monkeypatch.setattr(cli, "_ensure_gateway", lambda: None)
    monkeypatch.setattr(cli, "_port_in_use", lambda port: False)
    monkeypatch.setattr(cli, "_require_backend", lambda b: b)
    d = tmp_path / "qwen3"
    d.mkdir()
    (d / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    with open(d / "model.safetensors", "wb") as f:
        f.truncate(20 * 1024 ** 3)

    def run(*args):
        started.clear()
        r = CliRunner().invoke(cli.cli, ["run", "--ft", str(d), "--port", "8101", *args])
        assert r.exit_code == 0, r.output
        return started
    return run


@pytest.mark.parametrize("backend, flag", [("vllm", "--tensor-parallel-size"),
                                           ("sglang", "--tp-size")])
def test_hf_engines_are_told_how_many_cards(ckpt, monkeypatch, backend, flag):
    asked = []

    def memory(device=0):
        asked.append(device)
        return {0: (20000, 24576), 1: (18000, 24576), 2: (24000, 24576)}[device]
    monkeypatch.setattr(backends, "gpu_memory_mib", memory)
    _cards(monkeypatch, 20000, 18000, 24000)
    s = ckpt("--backend", backend)                         # 20 GiB of weights: two cards
    assert s["runtime"]["gpus"] == "0,2" and asked == [0, 2]
    assert s["cmd"][s["cmd"].index(flag) + 1] == "2"
    _cards(monkeypatch, 20000, 18000, 48000)               # one is enough: no flag
    s = ckpt("--backend", backend)
    assert s["runtime"]["gpus"] == "2" and flag not in s["cmd"]
    asked.clear()
    s = ckpt("--backend", backend, "--gpu", "1")           # its memory, not card 0's
    assert asked == [1] and flag not in s["cmd"]
    s = ckpt("--backend", backend, "-X", f"{flag} 1")      # typed: kept as it is
    assert s["cmd"].count(flag) == 1 and s["runtime"]["gpus"] == "2"


def test_the_tightest_card_sets_the_share(monkeypatch):
    mem = {0: (24000, 24564), 1: (12000, 24564)}
    monkeypatch.setattr(backends, "gpu_memory_mib", lambda device=0: mem[device])
    both, _ = backends.default_gpu_mem(backends.VLLM, [0, 1])
    assert both == backends.default_gpu_mem(backends.VLLM, [1])[0]
    assert both < backends.default_gpu_mem(backends.VLLM)[0]


# ------------------------------------------------------- the same model twice --

def test_copy_names():
    assert proc.copy_of("q~2") == "q" and proc.copy_of("q~12.ocr") == "q.ocr"
    assert proc.copy_of("q") is None and proc.copy_of("q~1") is None
    assert proc.base_name("q.v3~2") == "q.v3" and proc.base_name("q") == "q"


def test_again_starts_a_copy_and_restart_brings_that_one_back(gguf, monkeypatch):  # noqa: F811
    r = _run("--port", "8130", "--ctx-size", "4096")
    assert r.exit_code == 0, r.output
    r = _run("--port", "8131")
    assert r.exit_code == 1 and "already running on port 8130" in r.output
    assert "--again" in r.output and len(proc.list_running()) == 1
    r = _run("--port", "8131", "--again", "--ctx-size", "4096")
    assert r.exit_code == 0, r.output
    copy = proc.find("big-q4~2")
    assert copy.port == 8131 and copy.cmd[copy.cmd.index("--alias") + 1] == "big-q4~2"
    args = proc.autostart_find("big-q4~2").run_args
    assert args[args.index("--name") + 1] == "big-q4~2" and "--again" not in args
    r = CliRunner().invoke(cli.cli, ["restart", "big-q4~2"])
    assert r.exit_code == 0, r.output
    assert sorted(p.name for p in proc.list_running()) == ["big-q4", "big-q4~2"]


def test_again_with_none_up_is_a_plain_start(gguf):  # noqa: F811
    assert _run("--port", "8130", "--again").exit_code == 0
    assert proc.find("big-q4") and "--name" not in proc.autostart_find("big-q4").run_args


def test_both_copies_run_as_their_pin(gguf, monkeypatch):  # noqa: F811
    assert _run("--port", "8130", "--ctx-size", "4096").exit_code == 0
    assert CliRunner().invoke(cli.cli, ["pin", "big-q4", "aio"]).exit_code == 0
    r = _run("--port", "8131", model="aio")
    assert r.exit_code == 1 and "--again" in r.output
    r = _run("--port", "8131", "--again", model="aio")
    assert r.exit_code == 0, r.output
    [pin] = cli.pins_report()
    assert pin["launches"] == ["big-q4", "big-q4~2"] and pin["launch"] == "big-q4"
    assert cli._pins_running() == {"big-q4": "aio", "big-q4~2": "aio"}
    # `list` still shows the pin up when only its second copy is.
    proc.stop("big-q4")
    [row] = cli._pin_rows()
    assert row["state"] and row["state"] == row["model_state"]
    # Pinning the copy pins the model.
    assert CliRunner().invoke(cli.cli, ["pin", "big-q4~2", "two"]).exit_code == 0
    assert cli.pins_mod.find("two")["model"] == "big-q4"


# ------------------------------------------------------------------ routing --

def _inst(id_, groups=("big",), dedicated=False, node="ws"):
    copy = proc.copy_of(id_)
    return Instance(id=id_, node=node, priority=0, local=True, info={
        "group": groups[0], "groups": [*groups, *([copy] if copy and not dedicated else [])],
        "labels": ["chat"], "status": "ready", "dedicated": dedicated})


def _ids(pool, name):
    return [i.id for i in pick(pool, name, "openai")]


def test_the_id_reaches_every_copy():
    pool = [_inst("big-q4"), _inst("big-q4~2")]
    for name in ("big-q4", "big", "big-q", "chat", "", "big-q4@ws"):
        assert _ids(pool, name) == ["big-q4", "big-q4~2"], name
    assert _ids(pool, "big-q4~2") == ["big-q4~2"]
    assert _ids(pool[1:], "big-q4") == ["big-q4~2"]        # the first was stopped
    assert _ids(pool[1:], "big-") == ["big-q4~2"]
    assert _ids([pool[0], _inst("big-q4~2", dedicated=True)], "big-q4") == ["big-q4"]
    with pytest.raises(Unroutable, match="Running: big-q4$"):
        pick(pool, "nope", "openai")
    maps = routing_maps(pool)
    assert list(maps["groups"]) == ["big"] and maps["groups"]["big"]["models"] == ["big-q4"]


def test_the_gateway_lists_a_model_once(tmp_path):
    def rec(name, port, gpus):
        return {"name": name, "pid": os.getpid(), "port": port, "started_at": time.time(),
                "model_path": "/m/big.gguf", "log_file": "", "cmd": ["llama-server"],
                "backend": "llama", "group": "big",
                "runtime": {"kind": "host", "gpus": gpus}}
    state = tmp_path / "running.json"
    state.write_text(json.dumps([rec("big-q4", 1, "0"), rec("big-q4~2", 2, "all")]))
    g = gw.Gateway(gw.LocalModels(state), Cluster("ws", 0, None, None, "t", False))
    [entry] = g.model_list()
    assert entry["id"] == "big-q4" and entry["llmctl"]["path_prefix"] == "/m/big-q4"
    assert [n["model"] for n in entry["llmctl"]["nodes"]] == ["big-q4", "big-q4~2"]
    first, second = g.local_described()
    assert first["llmctl"]["gpus"] == [0] and second["llmctl"]["gpus"] is None
    assert "copy_of" not in first["llmctl"] and second["llmctl"]["copy_of"] == "big-q4"
    g.gpus = lambda: [gpu.GPU(0, "a", 24576, 9000), gpu.GPU(1, "b", 24576, 20000)]
    beat = g.heartbeat_payload()
    assert [c["free_mib"] for c in beat["gpus"]] == [9000, 20000]
    assert beat["capacity"]["free_mib"] == 20000           # for an older registry


# ---------------------------------------------------------------- placement --

def _n(name, free, pins, models=(), prio=0, ram=None):
    """A node with several cards; ``pins``: {pin: (model, vram, extras)}."""
    return {"node": name, "priority": prio, "url": f"http://{name}",
            "capacity": {"free_mib": max(free)}, "ram": ram and {"free_mib": ram},
            "gpus": [{"index": i, "free_mib": f} for i, f in enumerate(free)],
            "pins": [{"name": p, "model": m, "vram_mib": v, "backend": "llama", **x}
                     for p, (m, v, x) in pins.items()], "models": list(models)}


def _starts(plan):
    return [(a.role, a.cards) for a in plan.actions if a.kind == "start"]


CHAT, OCR = ("chat", ["big:aio"]), ("ocr", ["big:doc"])


def test_two_roles_get_a_card_each():
    n = _n("big", [24000, 24000], {"aio": ("q", 20000, {}), "doc": ("d", 9000, {})})
    assert _starts(sm.plan(_defs(CHAT, OCR), [n])) == [("chat", [0]), ("ocr", [1])]


def test_a_role_that_needs_two_cards_gets_them():
    n = _n("big", [24000, 24000, 5000], {"aio": ("q", 40000, {})})
    assert _starts(sm.plan(_defs(CHAT), [n])) == [("chat", [0, 1])]
    n = _n("big", [24000, 24000], {"aio": ("q", 40000, {"backend": "strata"})})
    p = sm.plan(_defs(CHAT), [n])                          # can't be split
    assert not p.actions and "23.4 GiB + 23.4 GiB free" in p.unplaced["chat"]


def test_a_pins_own_cards_are_kept():
    pins = {"aio": ("q", 9000, {"gpu": "1"})}
    assert _starts(sm.plan(_defs(CHAT), [_n("big", [24000, 10000], pins)])) == [("chat", [1])]
    assert "chat" in sm.plan(_defs(CHAT), [_n("big", [24000, 5000], pins)]).unplaced
    two = {"aio": ("q", 9000, {"gpu": "2x"})}
    assert _starts(sm.plan(_defs(CHAT), [_n("big", [9000, 24000, 9500], two)])) == \
        [("chat", [1, 2])]


def test_while_strata_loads_on_one_card_others_use_the_rest():
    loading = _m("q", status="loading", roles={"chat": ["notes"]})
    loading["llmctl"]["gpus"] = [0]
    pins = {"aio": ("q", 22000, {"backend": "strata", "launch": "q", "launches": ["q"]}),
            "doc": ("d", 9000, {})}
    p = sm.plan(_defs(CHAT, OCR), [_n("big", [23000, 12000], pins, [loading])])
    assert _starts(p) == [("ocr", [1])]
    p = sm.plan(_defs(CHAT, OCR), [_n("big", [23000, 4000], pins, [loading])])
    assert p.waiting == {"ocr": "waiting for q to load on big"}


def test_system_memory_counts():
    pins = {"aio": ("q", 9000, {"ram_mib": 26000}), "doc": ("d", 9000, {"ram_mib": 26000})}
    p = sm.plan(_defs(CHAT, OCR), [_n("big", [24000, 24000], pins, ram=40000)])
    assert _starts(p) == [("chat", [0])] and "of RAM free" in p.unplaced["ocr"]
    p = sm.plan(_defs(CHAT, OCR), [_n("big", [24000, 24000], pins, ram=60000)])
    assert len(_starts(p)) == 2


def test_an_older_node_is_one_card_and_isnt_told_which():
    n = _n("big", [24000], {"aio": ("q", 20000, {})})
    del n["gpus"], n["ram"]
    assert _starts(sm.plan(_defs(CHAT), [n])) == [("chat", None)]
    assert sm.plan(_data(), [n]).actions == []


def test_a_node_starts_the_pin_on_the_cards_it_is_told(tmp_path):
    g = gw.Gateway(gw.LocalModels(tmp_path / "running.json"),
                   Cluster("big", 0, None, None, "t", False))
    ran = []
    g.pins_report = lambda: [{"name": "aio", "model": "q"}]
    g.llmctl = lambda *a, **kw: ran.append(a) or (0, "")
    g._refresh = lambda: None
    req = {"role": "chat", "sets": ["notes"], "pin": "aio"}
    assert g.node_roles("start", {**req, "cards": [0, 1]})[0] == 200
    assert g.node_roles("start", req)[0] == 200
    assert ran == [("run", "aio", "--on-cards", "0,1"), ("run", "aio")]


def test_calls_go_to_the_free_copy_on_one_machine(tmp_path):
    """Over HTTP: the first copy is working, so the call reaches the second,
    asked for under its own name."""
    from test_cluster import _Fake, _call, _node, _rec, _serve
    one, two = _serve(_Fake, "one"), _serve(_Fake, "two")
    g, srv = _node(tmp_path, "ws", 0, [_rec("q", one.server_address[1]),
                                       _rec("q~2", two.server_address[1])], serve=True)

    def ask():
        return _call(g, "POST", "/v1/chat/completions", {"model": "q"})[1]
    assert ask() == {"who": "one", "model": "q"}
    one.busy = True
    assert ask() == {"who": "two", "model": "q~2"}
    two.busy = True                                 # both work: the first one's line
    assert ask()["who"] == "one"
    for s in (srv, one, two):
        s.shutdown()
