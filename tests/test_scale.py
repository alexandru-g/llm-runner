"""`llmctl set scale` (docs/scaling.md, step 2): several copies of a set's
roles. Placement on made-up nodes and cards, then three gateways over loopback
(test_sets's), where starting a model only adds its record."""
from __future__ import annotations

import json
import os
import random
import threading

import pytest
from click.testing import CliRunner

from llm_runner import cli
from llm_runner import gateway as gw
from llm_runner import process as proc
from llm_runner import sets as sm
from llm_runner.config import Cluster

from test_gpus import _n
from test_sets import _call, _defs, _m, _mem, _sets, _until, nodes  # noqa: F401  (fixture)


def _scaled(n, *roles, per=None, sets=None):
    d = _defs(*roles, sets=sets)
    for s in d["sets"]:
        sm.apply_op(d, {"op": "scale", "set": s, "instances": n, "per_role": per or {}})
    return d


def _acts(p):
    return [(a.kind, a.role, a.node, a.launch, a.cards) for a in p.actions]


def _up(id, role, gpus=None, status="ready", sets=("notes",), **info):
    m = _m(id, status, {role: list(sets)} if role else None)
    m["llmctl"].update(gpus=gpus, **info)
    return m


def _node(name, free, pins, models=(), prio=0, **kw):
    """test_gpus's node, its launches named as the pins they run as."""
    n = _n(name, free, pins, models, prio, **kw)
    for p in n["pins"]:
        p["launches"] = [m["id"] for m in models if proc.base_name(m["id"]) == p["model"]]
    return n


AIO = {"aio": ("q", 20000, {})}
BOTH = {**AIO, "doc": ("d", 9000, {})}
CHAT, OCR = ("chat", ["ws:aio", "big:aio"]), ("ocr", ["ws:doc", "big:doc"])


# -------------------------------------------------------------------- store --

def test_scale_op(tmp_path):
    d = _defs(CHAT, OCR)
    assert sm.instances(d) == {"chat": 1, "ocr": 1}
    msg = sm.apply_op(d, {"op": "scale", "set": "notes", "instances": 2, "per_role": {"ocr": 1}})
    assert msg == "Set notes: 2 copies of each role, 1 of ocr."
    assert sm.instances(d) == {"chat": 2, "ocr": 1}
    st = sm.Store(tmp_path / "sets.json")
    st.save(d)
    assert st.load() == d
    for bad in (0, -1, True, "2", None, sm.MAX_INSTANCES + 1):
        with pytest.raises(sm.SetError, match="How many copies"):
            sm.apply_op(d, {"op": "scale", "set": "notes", "instances": bad})
    with pytest.raises(sm.SetError, match="x isn't in set notes"):
        sm.apply_op(d, {"op": "scale", "set": "notes", "instances": 2, "per_role": {"x": 2}})
    # Kept through stop and start; a role taken out takes its number along.
    sm.apply_op(d, {"op": "stop", "set": "notes"})
    assert sm.instances(d) == {}
    sm.apply_op(d, {"op": "start", "set": "notes"})
    assert sm.instances(d) == {"chat": 2, "ocr": 1}
    sm.apply_op(d, {"op": "set-rm", "set": "notes", "roles": ["ocr"]})
    assert "per_role" not in d["sets"]["notes"]
    sm.apply_op(d, {"op": "scale", "set": "notes", "instances": 1})
    assert d["sets"]["notes"] == {"roles": ["chat"], "active": True, "off": []}


def test_sets_that_share_a_role_share_its_copies():
    d = _defs(CHAT, sets={"notes": ["chat"], "research": ["chat"]})
    sm.apply_op(d, {"op": "scale", "set": "notes", "instances": 2})
    assert sm.instances(d) == {"chat": 2}               # the largest, not the sum
    sm.apply_op(d, {"op": "stop", "set": "notes"})
    assert sm.instances(d) == {"chat": 1}


# ---------------------------------------------------------------- placement --

def test_copies_go_to_cards_of_their_own():
    p = sm.plan(_scaled(2, CHAT), [_node("big", [24000, 24000], AIO)])
    assert _acts(p) == [("start", "chat", "big", "q", [0]), ("start", "chat", "big", "q~2", [1])]
    assert [a.again for a in p.actions] == [False, True] and not p.why()
    # Room for two on one card, but they would only share its speed.
    p = sm.plan(_scaled(2, CHAT), [_node("big", [96000], AIO)])
    assert _acts(p) == [("start", "chat", "big", "q", None)]
    assert p.short["chat"].startswith("big has a copy")


def test_equal_nodes_get_one_each_and_priority_comes_first():
    ws, big = _node("ws", [24000, 24000], AIO), _node("big", [24000, 24000], AIO)
    assert [(a.node, a.cards) for a in sm.plan(_scaled(3, CHAT), [ws, big]).actions] == [
        ("big", [0]), ("ws", [0]), ("big", [1])]
    big["priority"] = 1
    assert [a.node for a in sm.plan(_scaled(3, CHAT), [ws, big]).actions] == ["ws", "ws", "big"]


def test_every_role_gets_its_first_copy_before_any_gets_a_second():
    d = _scaled(2, CHAT, OCR)
    p = sm.plan(d, [_node("ws", [24000], BOTH), _node("big", [24000], BOTH, prio=1)])
    assert [(a.role, a.node) for a in p.actions] == [("chat", "ws"), ("ocr", "big")]
    assert set(p.short) == {"chat", "ocr"} and not p.unplaced
    st = sm.status(d, [_node("ws", [0], {}, [_up("q", "chat")]),
                       _node("big", [0], {}, [_up("d", "ocr")])], p.why())["notes"]
    assert st["state"] == "running"                     # extras are a wish
    row = st["roles"][0]
    assert (row["copies"], row["instances"]) == (1, 2) and "big has" in row["why"]


def test_what_runs_counts_and_all_copies_serve_every_set():
    d = _scaled(2, CHAT, sets={"notes": ["chat"], "research": ["chat"]})
    ws = _node("ws", [1000], AIO, [_up("q", "chat")])
    big = _node("big", [1000, 1000], AIO, [_up("q", None, [1])])     # started by hand
    p = sm.plan(d, [ws, big])
    assert [(a.kind, a.node, a.sets) for a in p.actions] == [
        ("adopt", "ws", ["research"]), ("adopt", "big", ["notes", "research"])]


def test_two_roles_on_one_pin_share_the_launch_this_pass_starts():
    d = _defs(("chat", ["big:aio"]), ("think", ["big:aio"]))
    p = sm.plan(d, [_node("big", [24000, 24000], AIO)])
    assert _acts(p) == [("start", "chat", "big", "q", [0]), ("adopt", "think", "big", "q", None)]


def test_scaled_down_the_worst_goes_once_the_others_are_ready():
    ws = _node("ws", [1000, 1000], AIO, [_up("q", "chat", [0]), _up("q~2", "chat", [1])])
    d, mem = _defs(CHAT), _mem(ws=1000)
    assert _acts(sm.plan(d, [ws], mem, 1000)) == [("release", "chat", "ws", "q~2", None)]
    assert _acts(sm.plan(d, [ws], trim=True)) == [("release", "chat", "ws", "q~2", None)]
    assert sm.plan(d, [ws]).actions == []               # `set start` only starts
    ws["models"][0]["llmctl"]["status"] = "loading"
    assert sm.plan(d, [ws], mem, 1000).actions == []


def test_a_copy_moves_to_a_better_node_the_others_stay():
    ws = _node("ws", [24000], AIO)
    big = _node("big", [1000, 1000], AIO, [_up("q", "chat", [0]), _up("q~2", "chat", [1])], 1)
    d, mem = _scaled(2, CHAT), _mem(ws=1000, big=1000)
    assert _acts(sm.plan(d, [ws, big], mem, 1000)) == [("start", "chat", "ws", "q", None)]
    ws = _node("ws", [1000], AIO, [_up("q", "chat", status="loading")])
    assert sm.plan(d, [ws, big], mem, 1000).actions == []
    ws["models"][0]["llmctl"]["status"] = "ready"
    assert _acts(sm.plan(d, [ws, big], mem, 1000)) == [("release", "chat", "big", "q~2", None)]


def test_a_lost_nodes_copy_is_replaced_after_the_grace():
    big = _node("big", [1000, 24000], AIO, [_up("q", "chat", [0])], 1)
    d, mem = _scaled(2, CHAT), _mem(big=1000)
    mem.home["chat"], mem.last_present["ws"] = ["ws", "big"], 1000 - 60
    p = sm.plan(d, [big], mem, 1000)
    assert p.actions == [] and p.short["chat"] == "waiting for ws to come back (gone 60 s)"
    assert p.home["chat"] == ["big", "ws"]
    p = sm.plan(d, [big], mem, 1000 + sm.GRACE)
    assert _acts(p) == [("start", "chat", "big", "q~2", [1])]


def test_a_drained_nodes_copy_goes_at_once_when_another_serves():
    ws = _node("ws", [1000], AIO, [_up("q", "chat")])
    ws["drained"] = {"since": 1}
    big = _node("big", [1000, 24000], AIO, [_up("q", "chat", [0])], 1)
    p = sm.plan(_scaled(2, CHAT), [ws, big], _mem(ws=1000, big=1000), 1000)
    assert _acts(p) == [("release", "chat", "ws", "q", None),
                        ("start", "chat", "big", "q~2", [1])]


def test_a_moved_role_comes_before_an_extra_copy():
    """ws has room for one: ocr's own place there, not chat's second copy."""
    pins = {"aio": ("q", 8000, {}), "doc": ("d", 9000, {})}
    ws = _node("ws", [10000], pins)
    big = _node("big", [1000], pins, [_up("q", "chat"), _up("d", "ocr")], 1)
    d = _scaled(1, CHAT, OCR, per={"chat": 2})
    p = sm.plan(d, [ws, big], _mem(ws=1000, big=1000), 1000)
    assert _acts(p) == [("start", "ocr", "ws", "d", None)] and "chat" in p.short
    # And nothing extra goes to a node that has just come back.
    p = sm.plan(d, [ws, big], _mem(ws=5, big=1000), 1000)
    assert p.actions == [] and "ws has just come back" in p.short["chat"]


def test_what_still_loads_counts_in_full():
    """Its RAM too; and llama.cpp splits a model by what is free when it starts,
    so a split one waits for its neighbour."""
    pins = {"aio": ("q", 9000, {"ram_mib": 26000}), "doc": ("d", 30000, {"ram_mib": 26000})}
    chat = _up("q", "chat", [0], "loading")
    d = _defs(CHAT, OCR)
    p = sm.plan(d, [_node("big", [23000, 24000], pins, [chat], ram=50000)])
    assert p.actions == [] and "of RAM free" in p.unplaced["ocr"]
    big = _node("big", [23000, 24000], pins, [chat], ram=90000)
    p = sm.plan(d, [big])
    assert p.actions == [] and p.waiting["ocr"] == "waiting for q to load on big"
    chat["llmctl"]["status"] = "ready"
    assert _acts(sm.plan(d, [big])) == [("start", "ocr", "big", "d", [0, 1])]


# ------------------------------------------------------ an extra copy gives way --

def _crowded(status="ready", manual=False):
    """chat on both nodes, ocr (which ran on a node that left) nowhere."""
    return [_node("ws", [3000], AIO, [_up("q", "chat")]),
            _node("big", [3000], BOTH, [_up("q", "chat", status=status, manual=manual)], 1)]


def test_an_extra_copy_gives_way_to_a_role_that_runs_nowhere():
    d, mem = _scaled(2, CHAT, OCR, per={"ocr": 1}), _mem(ws=1000, big=1000)
    p = sm.plan(d, _crowded(), mem, 1000)
    assert _acts(p) == [("release", "chat", "big", "q", None)] and p.unplaced == {}
    assert p.waiting["ocr"] == "waiting for an extra copy of chat on big to make room"
    mem.remember(p)
    # Still finishing its requests: not taken back, and no second one goes.
    busy = _crowded()
    del busy[1]["models"][0]["llmctl"]["roles"]
    p = sm.plan(d, busy, mem, 1010)
    assert p.actions == [] and "ocr" in p.waiting
    assert p.short["chat"] == "ws has a copy; big makes room for another role"
    mem.remember(p)
    # Gone: ocr starts, and chat makes do with one.
    free = [busy[0], _node("big", [24000], BOTH, prio=1)]
    p = sm.plan(d, free, mem, 1020)
    assert _acts(p) == [("start", "ocr", "big", "d", None)] and "chat" in p.short
    mem.remember(p)
    p = sm.plan(d, [busy[0], _node("big", [14000], BOTH, [_up("d", "ocr")], 1)], mem, 1030)
    assert p.actions == [] and p.gave == {} and "ocr" not in p.why()


def test_it_gives_way_once_not_every_few_minutes():
    d, mem = _scaled(2, CHAT, OCR, per={"ocr": 1}), _mem(ws=1000, big=1000)
    mem.remember(sm.plan(d, _crowded(), mem, 1000))
    mem.failed[("ocr", "big")] = 1030                   # its pin doesn't start
    later = 1030 + sm.RETRY_AFTER
    mem.last_present.update(ws=later, big=later)
    p = sm.plan(d, _crowded(), mem, later)              # chat's copy is back meanwhile
    assert p.actions == [] and "ocr" in p.unplaced


def test_only_a_spare_copy_that_helps_gives_way():
    d, mem = _scaled(2, CHAT, OCR, per={"ocr": 1}), _mem(ws=1000, big=1000)
    assert sm.plan(d, _crowded(status="loading"), mem, 1000).actions == []
    assert sm.plan(d, _crowded(manual=True), mem, 1000).actions == []    # wouldn't stop
    assert sm.plan(d, _crowded()[1:], mem, 1000).unplaced                # chat's only one
    small = _crowded()
    small[1]["pins"][0]["vram_mib"] = 4000                               # too little
    assert sm.plan(d, small, mem, 1000).actions == []
    # `set start` leaves it to the loop, and says so.
    p = sm.plan(d, _crowded(), None, 1000)
    assert p.actions == [] and "extra copy of chat" in p.waiting["ocr"]


# ------------------------------------------------------------ nodes, commands --

def _gateway(tmp_path, *names):
    state = tmp_path / "running.json"
    state.write_text(json.dumps([
        {"name": n, "pid": os.getpid(), "port": 1, "started_at": 1.0, "model_path": "/m/q.gguf",
         "log_file": "", "cmd": ["llama-server"], "backend": "llama"} for n in names]))
    g = gw.Gateway(gw.LocalModels(state), Cluster("big", 0, None, None, "t", False))
    g._refresh = lambda: None
    g.pins_report = lambda: [{"name": "aio", "model": "q"}]
    return g


def test_a_node_starts_another_copy_under_its_own_name(tmp_path):
    g, ran = _gateway(tmp_path, "q"), []
    g.llmctl = lambda *a, **kw: ran.append(a) or (0, "")
    status, reply = g.node_roles("start", {"role": "chat", "sets": ["notes"], "pin": "aio",
                                           "again": True, "cards": [1]})
    assert status == 200 and reply["launch"] == "q~2"
    assert ran == [("run", "aio", "--again", "--on-cards", "1")]
    assert g.local.serving.of("q~2")["roles"] == {"chat": ["notes"]}
    assert g.local.serving.of("q") is None


def test_a_node_lets_one_copy_go(tmp_path):
    g, stopped, done = _gateway(tmp_path, "q", "q~2"), [], threading.Event()
    g.llmctl = lambda *a, **kw: stopped.append(a) or done.set() or (0, "")
    for name in ("q", "q~2"):
        g.local.serving.add(name, "chat", "notes")
    status, reply = g.node_roles("release", {"role": "chat", "sets": ["notes"],
                                             "launch": "q~2"})
    assert reply == {"stopping": ["q~2"]} and done.wait(5)
    assert stopped == [("stop", "q~2")] and g.local.serving.of("q")
    # Taken on again before its requests were done: it stays.
    stopped.clear()
    g._stop_after_requests("q")
    assert stopped == []


def test_set_scale_end_to_end(nodes, monkeypatch):  # noqa: F811
    ws, orin, lab = nodes["ws"], nodes["orin"], nodes["lab"].g
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    v = _sets(nodes, op="scale", set="notes", instances=2)
    assert v["message"] == ["Set notes: 2 copies of each role once it starts."]
    v = _sets(nodes, op="start", set="notes")
    assert v["message"] == ["Started set notes.", "chat: started aio on ws",
                            "chat: started qs on orin"]
    assert ws.running() == ["qwen4-aio"] and orin.running() == ["qwen4-s"]
    assert _until(lambda: sum(c["status"] == "ready" for c in _sets(nodes)["sets"]["notes"][
        "roles"][0]["where"]) == 2)
    m = sm.Memory(started=0.0)
    assert lab.sets_tick(m, now=100) == [] and m.home == {"chat": ["ws", "orin"]}
    # The role's calls go to ws, and to orin while ws works.
    def ask():
        return _call(lab, "/v1/chat/completions", {"model": "chat", "messages": []})[1]["who"]
    assert ask() == "ws"
    monkeypatch.setattr(ws.g.local, "busy", lambda name: True)
    assert ask() == "orin"
    v = _sets(nodes, op="scale", set="notes", instances=3)
    assert "chat: 2 of 3 copies: ws has a copy; orin has a copy" in v["message"]
    assert v["sets"]["notes"]["state"] == "running"
    v = _sets(nodes, op="scale", set="notes", instances=1)
    assert "chat: let go of qwen4-s on orin, stopping it once its requests are done" in \
        v["message"]
    assert _until(lambda: orin.running() == []) and ws.running() == ["qwen4-aio"]


def _view(**row):
    return {"message": ["ok"], "nodes": [], "roles": {}, "sets": {"notes": {
        "state": "running", "active": True, "roles": [{
            "role": "chat", "pins": [{"node": "ws", "pin": "aio"}], "off": False, "node": "ws",
            "launch": "q", "status": "ready", "manual": False, "copies": 1, **row}]}}}


def test_commands(monkeypatch):
    sent = []
    view = _view(instances=3, copies=2, why="ws has a copy", where=[
        {"node": "ws", "launch": "q", "status": "ready", "manual": False, "gpus": None},
        {"node": "big", "launch": "q~2", "status": "loading", "manual": False, "gpus": [1]}])
    monkeypatch.setattr(cli, "_sets_call", lambda req, timeout=30: sent.append(req) or view)

    def run(*args):
        return CliRunner().invoke(cli.cli, ["set", *args])
    assert run("scale", "notes", "2", "ocr=1").exit_code == 0
    assert sent == [{"op": "scale", "set": "notes", "instances": 2, "per_role": {"ocr": 1}}]
    for bad in (("notes", "0"), ("notes", "2", "ocr"), ("notes", "2", "ocr=x")):
        assert run("scale", *bad).exit_code == 2
    assert "chat 1/3 (ws, big:1)" in run("ls").output
    out = run("show", "notes").output
    assert "chat x3" in out and "big:1 (q~2, loading)" in out
    assert "chat: 2 of 3 copies: ws has a copy" in out
    view = _view()                                      # a registry before 1.53
    assert "chat@ws" in run("ls").output and "ws (q, ready)" in run("show", "notes").output


def test_the_lists_are_replaced_whole(tmp_path, monkeypatch):
    """A reader never finds half of running.json."""
    monkeypatch.setattr(proc, "STATE_FILE", tmp_path / "running.json")
    recs = [proc.RunningProcess(name=f"m{i}", pid=1, port=i, started_at=0.0, model_path="m",
                                log_file="l", cmd=["x" * 200] * 20) for i in range(20)]
    proc._save(recs)
    stop, seen = threading.Event(), set()

    def write():
        while not stop.is_set():
            proc._save(recs)
    t = threading.Thread(target=write)
    t.start()
    try:
        for _ in range(1500):
            seen.add(len(proc._load()))
    finally:
        stop.set()
        t.join()
    assert seen == {20} and [p.name for p in tmp_path.iterdir()] == ["running.json"]


# --------------------------------------------------------------- many passes --

@pytest.mark.parametrize("seed", range(40))
def test_the_loop_settles_and_never_overfills(seed):
    """A made-up cluster through 150 passes, a node drained and given back on
    the way: never two copies of a role on a card, never more on a card or in
    RAM than there is, and nothing left to do at the end."""
    rnd = random.Random(seed)
    cluster, up = [], {}                # up: {(node, launch): its state}
    for k in range(rnd.randint(1, 4)):
        cards = [rnd.choice([24000, 48000])] * rnd.randint(1, 3)
        pins = {f"p{m}": (f"m{m}", rnd.choice([1000, 9000, 20000, 30000]),
                          {"ram_mib": rnd.choice([None, 20000]),
                           "backend": rnd.choice(["llama", "strata", "vllm", "litert"])})
                for m in range(4) if rnd.random() < .8}
        cluster.append((f"n{k}", rnd.randint(0, 2), cards, rnd.choice([64000, 128000]), pins))
    roles = [(f"r{m}{x}", [f"{c[0]}:p{m}" for c in cluster])
             for m in range(4) for x in range(rnd.randint(1, 2))]
    d = _defs(*roles, sets={"notes": [r for r, _ in roles], "research": [roles[0][0]]})
    for s in d["sets"]:
        sm.apply_op(d, {"op": "scale", "set": s, "instances": rnd.randint(1, 4)})
    mem, late = sm.Memory(started=0.0), []

    def snapshot(drained):
        rows = []
        for name, prio, cards, ram, pins in cluster:
            free, here = list(cards), {ln: x for (nd, ln), x in up.items() if nd == name}
            for x in here.values():
                _, vram, extra = pins[x["pin"]]
                part = .3 if x["loads"] > 0 else 1
                ram -= (extra["ram_mib"] or 0) * part
                for card, share in x["share"].items():
                    free[card] -= vram * share * part
            assert min(free) >= 0 and ram >= 0, (seed, name, free, ram, here)
            row = _node(name, free, pins, [
                _up(ln, None, sorted(x["share"]) if len(cards) > 1 else None,
                    "loading" if x["loads"] > 0 else "ready", roles=x["roles"])
                for ln, x in here.items()], prio, ram=ram)
            row["drained"] = {"since": 1} if drained and name == "n0" else None
            rows.append(row)
        return rows
    for step in range(150):
        now = 1000.0 + 5 * step
        for key, x in list(up.items()):
            x["loads"] -= 1
            x["stops"] = 0 if x["roles"] else x["stops"] + 1
            if x["stops"] > 2:
                del up[key]
        rows = snapshot(40 <= step < 70)
        mem.see(rows, now)
        p = sm.plan(d, rows, mem, now)
        mem.remember(p)
        for a in p.actions:
            if a.kind == "start":
                assert (a.node, a.launch) not in up
                row = next(r for r in rows if r["node"] == a.node)
                on = {i: max(row["gpus"][i]["free_mib"], 1) for i in a.cards or [0]}
                pin = next(x for x in row["pins"] if x["name"] == a.pin)
                even = pin["backend"] != "llama"
                up[(a.node, a.launch)] = {
                    "pin": a.pin, "roles": {a.role: a.sets}, "loads": rnd.randint(1, 3),
                    "stops": 0, "share": {i: 1 / len(on) if even else f / sum(on.values())
                                          for i, f in on.items()}}
            elif a.kind == "adopt":
                had = up[(a.node, a.launch)]["roles"].get(a.role, [])
                up[(a.node, a.launch)]["roles"][a.role] = sorted({*had, *a.sets})
            else:
                up[(a.node, a.launch)]["roles"].pop(a.role)
        for r in dict(roles):
            on = [(nd, c) for (nd, _), x in up.items() if r in x["roles"] for c in x["share"]]
            assert len(on) == len(set(on)), (seed, r, on)
        if step >= 130:
            late += p.actions
    assert late == []
