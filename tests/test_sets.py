"""Sets (llmctl set / role): the node's serving file, the registry's store
and placement, and three gateways (lab registry, ws priority 0, orin
priority 1) placing and letting go roles over loopback. Starting and stopping
a model is faked: it adds or removes the model's record in that node's
running.json, which is all the gateway sees of it."""
from __future__ import annotations

import dataclasses
import http.client
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from click.testing import CliRunner

from llm_runner import cli
from llm_runner import gateway as gw
from llm_runner import process as proc
from llm_runner import sets as sm
from llm_runner.config import Cluster

TOKEN = "s3cret"


# ------------------------------------------------------------------ serving --

def test_serving_add_release_forget(tmp_path):
    s = sm.Serving(tmp_path / "set-roles.json")
    s.add("aio", "chat", "notes")
    s.add("aio", "chat", "research")
    s.add("bge", "embed", "notes", manual=True)
    assert s.roles("aio") == ["chat"] and sm.sets_of(s.of("aio")) == ["notes", "research"]
    assert s.release("chat", "notes") == []            # research still wants it
    assert s.release("chat", "research") == ["aio"]     # free, and a set started it
    assert s.of("aio") is None
    assert s.release("embed", "notes") == []           # started by hand: keeps running
    s.add("x", "r", "notes")
    assert s.forget("x")["roles"] == {"r": ["notes"]} and s.of("x") is None
    s.add("y", "r", "notes", manual=True)
    s.add("y", "r2", "notes", manual=False)            # manual is decided by the first
    assert s.of("y")["manual"] is True


# -------------------------------------------------------------------- store --

def _data():
    return {"roles": {}, "sets": {}, "aside": {}}


def test_ops_check_what_they_are_given():
    d = _data()
    sm.apply_op(d, {"op": "role-put", "role": "chat", "pins": ["ws:aio", "orin:qs"]})
    assert d["roles"]["chat"]["pins"] == [{"node": "ws", "pin": "aio"},
                                          {"node": "orin", "pin": "qs"}]
    with pytest.raises(sm.SetError, match="twice"):
        sm.apply_op(d, {"op": "role-put", "role": "x", "pins": ["ws:a", "ws:b"]})
    with pytest.raises(sm.SetError, match="NODE:PIN"):
        sm.apply_op(d, {"op": "role-put", "role": "x", "pins": ["aio"]})
    with pytest.raises(sm.SetError, match="No role embed"):
        sm.apply_op(d, {"op": "set-new", "set": "notes", "roles": ["chat", "embed"]})
    with pytest.raises(sm.SetError, match="name"):
        sm.apply_op(d, {"op": "set-new", "set": "p a", "roles": ["chat"]})
    sm.apply_op(d, {"op": "set-new", "set": "notes", "roles": ["chat"]})
    with pytest.raises(sm.SetError, match="already"):
        sm.apply_op(d, {"op": "set-new", "set": "notes", "roles": ["chat"]})
    with pytest.raises(sm.SetError, match="is in notes"):
        sm.apply_op(d, {"op": "role-rm", "role": "chat"})
    sm.apply_op(d, {"op": "start", "set": "notes"})
    with pytest.raises(sm.SetError, match="set stop notes"):
        sm.apply_op(d, {"op": "set-delete", "set": "notes"})
    sm.apply_op(d, {"op": "off", "set": "notes", "roles": ["chat"]})
    assert sm.wanted(d) == {}
    sm.apply_op(d, {"op": "start", "set": "notes"})       # a start brings roles back
    assert sm.wanted(d) == {"chat": ["notes"]}


def test_store_round_trip(tmp_path):
    st = sm.Store(tmp_path / "sets.json")
    assert st.load() == {"roles": {}, "sets": {}, "aside": {}}
    d = st.load()
    sm.apply_op(d, {"op": "role-put", "role": "chat", "pins": ["ws:aio"]})
    sm.apply_op(d, {"op": "set-new", "set": "notes", "roles": ["chat"]})
    st.save(d)
    assert st.load() == d
    (tmp_path / "bad.json").write_text("[1]")
    with pytest.raises(sm.SetError, match="fix or delete"):
        sm.Store(tmp_path / "bad.json").load()


# ---------------------------------------------------------------- placement --

def _n(name, prio, free, pins, models=()):
    return {"node": name, "priority": prio, "url": f"http://{name}",
            "capacity": None if free is None else {"free_mib": free},
            "pins": [{"name": p, "model": m, "vram_mib": v, "group": "g",
                      "launch": m if any(x["id"] == m for x in models) else None}
                     for p, (m, v) in pins.items()],
            "models": list(models)}


def _m(id, status="ready", roles=None):
    return {"id": id, "llmctl": {"status": status, **({"roles": roles} if roles else {})}}


def _defs(*roles, sets=None):
    d = _data()
    for name, pins in roles:
        sm.apply_op(d, {"op": "role-put", "role": name, "pins": pins})
    for s, rs in (sets or {"notes": [r for r, _ in roles]}).items():
        sm.apply_op(d, {"op": "set-new", "set": s, "roles": rs})
        sm.apply_op(d, {"op": "start", "set": s})
    return d


def test_biggest_first_to_the_best_node_that_fits():
    d = _defs(("embed", ["ws:bge", "orin:bge"]), ("chat", ["ws:aio", "orin:qs"]))
    nodes = [_n("orin", 1, 50000, {"bge": ("bge-m3", 1500), "qs": ("qwen4-s", 30000)}),
             _n("ws", 0, 24000, {"bge": ("bge-m3", 1500), "aio": ("qwen4-aio", 22000)})]
    p = sm.plan(d, nodes)
    # chat is placed first and takes ws; embed no longer fits beside it.
    assert [(a.kind, a.role, a.node, a.pin) for a in p.actions] == [
        ("start", "chat", "ws", "aio"), ("start", "embed", "orin", "bge")]
    assert p.unplaced == {}


def test_nowhere_to_run_says_why():
    d = _defs(("chat", ["ws:aio", "orin:qs", "lab:x"]))
    nodes = [_n("ws", 0, 8000, {"aio": ("qwen4-aio", 22000)}),
             _n("orin", 1, 50000, {}, models=[_m("qwen4-s")])]
    p = sm.plan(d, nodes)
    assert p.actions == [] and "ws has 7.8 GiB free, needs 22.0 GiB" in p.unplaced["chat"]
    assert "orin has no pin qs" in p.unplaced["chat"]
    assert "lab is not in the cluster" in p.unplaced["chat"]
    # The pin's model already runs there, another way: not started twice.
    nodes[1]["pins"] = [{"name": "qs", "model": "qwen4-s", "vram_mib": 1, "launch": None}]
    assert "orin runs qwen4-s with other settings" in sm.plan(d, nodes).unplaced["chat"]


def test_what_runs_is_used_not_started_again():
    d = _defs(("chat", ["ws:aio", "orin:qs"]), sets={"notes": ["chat"], "research": ["chat"]})
    # Runs as its pin, started by hand: taken over for both sets.
    nodes = [_n("ws", 0, 1000, {"aio": ("qwen4-aio", 22000)}, models=[_m("qwen4-aio")])]
    p = sm.plan(d, nodes)
    assert [(a.kind, a.launch, a.sets) for a in p.actions] == [("adopt", "qwen4-aio",
                                                                ["notes", "research"])]
    # Serving it for notes already: only research is added.
    nodes = [_n("ws", 0, 1000, {}, models=[_m("qwen4-aio", roles={"chat": ["notes"]})])]
    p = sm.plan(d, nodes)
    assert [(a.kind, a.sets) for a in p.actions] == [("adopt", ["research"])]
    nodes[0]["models"][0]["llmctl"]["roles"]["chat"].append("research")
    p = sm.plan(d, nodes)
    assert p.actions == [] and p.met["chat"].node == "ws"
    # A crashed copy doesn't count.
    nodes[0]["models"][0]["llmctl"]["status"] = "crashed"
    assert "chat" in sm.plan(d, nodes).unplaced


def test_reserves_what_it_places():
    d = _defs(("a", ["ws:a"]), ("b", ["ws:b"]))
    nodes = [_n("ws", 0, 10000, {"a": ("ma", 5000), "b": ("mb", 5000)})]
    p = sm.plan(d, nodes)
    assert [a.role for a in p.actions] == ["a"] and "b" in p.unplaced


def test_status_of_sets():
    d = _defs(("chat", ["ws:aio"]), ("embed", ["orin:bge"]))
    sm.apply_op(d, {"op": "set-new", "set": "idle", "roles": ["chat"]})
    nodes = [_n("ws", 0, 0, {}, models=[_m("qwen4-aio", "loading", {"chat": ["notes"]})])]
    st = sm.status(d, nodes)
    assert st["notes"]["state"] == "degraded"                   # embed runs nowhere
    assert st["notes"]["roles"][0]["node"] == "ws" and st["idle"]["state"] == "stopped"
    nodes.append(_n("orin", 1, 0, {}, models=[_m("bge-m3", "ready", {"embed": ["notes"]})]))
    assert sm.status(d, nodes)["notes"]["state"] == "starting"
    nodes[0]["models"][0]["llmctl"]["status"] = "ready"
    assert sm.status(d, nodes)["notes"]["state"] == "running"


# ------------------------------------------------------- three live gateways --

class _Backend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply({"status": "ok"} if self.path == "/health" else
                    [] if self.path == "/slots" else {})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self._reply({"who": self.server.label})


def _serve(srv, label=None):
    srv.daemon_threads = True
    srv.label = label
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    return srv


def _rec(name, port):
    return {"name": name, "pid": os.getpid(), "port": port, "started_at": 1.7e9,
            "model_path": f"/m/{name}.gguf", "log_file": "",
            "cmd": ["llama-server", "--ctx-size", "8192"], "backend": "llama", "env": {},
            "group": ""}


class FakeNode:
    """One machine: its gateway, its pins, its free memory, and llmctl run/stop
    as records in its running.json."""

    def __init__(self, tmp, name, prio, pins, free, registry_url=None, serve=False):
        self.dir = tmp / name
        self.dir.mkdir()
        self.state = self.dir / "running.json"
        self.state.write_text("[]")
        self.pins, self.free, self.calls = pins, free, []
        self.backend = _serve(ThreadingHTTPServer(("127.0.0.1", 0), _Backend), name)
        g = gw.Gateway(gw.LocalModels(self.state),
                       Cluster(name, prio, None, registry_url, TOKEN, serve))
        self.httpd = gw.make_server(0, "127.0.0.1", g)
        g.cluster = dataclasses.replace(g.cluster, node_advertise=f"http://127.0.0.1:{g.port}")
        g.pins_report = self.pins_report
        g.capacity = lambda: {"free_mib": self.free, "total_mib": 24576, "unified": False}
        g.llmctl = self.llmctl
        _serve(self.httpd)
        self.g = g

    def running(self) -> list[str]:
        return [r["name"] for r in json.loads(self.state.read_text())]

    def _write(self, names):
        # Replaced whole: the gateway's thread and the test's both read it.
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps([_rec(n, self.backend.server_address[1]) for n in names]))
        tmp.replace(self.state)

    def pins_report(self):
        up = self.running()
        return [{"name": p, "model": m, "backend": "llama", "vram_mib": v, "group": "g",
                 "launch": m if m in up else None} for p, (m, v) in self.pins.items()]

    def llmctl(self, *args, timeout=900):
        self.calls.append(args)
        if args[0] == "run":
            self._write(self.running() + [self.pins[args[1]][0]])
            return 0, f"Started {args[1]}"
        if args[0] == "stop":
            self._write([n for n in self.running() if n != args[1]])
            return 0, f"Stopped {args[1]}"
        if args[0] == "pin":
            self.pins[args[2]] = (args[1], 1000)
            return 0, f"Pinned {args[1]} as {args[2]}"
        return 1, "?"

    def close(self):
        self.httpd.shutdown()
        self.backend.shutdown()


@pytest.fixture
def nodes(tmp_path):
    lab = FakeNode(tmp_path, "lab", 9, {}, 0, serve=True)
    url = f"http://127.0.0.1:{lab.g.port}"
    ws = FakeNode(tmp_path, "ws", 0, {"aio": ("qwen4-aio", 22000), "bge": ("bge-m3", 1500)},
                  24000, registry_url=url)
    orin = FakeNode(tmp_path, "orin", 1, {"qs": ("qwen4-s", 30000), "bge": ("bge-m3", 1500)},
                    50000, registry_url=url)
    every = {"lab": lab, "ws": ws, "orin": orin}
    for _ in range(2):
        for n in every.values():
            n.g.heartbeat_once()
    yield every
    for n in every.values():
        n.close()


def _call(g, path, body=None, headers=None, method="POST"):
    conn = http.client.HTTPConnection("127.0.0.1", g.port, timeout=10)
    conn.request(method, path, body=None if body is None else json.dumps(body),
                 headers={"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw) if raw else None


def _sets(nodes, **req):
    status, reply = _call(nodes["lab"].g, sm.REGISTRY_PATH, req, {"X-Llmctl-Token": TOKEN})
    assert status == 200, reply
    return reply


def _until(check, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.05)
    return check()


def test_a_set_starts_where_it_fits_and_clients_call_the_role(nodes):
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="role-put", role="embed", pins=["ws:bge", "orin:bge"])
    reply = _sets(nodes, op="set-new", set="notes", roles=["chat", "embed"])
    assert reply["sets"]["notes"]["state"] == "stopped"
    reply = _sets(nodes, op="start", set="notes")
    assert "chat: started aio on ws" in reply["message"]
    assert "embed: started bge on orin" in reply["message"]      # ws is full after chat
    assert nodes["ws"].running() == ["qwen4-aio"] and nodes["orin"].running() == ["bge-m3"]
    assert nodes["ws"].g.local.serving.of("qwen4-aio") == {"roles": {"chat": ["notes"]},
                                                          "manual": False}
    assert {r["role"]: r["node"] for r in reply["sets"]["notes"]["roles"]} == \
        {"chat": "ws", "embed": "orin"}
    # The role's name reaches the launch that serves it, from any node.
    status, body = _call(nodes["orin"].g, "/v1/chat/completions",
                         {"model": "chat", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200 and body["who"] == "ws"
    # Started again: nothing new.
    reply = _sets(nodes, op="start", set="notes")
    assert "chat: runs on ws (qwen4-aio)" in reply["message"]
    # Another set: said only for its own roles, and nothing for one not started.
    reply = _sets(nodes, op="set-new", set="research", roles=["chat"])
    assert not any("runs on" in m for m in reply["message"])
    reply = _sets(nodes, op="start", set="research")
    assert not any(m.startswith("embed:") for m in reply["message"])
    assert "chat: qwen4-aio on ws serves it" in reply["message"]
    assert [c[0] for c in nodes["ws"].calls] == ["run"]


def test_stop_lets_go_of_what_no_other_set_needs(nodes):
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio"])
    _sets(nodes, op="role-put", role="embed", pins=["orin:bge"])
    _sets(nodes, op="set-new", set="notes", roles=["chat", "embed"])
    _sets(nodes, op="set-new", set="research", roles=["chat"])
    _sets(nodes, op="start", set="notes")
    reply = _sets(nodes, op="start", set="research")
    assert "chat: qwen4-aio on ws serves it" in reply["message"]
    assert [c[0] for c in nodes["ws"].calls] == ["run"]                  # shared, not twice
    reply = _sets(nodes, op="stop", set="notes")
    assert any("embed: stopping bge-m3 on orin" in m for m in reply["message"])
    assert _until(lambda: nodes["orin"].running() == [])
    assert nodes["ws"].running() == ["qwen4-aio"]                         # research needs it
    assert nodes["ws"].g.local.serving.of("qwen4-aio")["roles"] == {"chat": ["research"]}
    _sets(nodes, op="stop", set="research")
    assert _until(lambda: nodes["ws"].running() == [])


def test_a_model_started_by_hand_is_taken_over_and_kept(nodes):
    ws = nodes["ws"]
    ws._write(["qwen4-aio"])
    ws.g.heartbeat_once()
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    reply = _sets(nodes, op="start", set="notes")
    assert "chat: qwen4-aio on ws serves it (started by hand: kept when let go)" in \
        reply["message"] and ws.calls == []
    assert ws.g.local.serving.of("qwen4-aio")["manual"] is True
    reply = _sets(nodes, op="stop", set="notes")
    assert any("started by hand" in m for m in reply["message"])
    time.sleep(0.2)
    assert ws.running() == ["qwen4-aio"] and ws.g.local.serving.of("qwen4-aio") is None


def test_own_hands_a_set_what_it_took_over(nodes):
    ws = nodes["ws"]
    ws._write(["qwen4-aio"])
    ws.g.heartbeat_once()
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    reply = _sets(nodes, op="start", set="notes")
    assert any("started by hand: kept when let go" in m for m in reply["message"])
    assert reply["sets"]["notes"]["roles"][0]["manual"] is True
    status, reply = _call(nodes["lab"].g, sm.REGISTRY_PATH, {"op": "own", "set": "nope"},
                          {"X-Llmctl-Token": TOKEN})
    assert status == 400 and "No set nope" in reply["error"]["message"]
    reply = _sets(nodes, op="own", set="notes")
    assert reply["message"] == ["chat: qwen4-aio on ws is the set's now"]
    assert ws.g.local.serving.of("qwen4-aio")["manual"] is False
    assert reply["sets"]["notes"]["roles"][0]["manual"] is False
    assert _sets(nodes, op="own", set="notes")["message"] == \
        ["notes: no model of it was started by hand."]
    events = [json.loads(x) for x in (nodes["lab"].g.local.state_file.parent /
                                      "events.jsonl").read_text().splitlines()]
    assert [(e["model"], e["event"], e.get("launch")) for e in events[-1:]] == \
        [("role:chat", "set_own", "qwen4-aio")]
    _sets(nodes, op="stop", set="notes")
    assert _until(lambda: ws.running() == [])                      # stopped like its own


def test_no_room_goes_to_the_next_node_or_nowhere(nodes):
    nodes["ws"].free = 4000
    nodes["ws"].g.heartbeat_once()
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    reply = _sets(nodes, op="start", set="notes")
    assert "chat: started qs on orin" in reply["message"]
    _sets(nodes, op="role-put", role="big", pins=["ws:aio"])
    reply = _sets(nodes, op="set-add", set="notes", roles=["big"])
    assert any(m.startswith("big: nowhere to run it: ws has 3.9 GiB free") for m in
               reply["message"])
    assert reply["sets"]["notes"]["state"] == "degraded"


def test_held_off_roles_are_let_go(nodes):
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    _sets(nodes, op="start", set="notes")
    reply = _sets(nodes, op="off", set="notes", roles=["chat"])
    assert reply["sets"]["notes"]["roles"][0]["off"] is True
    assert _until(lambda: nodes["ws"].running() == [])


def test_node_endpoints_need_the_token(nodes):
    status, _ = _call(nodes["ws"].g, sm.NODE_PATH + "start", {"pin": "aio", "role": "x",
                                                              "sets": ["notes"]})
    assert status == 401 and nodes["ws"].calls == []
    status, reply = _call(nodes["ws"].g, sm.NODE_PATH + "start",
                          {"pin": "nope", "role": "x", "sets": ["notes"]},
                          {"X-Llmctl-Token": TOKEN})
    assert status == 404 and "no pin nope" in reply["error"]["message"]
    status, _ = _call(nodes["lab"].g, sm.REGISTRY_PATH, {"op": "status"})
    assert status == 401
    status, _ = _call(nodes["ws"].g, sm.REGISTRY_PATH, {"op": "status"},
                      {"X-Llmctl-Token": TOKEN})
    assert status == 404                                      # not the registry


def test_bad_requests_say_so(nodes):
    status, reply = _call(nodes["lab"].g, sm.REGISTRY_PATH, {"op": "set-new", "set": "notes",
                                                             "roles": ["nope"]},
                          {"X-Llmctl-Token": TOKEN})
    assert status == 400 and "No role nope" in reply["error"]["message"]


def test_pin_through_the_registry(nodes):
    nodes["orin"]._write(["inkling"])
    reply = _sets(nodes, op="pin", node="orin", launch="inkling", name="ink")
    assert "Pinned inkling as ink" in reply["message"]
    assert nodes["orin"].calls == [("pin", "inkling", "ink")]
    assert any(p["name"] == "ink" for n in reply["nodes"] if n["node"] == "orin"
               for p in n["pins"])


# ---------------------------------------------------------------------- cli --

def test_stop_away_from_a_terminal_stops_here_and_says_so(monkeypatch):
    serving = cli._serving()
    serving.add("qwen4-aio", "chat", "notes")
    stopped = []
    monkeypatch.setattr(proc, "find", lambda ident: None)
    monkeypatch.setattr(proc, "stop", lambda ident, **kw: stopped.append(ident))
    monkeypatch.setattr(cli, "_forget_down", lambda name: None)
    out = CliRunner().invoke(cli.cli, ["stop", "qwen4-aio"])
    assert out.exit_code == 0, out.output
    assert "serves chat for set notes" in out.output and stopped == ["qwen4-aio"]
    assert serving.of("qwen4-aio") is None


class _Q:
    """questionary, answering ``answer`` to a select."""

    def __init__(self, answer):
        self.answer = answer

    def Choice(self, title, value=None, **kw):
        return value

    def select(self, title, choices):
        assert self.answer in choices
        return type("A", (), {"ask": lambda _: self.answer})()


@pytest.mark.parametrize("answer,ops", [("here", [{"op": "aside", "node": "here",
                                                  "roles": ["chat"]}]),
                                        ("off", [{"op": "off", "set": "notes", "roles": ["chat"]},
                                                 {"op": "off", "set": "research",
                                                  "roles": ["chat"]}]),
                                        ("sets", [{"op": "stop", "set": "notes"},
                                                  {"op": "stop", "set": "research"}])])
def test_stop_in_a_terminal_asks(monkeypatch, answer, ops):
    serving = cli._serving()
    serving.add("qwen4-aio", "chat", "notes")
    serving.add("qwen4-aio", "chat", "research")
    calls = []
    from llm_runner import config as config_mod
    config_mod.update(node_name="here")
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_questionary", lambda: _Q(answer))
    monkeypatch.setattr(cli, "_sets_call", lambda req, timeout=30: calls.append(req) or {})
    cli._let_sets_go("qwen4-aio", "stop")
    assert calls == ops and serving.of("qwen4-aio") is None


def test_stop_cancelled_or_registry_down_keeps_the_roles(monkeypatch):
    serving = cli._serving()
    serving.add("qwen4-aio", "chat", "notes")
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_questionary", lambda: _Q("cancel"))
    import click
    with pytest.raises(click.Abort):
        cli._let_sets_go("qwen4-aio", "stop")
    assert serving.of("qwen4-aio") is not None

    def down(req, timeout=30):
        raise click.ClickException("the registry isn't answering")
    monkeypatch.setattr(cli, "_questionary", lambda: _Q("sets"))
    monkeypatch.setattr(cli, "_sets_call", down)
    with pytest.raises(click.ClickException):
        cli._let_sets_go("qwen4-aio", "stop")
    assert serving.of("qwen4-aio")["roles"] == {"chat": ["notes"]}


def test_set_commands_talk_to_the_registry(nodes, monkeypatch):
    from llm_runner import config as config_mod
    url = f"http://127.0.0.1:{nodes['lab'].g.port}"
    config_mod.update(registry_url=url, cluster_token=TOKEN)
    r = CliRunner()
    out = r.invoke(cli.cli, ["role", "put", "chat", "ws:aio", "orin:qs"])
    assert out.exit_code == 0 and "Made role chat: ws:aio, orin:qs" in out.output
    out = r.invoke(cli.cli, ["set", "new", "notes", "chat"])
    assert out.exit_code == 0 and "Set notes: chat." in out.output
    out = r.invoke(cli.cli, ["set", "start", "notes"])
    assert out.exit_code == 0 and "chat: started aio on ws" in out.output
    out = r.invoke(cli.cli, ["set"])
    assert "notes" in out.output and "chat@ws" in out.output
    out = r.invoke(cli.cli, ["set", "show", "notes"])
    assert "ws (qwen4-aio" in out.output and "ws:aio, orin:qs" in out.output
    out = r.invoke(cli.cli, ["role", "ls"])
    assert "chat" in out.output and "notes" in out.output
    out = r.invoke(cli.cli, ["set", "new", "x"])
    assert out.exit_code != 0 and "Name its roles" in out.output
    out = r.invoke(cli.cli, ["set", "delete", "notes"])
    assert out.exit_code != 0 and "set stop notes" in out.output
    out = r.invoke(cli.cli, ["set", "stop", "notes"])
    assert out.exit_code == 0 and "stopping qwen4-aio on ws" in out.output


def test_ps_shows_sets(monkeypatch):
    cli._serving().add("qwen4-aio", "chat", "notes")
    monkeypatch.setattr(proc, "list_running", lambda: [proc.RunningProcess(
        "qwen4-aio", os.getpid(), 8080, time.time(), "/m/q.gguf", "", ["llama-server"])])
    out = CliRunner().invoke(cli.cli, ["ps", "--json"])
    row = json.loads(out.output)["models"][0]
    assert row["sets"] == ["notes"] and row["roles"] == ["chat"]
    out = CliRunner().invoke(cli.cli, ["ps"])
    assert "SETS" in out.output and " notes " in out.output


def test_pins_report_for_the_heartbeat(tmp_path, monkeypatch):
    from llm_runner import registry
    from llm_runner.registry import ModelSpec
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    gguf = tmp_path / "qwen4-35b-a3b" / "q.gguf"
    specs = {"q": ModelSpec("q", gguf, None, 1)}
    monkeypatch.setattr(cli, "discover_models", lambda *a: specs)
    monkeypatch.setattr(cli, "_launches", lambda: {})
    monkeypatch.setattr(cli, "_pins", lambda: [
        {"name": "aio", "model": "q", "backend": "llama", "args": ["q"], "vram_mib": 22000},
        {"name": "own", "model": "q", "backend": "llama", "args": ["q", "--group", "chat,x"]},
        {"name": "gone", "model": "z", "backend": "llama", "args": ["z"]}])
    assert [{k: v for k, v in p.items() if k not in ("ram_mib", "gpu", "launches")}
            for p in cli.pins_report()] == [
        {"name": "aio", "model": "q", "backend": "llama", "vram_mib": 22000,
         "group": "qwen4-35b-a3b", "launch": None},
        {"name": "own", "model": "q", "backend": "llama", "vram_mib": None, "group": "chat",
         "launch": None},
        {"name": "gone", "model": "z", "backend": "llama", "vram_mib": None, "group": "",
         "launch": None}]
    assert all(p["launches"] == [] and p["gpu"] == "auto" and p["ram_mib"] is None
               for p in cli.pins_report())


# --------------------------------------------------------------------- loop --

def _mem(now=1000.0, **present):
    """A loop that has run a while, each node in ``present`` there since that long ago."""
    m = sm.Memory(started=0.0)
    for node, ago in present.items():
        m.present_since[node], m.last_present[node] = now - ago, now
    return m


def test_a_lost_node_keeps_its_roles_for_a_while():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    orin = _n("orin", 1, 50000, {"qs": ("qwen4-s", 30000)})
    m = _mem(orin=1000)
    m.home["chat"], m.last_present["ws"] = ["ws"], 1000 - 60
    p = sm.plan(d, [orin], m, 1000)
    assert p.actions == [] and "waiting for ws to come back (gone 60 s)" in p.waiting["chat"]
    p = sm.plan(d, [orin], m, 1000 + sm.GRACE)
    assert [(a.kind, a.node) for a in p.actions] == [("start", "orin")]
    assert sm.plan(d, [orin], None, 1000).actions[0].node == "orin"     # `set start`: at once


def test_a_role_moves_back_once_the_better_node_has_settled():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    nodes = [_n("ws", 0, 24000, {"aio": ("qwen4-aio", 22000)}),
             _n("orin", 1, 50000, {"qs": ("qwen4-s", 30000)},
                models=[_m("qwen4-s", roles={"chat": ["notes"]})])]
    assert sm.plan(d, nodes, _mem(ws=sm.SETTLE - 1, orin=1000), 1000).actions == []
    p = sm.plan(d, nodes, _mem(ws=sm.SETTLE, orin=1000), 1000)
    assert [(a.kind, a.node, a.pin) for a in p.actions] == [("start", "ws", "aio")]
    assert sm.plan(d, nodes, None, 1000).actions == []                  # `set start` doesn't
    nodes[0]["capacity"]["free_mib"] = 8000                             # no room: stays put
    assert sm.plan(d, nodes, _mem(ws=sm.SETTLE, orin=1000), 1000).actions == []
    # Its pin running there again (gpuq's standby came back): taken over at once.
    nodes[0] = _n("ws", 0, 1000, {"aio": ("qwen4-aio", 22000)}, models=[_m("qwen4-aio")])
    d["aside"] = {"chat": ["ws"]}
    p = sm.plan(d, nodes, _mem(ws=10, orin=1000), 1000)
    assert [(a.kind, a.node, a.launch) for a in p.actions] == [("adopt", "ws", "qwen4-aio")]


def test_moving_back_puts_the_biggest_first():
    d = _defs(("embed", ["orin:bge", "ws:bge"]), ("chat", ["ws:coding", "orin:aio"]))
    nodes = [_n("ws", 0, 24000, {"coding": ("qwen4-c", 23000), "bge": ("bge-m3", 1100)}),
             _n("orin", 1, 50000, {"aio": ("qwen4-s", None), "bge": ("bge-m3", None)},
                models=[_m("qwen4-s", roles={"chat": ["notes"]}),
                        _m("bge-m3", roles={"embed": ["notes"]})])]
    p = sm.plan(d, nodes, _mem(ws=1000, orin=1000), 1000)
    assert [(a.kind, a.node, a.role) for a in p.actions] == [("start", "ws", "chat")]


def test_a_model_still_loading_keeps_its_room():
    d = _defs(("chat", ["ws:coding", "orin:aio"]), ("embed", ["orin:bge", "ws:bge"]))
    nodes = [_n("ws", 0, 20000, {"coding": ("qwen4-c", 23000), "bge": ("bge-m3", 1100)},
                models=[_m("qwen4-c", "loading", {"chat": ["notes"]})]),
             _n("orin", 1, 50000, {"aio": ("qwen4-s", None), "bge": ("bge-m3", None)},
                models=[_m("qwen4-s", roles={"chat": ["notes"]}),
                        _m("bge-m3", roles={"embed": ["notes"]})])]
    assert sm.plan(d, nodes, _mem(ws=1000, orin=1000), 1000).actions == []
    nodes[0]["models"][0]["llmctl"]["status"] = "ready"               # loaded: 20 GB was wrong,
    nodes[0]["capacity"]["free_mib"] = 1000                           # 1 GB is what's left
    p = sm.plan(d, nodes, _mem(ws=1000, orin=1000), 1000)
    assert [(a.kind, a.node, a.role) for a in p.actions] == [("release", "orin", "chat")]


def _strata_beside_ocr(free, chat=None, on_orin=True):
    """ws can hold chat (Strata, leaving 5.4 GB) and ocr; orin runs what's in ``on_orin``."""
    ws = _n("ws", 0, free, {"coding-ocr": ("qwen4-c", 19163), "small": ("docling-s", 4204),
                            "bge": ("bge-m3", 1156), "dec": ("h2o-w", 6906)},
            models=[_m("qwen4-c", chat, {"chat": ["notes"]})] if chat else [])
    ws["pins"][0]["backend"] = "strata"
    pins = {"aio": ("qwen4-s", 30000), "docling": ("docling-v2", 4830), "bge": ("bge-m3", 1156),
            "h2o": ("h2o-4b", 6906)}
    roles = {"qwen4-s": "chat", "docling-v2": "ocr", "bge-m3": "embed", "h2o-4b": "decider"}
    return [ws, _n("orin", 1, 60000, pins, models=[_m(k, roles={r: ["notes"]})
                                                   for k, r in roles.items() if on_orin])]


STRATA_ROLES = (("chat", ["ws:coding-ocr", "orin:aio"]), ("ocr", ["ws:small", "orin:docling"]),
                ("embed", ["ws:bge", "orin:bge"]), ("decider", ["ws:dec", "orin:h2o"]))


def test_moving_back_waits_for_a_strata_model_to_load():
    """Docling was up in 2 s and Qwen4 in 8, so Strata left its room twice."""
    d = _defs(*STRATA_ROLES)

    def passes(*a, **kw):
        p = sm.plan(d, _strata_beside_ocr(*a, **kw), _mem(ws=1000, orin=1000), 1000)
        assert p.waiting == {} and p.unplaced == {}          # they all run on orin meanwhile
        return [(a.kind, a.role, a.node) for a in p.actions]

    assert passes(24563) == [("start", "chat", "ws")]
    assert passes(24000, "loading") == passes(9000, "loading") == passes(5400, "starting") == []
    assert passes(5400, "ready") == [("release", "chat", "orin"), ("start", "ocr", "ws")]


def test_a_set_that_starts_waits_for_strata_or_goes_elsewhere():
    d = _defs(*STRATA_ROLES)
    for mem in (None, _mem(ws=1000, orin=1000)):
        p = sm.plan(d, _strata_beside_ocr(24563, on_orin=False), mem, 1000)
        # ocr has room on ws beside chat and waits; the rest have none there.
        assert [(a.role, a.node) for a in p.actions] == [
            ("chat", "ws"), ("decider", "orin"), ("embed", "orin")]
        assert p.waiting == {"ocr": "waiting for qwen4-c to load on ws"}
        p = sm.plan(d, _strata_beside_ocr(12000, "loading", on_orin=False), mem, 1000)
        # Loading, what it leaves isn't known yet: nobody's hope takes ocr's room.
        assert "ocr" in p.waiting and p.actions == []
        p = sm.plan(d, _strata_beside_ocr(5400, "ready", on_orin=False), mem, 1000)
        assert [(a.role, a.node) for a in p.actions] == [
            ("decider", "orin"), ("ocr", "ws"), ("embed", "orin")] and p.waiting == {}


def test_other_engines_load_side_by_side():
    d = _defs(*STRATA_ROLES)
    nodes = _strata_beside_ocr(24563, on_orin=False)
    nodes[0]["pins"][0]["backend"] = "llama"
    p = sm.plan(d, nodes)
    assert [(a.role, a.node) for a in p.actions][:3] == [
        ("chat", "ws"), ("decider", "orin"), ("ocr", "ws")] and p.waiting == {}


def test_two_copies_keep_the_better_one_once_ready():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    nodes = [_n("ws", 0, 0, {}, models=[_m("qwen4-aio", "loading", {"chat": ["notes"]})]),
             _n("orin", 1, 0, {}, models=[_m("qwen4-s", "ready", {"chat": ["notes"]})])]
    m = _mem(ws=1000, orin=1000)
    p = sm.plan(d, nodes, m, 1000)
    assert p.actions == [] and p.met["chat"].node == "orin"             # ws still loading
    nodes[0]["models"][0]["llmctl"]["status"] = "ready"
    p = sm.plan(d, nodes, m, 1000)
    assert [(a.kind, a.node, a.sets) for a in p.actions] == [("release", "orin", ["notes"])]


def test_stopped_by_hand_or_failed_isnt_tried_again():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    nodes = [_n("ws", 0, 24000, {"aio": ("qwen4-aio", 22000)}),
             _n("orin", 1, 50000, {"qs": ("qwen4-s", 30000)})]
    d["aside"] = {"chat": ["ws"]}
    p = sm.plan(d, nodes, _mem(ws=1000, orin=1000), 1000)
    assert [(a.kind, a.node) for a in p.actions] == [("start", "orin")]
    nodes[1]["models"] = [_m("qwen4-s", roles={"chat": ["notes"]})]
    assert sm.plan(d, nodes, _mem(ws=1000, orin=1000), 1000).actions == []   # no move back
    d["aside"], nodes[1]["models"] = {}, []
    m = _mem(ws=1000, orin=1000)
    m.failed[("chat", "ws")] = 1000 - 10
    assert sm.plan(d, nodes, m, 1000).actions[0].node == "orin"
    assert sm.plan(d, nodes, m, 1000 + sm.RETRY_AFTER).actions[0].node == "ws"
    sm.apply_op(d, {"op": "aside", "node": "ws", "roles": ["chat"]})
    assert d["aside"] == {"chat": ["ws"]}
    sm.apply_op(d, {"op": "start", "set": "notes"})                       # clears it
    assert d["aside"] == {}


def _ready(node, launch):
    return any(m["id"] == launch and m["llmctl"]["status"] == "ready"
               for m in node.g.local_described())


def test_the_loop_moves_a_role_off_a_lost_node_and_back(nodes):
    lab, ws, orin = nodes["lab"].g, nodes["ws"], nodes["orin"]
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    _sets(nodes, op="start", set="notes")
    m = sm.Memory(started=0.0)
    assert lab.sets_tick(m, now=100) == []                     # all well: nothing to do
    assert m.home == {"chat": ["ws"]}
    # ws goes away (its model with it, as in a power cut).
    lab.table.goodbye("ws")
    ws._write([])
    assert lab.sets_tick(m, now=150) == ["chat: waiting for ws to come back (gone 50 s)"]
    assert lab.sets_tick(m, now=100 + sm.GRACE) == ["chat: started qs on orin"]
    assert orin.running() == ["qwen4-s"]
    # ws back, empty: chat goes back after it settles, then orin's copy goes.
    ws.g.heartbeat_once()
    assert lab.sets_tick(m, now=300) == []
    assert lab.sets_tick(m, now=300 + sm.SETTLE) == ["chat: started aio on ws"]
    assert _until(lambda: _ready(ws, "qwen4-aio"))
    ws.g.heartbeat_once()
    lines = lab.sets_tick(m, now=310 + sm.SETTLE)
    assert lines == ["chat: let go of qwen4-s on orin, stopping it once its requests are done"]
    assert _until(lambda: orin.running() == [])
    events = (lab.local.state_file.parent / "events.jsonl").read_text()
    assert '"set_start"' in events and '"set_release"' in events and '"set_waiting"' in events


def test_the_loop_waits_at_first_and_without_active_sets(nodes):
    lab = nodes["lab"].g
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    m = sm.Memory(started=0.0)
    assert lab.sets_tick(m, now=10) == [] and nodes["ws"].running() == []
    with lab.sets_store.lock:                     # active, but the registry just started
        d = lab.sets_store.load()
        d["sets"]["notes"]["active"] = True
        lab.sets_store.save(d)
    assert lab.sets_tick(m, now=sm.WARM_UP - 1) == []
    assert lab.sets_tick(m, now=sm.WARM_UP) == ["chat: started aio on ws"]


def _starts(d, nodes, m, now):
    m.see(nodes, now)
    return [(a.kind, a.node) for a in sm.plan(d, nodes, m, now).actions]


def test_a_registry_restart_doesnt_make_nodes_settle_again():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    ws = _n("ws", 0, 24000, {"aio": ("qwen4-aio", 22000)})
    orin = _n("orin", 1, 50000, {"qs": ("qwen4-s", 30000)},
              models=[_m("qwen4-s", roles={"chat": ["notes"]})])
    m = sm.Memory(started=1000.0)
    m.see([ws, orin], 1005)                                  # there while it warms up
    assert _starts(d, [ws, orin], m, 1000 + sm.WARM_UP) == [("start", "ws")]
    m = sm.Memory(started=1000.0)
    m.see([orin], 1005)
    late = 1000 + sm.WARM_UP + 10                            # ws came back later: it settles
    assert _starts(d, [ws, orin], m, late) == []
    assert _starts(d, [ws, orin], m, late + sm.SETTLE - 1) == []
    assert _starts(d, [ws, orin], m, late + sm.SETTLE) == [("start", "ws")]


def test_an_undrained_node_gets_its_roles_back_at_once():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    ws = {**_n("ws", 0, 24000, {"aio": ("qwen4-aio", 22000)}), "drained": {"since": 1}}
    orin = _n("orin", 1, 50000, {"qs": ("qwen4-s", 30000)},
              models=[_m("qwen4-s", roles={"chat": ["notes"]})])
    m = _mem(orin=1000)                                      # ws just rebooted, still drained
    assert _starts(d, [ws, orin], m, 1000) == []
    assert _starts(d, [orin], m, 1002) == []                 # a heartbeat lost meanwhile
    assert _starts(d, [{**ws, "drained": None}, orin], m, 1005) == [("start", "ws")]


def test_a_model_stood_aside_by_hand_runs_elsewhere_then_comes_back(nodes, monkeypatch):
    from llm_runner import config as config_mod
    lab, ws, orin = nodes["lab"].g, nodes["ws"], nodes["orin"]
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    _sets(nodes, op="start", set="notes")
    # As gpuq's standby does: `llmctl stop` with no terminal, on ws.
    config_mod.update(registry_url=f"http://127.0.0.1:{lab.port}", cluster_token=TOKEN,
                      node_name="ws")
    monkeypatch.setattr(cli, "_serving", lambda: ws.g.local.serving)
    cli._let_sets_go("qwen4-aio", "stop")
    ws._write([])
    ws.g.heartbeat_once()
    assert lab.sets_store.load()["aside"] == {"chat": ["ws"]}
    m = sm.Memory(started=0.0)
    assert lab.sets_tick(m, now=1000) == ["chat: started qs on orin"]
    assert lab.sets_tick(m, now=1000 + sm.SETTLE * 2) == []          # not back while aside
    # gpuq starts aio again: taken over, then orin's copy goes.
    ws._write(["qwen4-aio"])
    ws.g.heartbeat_once()
    assert lab.sets_tick(m, now=3000) == \
        ["chat: qwen4-aio on ws serves it (started by hand: kept when let go)"]
    assert lab.sets_store.load()["aside"] == {}
    assert _until(lambda: _ready(ws, "qwen4-aio"))
    ws.g.heartbeat_once()
    assert lab.sets_tick(m, now=3010)[0].startswith("chat: let go of qwen4-s on orin")
    assert _until(lambda: orin.running() == [])


# -------------------------------------------------------------------- drain --

def test_drain_flag(tmp_path):
    d = sm.Drain(tmp_path / "drained.json")
    assert d.get() is None and not d.overdue() and d.clear() is False
    d.set(120, "gpu work")
    assert d.get()["reason"] == "gpu work" and not d.overdue()
    assert d.overdue(time.time() + 121)
    assert d.clear() and d.get() is None


def test_a_drained_node_hands_its_roles_over():
    d = _defs(("chat", ["ws:aio", "orin:qs"]), ("embed", ["ws:bge"]))
    ws = _n("ws", 0, 24000, {"aio": ("qwen4-aio", 22000), "bge": ("bge-m3", 1500)},
            models=[_m("qwen4-aio", roles={"chat": ["notes"]}),
                    _m("bge-m3", roles={"embed": ["notes"]})])
    ws["drained"] = {"since": 1, "within": 120}
    orin = _n("orin", 1, 50000, {"qs": ("qwen4-s", 30000)})
    m = _mem(ws=1000, orin=1000)
    p = sm.plan(d, [ws, orin], m, 1000)
    # chat starts on orin; ws's copy stays until that one is ready. embed has nowhere.
    assert [(a.kind, a.role, a.node) for a in p.actions] == [("start", "chat", "orin")]
    assert p.unplaced == {"embed": "ws is drained"} and p.met["embed"].node == "ws"
    orin["models"] = [_m("qwen4-s", "loading", {"chat": ["notes"]})]
    assert sm.plan(d, [ws, orin], m, 1000).actions == []
    orin["models"][0]["llmctl"]["status"] = "ready"
    p = sm.plan(d, [ws, orin], m, 1000)
    assert [(a.kind, a.role, a.node) for a in p.actions] == [("release", "chat", "ws")]
    # Nothing new goes to a drained node, and nothing moves back to it.
    ws["models"] = []
    assert sm.plan(d, [ws, orin], m, 1000).actions == []
    del ws["drained"]                                         # undrained: back at once
    # embed, which runs nowhere, goes first; chat's move back no longer fits beside it.
    assert [(a.kind, a.role, a.node) for a in sm.plan(d, [ws, orin], m, 1000).actions] == [
        ("start", "embed", "ws")]


def test_a_drained_node_takes_over_nothing():
    d = _defs(("chat", ["ws:aio", "orin:qs"]))
    ws = _n("ws", 0, 0, {"aio": ("qwen4-aio", 22000)}, models=[_m("qwen4-aio")])
    ws["drained"] = {"since": 1, "within": 120}
    orin = _n("orin", 1, 0, {"qs": ("qwen4-s", 30000)}, models=[_m("qwen4-s")])
    p = sm.plan(d, [ws, orin], _mem(ws=1000, orin=1000), 1000)
    assert [(a.kind, a.node) for a in p.actions] == [("adopt", "orin")]


def test_release_on_a_drained_node_stops_models_started_by_hand_too(tmp_path):
    s = sm.Serving(tmp_path / "set-roles.json")
    s.add("aio", "chat", "notes", manual=True)
    assert s.release("chat", "notes", manual_too=True) == ["aio"]


def test_draining_ws_moves_chat_to_orin_and_stops_ws_copy(nodes):
    lab, ws, orin = nodes["lab"].g, nodes["ws"], nodes["orin"]
    ws._write(["qwen4-aio"])                                  # started by hand, then taken over
    ws.g.heartbeat_once()
    _sets(nodes, op="role-put", role="chat", pins=["ws:aio", "orin:qs"])
    _sets(nodes, op="set-new", set="notes", roles=["chat"])
    _sets(nodes, op="start", set="notes")
    ws.g.local.drain.set(120, "gpu work")
    ws.g.heartbeat_once()
    m = sm.Memory(started=0.0)
    assert lab.sets_tick(m, now=1000) == ["chat: started qs on orin"]
    assert _until(lambda: _ready(orin, "qwen4-s"))
    orin.g.heartbeat_once()
    assert lab.sets_tick(m, now=1010)[0].startswith("chat: let go of qwen4-aio on ws, stopping")
    assert _until(lambda: ws.running() == [])
    status, body = _call(ws.g, "/v1/chat/completions", {"model": "chat", "messages": []})
    assert status == 200 and body["who"] == "orin"
    assert lab.sets_tick(m, now=2000) == []                   # nothing goes back while drained
    ws.g.local.drain.clear()
    ws.g.heartbeat_once()
    assert lab.sets_tick(m, now=2010) == ["chat: started aio on ws"]


def test_past_the_deadline_the_node_stops_its_set_models_itself(nodes):
    ws = nodes["ws"]
    ws._write(["qwen4-aio", "other"])
    ws.g.local.serving.add("qwen4-aio", "chat", "notes", manual=True)
    ws.g.local.drain.set(120)
    assert ws.g.enforce_drain() == []
    ws.g.local.drain.set(0)
    assert ws.g.enforce_drain() == ["qwen4-aio"]
    assert ws.running() == ["other"] and ws.g.local.serving.load() == {}
    assert '"by": "drain"' in (ws.dir / "events.jsonl").read_text()


def test_node_drain_now_stops_set_models_here(monkeypatch):
    cli._serving().add("qwen4-aio", "chat", "notes")
    stopped = []
    monkeypatch.setattr(proc, "find", lambda ident: None)
    monkeypatch.setattr(proc, "stop", lambda ident, **kw: stopped.append(ident))
    monkeypatch.setattr(cli, "_forget_down", lambda name: None)
    out = CliRunner().invoke(cli.cli, ["node", "drain", "--now", "--reason", "gpu work"])
    assert out.exit_code == 0, out.output
    assert stopped == ["qwen4-aio"] and "is drained" in out.output
    assert cli._drain().get()["within"] == 0
    out = CliRunner().invoke(cli.cli, ["node"])
    assert "Drained:   since" in out.output and "gpu work" in out.output
    out = CliRunner().invoke(cli.cli, ["node", "undrain"])
    assert "takes set models again" in out.output and cli._drain().get() is None
    out = CliRunner().invoke(cli.cli, ["node", "drain"])
    assert "sets place nothing here" in out.output and cli._drain().get()["within"] == 120


def test_taking_over_a_model_that_just_stopped_starts_its_pin(nodes):
    ws = nodes["ws"]
    status, reply = _call(ws.g, sm.NODE_PATH + "adopt",
                          {"launch": "qwen4-aio", "pin": "aio", "role": "chat", "sets": ["notes"]},
                          {"X-Llmctl-Token": TOKEN})
    assert status == 200 and ws.calls == [("run", "aio")]
    assert ws.g.local.serving.of("qwen4-aio") == {"roles": {"chat": ["notes"]}, "manual": False}
    status, _ = _call(ws.g, sm.NODE_PATH + "adopt", {"launch": "gone", "role": "chat",
                                                     "sets": ["notes"]},
                      {"X-Llmctl-Token": TOKEN})
    assert status == 404                                       # no pin to start instead


# ------------------------------------------------------ calling a role --

def _i(id, node, api="openai", roles=None, endpoint_roles=None, labels=(), prio=0):
    from llm_runner.cluster import Instance
    info = {"api": api, "status": "ready", "port": 1, "labels": list(labels),
            "groups": [id, *(roles or {}), *(endpoint_roles or [])]}
    if roles:
        info["roles"] = roles
    if endpoint_roles:
        info["endpoint_roles"] = endpoint_roles
    return Instance(id, node, prio, False, info)


def test_role_prefix_reaches_only_the_role():
    from llm_runner.cluster import OCR, OPENAI, Unroutable, pick
    insts = [_i("qwen4", "ws", roles={"chat": ["notes"]}, labels=["chat"]),
             _i("gemma", "orin", labels=["chat"], prio=1),
             _i("docling", "orin", roles={"ocr": ["notes"]}, labels=["ocr"], prio=1),
             _i("docling.ocr", "orin", api=OCR, endpoint_roles=["ocr"], labels=["ocr"], prio=1),
             _i("other.ocr", "ws", api=OCR, labels=["ocr"])]
    assert [c.id for c in pick(insts, "role:chat", OPENAI)] == ["qwen4"]
    # On the OCR API the role reaches the endpoint in front of its model (the
    # bare name too: a role is a group, ahead of the label that has both).
    assert [c.id for c in pick(insts, "role:ocr", OCR)] == ["docling.ocr"]
    assert [c.id for c in pick(insts, "ocr", OCR)] == ["docling.ocr"]
    assert [c.id for c in pick(insts, "role:ocr", OPENAI)] == ["docling"]
    assert [c.id for c in pick(insts, "role:ocr@orin", OCR)] == ["docling.ocr"]
    with pytest.raises(Unroutable, match="not served on node \"ws\""):
        pick(insts, "role:ocr@ws", OCR)
    # Not running: an error, never a model that only has the label.
    down = [i for i in insts if i.id != "qwen4"]
    with pytest.raises(Unroutable, match="serves role \"chat\"; is its set running") as e:
        pick(down, "role:chat", OPENAI)
    assert e.value.status == 404 and e.value.code == "model_not_found"
    assert pick(down, "chat", OPENAI)[0].id == "gemma"            # the bare name falls back
    with pytest.raises(Unroutable, match="runs as embedder, on another API"):
        pick(insts + [_i("embedder", "orin", api="kserve", roles={"embed": ["notes"]})],
             "role:embed", OPENAI)


def test_an_endpoint_answers_to_its_models_roles(nodes):
    ws = nodes["ws"]
    port = ws.backend.server_address[1]
    base = _rec("docling", port)
    endpoint = {**_rec("docling.ocr", port + 1), "backend": "ocr",
                "cmd": ["ocr-proxy", "serve", "--backend", f"http://127.0.0.1:{port}"]}
    ws.state.write_text(json.dumps([base, endpoint]))
    ws.g.local.serving.add("docling", "ocr", "notes")
    info = {d["id"]: d["llmctl"] for d in ws.g.local_described()}
    assert info["docling"]["roles"] == {"ocr": ["notes"]}
    assert info["docling.ocr"]["endpoint_roles"] == ["ocr"]
    assert "ocr" in (info["docling.ocr"].get("groups") or [info["docling.ocr"]["group"]])
    assert "roles" not in info["docling.ocr"]           # not a copy of the role for placing
    assert [c.launch for c in sm.copies([{"node": "ws", "models": [
        {"id": k, "llmctl": v} for k, v in info.items()]}]) if c.roles] == ["docling"]
    # A model and its endpoint, on two APIs, aren't listed as a group "ocr".
    assert sorted(e["id"] for e in ws.g.model_list(local_only=True)) == \
        ["docling", "docling.ocr"]
