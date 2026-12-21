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
    return {"roles": {}, "sets": {}}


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
    assert st.load() == {"roles": {}, "sets": {}}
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
        self.state.write_text(json.dumps([_rec(n, self.backend.server_address[1])
                                          for n in names]))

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
    assert "chat: qwen4-aio on ws serves it" in reply["message"] and ws.calls == []
    assert ws.g.local.serving.of("qwen4-aio")["manual"] is True
    reply = _sets(nodes, op="stop", set="notes")
    assert any("started by hand" in m for m in reply["message"])
    time.sleep(0.2)
    assert ws.running() == ["qwen4-aio"] and ws.g.local.serving.of("qwen4-aio") is None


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


@pytest.mark.parametrize("answer,ops", [("here", []),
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
    assert cli.pins_report() == [
        {"name": "aio", "model": "q", "backend": "llama", "vram_mib": 22000,
         "group": "qwen4-35b-a3b", "launch": None},
        {"name": "own", "model": "q", "backend": "llama", "vram_mib": None, "group": "chat",
         "launch": None},
        {"name": "gone", "model": "z", "backend": "llama", "vram_mib": None, "group": "",
         "launch": None}]
