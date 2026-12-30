"""Cluster routing: selection logic, the registry table, and three gateways
(lab registry, rtx priority 0, orin priority 1) talking over loopback."""
from __future__ import annotations

import dataclasses
import http.client
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from llm_runner import cluster as cl
from llm_runner import gateway as gw
from llm_runner.cluster import (OPENAI, SYSTEMONE, Instance, RegistryTable, Unroutable,
                                calibration_wanted, decision_needs, pick, routing_maps)
from llm_runner.config import Cluster

TOKEN = "s3cret"


def inst(id, node, priority=0, local=False, status="ready", vision=False, api=OPENAI,
         group=None):
    return Instance(id, node, priority, local,
                    {"api": api, "status": status, "vision": vision, "port": 1,
                     "group": group})


# ------------------------------------------------------------------ routing --

def test_order_ready_then_priority_then_local():
    rtx = inst("quyet", "rtx", 0)
    orin = inst("quyet", "orin", 1, local=True)
    assert [c.node for c in pick([orin, rtx], "quyet", OPENAI)] == ["rtx", "orin"]
    loading = inst("quyet", "rtx", 0, status="loading")
    assert [c.node for c in pick([orin, loading], "quyet", OPENAI)] == ["orin", "rtx"]
    tie = inst("quyet", "rtx", 1)
    assert pick([tie, orin], "quyet", OPENAI)[0].node == "orin"


def test_pin_prefix_and_errors():
    insts = [inst("quyet-1.0-large.q8_0", "rtx", 0), inst("quyet-1.0-large.q8_0", "orin", 1),
             inst("gemma-4-26b-q4", "orin", 1), inst("gemma-4-26b-q8", "rtx", 0)]
    assert [c.node for c in pick(insts, "quyet", OPENAI)] == ["rtx", "orin"]   # one id, two nodes
    assert [c.node for c in pick(insts, "quyet@orin", OPENAI)] == ["orin"]
    with pytest.raises(Unroutable) as e:
        pick(insts, "gemma-4-26b-q4@rtx", OPENAI)
    assert e.value.status == 404 and "orin" in e.value.message
    with pytest.raises(Unroutable) as e:
        pick(insts, "gemma-4-26b", OPENAI)                                  # two ids
    assert e.value.code == "model_ambiguous"


def test_groups():
    g = "gemma-4-26b-a4b-it"
    insts = [inst("gemma-4-26b-a4b-it-ud-q4_k_m", "orin", 1, group=g),
             inst("gemma-4-26b-a4b-it-q8_0", "rtx", 0, group=g),
             inst("gemma-4-31b-it-q4_k_m", "rtx", 0, group="gemma-4-31b-it"),
             inst("h2o-lightning-4b.q8_0", "rtx", 0, group="h2o-lightning-4b")]
    by_group = pick(insts, g, OPENAI)
    assert [(c.id, c.node) for c in by_group] == [("gemma-4-26b-a4b-it-q8_0", "rtx"),
                                                  ("gemma-4-26b-a4b-it-ud-q4_k_m", "orin")]
    # A prefix of both quants means the group; of two groups, it is ambiguous.
    assert pick(insts, "gemma-4-26b", OPENAI) == by_group
    with pytest.raises(Unroutable) as e:
        pick(insts, "gemma-4", OPENAI)
    assert e.value.code == "model_ambiguous"
    assert [c.node for c in pick(insts, g + "@orin", OPENAI)] == ["orin"]
    # Exact ids still mean exactly that model; a lone member answers to its group.
    assert [c.node for c in pick(insts, "gemma-4-26b-a4b-it-ud-q4_k_m", OPENAI)] == ["orin"]
    assert pick(insts, "h2o-lightning-4b", OPENAI)[0].id == "h2o-lightning-4b.q8_0"


def test_default_group(tmp_path):
    from llm_runner.registry import default_group
    (tmp_path / "gemma-4-26b-a4b-it").mkdir()
    q4 = tmp_path / "gemma-4-26b-a4b-it" / "gemma-4-26b-a4b-it-UD-Q4_K_M.gguf"
    q4.touch()
    loose = tmp_path / "translategemma-27b-it.Q4_K_M.gguf"
    loose.touch()
    assert default_group(q4, tmp_path) == "gemma-4-26b-a4b-it"
    assert default_group(loose, tmp_path) == ""
    assert default_group(tmp_path / "gemma-4-26b-a4b-it", tmp_path) == ""   # a checkpoint dir


def test_decision_needs():
    q = {"a": {"type": "choice", "criteria": {"x": None, "y": "z", "w": None}},
         "b": {"type": "choice", "criteria": ["x", "y"]},
         "c": {"type": "score", "criteria": ["lo", "mid", "hi", "top"]},
         "d": {"type": "noul"}, "e": "junk"}
    assert decision_needs({"questions": q}) == {"questions": 5, "choice": 3, "score": 4}
    assert decision_needs({"questions": []}) is None and decision_needs(None) is None


def test_decision_requests_go_where_they_fit():
    def dec(id, node, lim):
        i = inst(id, node, api=SYSTEMONE)
        i.info.update(labels=["decide"], decision_limits=lim)
        return i
    quyet = dec("quyet.decide", "rtx", {"max_questions": 64, "max_choice_options": 10,
                                        "max_score_levels": 10})
    h2o = dec("h2o.decide", "orin", {"max_questions": 64, "max_choice_options": 255,
                                     "max_score_levels": 255})
    unknown = dec("old.decide", "lab", None)            # an older node: no limits published
    big = {"questions": 2, "choice": 93}
    assert {c.id for c in pick([quyet, h2o], "decide", SYSTEMONE, needs=big)} == {"h2o.decide"}
    assert {c.id for c in pick([quyet, h2o], "decide", SYSTEMONE, needs={"choice": 5})} == \
        {"quyet.decide", "h2o.decide"}
    assert {c.id for c in pick([quyet, unknown], "decide", SYSTEMONE, needs=big)} == \
        {"old.decide"}
    with pytest.raises(Unroutable) as e:
        pick([quyet], "quyet.decide", SYSTEMONE, needs={"questions": 70, "score": 12})
    assert e.value.status == 422 and e.value.code == "invalid_request"
    assert "70 questions, 12 levels in a score question" in e.value.message
    assert "at most 64 questions, at most 10 options" in e.value.message
    maps = routing_maps([quyet, h2o])["labels"]["decide"]
    assert maps["decision_limits"] == {"max_questions": 64, "max_choice_options": 255,
                                       "max_score_levels": 255}
    assert routing_maps([quyet, unknown])["labels"]["decide"]["decision_limits"] is None
    assert "decision_limits" not in routing_maps([inst("g", "rtx")])["groups"].get("g", {})


def test_calibrated_endpoints_first_or_only():
    def dec(id, node, key):
        i = inst(id, node, api=SYSTEMONE)
        i.info.update(labels=["decide"], model_key=key)
        return i
    a = dec("quyet.decide", "rtx", "quyet/profile/Q8_0/1")
    b = dec("h2o.decide", "orin", "h2o/native/Q8_0/2")
    c = dec("rune.decide", "lab", None)
    body = {"calibration": {"models": {"h2o/native/Q8_0/2": {}}}}
    want = calibration_wanted(body)
    assert want == (frozenset({"h2o/native/Q8_0/2"}), False)
    assert calibration_wanted({}) is None and calibration_wanted({"calibration": "x"}) is None
    assert [i.id for i in pick([a, b, c], "decide", SYSTEMONE, calibration=want)][0] == "h2o.decide"
    assert len(pick([a, b, c], "decide", SYSTEMONE, calibration=want)) == 3      # the rest follow
    strict = calibration_wanted({**body, "calibration_required": True})
    assert [i.id for i in pick([a, b, c], "decide", SYSTEMONE, calibration=strict)] == ["h2o.decide"]
    with pytest.raises(Unroutable) as e:
        pick([a, c], "decide", SYSTEMONE, calibration=strict)
    assert e.value.status == 422 and "quyet.decide@rtx: quyet/profile/Q8_0/1" in e.value.message
    assert "rune.decide@lab: model key unknown" in e.value.message


def test_vision_filter():
    insts = [inst("h2o", "rtx", 0, vision=False), inst("h2o", "orin", 1, vision=True)]
    assert [c.node for c in pick(insts, "h2o", OPENAI, needs_vision=True)] == ["orin"]
    with pytest.raises(Unroutable) as e:
        pick(insts[:1], "h2o", OPENAI, needs_vision=True)
    assert e.value.code == "vision_unavailable"


@pytest.mark.parametrize("payload, expected", [
    ({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]}, True),
    ({"messages": [{"role": "user", "content": "hi"}]}, False),
    ({"state": "x", "images": ["AA"], "questions": {}}, True),
    ({"state": "x", "images": [], "questions": {}}, False),
    ({"prompt": {"prompt_string": "x", "multimodal_data": ["AA"]}}, True),
    ({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:"}]}]}, True),
    ({"state": {"photo": "data:image/png;base64,AA"}, "questions": {}}, True),
    ({"state": {"doc": {"type": "base64", "data": "AA"}}, "questions": {}}, True),
    (None, False),
    # JSON schemas: "type" may be an object or a list, and property names
    # like "images" are not images.
    ({"messages": [{"role": "user", "content": "hi"}],
      "response_format": {"type": "json_schema", "json_schema": {"schema": {
          "type": "object", "properties": {
              "images": {"type": "array", "items": {"type": "string"}},
              "kind": {"type": ["string", "null"]},
              "box": {"type": {"weird": True}}}}}}}, False),
    ({"messages": [{"role": "user", "content": [{"type": {"x": 1}}]}],
      "tools": [{"type": "function", "function": {"parameters": {"type": "object"}}}]}, False),
])
def test_has_images(payload, expected):
    assert cl.has_images(payload) is expected


@pytest.mark.parametrize("status, body, expected", [
    (400, b'{"error":{"message":"the request exceeds the available context size, try increasing it"}}', True),
    (400, b"This model's maximum context length is 8192 tokens", True),
    (422, b'{"error": {"code": "input_too_long"}}', True),
    (400, b"'messages' is required", False),
    (500, b"exceeds the available context size", False),
])
def test_context_errors(status, body, expected):
    assert cl.is_context_error(status, body) is expected


# ----------------------------------------------------------------- registry --

def _hb(node, port=9000, **kw):
    return {"protocol": cl.PROTOCOL, "version": "0.9.0", "node": node, "priority": 0,
            "port": port, "models": [], **kw}


def test_registry_table(monkeypatch):
    t = RegistryTable("0.9.0")
    assert t.heartbeat(_hb("rtx"), "192.168.8.10")[0] == 200
    status, reply = t.heartbeat(_hb("orin"), "192.168.8.20")
    assert status == 200 and [n["node"] for n in reply["nodes"]] == ["rtx"]
    assert reply["nodes"][0]["url"] == "http://192.168.8.10:9000"
    assert reply["node_url"] == "http://192.168.8.20:9000" and reply["warnings"] == []
    # Another machine under a name in use.
    status, reply = t.heartbeat(_hb("rtx"), "192.168.8.99")
    assert status == 409 and reply["error"]["code"] == "node_name_taken"
    # Old protocol / other version.
    assert t.heartbeat(_hb("old", protocol=0), "10.0.0.1")[0] == 409
    status, reply = t.heartbeat(_hb("orin", version="0.8.0"), "192.168.8.20")
    assert "orin 0.8.0" in reply["warnings"][0]
    # Silence drops a node; a goodbye drops it at once.
    t.goodbye("orin")
    assert [n["node"] for n in t.snapshot()] == ["rtx"]
    monkeypatch.setattr(cl, "NODE_TIMEOUT", -1)
    assert t.snapshot() == []


def test_registry_behind_proxy():
    t = RegistryTable("0.9.0")
    lan = "http://192.168.8.247:9000"
    # Through a reverse proxy the peer is the proxy: the node's own address is used.
    status, reply = t.heartbeat(_hb("laptop", lan=lan, instance="a"), "172.20.0.45", proxied=True)
    assert status == 200 and reply["node_url"] == lan
    # --advertise still wins; a direct heartbeat still uses the peer address.
    assert t.heartbeat(_hb("x", lan=lan, advertise="http://x.ts:9000"), "172.20.0.45",
                       proxied=True)[1]["node_url"] == "http://x.ts:9000"
    assert t.heartbeat(_hb("y", lan=lan), "100.64.0.7")[1]["node_url"] == \
        "http://100.64.0.7:9000"
    # The same gateway on another network moves; another machine under its name doesn't.
    hotspot = "http://10.16.133.39:9000"
    status, reply = t.heartbeat(_hb("laptop", lan=hotspot, instance="a"), "172.20.0.45",
                                proxied=True)
    assert status == 200 and reply["node_url"] == hotspot
    status, reply = t.heartbeat(_hb("laptop", lan=lan, instance="b"), "172.20.0.45",
                                proxied=True)
    assert status == 409 and reply["error"]["code"] == "node_name_taken"
    assert t.heartbeat(_hb("laptop", lan=lan), "172.20.0.45", proxied=True)[0] == 409


LAN, TAILNET = "http://192.168.50.7:9000", "http://100.64.0.9:9000"


def _laptop_hb(t, instance="a", lan=LAN, **kw):
    return t.heartbeat(_hb("laptop", lan=lan, addresses=[lan, TAILNET], instance=instance, **kw),
                       "172.20.0.45", proxied=True)


def test_registry_keeps_the_address_that_answers():
    t = RegistryTable("1.52.0")
    assert _laptop_hb(t)[1]["node_url"] == LAN              # nothing probed yet
    assert t.targets() == [("laptop", [LAN, TAILNET])]
    assert t.probed("laptop", TAILNET)[1:] == (LAN, True)
    assert _laptop_hb(t)[1]["node_url"] == TAILNET          # the next heartbeat keeps it
    # Its gateway restarted: same machine, by an address both reported.
    status, reply = _laptop_hb(t, instance="b")
    assert status == 200 and reply["node_url"] == TAILNET
    # Another network: Tailscale's address is still good.
    assert _laptop_hb(t, instance="b", lan="http://10.0.0.7:9000")[1]["node_url"] == TAILNET
    assert t.probed("laptop", LAN) is None                  # an address it has left
    assert t.probed("gone", None) is None
    # --advertise is the only address used.
    _laptop_hb(t, instance="b", advertise="http://x.ts:9000")
    assert t.targets() == [("laptop", ["http://x.ts:9000"])]
    # A direct heartbeat: the address it came from first, and junk is ignored.
    t.heartbeat(_hb("orin", addresses=["http://192.168.8.20:9000", 7, "file:///x"]), "192.168.8.20")
    assert dict(t.targets())["orin"] == ["http://192.168.8.20:9000"]
    t.heartbeat(_hb("old", addresses="nope"), "192.168.8.21")
    assert dict(t.targets())["old"] == ["http://192.168.8.21:9000"]


def test_a_node_is_unreachable_after_a_few_misses():
    t = RegistryTable("1.52.0")

    def reachable():
        return t.snapshot()[0]["reachable"]
    _laptop_hb(t)
    assert reachable()
    t.probed("laptop", None)
    assert not reachable()                                  # it never answered
    t.probed("laptop", TAILNET)
    assert reachable()
    for _ in range(cl.PROBE_MISSES - 1):
        t.probed("laptop", None)
        _laptop_hb(t)                                       # a heartbeat isn't an answer
    assert reachable()                                      # a hiccup
    t.probed("laptop", None)
    assert not reachable()


def test_tailscale_ip(monkeypatch):
    class Sock:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def connect(self, addr):
            if ip is None:
                raise OSError("no route")

        def getsockname(self):
            return ip, 1
    monkeypatch.setattr(gw.socket, "socket", Sock)
    for ip, expected in (("100.64.0.9", "100.64.0.9"), ("192.168.8.2", None), (None, None)):
        assert gw.tailscale_ip() == expected


# ------------------------------------------------------- three live gateways --

class _Fake(BaseHTTPRequestHandler):
    """A model server: answers who it is; `long` prompts hit its context limit."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._reply(200, {"status": "ok"})
        if self.path == "/slots":
            return self._reply(200, [{"id": 0, "is_processing": getattr(self.server, "busy", False)}])
        self._reply(200, {"who": self.server.label, "path": self.path})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("long") and self.server.label == "rtx":
            return self._reply(400, {"error": {
                "message": "the request exceeds the available context size, try increasing it"}})
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for i in range(3):
                self.wfile.write(f"data: {self.server.label} {i}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.02)
            self.close_connection = True
            return
        self._reply(200, {"who": self.server.label, "model": body.get("model")})


def _serve(handler_or_httpd, label=None):
    srv = handler_or_httpd if isinstance(handler_or_httpd, ThreadingHTTPServer) \
        else ThreadingHTTPServer(("127.0.0.1", 0), handler_or_httpd)
    srv.daemon_threads = True
    srv.label = label
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    return srv


def _rec(name, port, vision=False, group=""):
    cmd = ["llama-server", "--ctx-size", "8192"] + (["--mmproj", "m"] if vision else [])
    return {"name": name, "pid": os.getpid(), "port": port, "started_at": 1.7e9,
            "model_path": f"/m/{name}.gguf", "log_file": "", "cmd": cmd,
            "backend": "llama", "env": {}, "group": group}


def _node(tmp, name, priority, records, registry_url=None, serve=False, token=TOKEN):
    state = tmp / f"{name}.json"
    state.write_text(json.dumps(records))
    g = gw.Gateway(gw.LocalModels(state), Cluster(name, priority, None, registry_url, token, serve))
    httpd = gw.make_server(0, "127.0.0.1", g)
    g.cluster = dataclasses.replace(g.cluster, node_advertise=f"http://127.0.0.1:{g.port}")
    _serve(httpd)
    return g, httpd


@pytest.fixture
def cluster(tmp_path):
    rtx_q = _serve(_Fake, "rtx")
    orin_q = _serve(_Fake, "orin")
    orin_ocr = _serve(_Fake, "orin-ocr")
    lab, lab_srv = _node(tmp_path, "lab", 5, [], serve=True)
    url = f"http://127.0.0.1:{lab.port}"
    rtx, rtx_srv = _node(tmp_path, "rtx", 0,
                         [_rec("quyet", rtx_q.server_address[1], vision=True),
                          _rec("gemma-q8", rtx_q.server_address[1], group="gemma")],
                         registry_url=url)
    orin, orin_srv = _node(tmp_path, "orin", 1,
                           [_rec("quyet", orin_q.server_address[1]),
                            _rec("glm-ocr", orin_ocr.server_address[1]),
                            _rec("gemma-q4", orin_q.server_address[1], group="gemma")],
                           registry_url=url)
    for _ in range(2):
        for g in (lab, rtx, orin):
            g.heartbeat_once()
    yield {"lab": lab, "rtx": rtx, "orin": orin, "rtx_q": rtx_q, "orin_q": orin_q,
           "tmp": tmp_path}
    for s in (rtx_q, orin_q, orin_ocr, lab_srv, rtx_srv, orin_srv):
        s.shutdown()


def _call(g, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", g.port, timeout=5)
    conn.request(method, path, body=None if body is None else json.dumps(body),
                 headers={"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw) if raw else None


def test_models_cover_the_cluster(cluster):
    status, out = _call(cluster["orin"], "GET", "/v1/models")
    by_id = {m["id"]: m["llmctl"] for m in out["data"]}
    assert set(by_id) == {"quyet", "glm-ocr", "gemma-q8", "gemma-q4", "gemma"}
    assert by_id["gemma"]["members"] == ["gemma-q4", "gemma-q8"]
    assert [(n["node"], n["model"]) for n in by_id["gemma"]["nodes"]] == \
        [("rtx", "gemma-q8"), ("orin", "gemma-q4")]
    q = by_id["quyet"]
    assert q["node"] == "rtx" and q["local"] is True          # here too, but rtx wins
    assert [n["node"] for n in q["nodes"]] == ["rtx", "orin"]
    status, out = _call(cluster["rtx"], "GET", "/v1/models")
    ocr = next(m["llmctl"] for m in out["data"] if m["id"] == "glm-ocr")
    assert ocr["node"] == "orin" and ocr["local"] is False
    # The registry runs no models but routes like any node.
    status, out = _call(cluster["lab"], "GET", "/v1/models")
    assert {m["id"] for m in out["data"]} >= {"quyet", "glm-ocr", "gemma"}


def test_routes_by_priority_pin_and_remote(cluster):
    orin, rtx, lab = cluster["orin"], cluster["rtx"], cluster["lab"]
    assert _call(orin, "POST", "/v1/chat/completions", {"model": "quyet"})[1]["who"] == "rtx"
    out = _call(orin, "POST", "/v1/chat/completions", {"model": "quyet@orin"})[1]
    assert out == {"who": "orin", "model": "quyet"}                 # pin stripped
    assert _call(rtx, "POST", "/v1/chat/completions", {"model": "glm"})[1]["who"] == "orin-ocr"
    assert _call(lab, "POST", "/v1/chat/completions", {"model": "quyet"})[1]["who"] == "rtx"
    assert _call(rtx, "GET", "/m/glm-ocr/props")[1] == {"who": "orin-ocr", "path": "/props"}
    assert _call(rtx, "GET", "/m/quyet@orin/props")[1]["who"] == "orin"


def test_streams_across_a_hop(cluster):
    conn = http.client.HTTPConnection("127.0.0.1", cluster["rtx"].port, timeout=5)
    conn.request("POST", "/v1/chat/completions",
                 body=json.dumps({"model": "glm-ocr", "stream": True}),
                 headers={"Content-Type": "application/json"})
    data = conn.getresponse().read()
    assert data == b"".join(f"data: orin-ocr {i}\n\n".encode() for i in range(3))


def test_failover_on_context_and_down(cluster):
    orin = cluster["orin"]
    # rtx refuses the long prompt; orin's own copy takes it.
    assert _call(orin, "POST", "/v1/chat/completions",
                 {"model": "quyet", "long": True})[1]["who"] == "orin"
    # rtx's model server dies: its gateway says 502 and orin falls back.
    cluster["rtx_q"].shutdown()
    cluster["rtx_q"].server_close()
    assert _call(orin, "POST", "/v1/chat/completions", {"model": "quyet"})[1]["who"] == "orin"


def test_images_go_where_vision_is(cluster):
    img = {"model": "quyet", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]}
    assert _call(cluster["orin"], "POST", "/v1/chat/completions", img)[1]["who"] == "rtx"
    status, out = _call(cluster["orin"], "POST", "/v1/chat/completions",
                        {**img, "model": "quyet@orin"})
    assert status == 400 and out["error"]["code"] == "vision_unavailable"


def test_hops_need_the_token(cluster):
    rtx = cluster["rtx"]
    status, out = _call(rtx, "POST", "/v1/chat/completions", {"model": "quyet"},
                        headers={cl.HOP_HEADER: "evil", cl.TOKEN_HEADER: "nope"})
    assert status == 401
    status, _ = _call(cluster["lab"], "GET", "/registry/v1/nodes")
    assert status == 401
    status, out = _call(cluster["lab"], "GET", "/registry/v1/nodes",
                        headers={cl.TOKEN_HEADER: TOKEN})
    assert status == 200 and [n["node"] for n in out["nodes"]] == ["rtx", "orin", "lab"]
    # A hop is only routed locally: rtx doesn't pass glm-ocr on.
    status, out = _call(rtx, "POST", "/v1/chat/completions", {"model": "glm-ocr"},
                        headers={cl.HOP_HEADER: "orin", cl.TOKEN_HEADER: TOKEN})
    assert status == 404


def test_wrong_token_and_goodbye(cluster, tmp_path):
    lab_url = f"http://127.0.0.1:{cluster['lab'].port}"
    intruder, srv = _node(tmp_path, "intruder", 0, [], registry_url=lab_url, token="guess")
    intruder.heartbeat_once()
    assert "token" in intruder.view.error and intruder.view.nodes() == []
    srv.shutdown()
    status, out = _call(cluster["rtx"], "GET", "/cluster/v1/status")
    assert out["registry_ok"] and {n["node"] for n in out["nodes"]} == {"orin", "lab"}
    cluster["orin"].goodbye()
    cluster["rtx"].heartbeat_once()
    status, out = _call(cluster["rtx"], "GET", "/v1/models")
    assert {m["id"] for m in out["data"]} == {"quyet", "gemma-q8"}


def test_failover_when_a_remote_model_is_gone(cluster):
    # rtx stopped its quyet since its last heartbeat: orin still lists it there.
    rtx = cluster["rtx"]
    rtx.local.state_file.write_text("[]")
    os.utime(rtx.local.state_file, (time.time() + 5, time.time() + 5))
    assert _call(cluster["orin"], "POST", "/v1/chat/completions",
                 {"model": "quyet"})[1]["who"] == "orin"


def test_registry_sees_a_goodbye_at_once(cluster):
    cluster["orin"].goodbye()
    status, out = _call(cluster["lab"], "GET", "/v1/models")   # no heartbeat in between
    q = next(m for m in out["data"] if m["id"] == "quyet")
    assert [n["node"] for n in q["llmctl"]["nodes"]] == ["rtx"]


def test_group_routes_each_member_by_its_own_name(cluster):
    orin = cluster["orin"]
    out = _call(orin, "POST", "/v1/chat/completions", {"model": "gemma"})[1]
    assert out == {"who": "rtx", "model": "gemma-q8"}
    out = _call(orin, "POST", "/v1/chat/completions", {"model": "gemma@orin"})[1]
    assert out == {"who": "orin", "model": "gemma-q4"}
    # rtx's q8 refuses the long prompt; orin's q4 gets it under its own name.
    out = _call(orin, "POST", "/v1/chat/completions", {"model": "gemma", "long": True})[1]
    assert out == {"who": "orin", "model": "gemma-q4"}
    assert _call(cluster["rtx"], "GET", "/m/gemma/props")[1]["who"] == "rtx"


def _who(g, model, **headers):
    return _call(g, "POST", "/v1/chat/completions", {"model": model}, headers=headers)[1]["who"]


def test_spill_to_a_free_instance(cluster):
    lab, rtx, orin = cluster["lab"], cluster["rtx"], cluster["orin"]
    cluster["rtx_q"].busy = True
    assert _who(orin, "quyet") == "orin"          # rtx (remote) busy, own copy free
    assert _who(rtx, "quyet") == "orin"           # own copy busy, orin free
    assert _who(lab, "quyet") == "orin"           # the registry routes the same way
    assert _who(orin, "gemma") == "orin"          # groups spill too (q8 busy → q4)
    cluster["orin_q"].busy = True                 # everyone busy: queue on priority
    assert _who(orin, "quyet") == "rtx"
    assert _who(rtx, "quyet") == "rtx"


def test_a_working_strata_is_busy_before_a_call_waits(tmp_path):
    """It has a queue counter too, but that is 0 until a second call is already
    waiting: the slots say it is working."""
    srv = _serve(_Fake, "ws")
    rec = _rec("qwen", srv.server_address[1]) | {"backend": "strata"}
    state = tmp_path / "ws.json"
    state.write_text(json.dumps([rec]))
    local = gw.LocalModels(state)
    assert not local.busy("qwen")
    srv.busy = True
    assert local.busy("qwen")
    srv.shutdown()


def test_no_spill_to_a_far_slower_copy(cluster, monkeypatch):
    lab, rtx, orin = cluster["lab"], cluster["rtx"], cluster["orin"]
    secs = {"rtx": 3.0, "orin": 15.0}
    monkeypatch.setattr(cl, "eval_speed", lambda i: secs.get(i.node))
    cluster["rtx_q"].busy = True
    assert _who(rtx, "quyet") == "rtx"            # own copy busy, orin 5x slower: queue
    assert _who(orin, "quyet") == "rtx"           # rtx (remote) busy: queue there too
    assert _who(lab, "quyet") == "rtx"
    secs["orin"] = 5.0                            # under 2x slower: spill as before
    assert _who(rtx, "quyet") == "orin"
    secs["orin"] = 15.0
    cluster["rtx_q"].busy = False                 # the fast one free: it takes it
    assert _who(orin, "quyet") == "rtx"


def test_spill_off_and_busy_reply(cluster):
    rtx, orin = cluster["rtx"], cluster["orin"]
    cluster["rtx_q"].busy = True
    orin.spill = False
    assert _who(orin, "quyet") == "rtx"           # strict priority
    status, out = _call(rtx, "POST", "/v1/chat/completions", {"model": "quyet"},
                        headers={cl.HOP_HEADER: "orin", cl.TOKEN_HEADER: TOKEN,
                                 cl.SPILL_HEADER: "1"})
    assert status == 503 and out["error"]["code"] == "busy"
    # Without the spill header a hop queues as before.
    assert _who(rtx, "quyet", **{cl.HOP_HEADER: "orin", cl.TOKEN_HEADER: TOKEN}) == "rtx"


def test_schema_requests_route_and_errors_keep_the_connection(cluster):
    orin = cluster["orin"]
    schema = {"type": "json_schema", "json_schema": {"name": "r", "schema": {
        "type": "object", "properties": {"images": {"type": {"x": 1}},
                                         "t": {"type": ["string", "null"]}}}}}
    conn = http.client.HTTPConnection("127.0.0.1", orin.port, timeout=5)
    for model, expect in (("nope", 404), ("glm-ocr", 200), ("glm-ocr", 200)):
        conn.request("POST", "/v1/chat/completions", headers={"Content-Type": "application/json"},
                     body=json.dumps({"model": model, "response_format": schema,
                                      "messages": [{"role": "user", "content": "x" * 3000}]}))
        resp = conn.getresponse()
        resp.read()
        assert resp.status == expect
    conn.close()


def test_unexpected_errors_answer_500(cluster, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(gw, "pick", boom)
    status, out = _call(cluster["orin"], "POST", "/v1/chat/completions", {"model": "glm-ocr"})
    assert status == 500 and out["error"]["code"] == "gateway_error" and "kaboom" in out["error"]["message"]


def test_a_node_it_cannot_reach_is_called_through_the_registry(cluster, monkeypatch, capsys):
    url = f"http://127.0.0.1:{cluster['lab'].port}"
    laptop, laptop_srv = _node(cluster["tmp"], "laptop", 5, [], registry_url=url)
    try:
        laptop.heartbeat_once()
        # Away from home: the LAN addresses of rtx and orin don't answer.
        monkeypatch.setattr(gw, "_answers_as", lambda u, node, timeout=1.0: node == "lab")
        laptop.probe_nodes()
        assert "orin at" in capsys.readouterr().out
        status, out = _call(laptop, "POST", "/v1/chat/completions", {"model": "glm-ocr"})
        assert status == 200 and out["who"] == "orin-ocr"
        assert _call(laptop, "GET", "/m/quyet@orin/props")[1]["who"] == "orin"
        # Back home: direct again.
        monkeypatch.setattr(gw, "_answers_as", lambda u, node, timeout=1.0: True)
        laptop.probe_nodes()
        assert all(laptop._direct.values())
    finally:
        laptop_srv.shutdown()


def test_the_registry_finds_a_laptop_away_from_home(cluster, monkeypatch, capsys):
    """It reports a LAN address nobody here reaches, and one that works
    (Tailscale's); its copy of quyet is tried only while it answers."""
    lab, q = cluster["lab"], _serve(_Fake, "laptop")
    laptop, srv = _node(cluster["tmp"], "laptop", -1, [_rec("quyet", q.server_address[1]),
                                                       _rec("own", q.server_address[1])],
                        registry_url=f"http://127.0.0.1:{lab.port}")
    works, dead = f"http://127.0.0.1:{laptop.port}", "http://127.0.0.1:1"
    payload = {**laptop.heartbeat_payload(), "advertise": None, "lan": dead,
               "addresses": [dead, works]}

    def beat():
        assert lab.table.heartbeat(payload, "172.20.0.45", proxied=True)[0] == 200
        lab.probe_table()

    def ask(model):
        return _call(lab, "POST", "/v1/chat/completions", {"model": model})
    tried = []
    connect = http.client.HTTPConnection.connect
    monkeypatch.setattr(http.client.HTTPConnection, "connect",
                        lambda self: (tried.append(self.port), connect(self))[1])
    try:
        beat()
        assert f"laptop answers at {works}" in capsys.readouterr().out
        assert ask("quyet")[1]["who"] == "laptop"
        # Asleep, or its Tailscale is off, while heartbeats still land.
        payload["addresses"] = [dead]
        beat()
        assert "laptop does not answer at" in capsys.readouterr().out
        tried.clear()
        assert ask("quyet")[1]["who"] == "rtx" and 1 not in tried
        # Its only copy is still tried, and the error says where.
        status, out = ask("own")
        assert status == 502 and "laptop" in out["error"]["message"] and 1 in tried
        # The other nodes hear of it, and one that reaches it itself may call it.
        orin = cluster["orin"]
        orin.heartbeat_once()
        c = next(i for i in orin.instances() if i.id == "quyet" and i.node == "laptop")
        rtx = next(i for i in orin.instances() if i.id == "quyet" and i.node == "rtx")
        assert not c.reachable and orin.without_unreachable([c, rtx]) == [rtx]
        orin._direct = {dead: True}
        assert orin.without_unreachable([c, rtx]) == [c, rtx]
        payload["addresses"] = [dead, works]
        beat()
        assert ask("quyet")[1]["who"] == "laptop"
    finally:
        srv.shutdown(); q.shutdown()


class _Recorder(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        type(self).seen.append((self.path, dict(self.headers)))
        body = b'{"who": "registry"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_relayed_calls_carry_the_key_not_the_token(tmp_path):
    from llm_runner import config as config_mod
    rec = _serve(_Recorder)
    registry = f"http://127.0.0.1:{rec.server_address[1]}/llmctl"
    (tmp_path / "laptop.json").write_text("[]")
    laptop = gw.Gateway(gw.LocalModels(tmp_path / "laptop.json"),
                        Cluster("laptop", 5, None, registry, TOKEN, False))
    srv = _serve(gw.make_server(0, "127.0.0.1", laptop))
    laptop.view.update({"nodes": [{"node": "orin", "url": "http://127.0.0.1:1", "priority": 1,
                                   "models": [{"id": "glm-ocr", "llmctl": {"status": "ready"}}]}]})
    laptop.probe_nodes()                                  # port 1: refused
    try:
        config_mod.update(gateway_upstream_key="llmctl-k")
        status, out = _call(laptop, "POST", "/v1/chat/completions", {"model": "glm-ocr"},
                            headers={"Authorization": "Bearer unused"})
        assert status == 200 and out == {"who": "registry"}
        path, headers = _Recorder.seen[-1]
        assert path == "/llmctl/v1/chat/completions"
        assert headers["Authorization"] == "Bearer llmctl-k"   # the client's is replaced
        assert "X-Llmctl-Hop" not in headers and "X-Llmctl-Token" not in headers
        # No key set: the client's own goes through.
        config_mod.update(gateway_upstream_key=None)
        _call(laptop, "POST", "/v1/chat/completions", {"model": "glm-ocr"},
              headers={"Authorization": "Bearer mine"})
        assert _Recorder.seen[-1][1]["Authorization"] == "Bearer mine"
    finally:
        rec.shutdown(); srv.shutdown()


def test_a_client_leaving_cancels_across_nodes_and_does_not_fail_over(tmp_path):
    asked, hung_up = threading.Event(), threading.Event()
    fell_over = threading.Event()

    class Silent(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            asked.set()
            try:
                self.connection.settimeout(10)
                while self.connection.recv(65536):
                    pass
            except OSError:
                pass
            hung_up.set()
            self.close_connection = True

    class Other(_Fake):
        def do_POST(self):
            fell_over.set()
            super().do_POST()

    silent, other = _serve(Silent, "rtx"), _serve(Other, "orin")
    lab, lab_srv = _node(tmp_path, "lab", 5, [], serve=True)
    url = f"http://127.0.0.1:{lab.port}"
    rtx, rtx_srv = _node(tmp_path, "rtx", 0, [_rec("quyet", silent.server_address[1])],
                         registry_url=url)
    orin, orin_srv = _node(tmp_path, "orin", 1, [_rec("quyet", other.server_address[1])],
                           registry_url=url)
    try:
        for _ in range(2):
            for g in (lab, rtx, orin):
                g.heartbeat_once()
        body = json.dumps({"model": "quyet", "stream": True}).encode()
        # Through orin's gateway, to rtx's model: the better copy.
        client = socket.create_connection(("127.0.0.1", orin.port), timeout=5)
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                       b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                       % (len(body), body))
        assert asked.wait(3)
        client.close()
        assert hung_up.wait(3)
        time.sleep(0.5)
        assert not fell_over.is_set()
    finally:
        for s in (silent, other, lab_srv, rtx_srv, orin_srv):
            s.shutdown()
