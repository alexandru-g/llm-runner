"""What a bare name can rely on (1.22): routing limits in /v1/models, the
X-Llmctl-* headers naming the copy that answered, shared context pools, and
the engines' "context ran out" errors as 400 context_exceeded."""
from __future__ import annotations

import http.client
import json
import threading
import time

import pytest

from llm_runner import gateway as gw
from llm_runner.cluster import (OPENAI, SYSTEMONE, Instance, limits, rewrite_context_body,
                                rewrite_context_events, routing_maps)

from test_gateway import _record, _serve, _Upstream


def _inst(id_, node="orin", prio=1, status="ready", api=OPENAI, group="inkling", labels=("chat",),
          ctx=131072, req=None, parallel=4, shared=True, vision=True, dedicated=False):
    return Instance(id=id_, node=node, priority=prio, local=False,
                    info={"api": api, "status": status, "group": group, "labels": list(labels),
                          "context": ctx, "request_context": req or ctx, "parallel": parallel,
                          "context_shared": shared, "vision": vision, "dedicated": dedicated})


ORIN = _inst("inkling-q4")
A1 = _inst("inkling-q4", node="ws", prio=0, ctx=32768, parallel=1, shared=False, dedicated=True)
SMALL = _inst("qwen-4b", node="ws", prio=0, group="qwen", ctx=8192, parallel=2, vision=False)


def test_limits_cover_the_copies_a_name_may_reach():
    assert limits([ORIN, SMALL]) == {"context": 8192, "vision": True, "ready": True,
                                     "slots": 6, "context_shared": True}
    down = _inst("x", status="down", ctx=4096)
    assert limits([ORIN, down])["context"] == 131072          # ready ones only, while any are
    assert limits([down]) == {"context": 4096, "vision": True, "ready": False, "slots": None,
                              "context_shared": True}


def test_groups_and_labels_leave_dedicated_copies_out():
    maps = routing_maps([A1, ORIN, SMALL])
    assert maps["labels"]["chat"]["context"] == 8192
    assert maps["labels"]["chat"]["models"] == ["qwen-4b", "inkling-q4"]
    assert maps["groups"]["inkling"] == {"context": 131072, "vision": True, "ready": True,
                                         "slots": 4, "context_shared": True, "api": OPENAI,
                                         "models": ["inkling-q4"]}
    assert maps["groups"]["qwen"]["models"] == ["qwen-4b"]           # single-member group too


def test_capability_labels_and_preferences_follow_pick():
    ocr = _inst("glm-ocr", group="glm", labels=("vision", "ocr"), ctx=32768, parallel=4)
    ink = _inst("inkling-q4", labels=("chat", "vision"))
    maps = routing_maps([ocr, ink], prefer={"chat": ["inkling"]})
    assert maps["labels"]["vision"]["models"] == ["inkling-q4"]    # chat models first, only
    assert maps["labels"]["ocr"]["models"] == ["glm-ocr"]
    pref = routing_maps([SMALL, ORIN], prefer={"chat": ["inkling"]})["labels"]["chat"]
    assert pref["models"] == ["inkling-q4", "qwen-4b"]


def test_a_name_on_several_apis_has_by_api():
    llama = _inst("h2o", group="decider", labels=("decide",), ctx=32768)
    proxy = _inst("h2o.decide", api=SYSTEMONE, group="decider.decide", labels=("decide",),
                  ctx=None, parallel=None, shared=False, vision=False)
    d = routing_maps([llama, proxy])["labels"]["decide"]
    assert d["api"] == OPENAI and set(d["by_api"]) == {OPENAI, SYSTEMONE}
    assert d["by_api"][SYSTEMONE]["models"] == ["h2o.decide"]


def test_context_errors_become_context_exceeded():
    too_long = (b'{"error":{"code":400,"message":"request (40006 tokens) exceeds the available '
                b'context size (32768 tokens), try increasing it","type":"exceed_context_size_'
                b'error","n_prompt_tokens":40006,"n_ctx":32768}}')
    e = json.loads(rewrite_context_body(400, too_long, None))["error"]
    assert (e["code"], e["n_ctx"], e["n_prompt_tokens"]) == ("context_exceeded", 32768, 40006)
    full = b'{"error":{"code":500,"message":"Context size has been exceeded.","type":"server_error"}}'
    e = json.loads(rewrite_context_body(500, full, 131072))["error"]
    assert (e["code"], e["n_ctx"], e["type"]) == ("context_exceeded", 131072,
                                                  "invalid_request_error")
    assert rewrite_context_body(500, b'{"error":{"message":"Compute error."}}', 1) is None
    sse = b'data: {"choices":[]}\n\ndata: {"error":{"message":"Context size has been exceeded."}}\n\n'
    out = rewrite_context_events(sse, 4096)
    assert out.startswith(b'data: {"choices":[]}\n\n') and b'"context_exceeded"' in out


# ------------------------------------------------------------- end to end --

FULL = {"error": {"code": 500, "message": "Context size has been exceeded.",
                  "type": "server_error"}}


class _Engine(_Upstream):
    """A llama-server: /props, a context error on demand (plain or mid-stream)."""

    def do_GET(self):
        if self.path == "/props":
            return self._reply(200, {"total_slots": 4,
                                     "default_generation_settings": {"n_ctx": 131072}})
        return super().do_GET()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("messages") == "too long":
            return self._reply(400, {"error": {
                "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 140000,
                "n_ctx": 131072, "message": "request (140000 tokens) exceeds the available "
                                            "context size (131072 tokens), try increasing it"}})
        if body.get("messages") == "fills up":
            if not body.get("stream"):
                return self._reply(500, FULL)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            self.wfile.write(b"data: " + json.dumps(FULL).encode() + b"\n\n")
            self.close_connection = True
            return
        self._reply(200, {"ok": True})


@pytest.fixture
def node(tmp_path):
    eng = _serve(_Engine, "inkling")
    state = tmp_path / "running.json"
    state.write_text(json.dumps([_record("inkling-q4", eng.server_address[1],
                                         cmd=("llama-server", "--ctx-size", "131072"))]))
    g = gw.Gateway(gw.LocalModels(state))
    httpd = gw.make_server(0, "127.0.0.1", g)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    yield httpd.server_address[1], g
    httpd.shutdown()
    eng.shutdown()


def _post(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def _models(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/v1/models")
    return json.loads(conn.getresponse().read())


def test_props_give_the_real_slots_and_a_shared_pool(node):
    port, g = node
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:          # /props is asked in the background
        [m] = _models(port)["data"]
        if m["llmctl"]["parallel"] == 4:
            break
        time.sleep(0.05)
    out = _models(port)
    [m] = out["data"]
    assert m["llmctl"]["routing"] == {"context": 131072, "vision": False, "ready": True,
                                      "slots": 4, "context_shared": True}
    assert m["llmctl"]["nodes"][0]["context_shared"] is True
    assert m["llmctl"]["nodes"][0]["parallel"] == 4
    assert out["llmctl"]["groups"] == {}        # its folder is MODELS_DIR's: no group
    assert out["llmctl"]["labels"]["chat"]["models"] == ["inkling-q4"]


def test_responses_name_the_copy_that_answered(node):
    port, g = node
    status, headers, _ = _post(port, {"model": "inkling-q4", "messages": []})
    assert status == 200
    assert headers["X-Llmctl-Node"] == g.node and headers["X-Llmctl-Model"] == "inkling-q4"
    assert headers["X-Llmctl-Context"] == "131072"


def test_context_errors_reach_the_client_as_context_exceeded(node):
    port, _ = node
    status, headers, body = _post(port, {"model": "inkling-q4", "messages": "too long"})
    e = json.loads(body)["error"]
    assert status == 400 and e["code"] == "context_exceeded"
    assert (e["n_ctx"], e["n_prompt_tokens"]) == (131072, 140000)
    assert headers["X-Llmctl-Model"] == "inkling-q4"
    status, _, body = _post(port, {"model": "inkling-q4", "messages": "fills up"})
    e = json.loads(body)["error"]
    assert status == 400 and e["code"] == "context_exceeded" and e["n_ctx"] == 131072
    status, _, body = _post(port, {"model": "inkling-q4", "messages": "fills up",
                                   "stream": True})
    assert status == 200 and b'"context_exceeded"' in body and b"hi" in body
