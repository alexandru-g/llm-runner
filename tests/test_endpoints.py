"""Decision and OCR endpoints start, stop and move with their model."""
from __future__ import annotations

import http.client
import json
import threading

import pytest
from click.testing import CliRunner

from llm_runner import backends, cli, registry
from llm_runner import config as config_mod
from llm_runner import gateway as gw
from llm_runner import labels as labels_mod
from llm_runner import process as proc

from test_apply import _write, host  # noqa: F401  (fixture)
from test_gateway import _Upstream, _record, _serve


def _cli(*args):
    return CliRunner().invoke(cli.cli, list(args))


@pytest.fixture
def models(host, monkeypatch):  # noqa: F811
    """An OCR checkpoint and a decision GGUF, and both proxies installed."""
    d = registry.MODELS_DIR / "granite-docling-v2-2b"
    d.mkdir()
    (d / "config.json").write_text('{"architectures": ["GraniteDoclingForConditionalGeneration"]}')
    (d / "model.safetensors").write_bytes(b"")
    d = registry.MODELS_DIR / "h2o-lightning-4b"
    d.mkdir()
    (d / "h2o-lightning-4b-q8_0.gguf").write_bytes(b"GGUF")
    real, real_decision = backends.find, backends.is_decision_model
    monkeypatch.setattr(backends, "find", lambda b: f"/usr/bin/{backends.PROXIES[b].command}"
                        if b in backends.PROXIES else real(b))
    monkeypatch.setattr(backends, "is_decision_model",
                        lambda p: "h2o" in p.name or real_decision(p))
    monkeypatch.setattr(cli, "_endpoint_profile", lambda kind, binary, rec: f"a-{kind}-profile")
    return host


def _run(*args):
    r = _cli("run", *args, "--no-menu")
    assert r.exit_code == 0, r.output
    return r


def _running():
    return {p.name: p for p in proc.list_running()}


OCR_NAME = "granite-docling-v2-2b"


def test_run_starts_the_ocr_endpoint(models):
    r = _run(OCR_NAME, "--port", "8101", "--group", "docs", "--owner", "helpdesk")
    up = _running()
    assert set(up) == {OCR_NAME, f"{OCR_NAME}.ocr"}
    ep = up[f"{OCR_NAME}.ocr"]
    assert (ep.backend, ep.group, ep.owner, ep.port) == ("ocr", "docs.ocr", "helpdesk", 8090)
    assert ep.cmd[:2] == ["/usr/bin/ocr-proxy", "serve"]
    assert ep.cmd[ep.cmd.index("--backend") + 1] == config_mod.local_url(8101)
    assert ep.cmd[ep.cmd.index("--profile") + 1] == "a-ocr-profile"
    assert "--cache" not in ep.cmd
    assert "/v1/ocr" in r.output and "llmctl ocr spec" in r.output
    assert labels_mod.of_launch(ep.name, ep.backend, ep.model_path, ep.cmd) == ["ocr"]


def test_run_json_names_the_endpoint(models):
    r = CliRunner().invoke(cli.cli, ["run", OCR_NAME, "--port", "8101", "--no-menu", "--json"])
    assert json.loads(r.stdout)["endpoint"] == {
        "name": f"{OCR_NAME}.ocr", "port": 8090, "backend": "ocr", "path": "/v1/ocr",
                               "call_as": "granite-docling-v2-2b.ocr"}
    r = CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--port", "8102", "--no-menu", "--json"])
    assert "endpoint" not in json.loads(r.stdout)


def test_run_starts_the_decision_endpoint(models):
    _run("h2o-lightning-4b-q8_0", "--port", "8101", "--n-parallel", "4")
    ep = _running()["h2o-lightning-4b-q8_0.decide"]
    assert ep.backend == "decide" and ep.cmd[0] == "/usr/bin/systemone-proxy"
    assert ep.cmd[ep.cmd.index("--concurrency") + 1] == "4"
    assert ep.cmd[-2:] == ["--cache", "off"]


def test_no_proxy_is_remembered(models):
    _run(OCR_NAME, "--port", "8101", "--no-proxy")
    assert set(_running()) == {OCR_NAME}
    r = _cli("restart", OCR_NAME)
    assert r.exit_code == 0 and set(_running()) == {OCR_NAME}
    r = _cli("ocr", OCR_NAME, "--no-wait")          # by hand it still starts
    assert r.exit_code == 0 and f"{OCR_NAME}.ocr" in _running()


def test_other_models_get_none(models):
    _run("qwen3-v1", "--port", "8101")
    assert set(_running()) == {"qwen3-v1"}


def test_a_missing_proxy_or_profile_never_fails_the_model(models, monkeypatch):
    monkeypatch.setattr(cli, "_endpoint_profile", lambda *a: None)
    r = _run(OCR_NAME, "--port", "8101")
    assert "no OCR endpoint: ocr-proxy has no profile" in r.output
    monkeypatch.setattr(backends, "find", lambda b: None if b in backends.PROXIES else "/x")
    r = _cli("restart", OCR_NAME)
    assert r.exit_code == 0 and "no OCR endpoint: `ocr-proxy` not found" in r.output
    assert set(_running()) == {OCR_NAME}


def test_it_follows_stop_pause_resume_and_restart(models):
    _run(OCR_NAME, "--port", "8101")
    assert _cli("restart", OCR_NAME).exit_code == 0
    was = _running()[f"{OCR_NAME}.ocr"]
    assert set(_running()) == {OCR_NAME, f"{OCR_NAME}.ocr"}   # one endpoint, still

    r = _cli("pause")                               # the one model, and its endpoint
    assert r.exit_code == 0 and not _running()
    assert {s.name for s in proc.paused_list()} == {OCR_NAME, f"{OCR_NAME}.ocr"}
    r = _cli("resume")
    assert r.exit_code == 0, r.output
    back = _running()[f"{OCR_NAME}.ocr"]
    assert set(_running()) == {OCR_NAME, f"{OCR_NAME}.ocr"}
    assert back.port == was.port and back.cmd == was.cmd

    assert _cli("pause").exit_code == 0             # `run` brings a paused pair back too
    _run(OCR_NAME, "--port", "8101")
    assert _running()[f"{OCR_NAME}.ocr"].port == was.port and not proc.paused_list()

    r = _cli("restart", OCR_NAME, "--port", "8105")           # a move takes it along
    assert r.exit_code == 0, r.output
    ep = _running()[f"{OCR_NAME}.ocr"]
    assert ep.cmd[ep.cmd.index("--backend") + 1] == config_mod.local_url(8105)
    assert ep.port == was.port

    assert _cli("stop").exit_code == 0 and not _running()
    assert not proc.autostart_list()


def test_starting_it_again_is_fine_and_options_move_it(models):
    _run("h2o-lightning-4b-q8_0", "--port", "8101")
    name = "h2o-lightning-4b-q8_0.decide"
    was = _running()[name]
    # Scripts from before `run` started it: the same command, no error.
    r = _cli("decide", "start", "h2o-lightning-4b-q8_0", "--no-wait")
    assert r.exit_code == 0 and "already running" in r.output
    assert _running()[name].pid == was.pid
    r = _cli("decide", "start", "h2o-lightning-4b-q8_0", "--no-wait", "--port", "8195",
             "--cache", "request")
    assert r.exit_code == 0, r.output
    now = _running()[name]
    assert now.port == 8195 and now.cmd[-2:] == ["--cache", "request"]
    assert now.cmd[now.cmd.index("--profile") + 1] == "a-decide-profile"


def test_ports_of_endpoints_still_waiting_are_taken(models):
    # An endpoint doesn't listen until its model is up (`_port_in_use` is
    # False for all of these): on orin two once took 8090.
    _run(OCR_NAME, "--port", "8101")
    _run("h2o-lightning-4b-q8_0", "--port", "8102")
    _run("qwen3-v1")
    _run("qwen3-v2")
    ports = [p.port for p in proc.list_running()]
    assert sorted(ports) == [8080, 8081, 8090, 8091, 8101, 8102]
    r = _cli("ocr", OCR_NAME, "--port", "8091", "--no-wait")
    assert r.exit_code != 0 and "in use (by h2o-lightning-4b-q8_0.decide)" in r.output


def test_ocr_needs_an_engine_it_knows(models):
    r = _cli("ocr", "nope")
    assert r.exit_code != 0 and "No running model matches" in r.output
    r = _cli("ocr", "start")
    assert r.exit_code != 0 and "No running OCR model" in r.output


# ------------------------------------------------------- serving files --

def _apply(path):
    r = CliRunner().invoke(cli.cli, ["apply", str(path), "--no-wait", "--json"])
    assert r.exit_code == 0, r.output
    return [(a["name"], a["action"]) for a in json.loads(r.stdout)["actions"]]


def test_serving_file_pins_the_ocr_endpoint(models, tmp_path):
    text = (f"models:\n  scans:\n    model: {OCR_NAME}\n    port: 8101\n"
            "    ocr:\n      port: 8193\n      concurrency: 2\n")
    f = _write(tmp_path, "s.yaml", text)
    assert _apply(f) == [("scans", "start"), ("scans.ocr", "start")]
    ep = _running()["scans.ocr"]
    assert ep.port == 8193 and ep.cmd[ep.cmd.index("--concurrency") + 1] == "2"
    assert _apply(f) == [("scans", "unchanged"), ("scans.ocr", "unchanged")]
    f = _write(tmp_path, "s.yaml", text.replace("concurrency: 2", "concurrency: 3"))
    assert _apply(f) == [("scans", "unchanged"), ("scans.ocr", "restart")]


def test_serving_file_without_the_key(models, tmp_path):
    f = _write(tmp_path, "s.yaml", f"models:\n  scans:\n    model: {OCR_NAME}\n    port: 8101\n")
    assert _apply(f) == [("scans", "start")]
    assert set(_running()) == {"scans", "scans.ocr"}          # `run` still starts it
    assert _apply(f) == [("scans", "unchanged")]
    f = _write(tmp_path, "s.yaml", f.read_text() + "    proxy: false\n")
    assert _cli("stop", "scans").exit_code == 0
    assert _apply(f) == [("scans", "start")] and set(_running()) == {"scans"}


# ------------------------------------------------------------- gateway --

class _Any(_Upstream):
    """Takes a form as well as JSON."""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self._reply(200, {"who": self.server.label})


@pytest.fixture
def routed(tmp_path):
    chat, scans, decide = (_serve(_Any, n) for n in ("chat", "ocr", "decide"))
    state = tmp_path / "running.json"
    ocr = _record("unlimited-ocr-2-q8_0.ocr", scans.server_address[1], backend="ocr",
                  cmd=("ocr-proxy", "serve", "--backend", "http://127.0.0.1:1"))
    state.write_text(json.dumps([
        _record("unlimited-ocr-2-q8_0", chat.server_address[1], cmd=("llama-server", "--mmproj", "x")),
        {**ocr, "group": "unlimited-ocr-2.ocr"},
        _record("quyet.decide", decide.server_address[1], backend="decide")]))
    httpd = gw.make_server(0, "127.0.0.1", gw.Gateway(gw.LocalModels(state)))
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    yield httpd.server_address[1]
    for s in (chat, scans, decide, httpd):
        s.shutdown()


def _call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    conn.request(method, path, body=data,
                 headers={"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    out = resp.status, json.loads(resp.read())
    conn.close()
    return out


@pytest.mark.parametrize("model", [None, "ocr", "unlimited-ocr-2-q8_0", "unlimited-ocr-2.ocr",
                                   "unlimited-ocr-2-q8_0.ocr", "unlimited"])
def test_v1_ocr_reaches_the_ocr_endpoint(routed, model):
    body = {"documents": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}
    status, out = _call(routed, "POST", "/v1/ocr", {**body, **({"model": model} if model else {})})
    assert status == 200 and out["who"] == "ocr"


def test_v1_ocr_by_form_field_and_header(routed):
    form = (b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\n%s\r\n'
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n'
            b"Content-Type: application/pdf\r\n\r\n%%PDF\r\n--b--\r\n")
    ctype = {"Content-Type": "multipart/form-data; boundary=b"}
    status, out = _call(routed, "POST", "/v1/ocr", form % b"ocr", ctype)
    assert status == 200 and out["who"] == "ocr"
    status, out = _call(routed, "POST", "/v1/ocr", form % b"nope", ctype)
    assert status == 404 and out["error"]["code"] == "model_not_found"
    status, out = _call(routed, "POST", "/v1/ocr", form % b"nope", {**ctype, "X-Model": "ocr"})
    assert status == 200 and out["who"] == "ocr"


def test_the_kinds_stay_apart(routed):
    status, out = _call(routed, "POST", "/v1/chat/completions", {"messages": []})
    assert out["who"] == "chat"                     # the one chat model, unnamed
    assert _call(routed, "GET", "/v1/spec")[1]["who"] == "decide"
    assert _call(routed, "GET", "/v1/ocr/spec")[1]["who"] == "ocr"
    status, out = _call(routed, "POST", "/v1/ocr", {"model": "quyet"})
    assert status == 404 and "OCR endpoint" in out["error"]["message"]
    ids = {m["id"]: m["llmctl"] for m in _call(routed, "GET", "/v1/models")[1]["data"]}
    ep = ids["unlimited-ocr-2-q8_0.ocr"]
    assert ep["api"] == "ocr" and ep["labels"] == ["ocr"] and ep["decision"] is False


# --------------------------------------------------------------- misc --

def test_recorded_commands_follow_the_bind_host_and_the_install(monkeypatch):
    cmd = ["/old/ocr-proxy", "serve", "--backend", "http://127.0.0.1:8084", "--host", "0.0.0.0",
           "--port", "8090", "--profile", "glm-ocr"]
    monkeypatch.setattr(backends, "find_proxy", lambda b: "/new/ocr-proxy")
    out = backends.with_bind_host(cmd, backends.OCR, "10.0.0.5")
    assert out[0] == "/new/ocr-proxy"
    assert out[out.index("--host") + 1] == "10.0.0.5"
    assert out[out.index("--backend") + 1] == "http://10.0.0.5:8084"
    monkeypatch.setattr(backends, "find_proxy", lambda b: None)
    assert backends.with_bind_host(cmd, backends.OCR, "10.0.0.5")[0] == "/old/ocr-proxy"
