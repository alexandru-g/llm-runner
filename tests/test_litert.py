"""The litert backend: LiteRT-LM's .litertlm models, llmctl's wrapper around
`litert-lm serve` (litert_server.py, run here against a stand-in for the
litert_lm_cli package), discovery, `run` and the gateway's view."""
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from click.testing import CliRunner

from llm_runner import backends, cli, gateway as gw, process as proc, registry


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


# The kind of chat template a .litertlm keeps in its metadata (Qwen4's).
_TEMPLATE = (b"{%- if enable_thinking is defined %}<think>{%- endif %}"
             b"{%- if tools -%}<tools>{{ tools }}</tools><tool_call>{%- endif -%}")


def _litertlm(path: Path, vision: bool = True, template: bytes = _TEMPLATE) -> Path:
    """A file with a .litertlm header: the sections it lists, its template, padding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sections = [b"tf_lite_prefill_decode", b"tf_lite_embedder"]
    if vision:
        sections += [b"tf_lite_vision_encoder", b"tf_lite_vision_adapter"]
    path.write_bytes(b"LITERTLM\x00" + b"\x00".join(sections) + b"\x00" * 4096
                     + template + b"\x00" * 4096)
    return path


# ------------------------------------------------------------ discovery --

def test_a_litertlm_file_is_a_litert_model(tmp_path):
    q4 = _litertlm(tmp_path / "qwen4-35b-a3b-litert" / "qwen4-35b-a3b-litert-q4.litertlm")
    _litertlm(tmp_path / "text-only" / "small-lm.litertlm", vision=False)
    specs = registry.discover_models(tmp_path)
    spec = specs["qwen4-35b-a3b-litert-q4"]
    assert spec.backend == backends.LITERT and spec.model_path == q4
    assert spec.has_vision and spec.size == q4.stat().st_size
    assert not specs["small-lm"].has_vision
    assert backends.infer_backend(q4) == backends.LITERT


def test_vision_needs_the_litertlm_magic(tmp_path):
    fake = tmp_path / "x.litertlm"
    fake.write_bytes(b"GGUF tf_lite_vision_encoder")
    assert not backends.litert_has_vision(fake)
    assert not backends.litert_has_vision(tmp_path / "missing.litertlm")


def test_labels_come_from_the_files_template(tmp_path):
    from llm_runner import labels
    model = _litertlm(tmp_path / "q4.litertlm")
    plain = _litertlm(tmp_path / "plain.litertlm", vision=False, template=b"{{ messages }}")
    cmd = backends.build_litert_cmd("py", model, name="q4", port=1, ctx_size=8192)
    assert labels.of_launch("q4", backends.LITERT, str(model), cmd) == \
        ["chat", "vision", "reasoning", "tools"]
    assert labels.of_launch("plain", backends.LITERT, str(plain), cmd) == ["chat"]


def test_the_eval_reads_its_context_and_thinking(tmp_path):
    from llm_runner import speedtest as st
    from llm_runner.evals import runner
    model = _litertlm(tmp_path / "q4.litertlm")
    cmd = backends.build_litert_cmd("py", model, name="q4", port=1, ctx_size=131072,
                                    reasoning=False)
    rec = proc.RunningProcess(name="q4", pid=1, port=1, started_at=0, model_path=str(model),
                              log_file="/dev/null", cmd=cmd, backend=backends.LITERT)
    assert st.context_size(st.target_of(rec)) == 131072
    assert not runner._thinks(rec, ["chat", "reasoning"])
    rec.cmd = backends.build_litert_cmd("py", model, name="q4", port=1, ctx_size=8)
    assert runner._thinks(rec, ["chat", "reasoning"])


# ------------------------------------------------------------------ argv --

def test_litert_cmd(monkeypatch):
    monkeypatch.setattr(backends.shutil, "which", lambda exe: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(backends, "is_jetson", lambda: False)
    cmd = backends.build_litert_cmd("/venv/bin/python", Path("/m/q4.litertlm"), name="q4",
                                    port=8085, ctx_size=262144, host="127.0.0.1",
                                    reasoning=False, extra=["--vision-backend", "gpu"])
    assert cmd[:3] == ["/venv/bin/python", "-I", backends.litert_server_script()]
    assert Path(cmd[2]).name == "litert_server.py" and Path(cmd[2]).is_file()
    assert _arg(cmd, "--model") == "/m/q4.litertlm" and _arg(cmd, "--name") == "q4"
    assert _arg(cmd, "--max-num-tokens") == "262144" and _arg(cmd, "--port") == "8085"
    assert _arg(cmd, "--backend") == "npu"          # TensorRT-RTX on an NVIDIA GPU
    assert _arg(cmd, "--thinking") == "off" and _arg(cmd, "--parallel") == "1"
    assert cmd[-2:] == ["--vision-backend", "gpu"]


def test_litert_without_nvidia_uses_its_gpu_backend(monkeypatch):
    monkeypatch.setattr(backends.shutil, "which", lambda exe: None)
    cmd = backends.build_litert_cmd("py", Path("/m.litertlm"), name="m", port=1, ctx_size=8)
    assert _arg(cmd, "--backend") == "gpu" and "--thinking" not in cmd


# ------------------------------------------------------------------- run --

@pytest.fixture
def run_env(tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "find", lambda b: f"/venv-{b}/bin/python")
    monkeypatch.setattr(cli, "_port_in_use", lambda p: False)
    monkeypatch.setattr(cli, "_ensure_gateway", lambda: None)
    started = {}
    monkeypatch.setattr(proc, "start", lambda **kw: started.update(kw) or proc.RunningProcess(
        name=kw["name"], pid=1, port=kw["port"], started_at=0, model_path=kw["model_path"],
        log_file="/dev/null", cmd=kw["cmd"], backend=kw["backend"]))
    return started


def test_run_a_litert_model(tmp_path, run_env):
    model = _litertlm(tmp_path / "q4.litertlm")
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(model), "--name", "q4",
                                       "--port", "8085", "--ctx-size", "131072",
                                       "--no-reasoning"])
    assert out.exit_code == 0, out.output
    assert "warning" not in out.output                # --ctx-size, --no-reasoning apply
    assert "one request at a time" in out.output
    cmd = run_env["cmd"]
    assert run_env["backend"] == backends.LITERT and cmd[0] == "/venv-litert/bin/python"
    assert _arg(cmd, "--max-num-tokens") == "131072" and _arg(cmd, "--thinking") == "off"


def test_run_warns_about_options_litert_has_no_use_for(tmp_path, run_env):
    model = _litertlm(tmp_path / "q4.litertlm")
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(model), "--kv-quant", "q8_0",
                                       "--n-parallel", "4", "--gpu-mem", "0.8"])
    assert out.exit_code == 0, out.output
    assert "--kv-quant" in out.output and "--n-parallel" in out.output
    assert "--gpu-mem" in out.output
    assert "--parallel" in run_env["cmd"] and _arg(run_env["cmd"], "--parallel") == "1"


def test_litert_serves_only_litertlm_files(tmp_path, run_env):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    model = _litertlm(tmp_path / "q4.litertlm")
    runner = CliRunner()
    out = runner.invoke(cli.cli, ["run", "--ft", str(gguf), "--backend", "litert"])
    assert out.exit_code != 0 and "not a LiteRT-LM model" in out.output
    out = runner.invoke(cli.cli, ["run", "--ft", str(model), "--backend", "llama"])
    assert out.exit_code != 0 and "only --backend litert" in out.output
    out = runner.invoke(cli.cli, ["run", "--ft", str(model), "--runtime", "docker"])
    assert out.exit_code != 0 and "no container runtime" in out.output


# --------------------------------------------------------------- gateway --

def test_gateway_describes_a_litert_model(tmp_path, monkeypatch):
    model = _litertlm(tmp_path / "q4.litertlm")
    cmd = backends.build_litert_cmd("py", model, name="q4", port=8085, ctx_size=262144)
    m = gw.Model(name="q4", pid=os.getpid(), port=8085, backend=backends.LITERT, started_at=0,
                 model_path=str(model), cmd=tuple(cmd))
    local = gw.LocalModels(tmp_path / "running.json")
    monkeypatch.setattr(local, "status", lambda m: "ready")
    info = local.describe(m)["llmctl"]
    assert info["context"] == 262144 and info["vision"] is True
    assert info["parallel"] == 1 and info["request_context"] == 262144
    assert not info["embeddings"] and not info["decision"]


# ---------------------------------------------------------------- server --

# Stands in for litert_lm_cli: an engine "load" that takes a moment, and a chat
# handler that answers with the model the engine was loaded for, slowly.
_FAKE_CLI = {
    "litert_lm_cli/__init__.py": "",
    "litert_lm_cli/commands/__init__.py": "",
    "litert_lm_cli/commands/serve/__init__.py": "",
    "litert_lm_cli/config.py": """
        PATH = None
        def set_config_path(p):
            global PATH
            PATH = p
    """,
    "litert_lm_cli/commands/serve/util.py": """
        import http.server, json, os, time
        LOADS = []
        class LiteRTLMServer(http.server.HTTPServer):
            def __init__(self, address, handler, origins=()):
                super().__init__(address, handler)
                self.litert_lm_engine = None
            def close_conversation(self):
                pass
        def get_or_initialize_server_engine(server, *, model_id, backend=None,
                                            max_num_tokens=None):
            if server.litert_lm_engine is None:
                time.sleep(0.5)
                from litert_lm_cli import config
                cfg = json.load(open(config.PATH))
                LOADS.append(model_id)
                server.litert_lm_engine = {"model": model_id, "config": cfg,
                                           "home": os.environ["LITERT_LM_DIR"]}
            return server.litert_lm_engine
    """,
    "litert_lm/__init__.py": "",
    "litert_lm/_messages.py": """
        class ToolCall:
            def __init__(self, name, arguments):
                self.name, self.arguments = name, arguments
            def to_json(self):
                return {"type": "function",
                        "function": {"name": self.name, "arguments": self.arguments}}
    """,
    "litert_lm_cli/commands/serve/openai_handler.py": """
        import http.server, json, time
        from litert_lm import _messages
        from litert_lm_cli.commands.serve import util
        class OpenAIHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_error(404, "Not Found")
            def _get_post_data(self):
                return json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            def do_POST(self):
                body = self._get_post_data()
                engine = util.get_or_initialize_server_engine(
                    self.server, model_id=body["model"], max_num_tokens=99)
                t0 = time.time()
                time.sleep(0.4)
                # The model's call, its values as the parser returns them: text.
                call = _messages.ToolCall("f", {"flag": "True", "n": "3", "s": "7"})
                out = json.dumps({**engine, "loads": util.LOADS, "t0": t0,
                                  "t1": time.time(), "call": call.to_json()}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
    """,
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return r.status, r.read().decode()


def _post(port, model, tools=None):
    body = {"model": model, **({"tools": tools} if tools else {})}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


@pytest.fixture
def server(tmp_path):
    pkg = tmp_path / "pkg"
    for rel, src in _FAKE_CLI.items():
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text(textwrap.dedent(src))
    model = _litertlm(tmp_path / "q4.litertlm")
    port = _free_port()
    p = subprocess.Popen(
        [sys.executable, backends.litert_server_script(), "--model", str(model),
         "--name", "q4", "--port", str(port), "--max-num-tokens", "4096",
         "--backend", "npu", "--thinking", "off"],
        env={**os.environ, "PYTHONPATH": str(pkg)}, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True)
    yield p, port, model
    p.terminate()
    p.wait(timeout=10)


def test_the_server_opens_its_port_once_the_model_is_loaded(server):
    p, port, model = server
    t0 = time.time()
    while True:
        try:
            status, _ = _get(port, "/health")
            break
        except OSError:                 # refused while loading: "starting"
            assert p.poll() is None and time.time() - t0 < 10
            time.sleep(0.05)
    assert status == 200
    r = _post(port, "anything-the-client-sends")
    assert r["model"] == str(model) and r["loads"] == [str(model)]       # loaded once
    assert r["config"] == {"default": {"backend": "npu", "cache": "disk",
                                       "max_num_tokens": 4096, "thinking": False}}
    assert not r["home"].startswith(str(Path.home() / ".litert-lm"))
    models = json.loads(_get(port, "/v1/models")[1])
    assert [m["id"] for m in models["data"]] == ["q4"]


def test_requests_take_turns_while_health_answers(server):
    p, port, _ = server
    for _ in range(200):
        try:
            _get(port, "/health")
            break
        except OSError:
            time.sleep(0.05)
    results, metrics = [], []
    threads = [threading.Thread(target=lambda: results.append(_post(port, "q4")))
               for _ in range(2)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    metrics.append(_get(port, "/metrics")[1])            # answered mid-request
    assert _get(port, "/health")[0] == 200
    for t in threads:
        t.join()
    a, b = sorted(results, key=lambda r: r["t0"])
    assert b["t0"] >= a["t1"] - 0.01                     # one after the other
    assert "litert_requests_running 1" in metrics[0]
    assert "litert_requests_waiting 1" in metrics[0]
    assert "litert_requests_total 2" in _get(port, "/metrics")[1]


def _wait_up(port):
    for _ in range(200):
        try:
            return _get(port, "/health")
        except OSError:
            time.sleep(0.05)
    raise AssertionError("server never came up")


def test_tool_call_arguments_take_the_schemas_types(server):
    _, port, _ = server
    _wait_up(port)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"flag": {"type": "boolean"},
                                         "n": {"type": "integer"}, "s": {"type": "string"}}}}}]
    args = _post(port, "q4", tools)["call"]["function"]["arguments"]
    assert args == {"flag": True, "n": 3, "s": "7"}
    # The next request has no such tool: values stay as the parser gave them.
    assert _post(port, "q4")["call"]["function"]["arguments"]["flag"] == "True"


def _litert_server():
    import importlib.util
    spec = importlib.util.spec_from_file_location("litert_server",
                                                  backends.litert_server_script())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("value, schema, want", [
    ("True", {"type": "boolean"}, True),
    ("false", {"type": "boolean"}, False),
    ("yes", {"type": "boolean"}, "yes"),                      # not a boolean: as written
    ("2300", {"type": "integer"}, 2300),
    ("2300.0", {"type": "integer"}, 2300),
    ("2.5", {"type": "integer"}, "2.5"),
    ("2.5", {"type": "number"}, 2.5),
    ("42", {"type": "string"}, "42"),
    ("42", {}, "42"),                                         # no type: untouched
    ("7", {"type": ["string", "integer"]}, "7"),              # a string is allowed
    ("7", {"anyOf": [{"type": "integer"}, {"type": "null"}]}, 7),
    ("null", {"type": ["integer", "null"]}, None),
    ('["a", "b"]', {"type": "array", "items": {"type": "string"}}, ["a", "b"]),
    (["1", "x"], {"type": "array", "items": {"type": "integer"}}, [1, "x"]),
    ('{"k": "true"}', {"type": "object", "properties": {"k": {"type": "boolean"}}},
     {"k": True}),
    ({"a": {"b": "3"}}, {"type": "object", "properties": {"a": {
        "type": "object", "properties": {"b": {"type": "number"}}}}}, {"a": {"b": 3}}),
    (True, {"type": "boolean"}, True),
])
def test_coerce(value, schema, want):
    got = _litert_server().coerce(value, schema)
    assert got == want and type(got) is type(want)


def test_typed_arguments_only_for_known_tools():
    m = _litert_server()
    schemas = m.tool_schemas({"tools": [{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object",
                                    "properties": {"x": {"type": "boolean"}}}}}]})
    assert m.typed_arguments("f", {"x": "True", "y": "1"}, schemas) == {"x": True, "y": "1"}
    assert m.typed_arguments("g", {"x": "True"}, schemas) == {"x": "True"}
    assert m.tool_schemas({"tools": "nope"}) == {} and m.tool_schemas(None) == {}


def test_the_gpu_accelerator_comes_from_ai_edge_litert(tmp_path, monkeypatch):
    m = _litert_server()
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    importlib.invalidate_caches()
    assert m.gpu_accelerator() is None or "ai_edge_litert" in m.gpu_accelerator()
    pkg = tmp_path / "ai_edge_litert"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('never imported')\n")
    importlib.invalidate_caches()
    assert m.gpu_accelerator() is None                   # the package, but no library
    (pkg / m.ACCELERATOR).write_bytes(b"")
    assert m.gpu_accelerator() == str(pkg / m.ACCELERATOR)
