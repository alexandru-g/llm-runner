"""LiteRT-LM's OpenAI server, made fit for llmctl: the ``litert`` backend's server.

Run by llmctl with the Python of a LiteRT-LM venv (``uv tool install
litert-lm-nightly --with ai-edge-litert-sdk-nvidia-nightly``), so it imports
nothing from llmctl; only ``litert_lm`` and its CLI package::

    python -I litert_server.py --model model.litertlm --name NAME --port 8080 \\
        [--host 0.0.0.0] [--max-num-tokens 262144] [--backend npu] \\
        [--vision-backend gpu] [--cache disk] [--thinking on|off] [--parallel 1]

It is ``litert-lm serve`` (its request handlers, unchanged) with what llmctl
needs around it:

- One model, loaded before the port opens, so a server that answers is ready.
  ``litert-lm serve`` loads a model on its first request, picked by the
  request's ``model``, and reloads when another name or ``max_num_tokens``
  comes in. Here every request goes to ``--model`` with the launch's settings,
  whatever name the client sent (the gateway sends the instance's own name).
- ``GET /health``, and ``GET /v1/models`` listing ``--name``.
- ``GET /metrics``: requests running and waiting (``litert_requests_*``), which
  the gateway reads to send work to a free copy instead of queueing it here.
- Health checks and ``/metrics`` answer while a request runs (a thread each);
  requests that use the model run one at a time, in arrival order, as
  ``litert-lm serve`` itself runs them. It keeps one conversation's KV cache:
  a follow-up turn of the latest conversation reuses it, any other request
  starts over.
- Tool-call arguments typed as the request's tool schema says. LiteRT-LM's
  parser returns some values as text (``"True"`` for a boolean); a string where
  the schema wants a boolean, number, integer, array or object is converted when
  it reads as one, anything else is left as the model wrote it.

- The GPU backend's accelerator. ``litert-lm-nightly`` doesn't ship it on
  Linux; ``ai-edge-litert-nightly`` does (``libLiteRtWebGpuAccelerator.so``,
  WebGPU on Vulkan), and LiteRT-LM finds it only on its library path. When
  that package is installed, the accelerator is loaded before the engine, so
  ``--backend gpu`` works (a Jetson's GPU, for one).

Its own state (config.json, imported-model folder) lives in a private
temporary directory, never in ``~/.litert-lm``. Compiled TensorRT-RTX
artifacts (``--cache disk``) are written next to the model file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from typing import Any


# ------------------------------------------------------ tool-call arguments --

def _types(schema: Any) -> list[str]:
    """The JSON types a schema allows, in its order ([] when it says nothing)."""
    if not isinstance(schema, dict):
        return []
    t = schema.get("type")
    if isinstance(t, str):
        return [t]
    if isinstance(t, list):
        return [x for x in t if isinstance(x, str)]
    out: list[str] = []
    for key in ("anyOf", "oneOf"):
        for sub in schema.get(key) or []:
            out += [x for x in _types(sub) if x not in out]
    return out


def _branch(schema: Any, kind: str) -> dict:
    """The part of a schema that describes values of ``kind``."""
    if not isinstance(schema, dict):
        return {}
    for key in ("anyOf", "oneOf"):
        for sub in schema.get(key) or []:
            if kind in _types(sub):
                return sub
    return schema


def _from_text(text: str, kind: str) -> tuple[bool, Any]:
    s = text.strip()
    if kind == "boolean":
        if s.lower() in ("true", "false"):
            return True, s.lower() == "true"
    elif kind == "integer":
        try:
            return True, int(s)
        except ValueError:
            try:
                f = float(s)
            except ValueError:
                return False, None
            if f.is_integer():
                return True, int(f)
    elif kind == "number":
        try:
            return True, int(s)
        except ValueError:
            try:
                return True, float(s)
            except ValueError:
                return False, None
    elif kind == "null":
        if s.lower() in ("null", "none"):
            return True, None
    elif kind in ("array", "object"):
        try:
            v = json.loads(s)
        except ValueError:
            return False, None
        if isinstance(v, list if kind == "array" else dict):
            return True, v
    return False, None


def coerce(value: Any, schema: Any) -> Any:
    """``value`` with the types ``schema`` asks for, where a string reads as one."""
    kinds = _types(schema)
    if isinstance(value, str):
        if not kinds or "string" in kinds:
            return value
        for kind in kinds:
            ok, v = _from_text(value, kind)
            if ok:
                return coerce(v, _branch(schema, kind))
        return value
    if isinstance(value, dict):
        sub = _branch(schema, "object")
        props = sub.get("properties") if isinstance(sub.get("properties"), dict) else {}
        return {k: coerce(v, props.get(k)) for k, v in value.items()}
    if isinstance(value, list):
        items = _branch(schema, "array").get("items")
        return [coerce(v, items) for v in value]
    return value


def tool_schemas(body: Any) -> dict[str, Any]:
    """A request's function tools: name -> parameters schema."""
    out: dict[str, Any] = {}
    if not isinstance(body, dict) or not isinstance(body.get("tools"), list):
        return out
    for t in body["tools"]:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            out[fn["name"]] = fn.get("parameters") or {}
    return out


def typed_arguments(name: str, arguments: Any, schemas: dict[str, Any]) -> Any:
    """A tool call's arguments typed by its tool's schema (unknown tools as they are)."""
    if name not in schemas or not isinstance(arguments, dict):
        return arguments
    return coerce(arguments, schemas[name] or {"type": "object"})


ACCELERATOR = "libLiteRtWebGpuAccelerator.so"


def gpu_accelerator() -> str | None:
    """ai-edge-litert's WebGPU accelerator, when that package is installed."""
    import importlib.util
    spec = importlib.util.find_spec("ai_edge_litert")   # not imported: just its folder
    for d in (spec.submodule_search_locations or []) if spec else []:
        path = os.path.join(d, ACCELERATOR)
        if os.path.isfile(path):
            return path
    return None


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--model", required=True, help="the .litertlm file")
    p.add_argument("--name", required=True, help="the name clients see")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--max-num-tokens", type=int, default=None,
                   help="context: prompt + output tokens (KV cache size)")
    p.add_argument("--backend", default=None, choices=("cpu", "gpu", "npu"),
                   help="text backend; npu = TensorRT-RTX on an NVIDIA RTX GPU")
    p.add_argument("--vision-backend", default=None, choices=("cpu", "gpu", "npu"))
    p.add_argument("--cache", default="disk", choices=("disk", "memory", "no"))
    p.add_argument("--thinking", default=None, choices=("on", "off"),
                   help="default when a request sends no reasoning_effort")
    p.add_argument("--parallel", type=int, default=1, choices=(1,),
                   help="requests served at once (always 1; here for llmctl's ps)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = _args(argv)
    model_path = os.path.abspath(a.model)
    if not os.path.isfile(model_path):
        sys.exit(f"litert_server: no such model file: {model_path}")

    home = tempfile.mkdtemp(prefix="llmctl-litert-")
    os.environ["LITERT_LM_DIR"] = home          # before the CLI package reads it
    cfg = {k: v for k, v in (("backend", a.backend), ("vision_backend", a.vision_backend),
                             ("cache", a.cache), ("max_num_tokens", a.max_num_tokens))
           if v is not None}
    if a.thinking is not None:
        cfg["thinking"] = a.thinking == "on"
    cfg_path = os.path.join(home, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({"default": cfg}, f)

    from litert_lm_cli import config as lconfig
    from litert_lm_cli.commands.serve import openai_handler, util
    lconfig.set_config_path(cfg_path)

    initialize = util.get_or_initialize_server_engine

    def the_model(server, *, model_id=None, backend=None, max_num_tokens=None):
        # Always this launch's model and settings: a client's name or override
        # would otherwise unload it and load something else.
        del model_id, backend, max_num_tokens
        return initialize(server, model_id=model_path)

    util.get_or_initialize_server_engine = the_model

    # The tools of the request a thread is answering, for typing its tool calls.
    request = threading.local()
    from litert_lm import _messages
    to_json = _messages.ToolCall.to_json

    def typed_to_json(call) -> dict:
        res = to_json(call)
        fn = res.get("function") or {}
        fn["arguments"] = typed_arguments(fn.get("name"), fn.get("arguments"),
                                          getattr(request, "tools", {}))
        return res

    _messages.ToolCall.to_json = typed_to_json

    gate = threading.Lock()                       # one request on the model at a time
    counts = {"running": 0, "waiting": 0, "done": 0, "failed": 0}
    counts_lock = threading.Lock()

    def count(**d: int) -> None:
        with counts_lock:
            for k, v in d.items():
                counts[k] += v

    class Handler(openai_handler.OpenAIHandler):
        def log_message(self, fmt, *args):     # health checks would flood the log
            if getattr(self, "command", None) == "GET":
                return
            super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                self._send(200, b'{"status":"ok"}', "application/json")
            elif path == "/v1/models":
                self._send(200, json.dumps({"object": "list", "data": [
                    {"id": a.name, "object": "model", "created": int(started),
                     "owned_by": "llmctl"}]}).encode(), "application/json")
            elif path == "/metrics":
                with counts_lock:
                    c = dict(counts)
                lines = [
                    "# TYPE litert_requests_running gauge", f"litert_requests_running {c['running']}",
                    "# TYPE litert_requests_waiting gauge", f"litert_requests_waiting {c['waiting']}",
                    "# TYPE litert_requests_total counter", f"litert_requests_total {c['done']}",
                    "# TYPE litert_requests_failed_total counter",
                    f"litert_requests_failed_total {c['failed']}"]
                self._send(200, ("\n".join(lines) + "\n").encode(), "text/plain; version=0.0.4")
            else:
                super().do_GET()

        def _get_post_data(self):
            body = super()._get_post_data()
            request.tools = tool_schemas(body)
            return body

        def do_POST(self) -> None:  # noqa: N802
            request.tools = {}
            count(waiting=1)
            with gate:
                count(waiting=-1, running=1)
                ok = False
                try:
                    super().do_POST()
                    ok = True
                finally:
                    count(running=-1, done=1, failed=0 if ok else 1)

    class Server(ThreadingHTTPServer, util.LiteRTLMServer):
        daemon_threads = True
        bound = False

        # Bind once the model is loaded: until then nothing answers, so
        # llmctl sees "starting", not a server that would hang on its first call.
        def server_bind(self) -> None:
            if self.bound:
                super().server_bind()

        def server_activate(self) -> None:
            if self.bound:
                super().server_activate()

    if a.backend in (None, "gpu") or a.vision_backend == "gpu":
        accel = gpu_accelerator()
        if accel:
            # LiteRT-LM dlopens it by name; once loaded, that name resolves.
            import ctypes
            ctypes.CDLL(accel, mode=ctypes.RTLD_GLOBAL)
            print(f"litert_server: GPU accelerator {accel}", flush=True)
        elif a.backend == "gpu":
            print("litert_server: no GPU accelerator found (install ai-edge-litert-nightly "
                  "in this venv); LiteRT-LM may fall back to the CPU", flush=True)

    server = Server((a.host, a.port), Handler, ())
    t0 = time.time()
    print(f"litert_server: loading {model_path} ({json.dumps(cfg)})", flush=True)
    initialize(server, model_id=model_path)
    print(f"litert_server: loaded in {time.time() - t0:.1f} s", flush=True)
    server.bound = True
    server.server_bind()
    server.server_activate()
    started = time.time()
    print(f"litert_server: {a.name} on {a.host}:{a.port}, one request at a time", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close_conversation()
        if server.litert_lm_engine is not None:
            server.litert_lm_engine.__exit__(None, None, None)


if __name__ == "__main__":
    main()
