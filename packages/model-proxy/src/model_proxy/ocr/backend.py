"""The model server: llama-server or vLLM, through the OpenAI API both speak."""
from __future__ import annotations

import http.client
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

from model_proxy.core.errors import ApiError, backend_error, too_long

_CONTEXT_ERROR = re.compile(r"context|too long|exceed|maximum.*(length|tokens)", re.I)


@dataclass(frozen=True)
class Completion:
    text: str
    finish: str                 # "stop" or "length"
    input_tokens: int
    output_tokens: int


class Abort:
    """Ends the calls it was given to, from another thread. The model server
    sees the connection close and stops generating."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._socks: set[socket.socket] = set()
        self.done = False

    def add(self, sock: socket.socket) -> None:
        with self._lock:
            if self.done:
                _shut(sock)
            self._socks.add(sock)

    def remove(self, sock: socket.socket) -> None:
        with self._lock:
            self._socks.discard(sock)

    def __call__(self) -> None:
        with self._lock:
            self.done = True
            for sock in self._socks:
                _shut(sock)


def _shut(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass                            # over already


class ChatBackend:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.model = ""                 # what the server calls its model
        self.n_ctx: int | None = None   # tokens one request may use

    def _call(self, method: str, path: str, body: dict | None = None,
              timeout: float | None = None, abort: "Abort | None" = None) -> dict:
        timeout = timeout or self.timeout
        u = urlsplit(self.url)
        conn = (http.client.HTTPSConnection if u.scheme == "https" else
                http.client.HTTPConnection)(u.hostname, u.port, timeout=timeout)
        try:
            conn.connect()
            if abort is not None:
                abort.add(conn.sock)
            conn.request(method, u.path + path, headers={"Content-Type": "application/json"},
                         body=None if body is None else json.dumps(body).encode())
            r = conn.getresponse()
            raw = r.read()
        except TimeoutError:
            raise ApiError(504, "backend_timeout",
                           f"the model server took over {timeout:.0f}s") from None
        except (OSError, http.client.HTTPException) as e:
            raise backend_error(f"the model server is unreachable: {e}") from None
        finally:
            if abort is not None and conn.sock is not None:
                abort.remove(conn.sock)
            conn.close()
        if r.status >= 400:
            detail = raw.decode("utf-8", "replace")[:500]
            if r.status == 400 and _CONTEXT_ERROR.search(detail):
                raise too_long(f"the model server: {detail}")
            raise backend_error(f"the model server answered {path} with {r.status}: {detail}")
        try:
            return json.loads(raw)
        except ValueError:
            raise backend_error("the model server's reply is not JSON") from None

    def wait_ready(self, timeout: float, log=print) -> None:
        """Until the model is loaded; then reads its name and context size."""
        deadline = time.monotonic() + timeout
        last = ""
        while True:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self._describe()
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                msg = str(getattr(e, "reason", e))
                if msg != last:
                    log(f"waiting for the model server at {self.url} ({msg})")
                    last = msg
            if time.monotonic() > deadline:
                raise RuntimeError(f"the model server at {self.url} is not ready after "
                                   f"{timeout:.0f}s")
            time.sleep(2)

    def _describe(self) -> None:
        served = (self._call("GET", "/v1/models", timeout=10).get("data") or [{}])[0]
        self.model = served.get("id") or ""
        n = served.get("max_model_len")                         # vLLM
        if not n:
            try:                                                # llama-server: per slot
                props = self._call("GET", "/props", timeout=10)
                n = (props.get("default_generation_settings") or {}).get("n_ctx")
            except ApiError:
                n = None
        self.n_ctx = int(n) if n else None

    def chat(self, content: list[dict], *, max_tokens: int, extra: dict | None = None,
             abort: Abort | None = None) -> Completion:
        out = self._call("POST", "/v1/chat/completions", {
            "model": self.model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}], **(extra or {})}, abort=abort)
        try:
            choice = out["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            raise backend_error("the model server's reply has no message") from None
        usage = out.get("usage") or {}
        return Completion(text, choice.get("finish_reason") or "stop",
                          int(usage.get("prompt_tokens") or 0),
                          int(usage.get("completion_tokens") or 0))
