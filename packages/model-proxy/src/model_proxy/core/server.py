"""Threaded stdlib HTTP server for any proxy kind.

A service is anything with the :class:`Service` shape: the kind's POST paths,
the model id it answers as, the backend it calls and ``handle(body)``. The
server does the rest the same way for every kind: body limits, JSON or
multipart bodies, ``/health``, ``/v1/spec``, ``/v1/models`` and error replies.
"""
from __future__ import annotations

import json
import select
import socket
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Protocol

from model_proxy.core import images as imagelib
from model_proxy.core.errors import ApiError, ClientGone

# room for a few 20 MB images (or a long PDF) as base64
MAX_BODY = 128 * 1024 * 1024


class Service(Protocol):
    kind: str                     # "systemone", "ocr": the proxy's name is "<kind>-proxy"
    post_paths: tuple[str, ...]   # the kind's API, e.g. ("/v1/ocr",)

    @property
    def model_id(self) -> str: ...

    @property
    def backend_url(self) -> str: ...

    # With ``watches_client = True``, called as ``handle(body, gone=...)``:
    # ``gone()`` says whether the client has hung up, for work long enough to be
    # worth dropping (raise :class:`~model_proxy.core.errors.ClientGone`).
    def handle(self, body) -> dict: ...


def make_handler(service: Service, spec: dict):
    kind = getattr(service, "kind", "systemone")
    post_paths = tuple(getattr(service, "post_paths", ("/v1/systemone", "/v1/decisions")))
    # a kind that takes other files than images (OCR: PDFs) parses its own
    parse_multipart = getattr(service, "parse_multipart", None) or imagelib.parse_multipart
    watches_client = getattr(service, "watches_client", False)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"{kind}-proxy"
        # Headers and body are separate small writes; with Nagle on, the body
        # waits for the client's delayed ACK (~40 ms) on every keep-alive reply.
        disable_nagle_algorithm = True

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, err: ApiError) -> None:
            self._send(err.status, err.to_json())

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send(200, {"status": "ok", "model": service.model_id, "kind": kind})
            elif path == "/v1/spec" or path in [f"{p}/spec" for p in post_paths]:
                # `/v1/ocr/spec`: the name a gateway can tell the kinds apart by
                self._send(200, spec)
            elif path == "/v1/models":
                self._send(200, {"object": "list", "data": [
                    {"id": service.model_id, "object": "model", "owned_by": f"{kind}-proxy"}]})
            else:
                self._error(ApiError(404, "not_found", f"no route for GET {path}"))

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in post_paths:
                self._error(ApiError(404, "not_found", f"no route for POST {path}"))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._error(ApiError(400, "bad_request", "invalid Content-Length"))
                return
            if length > MAX_BODY:
                self._error(ApiError(413, "body_too_large", f"body over {MAX_BODY} bytes"))
                self.close_connection = True
                return
            raw = self.rfile.read(length)
            ctype = self.headers.get("Content-Type") or ""
            try:
                if ctype.lower().startswith("multipart/form-data"):
                    body = parse_multipart(ctype, raw)
                else:
                    body = json.loads(raw)
            except ApiError as e:
                self._error(e)
                return
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                self._error(ApiError(400, "bad_request", f"body is not valid JSON: {e}"))
                return
            try:
                self._send(200, service.handle(body, gone=self._gone) if watches_client
                           else service.handle(body))
            except ClientGone:
                self.log_message("%s", "the client hung up; its request was dropped")
                self.close_connection = True
            except ApiError as e:
                self._error(e)
            except Exception as e:  # noqa: BLE001 — report, keep serving
                traceback.print_exc(file=sys.stderr)
                self._error(ApiError(500, "internal_error", f"{type(e).__name__}: {e}"))

        def _gone(self) -> bool:
            """Whether the client closed the connection (its whole request is
            read, so an end of file means it)."""
            try:
                poll = select.poll()
                poll.register(self.connection, select.POLLIN)
                return bool(poll.poll(0)) and \
                    not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            except BlockingIOError:
                return False
            except OSError:
                return True

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

    return Handler


def serve(service: Service, spec: dict, host: str, port: int) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(service, spec))
    httpd.daemon_threads = True
    print(f"{service.kind}-proxy: {service.model_id} on http://{host}:{port}"
          f"{service.post_paths[0]} → {service.backend_url}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
