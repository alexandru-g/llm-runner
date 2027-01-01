"""One port for every model running on this machine (and, in a cluster, on
the other machines too: see ``cluster.py``).

Each model keeps its own port; the gateway (default :9000) routes to them the
way the OpenAI API does on a single base URL:

``GET /v1/models``
    The running models, read from ``running.json`` on every request (so a
    model started or stopped a moment ago is already reflected). ``id`` is
    the llmctl instance name; an ``llmctl`` block adds backend, port, API,
    context, vision, decision flag and live status.
``POST /v1/...`` with a JSON body
    Routed by its ``model`` field: an exact name, else a unique prefix, else
    (when ``model`` is absent) the only model serving that API.
    ``/v1/systemone`` goes to the decision endpoints, everything else to the
    llama-server / vLLM instances.
``/m/<name>/<path>``
    Any method and path, forwarded verbatim to that model (llama-server's
    ``/completion``, ``/tokenize``, ``/props``, a decision endpoint's
    ``/v1/spec``, ...).

With a registry configured, the list and the routing cover every node's
models; ``model@node`` pins a node, and an instance that can't take the
request (down, still loading, prompt too long) hands it to the next one.

Responses are streamed through as they arrive (SSE included); a client that
hangs up closes the upstream connection, so the model stops generating.
Standard library only, like systemone-proxy.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
import http.client
import ipaddress
import json
import os
import random
import re
import uuid
import secrets
import select
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from llm_runner import __version__
from llm_runner import auth
from llm_runner import backends
from llm_runner import config as config_mod
from llm_runner import gpu as gpu_mod
from llm_runner import labels as labels_mod
from llm_runner import logs
from llm_runner import metrics as metrics_mod
from llm_runner import usage as usage_mod
from llm_runner import process as proc
from llm_runner import sets as sets_mod
from llm_runner import supervisor as sup_mod
from llm_runner import clone, soonest, sync, tool_schemas, tracing
from llm_runner.evals.published import Published
from llm_runner import backends as backends_mod
from llm_runner.backends import (CV_BACKENDS, DECIDE, DECIDER, GATEWAY, LITERT, OMNI, SGLANG,
                                 STRATA, VLLM, health_path, hf_has_vision, is_decision_model,
                                 litert_has_vision, strata_has_vision)
from llm_runner.cluster import (API_ORDER, BUSY_HEADER, HEARTBEAT_EVERY, HOP_HEADER, IMAGES, KSERVE,
                                MIN_SCORE_HEADER, OCR, OPENAI, PROTOCOL, ROLE_PREFIX,
                                ROUTE_HEADER, SOONEST, SPILL_HEADER,
                                SUITES_HEADER, SYSTEMONE, TOKEN_HEADER, ClusterView,
                                Instance, RegistryTable, Route, parse_route, rank, reachable,
                                Unroutable, calibration_wanted, decision_needs, has_images, is_context_error, limits,
                                order, pick, request_context, rewrite_context_body,
                                rewrite_context_events, routing_maps, too_slow_to_spill,
                                split_pin, token_ok)

DEFAULT_PORT = 9000
RETRY_BODY_MAX = 1 << 20     # an error reply this small is read to decide on failover
MAX_BODY = 256 * 1024 * 1024
HEALTH_TTL = 2.0
# Answered without an API key: health checks come from proxies and Compose.
OPEN_PATHS = ("/", "/health", "/healthz", "/readyz")
# Not forwarded either way: they describe one connection, not the message.
_HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te",
        "trailer", "upgrade", "host", "content-length"}


@dataclass(frozen=True)
class Model:
    name: str
    pid: int
    port: int
    backend: str
    started_at: float
    model_path: str
    cmd: tuple[str, ...]
    group: str = ""
    # (kind, image, digest, image_id); kind "host" for every record without
    # a runtime. image_id is what docker ran (an archive-loaded image runs by ID).
    runtime: tuple[str, str | None, str | None, str | None] = ("host", None, None, None)
    owner: str | None = None             # `run --owner`
    dedicated: bool = False              # `run --dedicated`: only its own name reaches it
    tool_schemas: str | None = None      # `run --tool-schemas as-is`: never reshaped
    gpus: tuple[int, ...] | None = None  # the cards it runs on; None: all of them

    @property
    def api(self) -> str:
        if self.backend == OMNI:
            return IMAGES
        if self.backend in CV_BACKENDS:
            return KSERVE
        if self.backend == backends.OCR:
            return OCR
        return SYSTEMONE if self.backend in (DECIDE, DECIDER) else OPENAI

    @property
    def groups(self) -> list[str]:
        return _groups(self.group)


def _flag(cmd: tuple[str, ...], *names: str) -> str | None:
    for i, a in enumerate(cmd[:-1]):
        if a in names:
            return cmd[i + 1]
    return None


# Prometheus gauge that says a new request would wait, per engine without slots.
# llmctl's LiteRT-LM server runs one request at a time: one running means busy.
_QUEUE_METRIC = {VLLM: "vllm:num_requests_waiting", SGLANG: "sglang:num_queue_reqs",
                 LITERT: "litert_requests_running"}
# Requests waiting for a slot, per engine, for llmctl_requests_queued. Not for
# "busy" with slots: it is 0 until a request already waits behind another.
_WAITING_METRIC = {**_QUEUE_METRIC, "llama": "llamacpp:requests_deferred",
                   STRATA: "llamacpp:requests_deferred", LITERT: "litert_requests_waiting"}
# Engines with a Prometheus /metrics on their own port.
_METRICS_BACKENDS = (VLLM, SGLANG, "llama", LITERT, STRATA)
# Where an engine serves Prometheus text when /metrics isn't it: Strata's
# /metrics is JSON; its llama.cpp-named metrics are here.
_METRICS_PATH = {STRATA: "/metrics/prometheus"}
# Metrics endpoints: the scrape-only token, else the API-key policy.
METRICS_PATHS = ("/metrics", "/metrics/sd")
_STATE_OF = {"ready": "ready", "loading": "starting", "down": "down"}
# Retry-After for a model held for a planned restart (`llmctl apply`), and
# for one whose engine says it is still loading.
HELD_RETRY_AFTER = 30
LOADING_RETRY_AFTER = 10
# How long a watcher (_ClientWatch) outlives its request, at most. A hang-up wakes it at once.
WATCH_EVERY_MS = 250
# Requests a stop ends are counted for this long, then logged as one event.
CUT_EVENT_AFTER = 1.0
# A client's X-Request-Id is kept when it is up to 128 visible ASCII characters.
_REQUEST_ID = re.compile(r"[\x21-\x7e]{1,128}")
# The flag carrying the context size in each engine's recorded command.
_CTX_FLAGS = {VLLM: ("--max-model-len",), SGLANG: ("--context-length",),
              LITERT: ("--max-num-tokens",)}


_decision_cache: dict[str, bool] = {}


_FORM_MODEL = re.compile(rb'Content-Disposition:\s*form-data;[^\r\n]*\bname="?model"?[^\r\n]*'
                         rb"(?:\r\n[^\r\n]+)*\r\n\r\n([^\r\n]{1,200})\r\n", re.I)


def _form_model(ctype: str, body: bytes) -> str | None:
    """The ``model`` field of a multipart form, None without one."""
    if not ctype.lower().startswith("multipart/form-data"):
        return None
    m = _FORM_MODEL.search(body)
    return (m[1].decode("utf-8", "replace").strip() or None) if m else None


def _is_decision(path: str) -> bool:
    if path not in _decision_cache:
        try:
            _decision_cache[path] = is_decision_model(Path(path))
        except OSError:
            _decision_cache[path] = False
    return _decision_cache[path]


_vision_cache: dict[str, bool] = {}
# Flags that keep vllm/sglang from loading a checkpoint's vision encoder, and
# the per-request multimodal limit that can turn images off (``{"image": 0}``).
_TEXT_ONLY_FLAGS = ("--language-model-only", "--language-only")
_MM_LIMIT_FLAGS = ("--limit-mm-per-prompt", "--limit-mm-data-per-request")


def _image_limit(cmd: tuple[str, ...]) -> int | None:
    """The image count a vllm/sglang command allows per request, or None when
    it sets no limit. Takes ``--flag JSON``, ``--flag=JSON`` and vLLM's
    ``--limit-mm-per-prompt.image N``."""
    for i, a in enumerate(cmd):
        name, eq, val = a.partition("=")
        if name in _MM_LIMIT_FLAGS:
            raw = val if eq else (cmd[i + 1] if i + 1 < len(cmd) else "")
            try:
                limits = json.loads(raw)
            except ValueError:
                continue
            if isinstance(limits, dict) and isinstance(limits.get("image"), int):
                return limits["image"]
        elif name in (f"{f}.image" for f in _MM_LIMIT_FLAGS):
            raw = val if eq else (cmd[i + 1] if i + 1 < len(cmd) else "")
            if raw.isdigit():
                return int(raw)
    return None


def _hf_vision(m: Model) -> bool:
    """A vllm/sglang instance reads images when its checkpoint has a vision
    tower (what ``llmctl list`` shows) and the command doesn't leave it out."""
    if any(a.partition("=")[0] in _TEXT_ONLY_FLAGS for a in m.cmd) or _image_limit(m.cmd) == 0:
        return False
    if m.model_path not in _vision_cache:
        try:
            _vision_cache[m.model_path] = hf_has_vision(Path(m.model_path))
        except OSError:
            _vision_cache[m.model_path] = False
    return _vision_cache[m.model_path]


def _runtime_of(rec: dict) -> tuple[str, str | None, str | None, str | None]:
    rt = rec.get("runtime") or {}
    return (rt.get("kind") or "host", rt.get("image"), rt.get("digest"), rt.get("image_id"))


def _gpus_of(rec: dict) -> tuple[int, ...] | None:
    spec = (rec.get("runtime") or {}).get("gpus") or "all"
    return None if spec == "all" else tuple(int(i) for i in spec.split(",") if i.isdigit())


_build_cache: dict[int, str | None] = {}


def _build_of(pid: int) -> str | None:
    """The llama.cpp build a running llama-server is (``b12818``), once per process."""
    if pid not in _build_cache:
        from llm_runner import llama_builds
        _build_cache[pid] = llama_builds.label(llama_builds.running(pid))
    return _build_cache[pid]


def _group_of(rec: dict) -> str:
    from llm_runner.registry import group_of
    return group_of(rec["name"], rec.get("backend", "llama"), rec.get("model_path", ""),
                    rec.get("group"))


def _groups(group: str | None) -> list[str]:
    from llm_runner.registry import split_groups
    return split_groups(group)


class LocalModels:
    """The live models on this machine, from the state file (reloaded when it
    changes)."""

    def __init__(self, state_file: Path = proc.STATE_FILE,
                 autostart_file: Path | None = None):
        self.state_file = state_file
        # Next to the state file, as proc.AUTOSTART_FILE is.
        self.autostart_file = autostart_file or state_file.with_name("autostart.json")
        self._mtime: float | None = None
        self._records: list[Model] = []
        self._health: dict[int, tuple[float, str]] = {}
        # port -> (pid, when it stopped answering in time): who has answered.
        self._answering: dict[int, tuple[int, float | None]] = {}
        self._lock = threading.Lock()
        self._seen: set[tuple[str, int]] = set()
        # holds.json, read when it changes: which engines `stop` is taking down.
        self.holds_file = state_file.with_name("holds.json")
        # set-roles.json: which launches serve which sets' roles (llm_runner.sets).
        self.serving = sets_mod.Serving(state_file.with_name("set-roles.json"))
        # drained.json: `llmctl node drain` (no set models here for now).
        self.drain = sets_mod.Drain(state_file.with_name("drained.json"))
        self._holds_key: tuple[int, int] | None = None
        self._holds: dict = {}
        self._holds_lock = threading.Lock()
        self._cut: dict[tuple[str, int], int] = {}
        self._relaying: dict[tuple[str, int], int] = {}     # requests per local engine
        # llama-server's /props per process: its real slot count and each
        # slot's context, asked once in the background (None until known).
        self._props: dict[int, dict] = {}
        self._props_asked: dict[int, float] = {}
        self._spec: dict[int, dict] = {}         # decision endpoints: limits, model_key
        self._spec_asked: dict[int, float] = {}
        # When each model last served a request (`llmctl list --sort used`).
        self.usage = usage_mod.Tracker(state_file.parent)
        # The eval results that hold for each running model (`llmctl eval`).
        self.evals = Published()
        # The calls each model is working on, its cached chats and speeds.
        self.ledger = soonest.Ledger()

    def note_used(self, name: str) -> None:
        """A request reached ``name`` on this machine (directly, or forwarded
        by another node's gateway)."""
        with self._lock:
            path = next((m.model_path for m in self._records if m.name == name), "")
        self.usage.note(path, name)

    def _hold(self, name: str, pid: int | None) -> dict | None:
        """The live hold on ``name``'s engine ``pid`` (holds.json, read again
        only when it changes), or None."""
        if pid is None:
            return None
        with self._holds_lock:
            try:
                st = self.holds_file.stat()
                key = (st.st_mtime_ns, st.st_size)
            except OSError:
                self._holds_key, self._holds = None, {}
                return None
            if key != self._holds_key:
                try:
                    raw = json.loads(self.holds_file.read_text())
                except (OSError, ValueError):
                    raw = {}
                self._holds_key, self._holds = key, raw if isinstance(raw, dict) else {}
            h = self._holds.get(name)
        if isinstance(h, dict) and h.get("pid") == pid and h.get("until", 0) > time.time():
            return h
        return None

    def stopping(self, name: str, pid: int | None) -> bool:
        """`llmctl stop` (or `apply`) is taking down ``name``'s engine ``pid``:
        its requests are ended and new ones refused. Matched by pid, so the
        new instance of a planned restart is not."""
        h = self._hold(name, pid)
        return h is not None and h.get("by") != "eval"

    def evaluating(self, name: str, pid: int | None) -> int | None:
        """`llmctl eval` has engine ``pid`` to itself (its requests already
        running finish): the seconds until its deadline, as a Retry-After, or
        None when it isn't being evaluated."""
        h = self._hold(name, pid)
        if h is None or h.get("by") != "eval":
            return None
        until = h.get("eval_until")
        return max(1, int(until - time.time())) if until else HELD_RETRY_AFTER

    @contextlib.contextmanager
    def relaying(self, name: str, pid: int | None):
        """Count a request to a local engine while it runs (see :meth:`cutting`)."""
        key = (name, pid or 0)
        with self._holds_lock:
            self._relaying[key] = self._relaying.get(key, 0) + 1
        try:
            yield
        finally:
            with self._holds_lock:
                if (n := self._relaying[key] - 1):
                    self._relaying[key] = n
                else:
                    del self._relaying[key]

    def cutting(self) -> bool:
        """A request to an engine being stopped is still running: it is about
        to get its error event, which a gateway exiting now would lose."""
        with self._holds_lock:
            keys = list(self._relaying)
        return any(self.stopping(name, pid) for name, pid in keys)

    def pid_of(self, name: str) -> int | None:
        return next((m.pid for m in self.models() if m.name == name), None)

    def count_cut(self, name: str, pid: int) -> None:
        """One request ended because its engine is being stopped. The first
        starts a short window; then one ``requests_cut`` event says how many."""
        with self._holds_lock:
            n = self._cut.get((name, pid), 0)
            self._cut[(name, pid)] = n + 1
        if n == 0:
            t = threading.Timer(CUT_EVENT_AFTER, self._report_cut, (name, pid))
            t.daemon = True
            t.start()

    def flush_cuts(self) -> None:
        """Log the counts still in their window (the gateway is exiting:
        `stop` of the last model takes it down within a second)."""
        with self._holds_lock:
            pending = list(self._cut)
        for name, pid in pending:
            self._report_cut(name, pid)

    def _report_cut(self, name: str, pid: int) -> None:
        with self._holds_lock:
            n = self._cut.pop((name, pid), 0)
        if not n:
            return
        proc.record_event(name, "requests_cut", f"{n} request(s) ended by stop; pid {pid}",
                          state_dir=self.state_file.parent, pid=pid, requests=n)

    def models(self) -> list[Model]:
        with self._lock:
            try:
                mtime = self.state_file.stat().st_mtime
            except OSError:
                self._mtime, self._records = None, []
                return []
            if mtime != self._mtime:
                try:
                    raw = json.loads(self.state_file.read_text())
                except (OSError, ValueError):
                    raw = []
                self._mtime = mtime
                self._records = [
                    Model(r["name"], r["pid"], r["port"], r.get("backend", "llama"),
                          r.get("started_at", 0.0), r.get("model_path", ""),
                          tuple(r.get("cmd", ())), _group_of(r), _runtime_of(r),
                          r.get("owner"), bool(r.get("dedicated")), r.get("tool_schemas"),
                          _gpus_of(r))
                    for r in raw if r.get("backend") != GATEWAY]
                self._log_new(self._records)
            records = list(self._records)
        # A model that died without `llmctl stop` is still in the file.
        return [m for m in records if proc._alive(m.pid)]

    def _log_new(self, records: list[Model]) -> None:
        """One log line per model the gateway starts routing to, with what
        runs it, so a benchmark log records the exact image."""
        now = {(m.name, m.pid) for m in records}
        for m in records:
            if (m.name, m.pid) not in self._seen:
                kind, image, digest, image_id = m.runtime
                where = (f"docker image={image} digest={digest} image_id={image_id}"
                         if kind == "docker" else kind)
                logs.emit(f"model {m.name}: backend={m.backend} port={m.port} runtime={where}",
                          event="model", model=m.name, backend=m.backend, port=m.port,
                          runtime=kind, image=image, image_digest=digest, image_id=image_id)
        self._seen = now
        self.ledger.forget({m.name for m in records})

    def _behind(self, m: Model) -> Model | None:
        """The model an endpoint (.decide, .ocr) stands in front of."""
        port = urlsplit(_flag(m.cmd, "--backend") or "").port
        return next((x for x in self.models() if x.port == port), None)

    def _capacity(self, m: Model) -> tuple[int | None, int]:
        """``(slots, chats)``: the calls ``m`` works on at once (None: it takes
        what comes) and the chats its engine can keep cached."""
        if m.backend in backends.PROXIES:
            behind = self._behind(m)
            return (self._capacity(behind)[0] if behind else None), 1
        flag = _flag(m.cmd, "--parallel", "-np", "--max-num-seqs", "--max-running-requests")
        slots = int(flag) if flag and flag.isdigit() else None
        if m.backend in (VLLM, SGLANG):
            return slots, soonest.PAGED_CHATS
        if m.backend not in ("llama", STRATA, LITERT):
            return None, 1
        slots = self._slots(m, None, slots).get("parallel") or slots or 1
        if m.backend == STRATA:
            return slots, slots + ((self._props.get(m.pid) or {}).get("parked") or 0)
        ram = _flag(m.cmd, "--cache-ram", "-cram")
        return slots, slots + (soonest.PAGED_CHATS if ram and ram != "0" else 0)

    def take(self, name: str, pid: int | None, ask: soonest.Ask,
             ahead: int | None = None) -> soonest.Call | None:
        """Count a call to a local model from now on (:meth:`soonest.Ledger.begin`)."""
        m = next((x for x in self.models() if x.name == name and x.pid == pid), None)
        if m is None:
            return None
        return self.ledger.begin(name, pid, m.backend, *self._capacity(m), ask, ahead)

    def loads(self, names: list[str], ask: soonest.Ask) -> dict[str, dict]:
        """What each of these local models has to do before and for ``ask``."""
        out = {}
        for m in self.models():
            if m.name not in names:
                continue
            slots, chats = self._capacity(m)
            n = sum(self.ledger.counts(m.name, m.pid).values())
            # Work that reached the engine some other way (its own port).
            outside = (slots is None or n < slots) and self.busy(m.name, timeout=0.1)
            out[m.name] = self.ledger.load(m.name, m.pid, m.backend, slots, chats, ask, outside)
        return out

    def busy(self, name: str, timeout: float = 0.5) -> bool:
        """Every slot of this local model is working, so a new request would
        queue. Unknown (no /slots, an error) counts as free."""
        models = self.models()
        m = next((x for x in models if x.name == name), None)
        if m is None:
            return False
        if m.backend in backends.PROXIES:
            # A decision or OCR endpoint is as busy as the model behind it.
            m = self._behind(m)
            if m is None:
                return False
        try:
            if m.backend in _QUEUE_METRIC:
                with urllib.request.urlopen(
                        config_mod.local_url(m.port, _METRICS_PATH.get(m.backend, "/metrics")),
                        timeout=timeout) as r:
                    for line in r.read().decode().splitlines():
                        if line.startswith(_QUEUE_METRIC[m.backend]):
                            return float(line.rsplit(" ", 1)[1]) > 0
                return False
            if m.backend not in ("llama", STRATA):      # Strata answers /slots as llama-server
                return False
            with urllib.request.urlopen(config_mod.local_url(m.port, "/slots"),
                                        timeout=timeout) as r:
                slots = json.loads(r.read())
            if not isinstance(slots, list) or not slots:
                return False
            return all(isinstance(sl, dict) and sl.get("is_processing") for sl in slots)
        except (OSError, ValueError, KeyError, IndexError):
            return False

    def backend_metrics(self, m: Model, timeout: float = 2.0) -> str | None:
        """The engine's own /metrics text, or None (no endpoint, not answering)."""
        if m.backend not in _METRICS_BACKENDS:
            return None
        try:
            with urllib.request.urlopen(
                    config_mod.local_url(m.port, _METRICS_PATH.get(m.backend, "/metrics")),
                    timeout=timeout) as r:
                return r.read().decode(errors="replace")
        except (OSError, ValueError):
            return None

    def waiting(self, m: Model) -> float | None:
        """Requests waiting for a slot on this model, from its engine."""
        name = _WAITING_METRIC.get(m.backend)
        text = self.backend_metrics(m, timeout=0.5) if name else None
        if text is None:
            return None
        total = None
        for line in text.splitlines():
            if line.startswith(name) and line[len(name):len(name) + 1] in ("{", " "):
                try:
                    total = (total or 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
        return total

    def status(self, m: Model, fresh: bool = False) -> str:
        now = time.monotonic()
        hit = self._health.get(m.port)
        if hit and now - hit[0] < HEALTH_TTL and not fresh:
            return hit[1]
        try:
            with urllib.request.urlopen(config_mod.local_url(m.port, health_path(m.backend)),
                                        timeout=1) as r:
                state = "ready" if r.status == 200 else "loading"
            if state == "ready":
                self._answering[m.port] = (m.pid, None)
        except urllib.error.HTTPError:
            state = "loading"        # llama-server answers 503 while it loads
        except (OSError, ValueError) as e:
            if self._answering.get(m.port, (None, None))[0] != m.pid:
                state = "loading"    # alive, and vLLM and Omni don't listen until they've loaded
            else:
                state = "ready" if sup_mod.timed_out(e) and self._busy_not_stuck(m, now) else "down"
        self._health[m.port] = (now, state)
        return state

    def _busy_not_stuck(self, m: Model, now: float) -> bool:
        """A model that has answered, and has been silent for less than
        :data:`supervisor.BUSY_GRACE`."""
        pid, since = self._answering.get(m.port, (None, None))
        if pid != m.pid:
            return False
        since = now if since is None else since
        self._answering[m.port] = (pid, since)
        return now - since < sup_mod.BUSY_GRACE

    def _slots(self, m: Model, ctx: int | None, parallel: int | None) -> dict:
        """``parallel`` (the real slot count), ``request_context`` (the most one
        request can use) and ``context_shared`` (slots draw on one pool)."""
        if m.backend in (VLLM, SGLANG):
            # Paged KV: every sequence draws on one pool, each up to max-model-len.
            return {"request_context": ctx, "context_shared": True}
        if m.backend == LITERT:
            return {"parallel": 1, "request_context": ctx, "context_shared": False}
        if m.backend not in ("llama", STRATA):     # Strata answers /props as llama-server
            return {}
        props = self._props.get(m.pid) or self.ask_props(m)
        if props:
            slots, slot_ctx = props.get("slots"), props.get("slot_ctx")
            return {"parallel": slots or parallel, "request_context": slot_ctx or ctx,
                    "context_shared": bool(slots and slots > 1 and slot_ctx and ctx
                                           and slot_ctx >= ctx)}
        # Until /props answers: llama-server shares one pool when it picks the
        # slot count itself, or with --kv-unified.
        unified = any(a in m.cmd for a in ("--kv-unified", "-kvu")) or (
            parallel is None and "--no-kv-unified" not in m.cmd and "-no-kvu" not in m.cmd)
        return {"request_context": ctx if unified or not parallel else ctx // parallel
                if ctx else None,
                "context_shared": unified and parallel != 1}

    def ask_props(self, m: Model) -> dict | None:
        """Start asking ``m``'s /props in the background (at most every 15 s
        until it answers); the answer lands in ``self._props``."""
        now = time.monotonic()
        if now - self._props_asked.get(m.pid, -1e9) < 15:
            return None
        self._props_asked[m.pid] = now

        def ask() -> None:
            try:
                with urllib.request.urlopen(config_mod.local_url(m.port, "/props"),
                                            timeout=3) as r:
                    d = json.loads(r.read())
            except (OSError, ValueError):
                return
            gen = d.get("default_generation_settings") or {}
            slots, slot_ctx = d.get("total_slots"), gen.get("n_ctx")
            if isinstance(slots, int) and isinstance(slot_ctx, int):
                self._props[m.pid] = {"slots": slots, "slot_ctx": slot_ctx,
                                      "parked": parked_chats(m) if m.backend == STRATA else 0}
        threading.Thread(target=ask, name=f"props-{m.pid}", daemon=True).start()
        return None

    def decision_spec(self, m: Model) -> dict:
        """``decision_limits`` (max_questions, max_choice_options,
        max_score_levels) and ``model_key`` (which weights answer, what a
        calibration is filed under) from a decision endpoint's /v1/spec,
        asked in the background (at most every 15 s until it answers); None
        until then."""
        if m.pid in self._spec:
            return self._spec[m.pid]
        now = time.monotonic()
        if now - self._spec_asked.get(m.pid, -1e9) >= 15:
            self._spec_asked[m.pid] = now

            def ask() -> None:
                try:
                    with urllib.request.urlopen(config_mod.local_url(m.port, "/v1/spec"),
                                                timeout=3) as r:
                        model = json.loads(r.read()).get("model") or {}
                    lim = model.get("limits") or {}
                except (OSError, ValueError, AttributeError):
                    return
                if isinstance(lim, dict):
                    key = model.get("model_key")
                    self._spec[m.pid] = {
                        "decision_limits": {k: lim[k] for k in ("max_questions",
                                                                "max_choice_options",
                                                                "max_score_levels")
                                            if isinstance(lim.get(k), int)},
                        "model_key": key if isinstance(key, str) and key else None}
            threading.Thread(target=ask, name=f"spec-{m.pid}", daemon=True).start()
        return {"decision_limits": None, "model_key": None}

    def readiness(self) -> tuple[bool, dict[str, str]]:
        """Whether every model this machine should serve is ready, and each
        one's status. "Should serve" is the autostart manifest: `llmctl stop`
        takes a model out, a crash doesn't, so a dead backend reads
        ``missing``. With an empty manifest, the running models count. No
        model at all is not ready."""
        models = {m.name: m for m in self.models()}
        try:
            wanted = [s["name"] for s in json.loads(self.autostart_file.read_text())
                      if s.get("backend") != GATEWAY]
        except (OSError, ValueError, KeyError, TypeError):
            wanted = []
        states = {n: self.status(models[n]) if n in models else "missing"
                  for n in wanted or models}
        return bool(states) and all(s == "ready" for s in states.values()), states

    def eval_of(self, m: Model) -> dict | None:
        """Its latest eval on this node that still holds (`llmctl eval`), or None."""
        kind, image, digest, _ = m.runtime
        try:
            return self.evals.of(m.pid, list(m.cmd), m.model_path, m.backend,
                                 {"kind": kind, "image": image, "digest": digest})
        except Exception as e:      # noqa: BLE001 - never in a request's way
            logs.emit(f"evals: can't read results for {m.name}: {e}")
            return None

    def tool_schemas_of(self, m: Model) -> dict | None:
        """``{"parser", "reshaped"}`` for a llama.cpp model whose tool-call
        parser drops the parameters beside a top-level oneOf/anyOf
        (tool_schemas); None for every other model."""
        try:
            parser = tool_schemas.format_of(m.backend, m.cmd, m.model_path)
        except Exception:
            parser = None
        if parser is None:
            return None
        return {"parser": parser, "reshaped": m.tool_schemas != tool_schemas.AS_IS}

    def describe(self, m: Model, models: list[Model] | None = None) -> dict:
        status = self.status(m)
        if status == "ready" and self.evaluating(m.name, m.pid) is not None:
            status = "evaluating"           # `llmctl eval` has it: routed to last
        served = None if m.dedicated else self.serving.of(m.name)
        # The model an endpoint (.decide, .ocr) stands in front of.
        behind = None
        if m.backend in backends.PROXIES:
            upstream = urlsplit(_flag(m.cmd, "--backend") or "").port
            behind = next((x for x in models or [] if x.port == upstream), None)
        # Its roles reach the endpoint too, on the endpoint's own API.
        via = [] if m.dedicated or behind is None else \
            sorted((self.serving.of(behind.name) or {}).get("roles", {}))
        # A launch that serves a set's role answers to the role's name too.
        # A second copy (ID~2) answers to the model's id.
        copy = None if m.dedicated else proc.copy_of(m.name)
        groups = m.groups + [r for r in [*sorted((served or {}).get("roles", {})), *via,
                                         *([copy] if copy else [])]
                             if r not in m.groups]
        info: dict = {"backend": m.backend, "api": m.api, "port": m.port,
                      "path_prefix": f"/m/{m.name}", "status": status,
                      "group": (groups or [None])[0], "owner": m.owner,
                      "model_path": m.model_path,
                      "runtime": m.runtime[0], "image": m.runtime[1],
                      "image_digest": m.runtime[2], "image_id": m.runtime[3],
                      "gpus": None if m.gpus is None else list(m.gpus),
                      "load": {**self.ledger.counts(m.name, m.pid),
                               "last_hour": self.usage.hour.count(m.name)}}
        if copy:
            info["copy_of"] = copy
        if len(groups) > 1:
            info["groups"] = groups
        if via:
            info["endpoint_roles"] = via
        if served:
            info["roles"] = served["roles"]
            info["sets"] = sets_mod.sets_of(served)
            info["manual"] = served["manual"]
        info["dedicated"] = m.dedicated
        if m.backend == DECIDE:
            # It reads images when the llama-server behind it has an mmproj.
            info["vision"] = bool(behind and "--mmproj" in behind.cmd)
            info["decision"] = True
            info.update(self.decision_spec(m))
            info["eval"] = self.eval_of(m)
        elif m.backend == DECIDER:
            info["vision"] = False
            info["decision"] = True
            info.update(self.decision_spec(m))
            info["eval"] = self.eval_of(m)
        elif m.backend == backends.OCR:
            info["vision"] = True           # it reads pages, if nothing else
            info["decision"] = False
        elif m.backend == OMNI or m.backend in CV_BACKENDS:
            info["vision"] = False
            info["decision"] = False
        if m.api == OPENAI:
            ctx = _flag(m.cmd, *_CTX_FLAGS.get(m.backend, ("--ctx-size", "-c")))
            info["context"] = int(ctx) if ctx and ctx.isdigit() else None
            # llama-server sees through its mmproj; vllm/sglang through the
            # checkpoint's own vision tower.
            info["vision"] = (_hf_vision(m) if m.backend in (VLLM, SGLANG) else
                              litert_has_vision(Path(m.model_path)) if m.backend == LITERT
                              else strata_has_vision(m.model_path, m.cmd) if m.backend == STRATA
                              else "--mmproj" in m.cmd)
            info["embeddings"] = any(a in m.cmd for a in ("--embeddings", "pooling",
                                                          "--is-embedding"))
            info["decision"] = _is_decision(m.model_path)
            par = _flag(m.cmd, "--parallel", "-np", "--max-num-seqs",
                        "--max-running-requests")
            info["parallel"] = int(par) if par and par.isdigit() else None
            info.update(self._slots(m, info["context"], info["parallel"]))
            info["eval"] = self.eval_of(m)
            info["tool_schemas"] = self.tool_schemas_of(m)
        if m.backend == "llama" and m.runtime[0] != "docker" and m.pid:
            info["build"] = _build_of(m.pid)
        elif m.backend == STRATA:
            info["build"] = backends_mod.strata_build(m.cmd)
        info["labels"] = labels_mod.of_instance(
            m.name, m.backend, m.model_path, vision=bool(info.get("vision")),
            decision=bool(info.get("decision")), embeddings=info.get("embeddings"))
        return {"id": m.name, "object": "model", "created": int(m.started_at),
                "owned_by": "llmctl", "llmctl": info}


def pins_mod_path() -> Path:
    from llm_runner import pins
    return pins.path()


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def parked_chats(m: Model) -> int:
    """How many conversations Strata can set aside in RAM besides the ones in
    its slots."""
    try:
        with urllib.request.urlopen(config_mod.local_url(m.port, "/metrics"), timeout=3) as r:
            cache = json.loads(r.read()).get("conversation_cache") or {}
        return int(cache.get("slots") or 0) if cache.get("enabled") else 0
    except (OSError, ValueError, AttributeError, TypeError):
        return 0


def _capacity(gpus: list[gpu_mod.GPU] | None = None) -> dict | None:
    """Free memory of the GPU with the most free, or a Jetson's system memory
    (it's the GPU's too): what a registry before 1.53 places set roles by."""
    known = [g for g in (gpu_mod.gpus() if gpus is None else gpus) if g.free_mib is not None]
    if not known:
        return None
    g = max(known, key=lambda g: g.free_mib)
    return {"free_mib": g.free_mib, "total_mib": g.total_mib, "unified": g.unified}


def _llmctl(*args: str, timeout: float = 900) -> tuple[int, str]:
    """Run llmctl here, as a person would, with no terminal to ask on."""
    import subprocess
    from llm_runner import control
    try:
        r = subprocess.run([*control.llmctl_argv(), *args], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)
    return r.returncode, (r.stdout + r.stderr).strip()


def _tail(text: str, n: int = 3) -> str:
    return " / ".join(line.strip() for line in text.strip().splitlines()[-n:] if line.strip())


def lan_ip() -> str:
    """This machine's address on the default route (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


_TAILNET = ipaddress.ip_network("100.64.0.0/10")


def tailscale_ip() -> str | None:
    """This machine's Tailscale address, None without Tailscale: the source
    address of the route to Tailscale's own resolver (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("100.100.100.100", 9))
            ip = s.getsockname()[0]
    except OSError:
        return None
    return ip if ipaddress.ip_address(ip) in _TAILNET else None


def _is_loopback(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False


def _answers_as(url: str, node: str, timeout: float = 1.0) -> bool:
    """The gateway at ``url`` is up and is ``node`` (not some other machine
    that has the same LAN address on another network)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            return json.loads(r.read()).get("node") == node
    except (OSError, ValueError, AttributeError):
        return False


_MIB = 1024 * 1024
_GPU_TTL = 2.0      # s: one GPU reading serves every gauge of a scrape
# (metric, help, gpu.Reading field, factor to the metric's unit)
_GPU_GAUGES = (
    ("llmctl_gpu_memory_total_bytes", "GPU memory (a Jetson: the machine's memory).",
     "total_mib", _MIB),
    ("llmctl_gpu_memory_used_bytes", "GPU memory in use (a Jetson: MemTotal - MemAvailable).",
     "used_mib", _MIB),
    ("llmctl_gpu_utilization_ratio", "Share of time the GPU was busy, 0..1.", "utilization", 1),
    ("llmctl_gpu_power_watts", "Power draw (a Jetson: the GPU+SoC rail).", "power_w", 1),
    ("llmctl_gpu_power_limit_watts", "Power limit (none on a Jetson).", "power_limit_w", 1),
    ("llmctl_gpu_temperature_celsius", "GPU temperature.", "temperature_c", 1),
    ("llmctl_gpu_clock_hertz", "GPU core (SM) clock.", "clock_mhz", 1e6),
)


class GatewayMetrics:
    """What ``/metrics`` reports. Calls are counted by the gateway the client
    called (a call another gateway hands on is not counted again where it
    lands); ``node`` is where the model that answered runs."""

    def __init__(self, gw: "Gateway"):
        self.gw = gw
        r = self.registry = metrics_mod.Registry()
        lbl = ("model", "node", "backend")
        self.requests = r.counter("llmctl_requests_total",
                                  "Calls answered, by HTTP status.", lbl + ("status",))
        self.errors = r.counter("llmctl_request_errors_total",
                                "Calls that ended in an error, by error code.", lbl + ("code",))
        self.duration = r.histogram("llmctl_request_duration_seconds",
                                    "From the call to its last byte.", lbl)
        self.ttft = r.histogram("llmctl_time_to_first_token_seconds",
                                "Streamed calls: from the call to the first event.", lbl,
                                buckets=metrics_mod.TTFT_BUCKETS)
        self.tokens = r.counter("llmctl_tokens_total",
                                "Tokens from the replies' usage, in (prompt) and out.",
                                lbl + ("direction",))
        self.in_flight = r.gauge("llmctl_requests_in_flight",
                                 "Calls being relayed now.", lbl)
        r.gauge("llmctl_requests_queued", "Calls waiting for a slot in the engine.", lbl,
                collect=self._queued)
        self.spills = r.counter("llmctl_spills_total",
                                "Calls the best instance was too busy for, sent elsewhere.",
                                ("model", "from_node", "to_node"))
        self.spill_waits = r.counter(
            "llmctl_spill_waits_total",
            "Calls queued on a busy instance because the free ones were far slower.",
            ("model", "node"))
        copy = ("model", "node")
        self.soonest = r.counter(
            "llmctl_soonest_calls_total",
            "Calls sent to the copy expected to finish first, by what decided it.",
            copy + ("why",))
        self.soonest_cached = r.counter(
            "llmctl_soonest_cached_tokens_total",
            "Prompt tokens those calls were expected to find cached, and really did.",
            copy + ("kind",))
        self.soonest_wait = r.counter(
            "llmctl_soonest_wait_seconds_total",
            "Time those calls were expected to wait in line, and really did.",
            copy + ("kind",))
        self.failovers = r.counter("llmctl_failovers_total",
                                   "Instances that refused a call before answering.",
                                   ("model", "from_node", "reason"))
        r.gauge("llmctl_node_up", "Cluster nodes seen by this gateway: 1 up, 0 gone.",
                ("node",), collect=self._nodes)
        r.gauge("llmctl_instance_state", "1 for the current state of each local model.",
                ("model", "node", "backend", "state"), collect=self._states)
        self.restarts = r.counter("llmctl_instance_restarts_total",
                                  "Restarts by the gateway's supervisor.", ("model", "node"))
        r.gauge("llmctl_build_info", "The llmctl version.", ("version", "node"),
                collect=lambda: [({"version": __version__, "node": gw.node}, 1)])
        self._seen_nodes: set[str] = set()
        # This machine's GPUs, read once per scrape (every gauge shares it).
        self.read_gpus: Callable[[], list] = gpu_mod.readings
        self.process_mib: Callable[[], dict | None] = gpu_mod.process_mib
        self._gpu_lock = threading.Lock()
        self._gpu_at, self._gpu = 0.0, ([], {})
        for name, help_, attr, scale in _GPU_GAUGES:
            r.gauge(name, help_, ("node", "gpu", "name"), collect=self._gpu_gauge(attr, scale))
        r.gauge("llmctl_model_gpu_memory_bytes",
                "GPU memory of each local model's processes (not on a Jetson, "
                "not for container runtimes).", ("model", "node", "backend"),
                collect=self._model_gpu_memory)

    def _gpu_snapshot(self) -> tuple[list, dict]:
        with self._gpu_lock:
            if time.monotonic() - self._gpu_at > _GPU_TTL:
                models = [m for m in self.gw.local.models()
                          if m.pid and m.runtime[0] != "docker"]
                per_pid = self.process_mib() if models else None
                vram = gpu_mod.tree_mib([m.pid for m in models], per_pid)
                self._gpu = (self.read_gpus(),
                             {m: vram[m.pid] for m in models if vram.get(m.pid) is not None})
                self._gpu_at = time.monotonic()
            return self._gpu

    def _gpu_gauge(self, attr: str, scale: float):
        def collect():
            for g in self._gpu_snapshot()[0]:
                v = getattr(g, attr)
                if v is not None:
                    yield {"node": self.gw.node, "gpu": str(g.index), "name": g.name}, v * scale
        return collect

    def _model_gpu_memory(self):
        for m, mib in self._gpu_snapshot()[1].items():
            yield {"model": m.name, "node": self.gw.node, "backend": m.backend}, mib * _MIB

    def _queued(self):
        for m in self.gw.local.models():
            n = self.gw.local.waiting(m)
            if n is not None:
                yield {"model": m.name, "node": self.gw.node, "backend": m.backend}, n

    def _nodes(self):
        up = {self.gw.node} | {n["node"] for n in self.gw.view.nodes()}
        self._seen_nodes |= up
        for node in sorted(self._seen_nodes):
            yield {"node": node}, 1 if node in up else 0

    def _states(self):
        for d in self.gw.local_described():
            info = d["llmctl"]
            yield {"model": d["id"], "node": self.gw.node, "backend": info["backend"],
                   "state": _STATE_OF.get(info["status"], info["status"])}, 1

    def render(self) -> str:
        return self.registry.render()


def _launches_report() -> list[dict]:
    from llm_runner import cli
    return cli.launches_report()


class Gateway:
    """State shared by the request threads: local models, and in a cluster
    the node's view of the others (plus the registry table on the registry)."""

    def __init__(self, local: LocalModels | None = None,
                 cluster: config_mod.Cluster | None = None, port: int = DEFAULT_PORT,
                 access=None):
        self.local = local or LocalModels()
        self.shelf = sync.Shelf()       # what `llmctl sync` copies from here
        self.launches: Callable[[], list[dict]] = _launches_report      # for `llmctl clone`
        # Who needs an API key: a callable returning the current auth.Policy.
        self.access = access or auth.ConfigPolicy()
        self.cluster = cluster if cluster and cluster.enabled else None
        self.node = cluster.node_name if cluster else socket.gethostname()
        self.priority = cluster.node_priority if cluster else 0
        self.spill = cluster.spill if cluster else True
        # `llmctl config route`: how calls that don't say are routed.
        self.default_route: Callable[[], str | None] = config_mod.Live(
            config_mod.route_from)
        self._own_key = secrets.token_bytes(32)
        self.port = port
        # Lets the registry tell this machine changing networks from another
        # machine using its name.
        self.instance = secrets.token_hex(8)
        self.view = ClusterView()
        # Node URL -> whether this machine reached it at the last probe.
        self._direct: dict[str, bool] = {}
        self.table = RegistryTable(__version__) if self.cluster and self.cluster.registry_serve \
            else None
        self._last_log: tuple | None = None
        self.metrics = GatewayMetrics(self)
        # OTLP span export, when configured (serve() sets it up), and the
        # Phoenix project for each API key name ("*": everything else).
        self.exporter: tracing.Exporter | None = None
        self.trace_projects: dict[str, str] = {}
        # Restarts crashed models; its loop runs in serve().
        self.supervisor = sup_mod.Supervisor(
            on_restart=lambda name: self.metrics.restarts.inc(model=name, node=self.node))
        # Sets (llm_runner.sets): the registry keeps them, every node serves roles.
        # The callables are what tests replace: they read or change this machine.
        self.sets_store = sets_mod.Store(self.local.state_file.with_name("sets.json")) \
            if self.table is not None else None
        self._placing = threading.Lock()
        self.sets_memory: sets_mod.Memory | None = None     # the loop's, once it runs
        self.sets_wake = threading.Event()                  # a pass now (`node drain`)
        self._pins_cache: tuple[tuple, list[dict]] = ((), [])
        self.pins_report: Callable[[], list[dict]] = self._pins_report
        self.gpus: Callable[[], list] = lambda: gpu_mod.gpus()
        self._seen_gpus: list | None = None     # the last heartbeat's reading
        self.capacity: Callable[[], dict | None] = lambda: _capacity(self._seen_gpus)
        self.llmctl: Callable[..., tuple[int, str]] = _llmctl

    @property
    def token(self) -> str | None:
        return self.cluster.token if self.cluster else None

    # -------------------------------------------------------------- models --
    @property
    def mark_key(self) -> bytes:
        """What conversations are fingerprinted with: the same on every node."""
        return self.token.encode() if self.token else self._own_key

    def loads(self, copies: list[Instance], ask: soonest.Ask,
              refused: set[int] = frozenset()) -> dict[int, dict]:
        """Each copy's load for ``ask``, by its ``id()``: from its own node,
        all asked at once, :data:`soonest.ASK_WITHIN` at most; else as its last
        heartbeat has it. ``refused``: copies that just turned the call away."""
        out: dict[int, dict] = {}
        remote: dict[str, list[Instance]] = {}
        for c in copies:
            if not c.local and c.url and self.relay_url(c) is None:
                remote.setdefault(c.url, []).append(c)
        answers: dict[str, tuple[dict, float]] = {}

        def ask_node(url: str, names: list[str]) -> None:
            t0 = time.monotonic()
            req = urllib.request.Request(
                url.rstrip("/") + soonest.LOAD_PATH,
                data=json.dumps({"models": names, "ask": ask.wire()}).encode(),
                headers={"Content-Type": "application/json", TOKEN_HEADER: self.token or ""})
            try:
                with urllib.request.urlopen(req, timeout=soonest.ASK_WITHIN) as r:
                    loads = json.loads(r.read()).get("loads")
            except (OSError, ValueError, AttributeError, http.client.HTTPException):
                return
            if isinstance(loads, dict):
                answers[url] = loads, time.monotonic() - t0
        asking = [threading.Thread(target=ask_node, args=(url, [c.id for c in cs]), daemon=True)
                  for url, cs in remote.items()]
        until = time.monotonic() + soonest.ASK_WITHIN
        for t in asking:
            t.start()
        here = [c.id for c in copies if c.local]
        own = self.local.loads(here, ask) if here else {}
        for t in asking:
            t.join(max(0.0, until - time.monotonic()))
        for c in copies:
            loads, rtt = (own, 0.0) if c.local else answers.get(c.url or "", ({}, 0.0))
            at = soonest.valid(loads.get(c.id))
            out[id(c)] = {**at, "rtt": rtt} if at else \
                soonest.guess(c.info, ask, busy=id(c) in refused)
        return out

    def local_described(self) -> list[dict]:
        """The live local models, plus supervised ones that are down
        (``restarting`` or ``crashed``): routable, so a call gets a 503."""
        models = self.local.models()
        out = [self.local.describe(m, models) for m in models]
        live = {m.name for m in models}
        for d in out:
            t = self.supervisor.state(d["id"])
            d["llmctl"]["restarts"] = t.total_restarts if t else 0
        down = {t.name: t for t in self.supervisor.down() if t.name not in live}
        if down:
            for spec in proc.autostart_list():
                t = down.get(spec.name)
                if t is None:
                    continue
                m = Model(spec.name, 0, spec.port, spec.backend, 0.0, spec.model_path,
                          tuple(spec.cmd), _group_of(vars(spec)),
                          _runtime_of({"runtime": spec.runtime}), spec.owner, spec.dedicated,
                          spec.tool_schemas, _gpus_of(vars(spec)))
                d = self.local.describe(m, models)
                d["llmctl"].update(status=t.state, restarts=t.total_restarts)
                out.append(d)
        return out

    def own_registry(self) -> bool:
        """This gateway is the registry and reports to itself (no hop needed)."""
        return self.table is not None and not self.cluster.registry_url

    def sync_from_table(self) -> None:
        """On the registry, see node changes as they land, not a heartbeat later."""
        if self.own_registry() and self.view.age is not None:
            nodes = [n for n in self.table.snapshot() if n["node"] != self.node]
            self.view.update({"nodes": nodes, "warnings": self.view.warnings,
                              "node_url": self.view.node_url})

    def instances(self, local_only: bool = False) -> list[Instance]:
        out = [Instance(id=d["id"], node=self.node, priority=self.priority, local=True,
                        info=d["llmctl"], created=d["created"])
               for d in self.local_described()]
        return out if local_only else out + self.view.instances()

    @staticmethod
    def entry(cands: list[Instance]) -> dict:
        best = cands[0]
        return {"id": best.id, "object": "model", "created": best.created, "owned_by": "llmctl",
                "llmctl": {**best.info, "node": best.node,
                           # What a request for this id can rely on (1.22).
                           "routing": limits(reachable(cands, best.id, None)),
                           "local": any(c.local for c in cands),
                           "nodes": [{"node": c.node, "priority": c.priority, "local": c.local,
                                      "status": c.status, "port": c.info.get("port"),
                                      "context": c.info.get("context"),
                                      "vision": c.info.get("vision"),
                                      "dedicated": bool(c.info.get("dedicated")),
                                      "parallel": c.info.get("parallel"),
                                      "request_context": request_context(c),
                                      "context_shared": c.info.get("context_shared"),
                                      "build": c.info.get("build"),
                                      "runtime": c.info.get("runtime") or "host",
                                      "image": c.info.get("image"),
                                      "image_digest": c.info.get("image_digest"),
                                      "image_id": c.info.get("image_id"),
                                      "eval": c.info.get("eval"),
                                      "gpus": c.info.get("gpus"),
                                      "load": c.info.get("load")}
                                     for c in cands]}}

    def model_list(self, local_only: bool = False) -> list[dict]:
        insts = self.instances(local_only)
        # A model's copies are one entry, under the id clients call.
        by_id: dict[str, list[Instance]] = {}
        for i in insts:
            by_id.setdefault(i.base, []).append(i)
        # Shared copies first: the entry describes what the id reaches.
        out = []
        for name, copies in by_id.items():
            cands = sorted(order(copies), key=lambda i: i.dedicated)
            e = self.entry(cands)
            if any(c.id != name for c in cands):
                e["id"] = name
                e["llmctl"].update(path_prefix=f"/m/{name}")
                e["llmctl"].pop("copy_of", None)
                for n, c in zip(e["llmctl"]["nodes"], cands):
                    n["model"] = c.id
            out.append(e)
        # A group shows as a model of its own once it has two members on one
        # API (one member is reachable by its group name too, but needn't be
        # listed twice; a role's model and its OCR or decision endpoint aren't
        # two models of one kind).
        by_group: dict[str, list[Instance]] = {}
        for i in insts:
            for g in i.groups if not i.dedicated else ():
                by_group.setdefault(g, []).append(i)
        for name, every in by_group.items():
            per_api = ([i for i in every if i.api == api] for api in API_ORDER)
            members = next((m for m in per_api if len({i.base for i in m}) > 1), [])
            ids = sorted({i.base for i in members})
            if len(ids) > 1 and name not in by_id:
                e = self.entry(order(members))
                e["id"] = name
                e["llmctl"].update(group=name, members=ids, path_prefix=f"/m/{name}",
                                   routing=limits(order(members)))
                e["llmctl"].pop("groups", None)          # the first member's, not this one's
                for n, c in zip(e["llmctl"]["nodes"], order(members)):
                    n["model"] = c.id
                out.append(e)
        return out

    def model_index(self, local_only: bool = False) -> dict:
        """GET /v1/models: the OpenAI list, plus ``llmctl.groups`` and
        ``llmctl.labels``, each name's routing limits (1.22)."""
        return {"object": "list", "data": self.model_list(local_only),
                "llmctl": routing_maps(self.instances(local_only), labels_mod.preferences())}

    # ---------------------------------------------------------------- sets --
    def _pins_report(self) -> list[dict]:
        """This machine's pins for the heartbeat (cli.pins_report), worked out
        again when the pins or the launches change, or a minute on."""
        files = (pins_mod_path(), self.local.state_file, self.local.autostart_file)
        key = tuple(_mtime(f) for f in files) + (int(time.monotonic() // 60),)
        if key != self._pins_cache[0]:
            try:
                from llm_runner import cli
                self._pins_cache = (key, cli.pins_report())
            except Exception as e:       # noqa: BLE001 - never stops the heartbeat
                logs.emit(f"sets: can't list the pins: {e}", event="sets", level="warn")
                self._pins_cache = (key, self._pins_cache[1])
        return self._pins_cache[1]

    def from_registry(self, peer: str) -> bool:
        """A call from the registry's machine (or this one)."""
        if _is_loopback(peer) or peer == lan_ip():
            return True
        if self.cluster is None or not self.cluster.registry_url:
            return False
        from llm_runner import control
        return peer in control._addresses(self.cluster.registry_url)

    def _refresh(self) -> None:
        """After a node change: tell the registry now, not at the next heartbeat."""
        self._pins_cache = ((), self._pins_cache[1])
        if self.cluster is not None:
            self.heartbeat_once()

    def node_roles(self, op: str, req: dict) -> tuple[int, dict]:
        """``/node/v1/roles/OP``, from the registry: start a pin for a role,
        take over a running launch, let a role go, or pin a launch."""
        role, sets = req.get("role"), [str(s) for s in req.get("sets") or []]
        serving = self.local.serving
        if op == "adopt" and req.get("pin") and not any(
                m.name == req.get("launch") for m in self.local.models()):
            # The registry saw it running a moment ago (a heartbeat behind): it
            # has just stopped, so start its pin instead.
            op = "start"
        if op == "start":
            pin = str(req.get("pin") or "")
            found = next((p for p in self.pins_report() if p["name"] == pin), None)
            if found is None:
                return 404, {"error": {"code": "pin_not_found",
                                       "message": f"{self.node} has no pin {pin}."}}
            launch = found["model"]
            if req.get("again"):        # another copy of what is up here: ID~2
                launch = proc.next_copy_name(launch, {
                    m.name for m in self.local.models() if m.pid and proc._alive(m.pid)})
            new = serving.of(launch) is None
            for s in sets:
                serving.add(launch, role, s)
            # On a node with several GPUs the registry says which: it knows
            # what else it is about to start here.
            cards = [str(c) for c in req.get("cards") or [] if isinstance(c, int)]
            code, out = self.llmctl("run", pin,
                                    *(["--again"] if req.get("again") else []),
                                    *(["--on-cards", ",".join(cards)] if cards else []))
            if code != 0:
                if new:
                    serving.forget(launch)
                return 409, {"error": {"code": "start_failed", "message":
                             f"{self.node}: llmctl run {pin} failed: {_tail(out)}"}}
            logs.emit(f"sets: started {pin} ({launch}) for {role} ({', '.join(sets)})",
                      event="sets", action="start", model=launch, role=role, sets=sets)
            self._refresh()
            return 200, {"launch": launch, "message": f"started {pin} on {self.node}"}
        if op == "adopt":
            launch = str(req.get("launch") or "")
            if not any(m.name == launch for m in self.local.models()):
                return 404, {"error": {"code": "model_not_found",
                                       "message": f"{launch} isn't running on {self.node}."}}
            manual = serving.of(launch) is None
            for s in sets:
                serving.add(launch, role, s, manual=manual)
            logs.emit(f"sets: {launch} serves {role} ({', '.join(sets)})", event="sets",
                      action="adopt", model=launch, role=role, sets=sets)
            self._refresh()
            return 200, {"launch": launch, "manual": (serving.of(launch) or {}).get("manual"),
                         "message": f"{launch} on {self.node} serves it"}
        if op == "release":
            freed = []
            drained = self.local.drain.get() is not None
            for s in sets:
                freed += serving.release(role, s, manual_too=drained,
                                         launch=req.get("launch"))
            for launch in freed:
                threading.Thread(target=self._stop_after_requests, args=(launch,),
                                 daemon=True).start()
            if freed:
                logs.emit(f"sets: {role} let go; stopping {', '.join(freed)}", event="sets",
                          action="release", role=role, sets=sets, models=freed)
            self._refresh()
            return 200, {"stopping": freed}
        if op == "own":
            launch = str(req.get("launch") or "")
            if not serving.own(launch):
                return 404, {"error": {"code": "model_not_found",
                                       "message": f"{launch} serves no set on {self.node}."}}
            logs.emit(f"sets: {launch} belongs to its sets now", event="sets", action="own",
                      model=launch)
            self._refresh()
            return 200, {"launch": launch}
        if op == "pin":
            launch, name = str(req.get("launch") or ""), str(req.get("name") or "")
            code, out = self.llmctl("pin", launch, name)
            if code != 0:
                return 409, {"error": {"code": "pin_failed", "message":
                             f"{self.node}: llmctl pin {launch} {name} failed: {_tail(out)}"}}
            self._refresh()
            return 200, {"pin": name, "message": _tail(out)}
        return 404, {"error": {"code": "not_found", "message": f"No node operation {op}."}}

    def _stop_after_requests(self, launch: str, wait: float = 120.0) -> None:
        """Stop a launch no set needs, once its open requests are done (or
        after ``wait`` seconds)."""
        end = time.monotonic() + wait
        while time.monotonic() < end and any(
                k[0] == launch and n for k, n in list(self.local._relaying.items())):
            time.sleep(1)
        if self.local.serving.of(launch):
            return                      # a set took it on again meanwhile
        code, out = self.llmctl("stop", launch)
        logs.emit(f"sets: stopped {launch}" if code == 0 else
                  f"sets: can't stop {launch}: {_tail(out)}", event="sets",
                  level="info" if code == 0 else "warn", action="stop", model=launch)
        self._refresh()

    def _to_node(self, node: dict, op: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            node["url"].rstrip("/") + sets_mod.NODE_PATH + op, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", TOKEN_HEADER: self.token or ""})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"error": {"message": f"HTTP {e.code}"}}
        except (OSError, ValueError) as e:
            return 0, {"error": {"message": f"{node['node']} unreachable: {e}"}}

    def sets_request(self, req: dict) -> tuple[int, dict]:
        """``/registry/v1/sets``: the sets as they stand (``op`` status), or a
        change to them, placed or let go at once (outside the store's lock:
        a start can take minutes, and `set ls` shouldn't wait for it)."""
        store = self.sets_store
        op = req.get("op") or "status"
        lines: list[str] = []
        gone: list[str] = []
        try:
            if op == "pass":
                self.sets_wake.set()
                return 200, self.sets_view(store.load(), [])
            if op == "pin":
                status, reply = self._to_node(self._node_row(str(req.get("node") or "")),
                                              "pin", req)
                if status != 200:
                    raise sets_mod.SetError(reply.get("error", {}).get("message", "failed"))
                return 200, self.sets_view(store.load(), [reply.get("message") or ""])
            if op == "own":
                return 200, self.sets_view(store.load(), self.own(store.load(), req))
            with store.lock:
                data = store.load()
                if op != "status":
                    name = req.get("set")
                    before = {s: list(v["roles"]) for s, v in data["sets"].items()}
                    was_off = {s: list(v["off"]) for s, v in data["sets"].items()}
                    lines.append(sets_mod.apply_op(data, req))
                    store.save(data)
                    if op == "stop":
                        gone = before.get(name, [])
                    elif op == "off":
                        gone = [r for r in data["sets"][name]["off"]
                                if r not in was_off.get(name, [])]
                    elif op == "set-rm":
                        gone = [r for r in before.get(name, [])
                                if r not in data["sets"][name]["roles"]]
        except sets_mod.SetError as e:
            return 400, {"error": {"code": "invalid_set", "message": str(e)}}
        if gone:
            lines += self.release(req.get("set"), gone)
        if op in ("start", "scale", "set-add", "set-new", "role-put") and sets_mod.wanted(data):
            # Placed for every running set; said only for the roles asked about.
            if op == "role-put":
                only = {str(req.get("role"))}
            else:
                st = data["sets"].get(str(req.get("set")), {})
                only = set(st.get("roles") or []) if st.get("active") else set()
            lines += self.place(data, only=only, trim=op == "scale")
            self.sets_wake.set()        # what has to wait for something is the loop's
        return 200, self.sets_view(store.load(), lines)

    def own(self, data: dict, req: dict) -> list[str]:
        """Op ``own``: the models a set took over from a person (started by
        hand) become the set's, so they stop when it lets them go."""
        name = str(req.get("set") or "")
        if name not in data["sets"]:
            raise sets_mod.SetError(f"No set {name}.")
        roles = list(req.get("roles") or data["sets"][name]["roles"])
        for r in roles:
            if r not in data["sets"][name]["roles"]:
                raise sets_mod.SetError(f"{r} isn't in set {name}.")
        lines = []
        for node in self.table.snapshot():
            for m in node.get("models") or []:
                info = m.get("llmctl") or {}
                mine = [r for r in roles if name in (info.get("roles") or {}).get(r, [])]
                if not mine or not info.get("manual"):
                    continue
                status, reply = self._to_node(node, "own", {"launch": m["id"]})
                for r in mine:
                    if status == 200:
                        what = f"{m['id']} on {node['node']} is the set's now"
                        self._set_event(r, "own", what, [name], node=node["node"],
                                        model=m["id"])
                    else:
                        what = reply.get("error", {}).get("message", status)
                    lines.append(f"{r}: {what}")
        return lines or [f"{name}: no model of it was started by hand."]

    def _node_row(self, name: str) -> dict:
        node = next((n for n in self.table.snapshot() if n["node"] == name), None)
        if node is None:
            raise sets_mod.SetError(f"No node {name} in the cluster.")
        return node

    def place(self, data: dict, memory: sets_mod.Memory | None = None,
              now: float | None = None, only: set[str] | None = None,
              trim: bool = False) -> list[str]:
        """Start, take over or let go what the active sets need (sets.plan).
        ``memory``: a pass of the loop (it also moves roles); None: `set start`.
        ``only``: the roles to say where they run or why they can't (what was
        done is said for every role). ``trim``: let go of copies above what's
        wanted too (the loop always does)."""
        lines = []
        with self._placing:
            nodes = self.table.snapshot()
            now = time.monotonic() if now is None else now
            if memory is not None:
                memory.see(nodes, now)
            plan = sets_mod.plan(data, nodes, memory, now, trim=trim)
            by_node = {n["node"]: n for n in nodes}
            broken: set[tuple[str, str | None]] = set()     # (node, pin) that didn't start
            for a in plan.actions:
                if a.kind != "release" and (a.node, a.pin) in broken:
                    continue            # its other copies, and roles that would share it
                body = {"role": a.role, "sets": a.sets, "pin": a.pin, "launch": a.launch,
                        **({"cards": a.cards} if a.cards else {}),
                        **({"again": True} if a.again else {})}
                status, reply = self._to_node(by_node[a.node], a.kind, body)
                if status == 200:
                    launch = reply.get("launch") or a.launch
                    what = (f"started {a.pin} on {a.node}"
                            + (f" as {launch}, another copy" if a.again else "")
                            if a.kind == "start" else
                            f"{a.launch} on {a.node} serves it"
                            + (" (started by hand: kept when let go)"
                               if reply.get("manual") else "")
                            if a.kind == "adopt" else
                            f"let go of {a.launch} on {a.node}"
                            + (", stopping it once its requests are done"
                               if reply.get("stopping") else ""))
                    lines.append(f"{a.role}: {what}")
                    self._set_event(a.role, a.kind, what, a.sets, node=a.node, model=launch)
                    if a.kind == "adopt":
                        self._clear_aside(a.role, a.node)
                else:
                    msg = reply.get("error", {}).get("message", status)
                    lines.append(f"{a.role}: {msg}")
                    if a.kind == "start":
                        broken.add((a.node, a.pin))
                        if memory is not None:
                            memory.failed[(a.role, a.node)] = now
                    self._set_event(a.role, f"{a.kind}_failed", str(msg), a.sets, node=a.node,
                                    level="warn")
            if memory is None:
                for role, copy in plan.met.items():
                    if not any(a.role == role for a in plan.actions) and \
                            (only is None or role in only):
                        lines.append(f"{role}: runs on " + ", ".join(
                            f"{c.node} ({c.launch})" for c in plan.copies[role] or [copy]))
            for role, why in [*plan.unplaced.items(), *plan.waiting.items()]:
                text = why if role in plan.waiting else f"nowhere to run it: {why}"
                if only is None or role in only:
                    lines.append(f"{role}: {text}")
                # The loop says a role's trouble when it changes, not every pass.
                if memory is None or memory.said.get(role) != text:
                    self._set_event(role, "waiting" if role in plan.waiting else "unplaced",
                                    text, level="warn")
            for role, why in plan.short.items():
                have, n = len(plan.copies[role]), sets_mod.instances(data)[role]
                if only is None or role in only:
                    lines.append(f"{role}: {have} of {n} copies: {why}")
                # Said again only when the numbers change: it can stay so for
                # days, while the free memory in the reason moves all the time.
                if memory is None or memory.said.get(role) != f"{have}/{n}":
                    self._set_event(role, "short", f"{have} of {n} copies: {why}")
            if memory is not None:
                for role in list(memory.said):
                    if role not in plan.why():
                        del memory.said[role]
                for role in plan.short:
                    memory.said[role] = \
                        f"{len(plan.copies[role])}/{sets_mod.instances(data)[role]}"
                for role, why in plan.unplaced.items():
                    memory.said[role] = f"nowhere to run it: {why}"
                for role, why in plan.waiting.items():
                    memory.said[role] = why
                memory.remember(plan)
        return lines

    def _set_event(self, role: str, event: str, detail: str, sets: list[str] | None = None,
                   level: str = "info", **fields) -> None:
        """A line in the registry's `llmctl events` (as role:NAME) and its log."""
        model = fields.get("model")
        proc.record_event(f"role:{role}", f"set_{event}", detail,
                          state_dir=self.local.state_file.parent,
                          sets=",".join(sets) if sets else None, launch=model,
                          **{k: v for k, v in fields.items() if k != "model"})
        logs.emit(f"sets: {role}: {detail}", event="sets", level=level, action=event,
                  role=role, **fields)

    def _clear_aside(self, role: str, node: str) -> None:
        with self.sets_store.lock:
            data = self.sets_store.load()
            nodes = data["aside"].get(role) or []
            if node in nodes:
                nodes.remove(node)
                if not nodes:
                    del data["aside"][role]
                self.sets_store.save(data)

    def sets_tick(self, memory: sets_mod.Memory, now: float | None = None) -> list[str]:
        """One pass of the registry's loop: what the active sets need, placed."""
        now = time.monotonic() if now is None else now
        data = self.sets_store.load()
        if now - memory.started < sets_mod.WARM_UP or not sets_mod.wanted(data):
            memory.see(self.table.snapshot(), now)
            return []
        return self.place(data, memory, now)

    def run_sets_loop(self, stop: threading.Event) -> None:
        """The registry keeps the active sets running (docs/sets.md). A pass
        every LOOP_EVERY seconds, or at once when woken (`op: pass`)."""
        memory = self.sets_memory = sets_mod.Memory()
        while not stop.is_set():
            self.sets_wake.wait(sets_mod.LOOP_EVERY)
            self.sets_wake.clear()
            if stop.is_set():
                break
            try:
                self.sets_tick(memory)
            except Exception as e:      # noqa: BLE001 - a bad pass mustn't end the loop
                logs.emit(f"sets: loop: {type(e).__name__}: {e}", event="sets", level="error")

    def wake_registry(self) -> None:
        """Ask the registry's loop for a pass now (this node was drained or
        undrained): the hand-over starts in seconds, not at the next pass."""
        try:
            if self.own_registry():
                self.sets_wake.set()
            elif self.cluster is not None and self.cluster.registry_url:
                self._post_registry(sets_mod.REGISTRY_PATH, {"op": "pass"}, timeout=4)
        except (OSError, ValueError) as e:
            logs.emit(f"sets: can't reach the registry: {e}", event="sets", level="warn")

    def enforce_drain(self) -> list[str]:
        """On a drained node past its deadline: stop every model that still
        serves a set (the other nodes had their chance). Returns their names."""
        if not self.local.drain.overdue():
            return []
        stopped = []
        for launch, entry in self.local.serving.load().items():
            self.local.serving.forget(launch)
            code, out = self.llmctl("stop", launch)
            stopped.append(launch)
            self._drain_event(launch, entry, code, out)
        if stopped:
            self._refresh()
        return stopped

    def _drain_event(self, launch: str, entry: dict, code: int, out: str) -> None:
        roles = ", ".join(sorted(entry["roles"]))
        logs.emit(f"sets: drained: stopped {launch} ({roles})" if code == 0 else
                  f"sets: drained: can't stop {launch}: {_tail(out)}", event="sets",
                  level="info" if code == 0 else "warn", action="drain", model=launch)
        proc.record_event(launch, "stopped", f"node drained; served {roles}", by="drain",
                          state_dir=self.local.state_file.parent)

    def release(self, set_name: str, roles: list[str]) -> list[str]:
        """``set_name`` lets ``roles`` go on every node that serves them for it."""
        lines = []
        for n in self.table.snapshot():
            for role in roles:
                if not any(set_name in ((m.get("llmctl") or {}).get("roles") or {}).get(role, [])
                           for m in n.get("models") or []):
                    continue
                status, reply = self._to_node(n, "release", {"role": role, "sets": [set_name]})
                if status != 200:
                    lines.append(f"{role}: {reply.get('error', {}).get('message', status)}")
                elif reply.get("stopping"):
                    lines.append(f"{role}: stopping {', '.join(reply['stopping'])} on "
                                 f"{n['node']} once its requests are done")
                else:
                    lines.append(f"{role}: let go on {n['node']} (still running: "
                                 "another set uses it, or it was started by hand)")
        return lines

    def sets_view(self, data: dict, lines: list[str] | None = None) -> dict:
        nodes = self.table.snapshot()
        why = sets_mod.plan(data, nodes, self.sets_memory).why()
        return {"message": [x for x in lines or [] if x], "roles": data["roles"],
                "sets": sets_mod.status(data, nodes, why), "nodes": nodes}

    # ---------------------------------------------------------- heartbeats --
    def heartbeat_payload(self) -> dict:
        gpus = self._seen_gpus = self.gpus()
        return {"protocol": PROTOCOL, "version": __version__, "node": self.node,
                "priority": self.priority, "port": self.port,
                "advertise": self.cluster.node_advertise if self.cluster else None,
                # For a registry behind a reverse proxy, which sees the proxy's address.
                "lan": f"http://{lan_ip()}:{self.port}", "instance": self.instance,
                # Every address it may answer at, best first (1.52): the registry
                # uses the first that does.
                "addresses": [f"http://{ip}:{self.port}" for ip in
                              dict.fromkeys((lan_ip(), tailscale_ip()))
                              if ip and not _is_loopback(ip)],
                "models": self.local_described(),
                "pins": self.pins_report(), "capacity": self.capacity(),
                "gpus": [g.as_dict() for g in gpus], "ram": gpu_mod.ram(),
                "drained": self.local.drain.get()}

    def _post_registry(self, path: str, payload: dict, timeout: float = 4) -> tuple[int, dict]:
        req = urllib.request.Request(
            self.cluster.registry_url.rstrip("/") + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", TOKEN_HEADER: self.token or ""})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"error": {"message": f"HTTP {e.code}"}}

    def heartbeat_once(self) -> None:
        payload = self.heartbeat_payload()
        try:
            if self.own_registry():
                if not payload["advertise"]:
                    payload["advertise"] = f"http://{lan_ip()}:{self.port}"
                status, reply = self.table.heartbeat(payload, "127.0.0.1")
            else:
                status, reply = self._post_registry("/registry/v1/heartbeat", payload)
        except (OSError, ValueError) as e:
            status, reply = 0, {"error": {"message": f"registry unreachable: {e}"}}
        if status == 200:
            self.view.update(reply)
        else:
            self.view.fail(reply.get("error", {}).get("message", f"HTTP {status}"))
        self._log_state()

    def probe_nodes(self) -> None:
        """Check that each node answers at the address the registry gave. A
        laptop away from home can't reach LAN addresses: its calls for those
        nodes then go through the registry instead (``relay_url``)."""
        if self.cluster is None or self.own_registry() or not self.cluster.registry_url:
            return
        direct = {n["url"]: _answers_as(n["url"], n["node"]) for n in self.view.nodes()}
        for n in self.view.nodes():
            if direct[n["url"]] != self._direct.get(n["url"], True):
                logs.emit(f"cluster: {n['node']} at {n['url']} " +
                          ("answers again; calling it directly" if direct[n["url"]] else
                           f"does not answer; its calls go through the registry "
                           f"({self.cluster.registry_url})"), event="cluster",
                          level="info" if direct[n["url"]] else "warn", peer=n["node"])
        self._direct = direct

    def probe_table(self) -> None:
        """On the registry: find the address each node answers at, as itself.
        A laptop away from home reports a LAN address nobody here can reach (or
        that is some other machine's here); its Tailscale one may work."""
        if self.table is None:
            return
        nodes = [(name, urls) for name, urls in self.table.targets() if name != self.node]
        if not nodes:
            return
        with ThreadPoolExecutor(max_workers=16) as pool:
            asked = [(name, urls, [pool.submit(_answers_as, u, name, timeout=2.0) for u in urls])
                     for name, urls in nodes]
        for name, urls, answers in asked:
            url = next((u for u, a in zip(urls, answers) if a.result()), None)
            done = self.table.probed(name, url)
            if done is None:
                continue
            node, old_url, was_reachable = done
            if was_reachable and not node.reachable:
                logs.emit(f"cluster: {name} does not answer at {' or '.join(urls)}; calls go to "
                          "other copies of its models", event="cluster", level="warn", peer=name)
            elif node.reachable and (node.url != old_url or not was_reachable):
                logs.emit(f"cluster: {name} answers at {node.url}", event="cluster", peer=name)
        self.sync_from_table()

    def without_unreachable(self, cands: list[Instance]) -> list[Instance]:
        """``cands`` less those on nodes neither the registry nor this machine
        reaches; all of them when nothing else is left (the probe may be wrong)."""
        return [c for c in cands if c.local or c.reachable
                or self._direct.get(c.url, False)] or cands

    def relay_url(self, c: Instance) -> str | None:
        """The registry's URL when ``c``'s node didn't answer the last probe,
        else None (call it directly)."""
        if c.local or self.cluster is None or not self.cluster.registry_url:
            return None
        if self._direct.get(c.url, True) or c.url == self.cluster.registry_url:
            return None
        return self.cluster.registry_url

    def _log_state(self) -> None:
        nodes = sorted(n["node"] for n in self.view.nodes())
        state = (self.view.error, tuple(self.view.warnings), tuple(nodes))
        if state == self._last_log:
            return
        self._last_log = state
        if self.view.error:
            logs.emit(f"cluster: {self.view.error}", event="cluster", level="error")
        else:
            logs.emit(f"cluster: node {self.node} (priority {self.priority}) at "
                      f"{self.view.node_url}; other nodes: {', '.join(nodes) or '(none)'}",
                      event="cluster", nodes=nodes)
        for w in self.view.warnings:
            logs.emit(f"cluster warning: {w}", event="cluster", level="warn")

    def run_heartbeats(self, stop: threading.Event) -> None:
        last_sent, last_mtime = 0.0, None
        last_drain = _mtime(self.local.drain.path)
        while not stop.is_set():
            mtime = _mtime(self.local.state_file)
            drain = _mtime(self.local.drain.path)
            if time.monotonic() - last_sent >= HEARTBEAT_EVERY or mtime != last_mtime \
                    or drain != last_drain:
                last_sent, last_mtime = time.monotonic(), mtime
                self.heartbeat_once()
                self.probe_table()
                self.probe_nodes()
                if drain != last_drain:
                    last_drain = drain
                    self.wake_registry()
            try:
                self.enforce_drain()
            except Exception as e:      # noqa: BLE001 - never ends the heartbeats
                logs.emit(f"sets: drain: {type(e).__name__}: {e}", event="sets", level="error")
            stop.wait(1.0)

    def goodbye(self) -> None:
        if self.cluster is None:
            return
        if self.own_registry():
            self.table.goodbye(self.node)
            return
        try:
            self._post_registry("/registry/v1/goodbye", {"node": self.node}, timeout=2)
        except (OSError, ValueError):
            pass

    def status(self) -> dict:
        age = self.view.age
        return {"node": self.node, "priority": self.priority, "version": __version__,
                "protocol": PROTOCOL, "cluster": self.cluster is not None,
                "registry": (self.cluster.registry_url or "self") if self.cluster else None,
                "registry_serve": self.table is not None,
                "registry_ok": self.cluster is not None and self.view.error is None
                and age is not None,
                "last_heartbeat_age": None if age is None else round(age, 1),
                "error": self.view.error, "warnings": self.view.warnings,
                "node_url": self.view.node_url,
                "drained": self.local.drain.get(),
                "local_models": [d["id"] for d in self.local_described()],
                "nodes": [{k: n[k] for k in ("node", "url", "priority", "version", "age")}
                          | {"models": [m["id"] for m in n.get("models", [])],
                             "drained": n.get("drained"),
                             "reachable": n.get("reachable") is not False}
                          for n in self.view.nodes()]}


# llama-server's `timings` → span attributes (llmctl.<name>): numbers only.
_TIMINGS = {"prompt_ms": "prefill_ms", "prompt_n": "prefill_tokens", "cache_n": "cached_tokens",
            "predicted_ms": "decode_ms", "predicted_per_second": "decode_tokens_per_s"}


def _last_event(body: bytes, key: bytes) -> dict:
    """The last SSE event whose data names ``key``."""
    for line in reversed(body.split(b"\n")):
        if line.startswith(b"data:") and key in line:
            try:
                doc = json.loads(line[5:])
            except ValueError:
                continue
            return doc if isinstance(doc, dict) else {}
    return {}


def _reply_meta(body: bytes, stream: bool) -> tuple[dict | None, str | None, dict | None]:
    """``usage``, ``error.code`` and llama-server's ``timings`` (renamed, see
    _TIMINGS) from a reply body (JSON), or from the last SSE events that
    carry them. Nothing else of a reply is kept."""
    if not body:
        return None, None, None
    if stream:
        doc, timed = _last_event(body, b'"usage"'), _last_event(body, b'"timings"')
    else:
        try:
            doc = json.loads(body)
        except ValueError:
            return None, None, None
        doc = doc if isinstance(doc, dict) else {}
        timed = doc
    usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else None
    err = doc.get("error")
    code = err.get("code") if isinstance(err, dict) and isinstance(err.get("code"), str) \
        else None
    t = timed.get("timings") if isinstance(timed.get("timings"), dict) else {}
    timings = {name: round(t[k], 1) if isinstance(t[k], float) else t[k]
               for k, name in _TIMINGS.items()
               if isinstance(t.get(k), (int, float)) and not isinstance(t.get(k), bool)}
    return usage, code, timings or None


def _exactly(cands: list[Instance], name: object) -> list[Instance]:
    """On a hop: the copy it names. The gateway that sent it has chosen between
    ``ID`` and ``ID~2`` (which answers to ``ID`` too), and tries the other
    itself if this one can't take the call."""
    return [c for c in cands if c.id == name] or cands


def make_handler(gw: Gateway):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "llmctl-gateway"
        # Headers and body go out as separate small writes; with Nagle on, the
        # body waits for the client's delayed ACK (~40 ms on Linux) on every
        # keep-alive reply, and every SSE chunk after the first is held back too.
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):  # one line per request, to the log file
            if not logs.is_json():           # JSON mode writes its own (_record)
                print(f"{self.address_string()} {fmt % args}", flush=True)

        # ---------------------------------------------------------- replies --
        def _json(self, status: int, payload: dict, headers: dict | None = None) -> None:
            body = json.dumps(payload).encode()
            self._replied = True
            self._obs["status"] = status
            self.send_response(status)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("X-Request-Id", self._obs["rid"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _error(self, status: int, code: str, message: str,
                   headers: dict | None = None) -> None:
            self._obs["code"] = code
            kind = "invalid_request_error" if status < 500 else "server_error"
            self._json(status, {"error": {"message": message, "type": kind,
                                          "param": "model" if "model" in code else None,
                                          "code": code}}, headers)

        def _unavailable(self, name: str, down: tuple[str, int | None]) -> None:
            """503 for a model that is configured here but not answering."""
            why, wait = down
            self._error(503, "model_unavailable", f"{name} is unavailable: {why}",
                        {"Retry-After": str(wait)} if wait is not None else None)

        def _configured_down(self, name: str | None) -> tuple[str, int | None] | None:
            """Why ``name`` (a model or group in this machine's autostart
            manifest, or one held for a planned restart) isn't running, and
            the Retry-After to send; None if it isn't configured here."""
            if not name:
                return None
            if held := self._held(name):
                return held
            for spec in proc.autostart_list():
                if spec.backend != GATEWAY and (
                        name == spec.name or (not spec.dedicated and name in _groups(spec.group))):
                    if spec.paused:
                        return "it is paused (`llmctl resume`)", None
                    t = gw.supervisor.state(spec.name)
                    return (f"it is {t.state}" if t else "it is not running",
                            gw.supervisor.retry_after(spec.name))
            return None

        @staticmethod
        def _loading(name: str) -> bool:
            m = next((m for m in gw.local.models() if m.name == name), None)
            return m is not None and gw.local.status(m, fresh=True) == "loading"

        @staticmethod
        def _held(name: str) -> tuple[str, int | None] | None:
            for held, h in proc.holds().items():
                if name == held or name in _groups(h.get("group")):
                    if h.get("by") == "stop":       # not coming back: no Retry-After
                        return "it is being stopped (llmctl stop)", None
                    if h.get("by") == "eval":
                        left = int(h["eval_until"] - time.time()) if h.get("eval_until") else 0
                        return ("it is being evaluated (llmctl eval)",
                                max(1, left) if left > 0 else HELD_RETRY_AFTER)
                    return f"it is being restarted ({h.get('reason')})", HELD_RETRY_AFTER
            return None

        def _body(self) -> bytes | None:
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                out = bytearray()
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size == 0:
                        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                            pass
                        return bytes(out)
                    out += self.rfile.read(size)
                    self.rfile.readline()
                    if len(out) > MAX_BODY:
                        return None
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return None
            return self.rfile.read(n) if n else b""

        def _key_ok(self) -> bool:
            """An API key, when this caller needs one (see auth.py)."""
            policy = gw.access()
            if policy.mode == auth.OFF or not policy.needs_key(self.client_address[0],
                                                              self.headers):
                return True
            if policy.key_name(self.headers):
                return True
            sent = bool(self.headers.get("Authorization") or self.headers.get("X-Api-Key"))
            self._error(401, "invalid_api_key",
                        "Wrong API key." if sent else
                        "This gateway needs an API key: Authorization: Bearer <key>.")
            return False

        def _authorized(self) -> bool:
            if token_ok(gw.token, self.headers.get(TOKEN_HEADER)):
                return True
            self._error(401, "unauthorized", "Missing or wrong cluster token."
                        if gw.token else "This gateway is not in a cluster.")
            return False

        # ---------------------------------------------------------- routing --
        def _handle(self) -> None:
            self._replied = False
            self._raw, self._payload, self._asked = b"", None, None     # see _ask
            self._call: soonest.Call | None = None
            sent_id = self.headers.get("X-Request-Id") or ""
            # What /metrics and the request log learn about this call (_record).
            self._obs = {"t0": time.monotonic(), "count": False, "inst": None,
                         "status": None, "code": None, "ttft": None, "usage": None,
                         "rid": sent_id if _REQUEST_ID.fullmatch(sent_id) else uuid.uuid4().hex,
                         "failovers": 0, "bytes": 0, "trace": None, "timings": None,
                         "why": None, "choice": None, "sent": None}
            self._trace = tracing.Context.from_headers(self.headers)
            path = self.path.partition("?")[0]
            key = None
            if gw.exporter is not None and gw.trace_projects:
                key = gw.access().key_name(self.headers)
                project = gw.trace_projects.get(key or "")
                self._trace.project = project if project is not None else \
                    gw.trace_projects.get("*")
            self._span = self._trace.span(
                f"{self.command} {path}", tracing.SERVER, **{
                    "http.request.method": self.command, "url.path": path,
                    "llmctl.request_id": self._obs["rid"], "llmctl.node": gw.node,
                    "llmctl.key_name": key})
            self._obs["trace"] = {"trace_id": self._trace.trace_id}
            try:
                self._route()
            except Exception as e:  # never drop a connection without an answer
                import traceback
                traceback.print_exc()
                self.close_connection = True
                if not self._replied:
                    self._error(500, "gateway_error", f"llmctl gateway: {type(e).__name__}: {e}")
            finally:
                self._record()

        def _record(self) -> None:
            o = self._obs
            self._log_request()
            self._export_span()
            c = o["inst"]
            # Recorded where the model runs, so a hop counts too (not metrics:
            # the gateway that took the call counts those). Only what the
            # engine answered: the gateway's own errors carry a code.
            if c is not None and c.local and o["status"] is not None and \
                    o["code"] in (None, "client_left"):
                gw.local.note_used(c.id)
            if not o["count"]:
                return
            lbl = {"model": c.id if c else "", "node": c.node if c else "",
                   "backend": (c.info.get("backend") or "") if c else ""}
            m = gw.metrics
            status = o["status"] or 0
            m.requests.inc(**lbl, status=str(status))
            if status >= 400 or o["code"]:
                m.errors.inc(**lbl, code=o["code"] or f"http_{status}")
            if c is not None:
                m.duration.observe(time.monotonic() - o["t0"], **lbl)
                if o["ttft"] is not None:
                    m.ttft.observe(o["ttft"], **lbl)
                usage = o["usage"] or {}
                for direction, key in (("in", "prompt_tokens"), ("out", "completion_tokens")):
                    if isinstance(usage.get(key), int):
                        m.tokens.inc(usage[key], **lbl, direction=direction)
                if o["why"]:
                    self._record_choice(c, o)

        def _record_choice(self, c: Instance, o: dict) -> None:
            """How a call routed `soonest` turned out, next to what was expected."""
            m, copy, choice = gw.metrics, {"model": c.id, "node": c.node}, o["choice"]
            m.soonest.inc(**copy, why=o["why"])
            if choice is None or o["status"] != 200:
                return
            cached = soonest.cached_tokens(o["usage"], o["timings"])
            if cached is not None:
                m.soonest_cached.inc(choice.cached, **copy, kind="expected")
                m.soonest_cached.inc(cached, **copy, kind="real")
            waited = soonest.waited(time.monotonic() - o["sent"], o["timings"])
            if waited is not None:
                m.soonest_wait.inc(choice.line, **copy, kind="expected")
                m.soonest_wait.inc(waited, **copy, kind="real")

        def _export_span(self) -> None:
            path = self.path.partition("?")[0]
            if gw.exporter is None or not self._trace.exported or path in OPEN_PATHS \
                    or path.startswith("/metrics") or path in (
                        soonest.LOAD_PATH, sync.MODELS_PATH, sync.FILE_PATH,
                        clone.LAUNCHES_PATH):
                return
            o, c = self._obs, self._obs["inst"]
            usage = o["usage"] or {}
            self._span.error = (o["status"] or 0) >= 500 or o["code"] == "model_unavailable"
            self._span.end(**{
                "http.response.status_code": o["status"], "error.type": o["code"],
                "llmctl.model": c.id if c else None,
                "llmctl.backend": c.info.get("backend") if c else None,
                "llmctl.served_by": c.node if c else None,
                "llmctl.ttft_ms": None if o["ttft"] is None else round(o["ttft"] * 1000, 1),
                "gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
                "gen_ai.usage.output_tokens": usage.get("completion_tokens"),
                "llmctl.failovers": o["failovers"] or None,
                **{f"llmctl.{k}": v for k, v in (o["timings"] or {}).items()}})
            gw.exporter.submit(self._span)

        def _log_request(self) -> None:
            """JSON mode: one line per call, without bodies. Probes and scrapes
            (health, /metrics) are left out."""
            if not logs.is_json():
                return
            path = self.path.partition("?")[0]
            if path in OPEN_PATHS or path.startswith("/metrics") or path == soonest.LOAD_PATH:
                return
            o, c = self._obs, self._obs["inst"]
            usage = o["usage"] or {}
            logs.request({
                "request_id": o["rid"], "trace_id": (o["trace"] or {}).get("trace_id"),
                "method": self.command, "path": path,
                "model": c.id if c else None, "backend": c.info.get("backend") if c else None,
                "served_by": c.node if c else None, "status": o["status"], "code": o["code"],
                "duration_ms": round((time.monotonic() - o["t0"]) * 1000, 1),
                "ttft_ms": None if o["ttft"] is None else round(o["ttft"] * 1000, 1),
                "tokens_in": usage.get("prompt_tokens"),
                "tokens_out": usage.get("completion_tokens"),
                "tokens_cached": soonest.cached_tokens(o["usage"], o["timings"]),
                "why": o["why"],
                "bytes_out": o["bytes"], "failovers": o["failovers"] or None,
                "client": self.address_string()}, f"{self.command} {path} {o['status']}")

        def _metrics_ok(self) -> bool:
            """Scrapes: the scrape-only token when one is set, else the API-key
            policy (``/v1`` callers' keys)."""
            policy = gw.access()
            if policy.mode == auth.OFF or not policy.needs_key(self.client_address[0],
                                                              self.headers):
                return True
            if policy.metrics_token:
                if policy.is_metrics_token(self.headers):
                    return True
                self._error(401, "invalid_api_key", "Scrapes need the metrics token: "
                            "Authorization: Bearer <token> (`llmctl gateway metrics-token`).")
                return False
            return self._key_ok()

        def _metrics(self, path: str) -> None:
            if path == "/metrics":
                body = gw.metrics.render().encode()
                ctype = "text/plain; version=0.0.4; charset=utf-8"
            elif path == "/metrics/sd":
                host = self.headers.get("Host") or f"{lan_ip()}:{gw.port}"
                body = json.dumps([
                    {"targets": [host],
                     "labels": {"__metrics_path__": f"/metrics/backends/{m.name}",
                                "model": m.name, "node": gw.node, "backend": m.backend}}
                    for m in gw.local.models() if m.backend in _METRICS_BACKENDS]).encode()
                ctype = "application/json"
            else:
                name = unquote(path[len("/metrics/backends/"):])
                m = next((x for x in gw.local.models() if x.name == name), None)
                if m is None or m.backend not in _METRICS_BACKENDS:
                    return self._error(404, "model_not_found",
                                       f"No local model \"{name}\" with engine metrics.")
                text = gw.local.backend_metrics(m)
                if text is None:
                    return self._error(503, "model_unavailable",
                                       f"{name}'s engine is not answering /metrics.")
                body = metrics_mod.add_labels(text, {"model": m.name, "node": gw.node,
                                                     "backend": m.backend}).encode()
                ctype = "text/plain; version=0.0.4; charset=utf-8"
            self._replied = True
            self._obs["status"] = 200
            self.send_response(200)
            self.send_header("X-Request-Id", self._obs["rid"])
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _route(self) -> None:
            path, _, query = self.path.partition("?")
            body = self._body()
            if body is None:
                self.close_connection = True
                return self._error(413, "body_too_large", f"Body over {MAX_BODY >> 20} MiB.")

            if path.startswith("/registry/v1/"):
                return self._registry(path, body)
            if path.startswith(sets_mod.NODE_PATH):
                return self._node_roles(path, body)
            if path.startswith("/control/v1/"):
                return self._control(path, body)
            if path == soonest.LOAD_PATH:
                return self._node_load(body)
            if path == sync.MODELS_PATH:
                return self._node_models(body)
            if path == sync.FILE_PATH:
                return self._node_file(body)
            if path == clone.LAUNCHES_PATH:
                return self._node_launches(body)
            # A request from another gateway: authenticated, and never sent on.
            hop = HOP_HEADER in self.headers
            if hop and not self._authorized():
                return
            self._raw = body
            is_metrics = path in METRICS_PATHS or path.startswith("/metrics/backends/")
            if not hop and path not in OPEN_PATHS and not is_metrics and not self._key_ok():
                return
            if path == "/cluster/v1/status":
                return self._json(200, gw.status())
            if not hop and self.command in ("GET", "HEAD") and (
                    path in METRICS_PATHS or path.startswith("/metrics/backends/")):
                return self._metrics(path) if self._metrics_ok() else None

            if path.startswith("/m/"):
                self._obs["count"] = not hop
                name, _, rest = path[3:].partition("/")
                name, node = split_pin(unquote(name))
                insts = gw.instances(local_only=hop)
                cands = order(reachable([i for i in insts if i.answers_to(name)
                                     and (node is None or i.node == node)], name, node))
                if not cands and node is None and (down := self._configured_down(name)):
                    return self._unavailable(name, down)
                if not cands:
                    where = f" on node \"{node}\"" if node else ""
                    return self._error(404, "model_not_found",
                                       f"No running model named \"{name}\"{where}. Running: "
                                       + (", ".join(sorted({i.id for i in insts})) or "(none)"))
                try:
                    route = None if hop else self._route_wanted()
                    cands = rank(cands, route)
                except Unroutable as e:
                    return self._error(e.status, e.code, e.message)
                if hop:
                    cands = _exactly(cands, name)
                rivals = None if hop else self._rivals(cands, name, route)
                local_path = "/" + rest + ("?" + query if query else "")
                fixed: list[bytes] = []

                def raw_body_for(c: Instance) -> bytes:
                    if not self._reshape_tools(c):
                        return body
                    if not fixed:
                        try:
                            doc = tool_schemas.for_llama(json.loads(body)) if body else None
                        except ValueError:
                            doc = None
                        fixed.append(json.dumps(doc).encode() if doc is not None else body)
                    return fixed[0]
                return self._forward(cands, lambda c: local_path if c.local
                                     else f"/m/{c.id}{local_path}", raw_body_for, rivals)

            if path.startswith("/v2/models/"):
                return self._kserve(path, query, body, hop)

            if path in ("/health", "/healthz", "/"):
                return self._json(200, {"status": "ok", "node": gw.node,
                                        "models": len(gw.local.models())})
            if path == "/readyz":
                ready, models = gw.local.readiness()
                return self._json(200 if ready else 503,
                                  {"status": "ready" if ready else "not_ready",
                                   "models": models})
            if path == "/v1/models" and self.command in ("GET", "HEAD"):
                return self._json(200, gw.model_index(hop))
            if path.startswith("/v1/models/") and self.command in ("GET", "HEAD"):
                name = unquote(path[len("/v1/models/"):])
                m = next((m for m in gw.model_list(hop) if m["id"] == name), None)
                if m is None:
                    return self._error(404, "model_not_found", f"No running model \"{name}\".")
                return self._json(200, m)

            api = SYSTEMONE if path.rstrip("/") in ("/v1/systemone", "/v1/decisions",
                                                    "/v1/spec", "/v1/systemone/spec") else \
                OCR if path.rstrip("/") in ("/v1/ocr", "/v1/ocr/spec") else \
                IMAGES if path.startswith("/v1/images/") else OPENAI
            self._obs["count"] = not hop
            payload = None
            ctype = self.headers.get("Content-Type", "")
            if body and not ctype.startswith("multipart/"):
                # Parsed whatever the declared type: `curl -d` says form-urlencoded.
                try:
                    payload = json.loads(body)
                except ValueError:
                    if "json" in ctype:
                        return self._error(400, "invalid_json", "Body is not valid JSON.")
            self._payload = payload
            by_header = not isinstance(payload, dict)
            requested = self.headers.get("X-Model") if by_header else payload.get("model")
            if api == OCR and by_header and requested is None and \
                    (field := _form_model(ctype, body)):
                # An uploaded document can't name its model in JSON.
                self.headers["X-Model"] = requested = field
            covers = calibration_wanted(payload) if api == SYSTEMONE else None
            try:
                route = None if hop else self._route_wanted()
                # An image pipeline takes its input images itself (edits), as
                # an OCR endpoint does its documents.
                cands = pick(gw.instances(local_only=hop), requested, api,
                             needs_vision=api not in (IMAGES, OCR) and has_images(payload),
                             prefer=labels_mod.preferences(),
                             route=route,
                             needs=decision_needs(payload) if api == SYSTEMONE else None,
                             calibration=covers)
            except Unroutable as e:
                name, pin = split_pin(requested) if isinstance(requested, str) else (None, None)
                if e.code == "model_not_found" and pin is None and \
                        (down := self._configured_down(name)):
                    return self._unavailable(name, down)
                return self._error(e.status, e.code, e.message)
            if hop:
                cands = _exactly(cands, requested)
            if hop and self.headers.get(SPILL_HEADER) == "1":
                cands = [c for c in cands if not gw.local.busy(c.id)]
                if not cands:
                    return self._busy()
            # A prefix, group, pin or nothing was sent: each instance gets its
            # own exact name (vLLM insists on it; a hop routes by it).
            # A llama.cpp model here gets tool schemas it can read (tool_schemas).
            bodies: dict[tuple[str, bool], bytes] = {}
            reshaped = None if by_header else tool_schemas.for_llama(payload)

            def body_for(c: Instance) -> bytes:
                use = reshaped if reshaped is not None and self._reshape_tools(c) else None
                if use is None and (by_header or requested == c.id):
                    return body
                key = (c.id, use is not None)
                if key not in bodies:
                    bodies[key] = json.dumps({**(use or payload), "model": c.id}).encode()
                return bodies[key]
            if by_header and requested is not None:
                self.headers.replace_header("X-Model", cands[0].id)
            rivals = None if hop else self._rivals(cands, requested, route,
                                                   covers[0] if covers else frozenset())
            return self._forward(cands, lambda c: self.path, body_for, rivals)

        def _rivals(self, cands: list[Instance], requested: object, route: Route | None,
                    calibrated: frozenset[str] = frozenset()) -> list[Instance] | None:
            """The copies that compete for this call, when it goes to the one
            that finishes first; None when it is routed some other way.

            A set's role: all its copies. Anything else: the copies of the
            model that comes first. It is asked for by the route header, else
            by `llmctl config route`, else by a role having several copies."""
            first = cands[0]
            if self.command != "POST" or not soonest.works(self.path) \
                    or first.api in (IMAGES, KSERVE) or first.status != "ready":
                return None
            name = split_pin(requested)[0] if isinstance(requested, str) else ""
            role = name[len(ROLE_PREFIX):] if name.startswith(ROLE_PREFIX) else name
            by_role = role in first.roles and (
                role != name or not any(name in (c.id, c.base) for c in cands))

            def covered(c: Instance) -> bool:
                return c.info.get("model_key") in calibrated
            out = [c for c in cands if c.status == "ready" and covered(c) == covered(first)
                   and (role in c.roles if by_role else c.base == first.base)]
            mode = (route.mode if route else None) or gw.default_route()
            if mode is None and by_role and len(out) > 1 and gw.spill:
                mode = SOONEST
            return out if mode == SOONEST else None

        def _ask(self) -> soonest.Ask:
            """This call as :mod:`soonest` sees it, worked out once."""
            if self._asked is None:
                doc = self._payload
                try:
                    if doc is None and self._raw[:1] in (b"{", b" ", b"\n"):
                        doc = json.loads(self._raw)
                    self._asked = soonest.ask_of(doc, self.path, gw.mark_key,
                                                 self.headers.get(soonest.SESSION_HEADER))
                except (ValueError, TypeError, AttributeError, RecursionError):
                    # Whatever is wrong with it, the engine will say.
                    self._asked = soonest.Ask(size=len(self._raw))
            return self._asked

        def _reshape_tools(self, c: Instance) -> bool:
            """Whether a request to ``c`` gets its tool schemas reshaped: a model
            on this node (another node does it for its own) whose llama.cpp
            parser drops parameters, not started with ``--tool-schemas as-is``,
            unless the client asked for them as they are."""
            return c.local and bool((c.info.get("tool_schemas") or {}).get("reshaped")) and \
                (self.headers.get(tool_schemas.HEADER) or "").strip().lower() != \
                tool_schemas.AS_IS

        def _route_wanted(self) -> Route | None:
            """The client's X-Llmctl-Route/-Suites/-Min-Score (raises Unroutable)."""
            h = self.headers
            if not any(h.get(k) for k in (ROUTE_HEADER, SUITES_HEADER, MIN_SCORE_HEADER)):
                return None
            return parse_route(h.get(ROUTE_HEADER), h.get(SUITES_HEADER),
                               h.get(MIN_SCORE_HEADER))

        def _kserve(self, path: str, query: str, body: bytes, hop: bool) -> None:
            """Triton's HTTP API (``/v2/models/<m>/...``) for CV models: routed by
            the name in the path (an id, group, prefix or ``name@node``), which
            each instance gets as its own exact name; the body (JSON, or the
            binary tensor extension) passes through as is."""
            self._obs["count"] = not hop
            name, _, rest = path[len("/v2/models/"):].partition("/")
            name = unquote(name)
            try:
                cands = pick(gw.instances(local_only=hop), name, KSERVE,
                             prefer=labels_mod.preferences())
            except Unroutable as e:
                bare, pin = split_pin(name)
                if e.code == "model_not_found" and pin is None and \
                        (down := self._configured_down(bare)):
                    return self._unavailable(bare, down)
                return self._error(e.status, e.code, e.message)
            if hop and self.headers.get(SPILL_HEADER) == "1":
                cands = [c for c in cands if not gw.local.busy(c.id)]
                if not cands:
                    return self._busy()
            tail = (f"/{rest}" if rest else "") + (f"?{query}" if query else "")

            def path_for(c: Instance) -> str:
                own = f"/v2/models/{quote(c.id, safe='')}{tail}"
                return own if c.local else f"/m/{quote(c.id, safe='')}{own}"
            return self._forward(cands, path_for, lambda c: body)

        def _busy(self) -> None:
            self._obs.update(status=503, code="busy")
            body = json.dumps({"error": {"message": "all slots busy", "type": "server_error",
                                         "param": None, "code": "busy"}}).encode()
            self._replied = True
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Request-Id", self._obs["rid"])
            self.send_header(BUSY_HEADER, "1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _registry(self, path: str, body: bytes) -> None:
            if gw.table is None:
                return self._error(404, "not_a_registry",
                                   "This gateway is not the registry (`llmctl registry serve`).")
            if not self._authorized():
                return
            if path == "/registry/v1/nodes" and self.command == "GET":
                return self._json(200, {"registry_version": __version__, "protocol": PROTOCOL,
                                        "nodes": gw.table.snapshot()})
            try:
                payload = json.loads(body or b"{}")
            except ValueError:
                return self._error(400, "invalid_json", "Body is not valid JSON.")
            if path == "/registry/v1/heartbeat" and self.command == "POST":
                peer = self.client_address[0]
                if _is_loopback(peer):
                    peer = lan_ip()      # a node on this machine: others can't use 127.0.0.1
                status, reply = gw.table.heartbeat(
                    payload, peer, proxied=gw.access().via_proxy(peer, self.headers))
                gw.sync_from_table()
                return self._json(status, reply)
            if path == sets_mod.REGISTRY_PATH and self.command == "POST":
                if not isinstance(payload, dict):
                    return self._error(400, "invalid_json", "Send a JSON object.")
                status, reply = gw.sets_request(payload)
                return self._json(status, reply)
            if path == "/registry/v1/goodbye" and self.command == "POST":
                gw.table.goodbye(str(payload.get("node", "")))
                gw.sync_from_table()
                return self._json(200, {"ok": True})
            return self._error(404, "not_found", f"No registry endpoint {self.command} {path}.")

        def _node_roles(self, path: str, body: bytes) -> None:
            """The registry placing a set's role here (Gateway.node_roles)."""
            if not self._authorized():
                return
            peer = self.client_address[0]
            if not gw.from_registry(peer):
                return self._error(403, "forbidden", "Only the registry places roles here.")
            if self.command != "POST":
                return self._error(405, "method_not_allowed", "POST only.")
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                return self._error(400, "invalid_json", "Body is not valid JSON.")
            if not isinstance(req, dict):
                return self._error(400, "invalid_json", "Send a JSON object.")
            status, reply = gw.node_roles(path[len(sets_mod.NODE_PATH):], req)
            return self._json(status, reply)

        def _node_load(self, body: bytes) -> None:
            """Another gateway choosing between copies: what the ones here
            have to do before and for its call."""
            if not self._authorized():
                return
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                req = None
            if not isinstance(req, dict) or not isinstance(req.get("models"), list):
                return self._error(400, "invalid_json", "Send {models, ask}.")
            names = [n for n in req["models"] if isinstance(n, str)]
            return self._json(200, {"node": gw.node, "loads": gw.local.loads(
                names, soonest.from_wire(req.get("ask")))})

        def _sync_request(self, body: bytes) -> dict | None:
            """The JSON object another node sent, or None once refused."""
            if not self._authorized():
                return None
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                req = None
            if not isinstance(req, dict):
                self._error(400, "invalid_json", "Send a JSON object.")
                return None
            return req

        def _node_models(self, body: bytes) -> None:
            """`llmctl sync` on another node: the models on disk here."""
            req = self._sync_request(body)
            if req is None:
                return
            keys = req.get("sample")
            self._json(200, {"node": gw.node, "models": gw.shelf.models(
                [k for k in keys if isinstance(k, str)] if isinstance(keys, list) else [])})

        def _node_launches(self, body: bytes) -> None:
            """`llmctl clone` on another node: how the models here run."""
            if self._sync_request(body) is not None:
                self._json(200, {"node": gw.node, "launches": gw.launches()})

        def _node_file(self, body: bytes) -> None:
            """`llmctl sync` on another node: one of a model's files, in
            checked frames."""
            req = self._sync_request(body)
            if req is None:
                return
            key, rel, offset = req.get("model"), req.get("path"), req.get("offset", 0)
            path = gw.shelf.find(key, rel) if isinstance(key, str) and isinstance(rel, str) \
                else None
            try:
                f = path.open("rb") if path is not None else None
            except OSError:
                f = None
            if f is None:
                return self._error(404, "file_not_found", f"{key} has no file {rel!r} here.")
            with f:
                st = os.fstat(f.fileno())
                if req.get("tag") != sync._tag(st):
                    return self._error(409, "file_changed",
                                       f"{rel} changed since the listing; run the sync again.")
                if not isinstance(offset, int) or not 0 <= offset <= st.st_size:
                    return self._error(400, "invalid_offset", "offset is not in the file.")
                self._replied = True
                self._obs["status"] = 200
                self.send_response(200)
                self.send_header("X-Request-Id", self._obs["rid"])
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length",
                                 str(sync.framed_length(st.st_size - offset)))
                try:
                    self.end_headers()
                    if not sync.send_frames(f, st.st_size, offset, self.wfile.write):
                        self.close_connection = True
                except OSError:                 # the other node left, or a disk error
                    self._obs["code"] = "client_left"
                    self.close_connection = True

        # ------------------------------------------------------------ control --
        def _control(self, path: str, body: bytes) -> None:
            """`llmctl … --node THIS`: run an llmctl command here and relay its
            terminal (see llm_runner.control)."""
            from llm_runner import control
            work = None
            try:
                who = control.authorize(self.headers, self.client_address[0], token=gw.token,
                                        policy=gw.access(), nodes=gw.view.nodes(),
                                        node=gw.node)
                if path == control.STATUS_PATH and self.command == "GET":
                    s = control.settings()
                    return self._json(200, {"node": gw.node, "version": __version__,
                                            "control": s["on"], "nodes": s["nodes"],
                                            "you": who})
                if path != control.EXEC_PATH or self.command != "POST":
                    return self._error(404, "not_found",
                                       f"No route {self.command} {path}.")
                try:
                    req = json.loads(body or b"{}")
                except ValueError:
                    return self._error(400, "invalid_json", "Body is not valid JSON.")
                argv = req.get("argv") if isinstance(req, dict) else None
                command = control.check_argv(argv)
                files = req.get("files") or {}
                if files:
                    work = control.workdir()
                argv = control.stage_files(command, list(argv), files, work)
            except control.Refused as e:
                return self._error(e.status, e.code, e.message)
            if (self.headers.get("Upgrade") or "").lower() != control.UPGRADE:
                return self._error(400, "upgrade_needed",
                                   f"Send Upgrade: {control.UPGRADE} (llmctl --node does).")
            size = req.get("size")
            size = tuple(size) if isinstance(size, list) and len(size) == 2 and all(
                isinstance(n, int) and 0 < n < 10000 for n in size) else None
            logs.emit(f"control: {who} runs llmctl {' '.join(argv)}", event="control",
                      who=who, argv=argv)
            self.send_response(101)
            self.send_header("Upgrade", control.UPGRADE)
            self.send_header("Connection", "Upgrade")
            self.end_headers()
            self.wfile.flush()
            self._replied, self._obs["status"] = True, 101
            self.close_connection = True
            try:
                code = control.run_exec(self.connection, argv, who=who,
                                        use_tty=bool(req.get("tty")), size=size,
                                        term=req.get("term") if isinstance(req.get("term"), str)
                                        else None)
                logs.emit(f"control: {who}: llmctl {argv[0]} exited {code}", event="control",
                          who=who, exit_code=code)
            finally:
                if work is not None:
                    import shutil
                    shutil.rmtree(work, ignore_errors=True)

        # --------------------------------------------------------- forwarding --
        def _forward(self, cands: list[Instance], path_for, body_for,
                     rivals: list[Instance] | None = None) -> None:
            """Send to the best instance; on refusal before anything was relayed
            (unreachable, 502/503, gone, prompt too long) try the next one.

            With spill on and a choice of instances, a first pass skips any
            whose slots are all busy, so a free one further down the list takes
            the call. A free one far slower than a busy one ahead of it (by
            their evals' seconds per item) is passed over too. If every one is
            busy or passed over, the call queues on the best busy one, and the
            passed-over ones stay as fallbacks.

            With ``rivals`` (the call is routed `soonest`), those compete
            first; the others are fallbacks."""
            cands = gw.without_unreachable(cands)
            rivals = [c for c in rivals or [] if c in cands]

            def attempt(c: Instance, last: bool, spill: bool, ahead: int | None = None,
                        choice: soonest.Choice | None = None) -> str:
                if "X-Model" in self.headers:
                    self.headers.replace_header("X-Model", c.id)
                self._obs.update(choice=choice, sent=time.monotonic(),
                                 why=choice.why if choice else
                                 soonest.ONLY if rivals == [c] else None)
                return self._try(c, path_for(c), body_for(c), last=last, spill=spill,
                                 ahead=ahead)

            if len(rivals) > 1:
                others = [c for c in cands if c not in rivals]
                if self._compete(rivals, attempt, bool(others)):
                    return
                cands = others

            busy: list[Instance] = []
            slow: list[Instance] = []
            if gw.spill and len(cands) > 1:
                for n, c in enumerate(cands):
                    if busy and too_slow_to_spill(busy[0], c):
                        slow.append(c)
                        continue
                    # The last one may relay its error, unless busy ones wait.
                    last = n == len(cands) - 1 and not busy
                    if c.local and gw.local.busy(c.id):
                        result = "busy"
                    else:
                        result = attempt(c, last, spill=not c.local)
                    if result == "done":
                        if busy:
                            gw.metrics.spills.inc(model=c.id, from_node=busy[0].node,
                                                  to_node=c.node)
                        return
                    if result == "busy":
                        busy.append(c)
                if not busy:
                    return
                why = (f"the free ones ({', '.join(c.node for c in slow)}) are too slow"
                       if slow else "every instance is busy")
                logs.emit(f"spill: {cands[0].id}: {why}; queueing on {busy[0].node}",
                          event="spill", model=cands[0].id, request_id=self._obs["rid"],
                          passed_over=[c.node for c in slow])
                if slow:
                    gw.metrics.spill_waits.inc(model=busy[0].id, node=busy[0].node)
                cands = busy + slow
            for n, c in enumerate(cands):
                if attempt(c, n == len(cands) - 1, spill=False) == "done":
                    return

        def _compete(self, rivals: list[Instance], attempt, more: bool) -> bool:
            """Send the call to the copy that finishes it first; False when
            none took it (``more``: there are other instances to try)."""
            ask, left = self._ask(), list(rivals)
            refused: set[int] = set()
            loads, rounds = gw.loads(left, ask), 0
            while left:
                choice = soonest.choose(left, loads, ask)
                c, at = choice.copy, loads[id(choice.copy)]
                # A copy whose line grew since it was asked, or whose node
                # couldn't say, may turn the call away: then choose again.
                # After a few times, wait wherever is best.
                again = rounds < soonest.ROUNDS and len(left) > 1
                guessed = bool(at.get("guessed"))
                result = attempt(c, len(left) == 1 and not more,
                                 spill=again and guessed and not c.local,
                                 ahead=at["calls"] if again and not guessed else None,
                                 choice=choice)
                if result == "done":
                    return True
                if result == "busy":
                    rounds += 1
                    refused.add(id(c))
                    # Many calls at once choose alike: each round lets one more
                    # into every line, sooner when they don't all ask together.
                    time.sleep(random.uniform(0, 0.003 * rounds))
                    loads = gw.loads(left, ask, refused)
                else:
                    left.remove(c)
            return False

        def _try(self, c: Instance, path: str, body: bytes, last: bool,
                 spill: bool = False, ahead: int | None = None) -> str:
            """"done" (a reply was relayed), "failed" (try the next instance) or
            "busy": a remote instance with every slot taken (only with spill), or
            one with more than ``ahead`` calls in line by now."""
            self._obs["inst"] = c
            lbl = {"model": c.id, "node": c.node, "backend": c.info.get("backend") or ""}
            tls, relay = False, None
            pid = gw.local.pid_of(c.id) if c.local else None
            if c.local and gw.local.stopping(c.id, pid):
                # Its engine is going down: another copy, or 503 at once.
                if not last:
                    logs.emit(f"failover: {c.id} on {c.node} is being stopped",
                              event="failover", level="warn", model=c.id, peer=c.node,
                              reason="stopping", request_id=self._obs["rid"])
                    self._obs["failovers"] += 1
                    gw.metrics.failovers.inc(model=c.id, from_node=c.node, reason="stopping")
                    return "failed"
                self._unavailable(c.id, self._held(c.id) or ("it is being stopped", None))
                return "done"
            if c.local and (wait := gw.local.evaluating(c.id, pid)) is not None:
                # `llmctl eval` has it to itself: another model, or 503 until it's done.
                if not last:
                    self._obs["failovers"] += 1
                    gw.metrics.failovers.inc(model=c.id, from_node=c.node, reason="evaluating")
                    return "failed"
                self._unavailable(c.id, ("it is being evaluated (llmctl eval)", wait))
                return "done"
            if c.local:
                host, port, extra = config_mod.local_host(), c.info["port"], {}
            elif relay := gw.relay_url(c):
                # Through the registry's gateway as an ordinary client call (it
                # routes it on): with this machine's key, not the cluster token.
                u = urlsplit(relay)
                tls = u.scheme == "https"
                host, port = u.hostname, u.port or (443 if tls else 80)
                path = u.path.rstrip("/") + path
                key = config_mod.get_upstream_key()
                extra = {"Authorization": f"Bearer {key}"} if key else {}
                if (self.headers.get(ROUTE_HEADER) or "").strip().lower() == SOONEST:
                    # Chosen already, and a registry before 1.53 refuses it.
                    extra[ROUTE_HEADER] = "priority"
                # This machine chose the node (and fails over itself): pin it,
                # or the registry would choose again.
                pinned = f"{c.id}@{c.node}"
                if path.startswith(f"{u.path.rstrip('/')}/m/{c.id}/"):
                    path = path.replace(f"/m/{c.id}/", f"/m/{pinned}/", 1)
                elif self.headers.get("X-Model") == c.id:
                    extra["X-Model"] = pinned
                elif body:
                    try:
                        payload = json.loads(body)
                    except ValueError:
                        payload = None
                    if isinstance(payload, dict) and payload.get("model") == c.id:
                        body = json.dumps({**payload, "model": pinned}).encode()
            else:
                u = urlsplit(c.url)
                host, port = u.hostname, u.port or 80
                extra = {HOP_HEADER: gw.node, TOKEN_HEADER: gw.token or ""}
                if spill:
                    extra[SPILL_HEADER] = "1"
                if ahead is not None:
                    extra[soonest.AHEAD_HEADER] = str(ahead)
            self._call = None
            if c.local and self.command == "POST" and soonest.works(self.path):
                hop = HOP_HEADER in self.headers
                if hop:
                    sent = self.headers.get(soonest.AHEAD_HEADER) or ""
                    ahead = int(sent) if sent.isdecimal() else None
                try:
                    self._call = gw.local.take(c.id, pid, self._ask(), ahead)
                except soonest.Behind:
                    if not hop:
                        return "busy"
                    self._busy()
                    return "done"
            attempt = self._trace.span(f"upstream {c.id}", tracing.CLIENT,
                                       parent=self._span.span_id, **{
                                           "llmctl.model": c.id, "llmctl.node": c.node,
                                           "server.address": host, "server.port": port})
            extra = {**extra, "X-Request-Id": self._obs["rid"],
                     "traceparent": self._trace.traceparent(attempt)}
            conn = (http.client.HTTPSConnection if tls else http.client.HTTPConnection)(
                host, port, timeout=10)
            gw.metrics.in_flight.add(1, **lbl)
            counted = gw.local.relaying(c.id, pid) if c.local else contextlib.nullcontext()
            counted.__enter__()
            outcome = "error"
            watch = None
            answered = False
            try:
                replaced = {k.lower() for k in extra}
                if "authorization" in replaced:
                    replaced.add("x-api-key")
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in _HOP and k.lower() not in replaced
                           and k not in (HOP_HEADER, TOKEN_HEADER, SPILL_HEADER,
                                         soonest.AHEAD_HEADER)}
                headers.update(extra)
                if body or self.command in ("POST", "PUT", "PATCH"):
                    headers["Content-Length"] = str(len(body))
                try:
                    conn.connect()
                    conn.sock.settimeout(None)   # a long generation is not a hang
                    watch = _ClientWatch(self.connection, conn.sock, stopping=(
                        lambda: gw.local.stopping(c.id, pid)) if pid is not None else None)
                    conn.request(self.command, path, body=body or None, headers=headers)
                    resp = conn.getresponse()
                    attempt.attrs["http.response.status_code"] = resp.status
                except OSError as e:
                    if watch is not None and watch.left:
                        raise
                    cut = watch is not None and watch.cut
                    if cut:             # waiting for the engine when the stop came
                        gw.local.count_cut(c.id, pid)
                    attempt.attrs["error.type"] = "stopped" if cut else type(e).__name__
                    where = f"port {port}" if c.local else \
                        f"node {c.node} (via {relay})" if relay else f"node {c.node} ({c.url})"
                    if not last:
                        logs.emit(f"failover: {c.id} on {c.node} unreachable ({e})",
                                  event="failover", level="warn", model=c.id, peer=c.node,
                                  reason="unreachable", request_id=self._obs["rid"])
                        self._obs["failovers"] += 1
                        gw.metrics.failovers.inc(model=c.id, from_node=c.node,
                                                 reason="unreachable")
                        return "failed"
                    if c.local:
                        self._unavailable(c.id, self._held(c.id) or (
                            f"its server ({where}) is not answering",
                            gw.supervisor.retry_after(c.id)))
                    else:
                        self._error(502, "upstream_unavailable",
                                    f"{c.id} ({where}) is not answering: {e}")
                    return "done"
                if (spill or ahead is not None) and resp.status == 503 \
                        and resp.getheader(BUSY_HEADER):
                    resp.read()
                    return "busy"
                if last and c.local and resp.status == 503 and (down := self._held(c.id) or (
                        ("it is loading", LOADING_RETRY_AFTER) if self._loading(c.id) else None)):
                    # The engine's own "Loading model" (llama-server answers
                    # while it loads; vLLM doesn't listen yet): the same 503
                    # as for any model that is coming back.
                    resp.read()
                    attempt.attrs["error.type"] = "loading"
                    self._unavailable(c.id, down)
                    return "done"
                length = resp.getheader("Content-Length")
                if not last and (resp.status in (502, 503) or (
                        resp.status in (400, 404, 413, 422) and length is not None
                        and int(length) <= RETRY_BODY_MAX)):
                    data = resp.read()
                    # 404 from another gateway: the model went away since its
                    # last heartbeat.
                    gone = resp.status == 404 and not c.local and b"model_not_found" in data
                    if resp.status in (502, 503) or gone or is_context_error(resp.status, data):
                        logs.emit(f"failover: {c.id} on {c.node} answered {resp.status}",
                                  event="failover", level="warn", model=c.id, peer=c.node,
                                  reason=str(resp.status), request_id=self._obs["rid"])
                        self._obs["failovers"] += 1
                        gw.metrics.failovers.inc(
                            model=c.id, from_node=c.node,
                            reason="gone" if gone else str(resp.status)
                            if resp.status in (502, 503) else "context")
                        return "failed"
                    self._relay(resp, data, served=c)
                    return "done"
                answered = resp.status == 200
                self._relay(resp, watch=watch, served=c)
                if watch is not None and watch.cut:
                    gw.local.count_cut(c.id, pid)
                    attempt.attrs["error.type"] = "stopped"
                outcome = "done"
                return "done"
            except (OSError, http.client.HTTPException):
                if watch is None or not watch.left:
                    raise
                # Gone before any reply: nobody to answer, and no other node to try.
                logs.emit(f"relay: client left: {self.command} {self.path} for "
                          f"{self.address_string()} while waiting for the model",
                          event="relay", level="warn", request_id=self._obs["rid"],
                          side="client", bytes_out=0)
                attempt.attrs["error.type"] = "client_left"
                self._replied = True
                self._obs["status"], self._obs["code"] = 499, "client_left"
                self.close_connection = True
                outcome = "done"
                return "done"
            finally:
                if watch is not None:
                    watch.stop()
                counted.__exit__(None, None, None)
                self._settle(answered)
                gw.metrics.in_flight.add(-1, **lbl)
                conn.close()
                if gw.exporter is not None and self._trace.exported:
                    status = attempt.attrs.get("http.response.status_code") or 0
                    attempt.error = outcome != "done" or status >= 500
                    attempt.end()
                    gw.exporter.submit(attempt)

        def _settle(self, answered: bool) -> None:
            """The engine is done with this call: note what its reply said."""
            call, self._call = self._call, None
            if call is not None:
                gw.local.ledger.end(call, answered, self._obs["usage"], self._obs["timings"])

        def _relay(self, resp: http.client.HTTPResponse, data: bytes | None = None,
                   watch: _ClientWatch | None = None, served: Instance | None = None) -> None:
            self._replied = True
            ctype = (resp.getheader("Content-Type") or "").lower()
            stream = ctype.startswith("text/event-stream")
            n_ctx = request_context(served) if served is not None else None
            status, reason = resp.status, resp.reason
            # An engine's "the context ran out" as llmctl's 400 context_exceeded
            # (1.22): read the (small) JSON error whole to look.
            if status >= 400 and not stream and "json" in ctype:
                size = resp.getheader("Content-Length")
                if data is None and size is not None and int(size) <= RETRY_BODY_MAX:
                    data = resp.read()
                new = rewrite_context_body(status, data, n_ctx) if data is not None else None
                if new is not None:
                    data, status, reason = new, 400, "Bad Request"
                    self._obs["code"] = "context_exceeded"
            self._obs["status"] = status
            # Kept to read `usage` (and an error code) from: a JSON reply
            # whole, up to 4 MiB; the tail of a stream, where the usage
            # chunk comes last.
            keep = bytearray()
            keep_json = "json" in ctype and int(resp.getheader("Content-Length") or 0) <= 4 << 20
            self.send_response(status, reason)
            length = str(len(data)) if data is not None else resp.getheader("Content-Length")
            for k, v in resp.getheaders():
                # (Another gateway's X-Llmctl-* name its copy; this one says it below.)
                if k.lower() not in _HOP and k.lower() != "x-request-id" \
                        and not k.lower().startswith("x-llmctl-"):
                    self.send_header(k, v)
            self.send_header("X-Request-Id", self._obs["rid"])
            if served is not None:
                # Which copy answered, after any failover (1.22).
                self.send_header("X-Llmctl-Node", served.node)
                self.send_header("X-Llmctl-Model", served.id)
                if n_ctx:
                    self.send_header("X-Llmctl-Context", str(n_ctx))
                if served.info.get("context_shared"):
                    self.send_header("X-Llmctl-Context-Shared", "1")
                if self._obs["why"]:
                    self.send_header(soonest.WHY_HEADER, self._obs["why"])
            chunked = length is None and self.command != "HEAD" and resp.status not in (204, 304)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            elif length is not None:
                self.send_header("Content-Length", length)
            self.end_headers()
            sent, side = 0, "client"
            try:
                if data is not None:
                    keep += data
                    self.wfile.write(data)
                    self._obs["bytes"] = len(data)
                    return
                while True:
                    side = "upstream"
                    chunk = resp.read1(65536)
                    side = "client"
                    if not chunk:
                        if watch is not None and watch.left and not resp.chunked \
                                and resp.length != 0:
                            raise ConnectionAbortedError("client hung up")
                        # Cut by a stop, or an engine that ended the stream
                        # itself on SIGTERM before the watch saw the stop.
                        if watch is not None and not watch.left and (watch.cut or (
                                stream and b"[DONE]" not in keep and watch.stopping_now())):
                            watch.cut, side = True, "upstream"
                            raise ConnectionAbortedError("the model is being stopped")
                        break
                    if stream and self._obs["ttft"] is None:
                        self._obs["ttft"] = time.monotonic() - self._obs["t0"]
                        if self._call is not None:
                            self._call.first = time.monotonic()
                    if stream:
                        if chunked:
                            chunk = rewrite_context_events(chunk, n_ctx)
                            if b"context_exceeded" in chunk and b'"error"' in chunk:
                                self._obs["code"] = "context_exceeded"
                        keep += chunk
                        del keep[:-32768]
                    elif keep_json and len(keep) < 4 << 20:
                        keep += chunk
                    if self._call is not None and (resp.length == 0 or (
                            stream and b"[DONE]" in chunk)):
                        # Before the client has it all: its next call may come
                        # at once, and should find this one done.
                        self._obs["usage"], _, self._obs["timings"] = _reply_meta(
                            bytes(keep), stream)
                        self._settle(status == 200)
                    if chunked:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    else:
                        self.wfile.write(chunk)
                    sent += len(chunk)
                    self._obs["bytes"] = sent
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")
            except (OSError, http.client.HTTPException) as e:
                if watch is not None and watch.left:
                    side = "client"
                elif side == "upstream" and watch is not None and watch.stopping_now():
                    watch.cut = True       # the engine broke the stream on SIGTERM
                # Either way the connection is done: a client that left gets
                # nothing more, and one whose upstream broke sees the stream
                # cut short. Closing upstream (in _try) stops generation.
                who = "client left" if side == "client" else \
                    "model stopped" if watch is not None and watch.cut else "upstream broke"
                logs.emit(f"relay: {who}: {self.command} {self.path} for "
                          f"{self.address_string()} after {sent} bytes ({e!r})",
                          event="relay", level="warn", request_id=self._obs["rid"],
                          side=side, bytes_out=sent)
                self._obs["code"] = "client_left" if side == "client" else "stream_aborted"
                if side == "upstream" and stream and chunked:
                    # Say so instead of cutting the stream: one last SSE
                    # event with an OpenAI-style error, then a clean end.
                    cut = watch is not None and watch.cut
                    event = b"data: " + json.dumps({"error": {
                        "message": "The model was stopped mid-stream." if cut
                        else "The model stopped answering mid-stream.",
                        "type": "server_error", "param": None,
                        "code": "model_unavailable"}}).encode() + b"\n\n"
                    try:
                        self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(event), event))
                        self._obs["code"] = "model_unavailable"
                    except OSError:
                        pass
                self.close_connection = True
            finally:
                self._obs["usage"], code, self._obs["timings"] = _reply_meta(bytes(keep), stream)
                if resp.status >= 400 and code and not self._obs["code"]:
                    self._obs["code"] = code

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _handle

    return Handler


class _ClientWatch:
    """Hangs up on the model as soon as the client does. A write is otherwise the
    only way to learn a client left, so a request still queued, or a reply gone
    silent, would keep the model's slot for nobody.

    Also hangs up when ``stopping()`` says the engine is being stopped
    (``cut``): a dying llama-server keeps the stream open and silent."""

    def __init__(self, client: socket.socket, upstream: socket.socket,
                 stopping: Callable[[], bool] | None = None):
        self.left = self.cut = False
        self._client, self._upstream = client, upstream
        self._stopping = stopping
        self._done = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def stopping_now(self) -> bool:
        return self._stopping is not None and self._stopping()

    def _hang_up(self) -> None:
        try:
            self._upstream.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _run(self) -> None:
        poll = select.poll()
        try:
            poll.register(self._client, select.POLLIN)
        except (OSError, ValueError):
            return
        while not self._done.is_set():
            ready = poll.poll(WATCH_EVERY_MS)
            if self._done.is_set():
                return
            if self.stopping_now():
                self.cut = True
                self._hang_up()
                return
            if not ready:
                continue
            try:
                # Peeked, not read: bytes here are the client's next request.
                if self._client.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                    return
            except BlockingIOError:
                continue
            except OSError:
                pass
            self.left = True
            self._hang_up()
            return

    def stop(self) -> None:
        self._done.set()


class _Server(ThreadingHTTPServer):
    # socketserver's default listen backlog is 5. A burst of new connections
    # (a load test opening 16 streams at once) overflowed it, and the kernel
    # dropped the extra SYNs, so clients saw stalls and retries.
    request_queue_size = 128


def make_server(port: int, host: str = "0.0.0.0", gw: Gateway | None = None) -> ThreadingHTTPServer:
    gw = gw or Gateway(port=port)
    httpd = _Server((host, port), make_handler(gw))
    httpd.daemon_threads = True
    gw.port = httpd.server_address[1]
    return httpd


def otlp_headers(text: str | None) -> dict[str, str]:
    """``"Name=value,Name2=value2"`` (as OTEL_EXPORTER_OTLP_HEADERS) to a dict."""
    pairs = [p.partition("=") for p in (text or "").split(",") if p.strip()]
    return {k.strip(): v.strip() for k, eq, v in pairs if eq and k.strip()}


def serve(port: int = DEFAULT_PORT, host: str = "0.0.0.0") -> None:
    cluster = config_mod.get_cluster()
    gw = Gateway(LocalModels(), cluster, port)
    httpd = make_server(port, host, gw)
    cfg = config_mod.load()
    logs.configure(os.environ.get("LLM_RUNNER_GATEWAY_LOG") or cfg.get("gateway_log_format"),
                   gw.node)
    endpoint = os.environ.get("LLM_RUNNER_GATEWAY_OTLP") or cfg.get("gateway_otlp_endpoint")
    if endpoint:
        gw.exporter = tracing.Exporter(
            endpoint, {"service.name": "llmctl-gateway", "service.version": __version__,
                       "host.name": gw.node},
            protocol=os.environ.get("LLM_RUNNER_GATEWAY_OTLP_PROTOCOL")
            or cfg.get("gateway_otlp_protocol") or tracing.JSON,
            headers=otlp_headers(os.environ.get("LLM_RUNNER_GATEWAY_OTLP_HEADERS"))
            or cfg.get("gateway_otlp_headers"))
        gw.trace_projects = dict(cfg.get("gateway_otlp_projects") or {})
        logs.emit(f"otlp: exporting gateway spans to {gw.exporter.url} "
                  f"({gw.exporter.protocol})" + (
                      "; projects: " + ", ".join(f"{k}={v}" for k, v in gw.trace_projects.items())
                      if gw.trace_projects else ""), event="otlp")
    logs.emit(f"llmctl gateway {__version__} on http://{host}:{port}/v1  "
              f"(node {gw.node}, state: {proc.STATE_FILE})", event="start",
              version=__version__, port=port)
    stop = threading.Event()
    if gw.cluster:
        if not gw.token:
            logs.emit("cluster: no token set; registry and other nodes will refuse this one "
                      "(`llmctl registry set URL --token T`)", event="cluster", level="warn")
        role = "registry" if gw.table else "node"
        logs.emit(f"cluster: {role}, reporting to {gw.cluster.registry_url or 'itself'}",
                  event="cluster")
        threading.Thread(target=gw.run_heartbeats, args=(stop,), daemon=True).start()
        if gw.sets_store is not None:
            threading.Thread(target=gw.run_sets_loop, args=(stop,), daemon=True).start()
    threading.Thread(target=gw.supervisor.run, args=(stop,), daemon=True).start()

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # `stop` of the last model takes the gateway down right after: let the
        # requests it cut say so first.
        deadline = time.monotonic() + 1.0
        while gw.local.cutting() and time.monotonic() < deadline:
            time.sleep(0.05)
        stop.set()
        gw.local.flush_cuts()
        gw.local.usage.flush()
        gw.goodbye()
        if gw.exporter is not None:
            gw.exporter.close()
        httpd.server_close()
