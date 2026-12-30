"""Several machines, one model list: the registry, node views and routing.

Every machine runs an llmctl gateway (a *node*, with a name and a priority).
One gateway, usually on an always-on box, also acts as the *registry*. Each
node sends it a heartbeat every few seconds with its running models; the
reply is the rest of the cluster. A node whose heartbeats stop is dropped, so
the heartbeat is the health check.

A gateway can then route a request to any instance of a model in the
cluster: ready instances first, then the lowest priority number, then the
local copy. ``model@node`` pins a node. Requests between gateways carry the
cluster token and a hop header, and a hop is only ever routed locally.

This module holds the logic (no sockets); ``gateway.py`` wires it to HTTP.
"""
from __future__ import annotations

import hmac
import json
import re
import threading
import time
from dataclasses import dataclass, field

from llm_runner.process import base_name, copy_of

PROTOCOL = 1
HEARTBEAT_EVERY = 5.0        # s between heartbeats
NODE_TIMEOUT = 15.0          # the registry drops a node silent this long
PROBE_MISSES = 3             # failed probes in a row before a node that answered is unreachable
VIEW_TTL = 120.0             # a node forgets remote models after this long without the registry

TOKEN_HEADER = "X-Llmctl-Token"
HOP_HEADER = "X-Llmctl-Hop"
# On a hop: "the caller has other instances to try; if all your slots are
# busy, say so (503 + BUSY_HEADER) instead of queueing the request".
SPILL_HEADER = "X-Llmctl-Spill"
BUSY_HEADER = "X-Llmctl-Busy"

OPENAI = "openai"
SYSTEMONE = "systemone"
# /v1/images/*: image-generation pipelines (vLLM-Omni). Kept apart from openai
# so a chat call without "model" still finds the one chat model.
IMAGES = "images"
# Triton's HTTP API (KServe v2, /v2/models/<m>/...): CV models on the onnx
# and triton backends. The model is named in the path, not the body.
KSERVE = "kserve"
# /v1/ocr: the ocr-proxy in front of an OCR model (documents to text).
OCR = "ocr"

_STATUS_RANK = {"ready": 0, "loading": 1}


class Unroutable(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def token_ok(expected: str | None, given: str | None) -> bool:
    return bool(expected) and given is not None and hmac.compare_digest(expected, given)


# ------------------------------------------------------------------ routing --

@dataclass(frozen=True)
class Instance:
    """One running copy of a model, on this machine or another node."""
    id: str
    node: str
    priority: int
    local: bool
    info: dict                      # the `llmctl` block of /v1/models
    url: str | None = None          # the remote node's gateway; None when local
    created: int = 0
    reachable: bool = True          # False: the registry gets no answer from its node

    @property
    def api(self) -> str:
        return self.info.get("api", OPENAI)

    @property
    def status(self) -> str:
        return self.info.get("status", "unknown")

    @property
    def group(self) -> str:
        return self.info.get("group") or ""

    @property
    def groups(self) -> list[str]:
        """Every group name it answers to; ``group`` is the first (and the
        only one llmctl before 1.6 sends)."""
        return self.info.get("groups") or ([self.group] if self.group else [])

    @property
    def dedicated(self) -> bool:
        """`run --dedicated` (1.20): only its exact id reaches it."""
        return bool(self.info.get("dedicated"))

    @property
    def labels(self) -> list[str]:
        """What it is or can do (chat, vision, ...; llmctl 1.19+)."""
        return self.info.get("labels") or []

    @property
    def roles(self) -> list[str]:
        """The set roles it serves (1.48+), or that the model behind this
        endpoint serves (``endpoint_roles``, 1.49.4+)."""
        return list(self.info.get("roles") or {}) + list(self.info.get("endpoint_roles") or [])

    @property
    def base(self) -> str:
        """The model id clients call: ``ID`` for a second copy, ``ID~2`` (which
        also has it as a group, so gateways before 1.53 route to it too)."""
        return self.id if self.dedicated else base_name(self.id)

    def answers_to(self, name: str) -> bool:
        return name == self.id or name in self.groups


def order(cands: list[Instance]) -> list[Instance]:
    """Best first: ready, then lowest priority number, then local, then name."""
    return sorted(cands, key=lambda i: (_STATUS_RANK.get(i.status, 2), i.priority,
                                        not i.local, i.node))


# ------------------------------------------------------ routing by evals --
# A client says what matters to it (1.32): the best answers, the fastest, or
# both (balanced: the fastest of those as good as the best, within its
# measurement's 95% interval). Scores come from `llmctl eval`, published per
# instance in ``llmctl.eval``; an instance never measured goes after the
# measured ones. A label (``chat``) is routed balanced unless the client says
# otherwise; a model id or group keeps the priority order.

ROUTE_HEADER = "X-Llmctl-Route"
SUITES_HEADER = "X-Llmctl-Suites"
MIN_SCORE_HEADER = "X-Llmctl-Min-Score"
# (1.53) The copy that finishes first, by its line, its cache and its speed
# (llm_runner.soonest); it orders the copies as if no route had been asked.
SOONEST = "soonest"
ROUTES = ("balanced", "best", "fastest", "priority", SOONEST)


@dataclass(frozen=True)
class Route:
    """How a request wants its instances ordered and filtered."""
    mode: str | None = None                       # None: balanced for a label, else priority
    suites: tuple[str, ...] = ()                  # score on these suites (their mean)
    min_score: float | None = None                # a floor on that score
    floors: tuple[tuple[str, float], ...] = ()    # a floor per suite

    @property
    def filters(self) -> bool:
        return self.min_score is not None or bool(self.floors)


def _fraction(text: str, what: str) -> float:
    try:
        x = float(text.strip().rstrip("%"))
    except ValueError:
        raise Unroutable(400, "invalid_route", f"{what}: \"{text}\" is not a score "
                         "(0 to 1, or a percentage).") from None
    if text.strip().endswith("%") or x > 1:
        x /= 100
    if not 0 <= x <= 1:
        raise Unroutable(400, "invalid_route", f"{what}: \"{text}\" is out of range.")
    return x


def parse_route(mode: str | None, suites: str | None, min_score: str | None) -> Route:
    """The route headers of a request (all optional). ``min_score`` is one
    floor (``0.7`` or ``70%``) on the chosen score, or per suite
    (``helpdesk=0.7,tools=0.8``). Raises :class:`Unroutable` (400) when malformed."""
    m = (mode or "").strip().lower() or None
    if m is not None and m not in ROUTES:
        raise Unroutable(400, "invalid_route", f"{ROUTE_HEADER}: \"{mode}\" is not one of "
                         + ", ".join(ROUTES) + ".")
    names = tuple(x.strip() for x in (suites or "").split(",") if x.strip())
    floor, floors = None, []
    for part in (x.strip() for x in (min_score or "").split(",") if x.strip()):
        if "=" in part:
            k, _, v = part.partition("=")
            floors.append((k.strip(), _fraction(v, MIN_SCORE_HEADER)))
        else:
            floor = _fraction(part, MIN_SCORE_HEADER)
    return Route(m, names, floor, tuple(floors))


def _wilson_hi(passed: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 1.0
    p = passed / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return min(1.0, c + h)


def eval_score(i: Instance, suites: tuple[str, ...] = ()) -> tuple[float, float] | None:
    """``(score, upper 95% bound)`` of ``i``'s eval, on ``suites`` (their mean;
    every one must have been run) or overall; None when it has none."""
    ev = i.info.get("eval")
    if not isinstance(ev, dict):
        return None
    table = ev.get("suites") or {}
    names = suites or tuple(table)
    rows = [table.get(n) for n in names]
    if not rows or any(not isinstance(r, dict) or r.get("score") is None for r in rows):
        return None
    score = ev.get("score") if not suites and ev.get("score") is not None else \
        sum(r["score"] for r in rows) / len(rows)
    hi = _wilson_hi(sum(r.get("passed") or 0 for r in rows), sum(r.get("ran") or 0 for r in rows))
    return score, max(hi, score)


def eval_speed(i: Instance) -> float | None:
    """Seconds per eval item, while the measurement holds for how it runs now."""
    ev = i.info.get("eval")
    if not isinstance(ev, dict) or not ev.get("speed_current"):
        return None
    s = ev.get("seconds_per_item")
    return s if isinstance(s, (int, float)) and s > 0 else None


# A free instance this many times slower (seconds per eval item) than a busy
# one ahead of it doesn't take the call: the call queues on the busy one,
# whose turn usually comes sooner than the slow one would finish (1.37).
SPILL_MAX_SLOWDOWN = 2.0


def too_slow_to_spill(busy: Instance, free: Instance) -> bool:
    """``free`` is so much slower than ``busy`` that waiting for ``busy`` is
    better than spilling to ``free``. Without both speeds, spill as before."""
    b, f = eval_speed(busy), eval_speed(free)
    return b is not None and f is not None and f > b * SPILL_MAX_SLOWDOWN


def meets(i: Instance, route: Route) -> bool:
    """Whether ``i``'s eval clears the route's floors (never, unmeasured)."""
    if route.min_score is not None:
        sc = eval_score(i, route.suites)
        if sc is None or sc[0] < route.min_score:
            return False
    for name, floor in route.floors:
        sc = eval_score(i, (name,))
        if sc is None or sc[0] < floor:
            return False
    return True


def _floor_view(i: Instance, route: Route) -> str:
    """``id@node`` and its scores on what the floors are about."""
    if not isinstance(i.info.get("eval"), dict):
        return f"{i.id}@{i.node} not evaluated"
    parts = []
    if route.min_score is not None:
        sc = eval_score(i, route.suites)
        parts.append(("+".join(route.suites) or "score") + " "
                     + (f"{round(100 * sc[0])}%" if sc else "not run"))
    for name, _ in route.floors:
        sc = eval_score(i, (name,))
        parts.append(f"{name} " + (f"{round(100 * sc[0])}%" if sc else "not run"))
    return f"{i.id}@{i.node} " + ", ".join(parts)


def _route_keys(cands: list[Instance], mode: str, suites: tuple[str, ...]) -> list[tuple]:
    """A sort key per candidate (same order) for ``mode``; ties keep the
    priority order."""
    scores = [eval_score(c, suites) for c in cands]
    speeds = [eval_speed(c) for c in cands]
    if mode == "best":
        return [(0, -s[0]) if s else (1, 0) for s in scores]
    if mode == "fastest":
        return [(0, t) if t is not None else (1, 0) for t in speeds]
    # balanced: within each status, the ones as good as the best (their upper
    # bound reaches its score) by speed, then the others by score.
    keys: list[tuple] = []
    tops: dict[int, float] = {}
    for c, s in zip(cands, scores):
        if s:
            r = _STATUS_RANK.get(c.status, 2)
            tops[r] = max(tops.get(r, 0.0), s[0])
    inf = float("inf")
    for c, s, t in zip(cands, scores, speeds):
        if not s:
            keys.append((2, 0, 0))
        elif s[1] >= tops[_STATUS_RANK.get(c.status, 2)]:
            keys.append((0, t if t is not None else inf, -s[0]))
        else:
            keys.append((1, -s[0], 0))
    return keys


def rank(cands: list[Instance], route: Route | None = None, by_label: bool = False,
         names: list[str] | None = None) -> list[Instance]:
    """``cands`` best first: by status, then a label's preferred names, then
    the route (balanced for a label, priority otherwise), then priority,
    locality and node. Floors drop instances first; raises
    :class:`Unroutable` when none is left."""
    route = route or Route()
    base = order(cands)
    if route.filters:
        kept = [c for c in base if meets(c, route)]
        if not kept:
            raise Unroutable(404, "no_model_meets_floor",
                             f"No instance meets {MIN_SCORE_HEADER}: "
                             + "; ".join(_floor_view(c, route) for c in base) + ".")
        base = kept
    mode = route.mode if route.mode not in (None, SOONEST) else \
        "balanced" if by_label else "priority"
    keys = [()] * len(base) if mode == "priority" else _route_keys(base, mode, route.suites)
    at = {id(c): n for n, c in enumerate(base)}
    return sorted(base, key=lambda c: (_STATUS_RANK.get(c.status, 2),
                                       _preferred(c, names or []), keys[at[id(c)]]))


# `"model": "role:chat"` reaches only what serves the set role chat (1.49.4).
ROLE_PREFIX = "role:"


def split_pin(requested: str) -> tuple[str, str | None]:
    name, at, node = requested.rpartition("@")
    return (name, node) if at and name and node else (requested, None)


# What a chat model can do (vision, reasoning, tools): a request for one goes
# to the chat models that have it, if any, and never to an OCR model or a
# decision model that only also reads images.
CAPABILITY_LABELS = ("vision", "reasoning", "tools")


def chat_first(cands: list, label: str, labels_of) -> list:
    """For a capability label, only its chat models while there are any."""
    if label not in CAPABILITY_LABELS:
        return cands
    chat = [c for c in cands if "chat" in labels_of(c)]
    return chat or cands


def reachable(cands: list[Instance], name: str, node: str | None) -> list[Instance]:
    """Who ``name`` reaches among ``cands`` (the instances answering to it):
    a dedicated copy only by its exact id, and then only when no shared copy
    has that id or the name pins a node."""
    shared = [i for i in cands if not i.dedicated]
    own = [i for i in cands if i.dedicated and i.id == name]
    if own and (node is not None or not any(i.id == name for i in shared)):
        return shared + own
    return shared


def _preferred(i: Instance, names: list[str]) -> int:
    """Where ``i`` stands in a label's preferred order (models or groups)."""
    for n, name in enumerate(names):
        if i.answers_to(name):
            return n
    return len(names)


def pick(instances: list[Instance], requested: object, api: str,
         needs_vision: bool = False,
         prefer: dict[str, list[str]] | None = None,
         route: Route | None = None,
         needs: dict[str, int] | None = None,
         calibration: tuple[frozenset[str], bool] | None = None) -> list[Instance]:
    """The instances a request may go to, best first. Raises :class:`Unroutable`.

    ``requested`` is a model id, a group (any of its members will do), a
    unique prefix of either, a label (any model labelled so will do; only
    when no model or group has the name, and never by prefix), or empty when
    only one model serves ``api``; ``name@node`` keeps it to one node.
    ``prefer`` orders a label's models: ``{label: [model or group, ...]}``,
    the ones named first in that order, then the rest as a group's are.
    A dedicated instance (``run --dedicated``) is reached by its exact id
    only: no group, label, prefix or empty ``model`` leads to it.
    ``route`` orders and filters by eval scores (see :func:`rank`).
    ``needs`` (a decision request's size, :func:`decision_needs`) keeps to
    the decision endpoints whose limits it fits. ``calibration`` (the model
    keys a request's calibration covers, and whether it requires one,
    :func:`calibration_wanted`) puts the covered endpoints first, or keeps to
    them."""
    pool = [i for i in instances if i.api == api]
    shared = [i for i in pool if not i.dedicated]
    kind = {SYSTEMONE: "decision endpoint", IMAGES: "image model",
            KSERVE: "CV model", OCR: "OCR endpoint"}.get(api, "model")
    ids = sorted({i.id for i in pool} | {i.base for i in pool})
    open_ids = sorted({i.base for i in shared})
    groups = {g: [] for i in shared for g in i.groups if g not in ids}
    for i in shared:
        for g in i.groups:
            if g in groups:
                groups[g].append(i.id)
    labels: dict[str, list[str]] = {}
    for i in shared:
        for lb in i.labels:
            if lb not in ids and lb not in groups:
                labels.setdefault(lb, []).append(i.id)
    by_label = False
    listing = ", ".join(sorted({i.base for i in pool})) or "(none running)"
    if requested is not None and not isinstance(requested, str):
        raise Unroutable(400, "invalid_model", "\"model\" must be a string.")
    name, node = split_pin(requested) if requested else ("", None)

    if name.startswith(ROLE_PREFIX):
        # `role:NAME`: only what serves the set role, never a label or prefix.
        role = name[len(ROLE_PREFIX):]
        cands = [i for i in shared if role in i.roles]
        if not cands:
            serving = sorted({i.id for i in instances if role in i.roles and not i.dedicated})
            raise Unroutable(404, "model_not_found",
                             f"No running {kind} serves role \"{role}\"" +
                             (f" (it runs as {', '.join(serving)}, on another API)."
                              if serving else "; is its set running? (`llmctl set ls`)"))
        chosen, by_label = role, False
        if node is not None:
            where = ", ".join(sorted({i.node for i in cands}))
            cands = [i for i in cands if i.node == node]
            if not cands:
                raise Unroutable(404, "model_not_found",
                                 f"Role {role} is not served on node \"{node}\" (it is on: "
                                 f"{where}).")
        return _pick_tail(cands, chosen, by_label, kind, needs_vision, prefer, route, needs,
                          calibration)

    if not name:
        if len(open_ids) == 1:
            chosen = open_ids[0]
        elif not ids:
            raise Unroutable(503, "no_models", f"No {kind} is running in the cluster.")
        else:
            raise Unroutable(400, "model_required",
                             f"Several {kind}s are running; set \"model\" to one of: {listing}")
    elif name in ids or name in groups:
        chosen = name
    elif name in labels:
        chosen, by_label = name, True
    else:
        prefixed = [i for i in open_ids if i.startswith(name)]
        owners = {i.group for i in shared if i.base in prefixed}
        named = [g for g in groups if g.startswith(name)]
        if len(prefixed) == 1:
            chosen = prefixed[0]
        elif prefixed and len(owners) == 1 and "" not in owners:
            chosen = owners.pop()               # several quants of one model
        elif not prefixed and len(named) == 1:
            chosen = named[0]
        elif prefixed or named:
            raise Unroutable(400, "model_ambiguous",
                             f"\"{name}\" matches several {kind}s: "
                             + ", ".join(sorted(set(prefixed) | set(named))))
        else:
            raise Unroutable(404, "model_not_found",
                             f"No running {kind} named \"{name}\". Running: {listing}")

    cands = [i for i in shared if chosen in i.labels] if by_label else \
        reachable([i for i in pool if i.answers_to(chosen)], chosen, node)
    if by_label:
        cands = chat_first(cands, chosen, lambda i: i.labels)
    if node is not None:
        where = ", ".join(sorted({i.node for i in cands}))
        cands = [i for i in cands if i.node == node]
        if not cands:
            raise Unroutable(404, "model_not_found",
                             f"{chosen} is not running on node \"{node}\" (it runs on: {where}).")
    return _pick_tail(cands, chosen, by_label, kind, needs_vision, prefer, route, needs,
                      calibration)


def _pick_tail(cands: list[Instance], chosen: str, by_label: bool, kind: str,
               needs_vision: bool, prefer: dict[str, list[str]] | None, route: Route | None,
               needs: dict[str, int] | None,
               calibration: tuple[frozenset[str], bool] | None) -> list[Instance]:
    """:func:`pick` once the name is settled: vision, request size,
    calibration, then the order."""
    if needs_vision:
        seeing = [i for i in cands if i.info.get("vision")]
        if not seeing:
            raise Unroutable(400, "vision_unavailable",
                             f"The request has images, but no instance of {chosen} reads them "
                             f"(running on: {', '.join(sorted({i.node for i in cands}))}; "
                             "start one with its mmproj).")
        cands = seeing
    if needs:
        fitting = [i for i in cands if fits(i, needs)]
        if not fitting:
            raise Unroutable(422, "invalid_request",
                             f"The request has {_describe_needs(needs)}, more than any "
                             f"instance of {chosen} takes ("
                             + "; ".join(f"{i.id}@{i.node}: {_describe_limits(i)}"
                                         for i in cands) + ").")
        cands = fitting
    covered: list[Instance] = []
    if calibration is not None:
        keys, required = calibration
        covered = [i for i in cands if i.info.get("model_key") in keys]
        if required:
            if not covered:
                raise Unroutable(422, "invalid_request",
                                 f"calibration_required, but the calibration covers no "
                                 f"instance of {chosen} ("
                                 + "; ".join(f"{i.id}@{i.node}: "
                                             f"{i.info.get('model_key') or 'model key unknown'}"
                                             for i in cands) + ").")
            cands = covered
    names = (prefer or {}).get(chosen) if by_label else None
    ranked = rank(cands, route, by_label, names)
    if covered and len(covered) < len(cands):
        ranked = [i for i in ranked if i in covered] + [i for i in ranked if i not in covered]
    return ranked


# ------------------------------------------------- decision request size --
# A decision endpoint publishes its model's limits (1.45, ``decision_limits``:
# max_questions, max_choice_options, max_score_levels, from its /v1/spec), so
# a label or group spanning several decision models sends a request only to
# those that take it. One with no limits known is assumed to take anything.

_NEEDS = (("questions", "max_questions", "questions"),
          ("choice", "max_choice_options", "options in a choice question"),
          ("score", "max_score_levels", "levels in a score question"))


def decision_needs(payload: object) -> dict[str, int] | None:
    """A SystemOne request's size: how many questions, the most options of a
    choice question and the most levels of a score question. None when it
    has no questions to measure (the endpoint reports what's wrong)."""
    qs = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(qs, dict) or not qs:
        return None
    out = {"questions": len(qs)}
    for q in qs.values():
        if not isinstance(q, dict) or not isinstance(q.get("criteria"), (dict, list)):
            continue
        key = {"choice": "choice", "score": "score"}.get(q.get("type"))
        if key:
            out[key] = max(out.get(key, 0), len(q["criteria"]))
    return out


def calibration_wanted(payload: object) -> tuple[frozenset[str], bool] | None:
    """A SystemOne request's calibration: the model keys it has entries for,
    and whether it asks for ``calibration_required``. None without one."""
    cal = payload.get("calibration") if isinstance(payload, dict) else None
    if not isinstance(cal, dict):
        return None
    models = cal.get("models")
    return (frozenset(models) if isinstance(models, dict) else frozenset(),
            payload.get("calibration_required") is True)


def fits(i: Instance, needs: dict[str, int]) -> bool:
    lim = i.info.get("decision_limits")
    if not isinstance(lim, dict):
        return True
    return all(not isinstance(lim.get(field), int) or needs.get(key, 0) <= lim[field]
               for key, field, _ in _NEEDS)


def _describe_needs(needs: dict[str, int]) -> str:
    return ", ".join(f"{needs[k]} {what}" for k, _, what in _NEEDS if k in needs)


def _describe_limits(i: Instance) -> str:
    lim = i.info.get("decision_limits") or {}
    return ", ".join(f"at most {lim[f]} {what}" for _, f, what in _NEEDS
                     if isinstance(lim.get(f), int)) or "limits unknown"


# ------------------------------------------------------- routing limits --
# What a request to a bare name can rely on (1.22): worked out with pick's own
# rules, so clients needn't copy them.

API_ORDER = (OPENAI, SYSTEMONE, IMAGES, KSERVE, OCR)


def request_context(i: Instance) -> int | None:
    """The longest prompt plus answer one request can have on ``i``: the
    slot's context (the whole pool when slots share it), else ``--ctx-size``."""
    return i.info.get("request_context") or i.info.get("context")


def limits(copies: list[Instance]) -> dict:
    """``{context, vision, ready, slots, context_shared}`` over the copies a
    name may be routed to: the ready ones, or all of them when none is; for
    decision endpoints also ``decision_limits``, the largest request one of
    them takes (None while one's aren't known)."""
    ready = [i for i in copies if i.status == "ready"]
    pool = ready or copies
    ctxs = [c for c in (request_context(i) for i in pool) if c]
    slots = [i.info.get("parallel") for i in ready]
    out = {"context": min(ctxs) if ctxs else None,
           "vision": any(bool(i.info.get("vision")) for i in pool),
           "ready": bool(ready),
           "slots": sum(n for n in slots if n) or None,
           "context_shared": any(bool(i.info.get("context_shared")) for i in pool)}
    if any(i.api == SYSTEMONE for i in pool):
        # the largest request some copy takes; unknown if one copy's are
        lims = [i.info.get("decision_limits") for i in pool]
        out["decision_limits"] = None if not all(isinstance(x, dict) for x in lims) else {
            f: max(x[f] for x in lims) for _, f, _ in _NEEDS
            if all(isinstance(x.get(f), int) for x in lims)}
    return out


def routing_maps(instances: list[Instance], prefer: dict[str, list[str]] | None = None) -> dict:
    """``{"groups": {name: …}, "labels": {name: …}}``: each name's limits, its
    models (best first) and API. A name served on several APIs (a decision
    model's label on openai and systemone) also has ``by_api``; the top
    fields are those of the first of openai, systemone, images, kserve, ocr."""
    shared = [i for i in instances if not i.dedicated]
    out: dict[str, dict] = {"groups": {}, "labels": {}}
    names = {"groups": sorted({g for i in shared for g in i.groups if g != copy_of(i.id)}),
             "labels": sorted({lb for i in shared for lb in i.labels})}
    for kind, all_names in names.items():
        for name in all_names:
            by_api = {}
            for api in API_ORDER:
                pool = [i for i in shared if i.api == api and
                        (name in i.groups if kind == "groups" else name in i.labels)]
                if not pool:
                    continue
                if kind == "labels":
                    pool = chat_first(pool, name, lambda i: i.labels)
                    pool = rank(pool, None, True, (prefer or {}).get(name))
                else:
                    pool = order(pool)
                by_api[api] = {**limits(pool), "api": api,
                               "models": list(dict.fromkeys(i.base for i in pool))}
            if by_api:
                first = next(iter(by_api.values()))
                out[kind][name] = {**first, **({"by_api": by_api} if len(by_api) > 1 else {})}
    return out


_IMAGE_PART_TYPES = {"image_url", "input_image", "image"}


def _is_image_part(part: object) -> bool:
    # "type" is not always a string: in a JSON schema (response_format,
    # tools) it can be an object or a list.
    return isinstance(part, dict) and isinstance(part.get("type"), str) \
        and part["type"] in _IMAGE_PART_TYPES


def _state_has_image(state: object, depth: int = 0) -> bool:
    """SystemOne ``state``: data-URL strings or image parts anywhere in it."""
    if depth > 8:
        return False
    if isinstance(state, str):
        return state.startswith("data:image/")
    if isinstance(state, dict):
        if _is_image_part(state) or (state.get("type") == "base64"
                                     and isinstance(state.get("data"), str)):
            return True
        return any(_state_has_image(v, depth + 1) for v in state.values())
    if isinstance(state, list):
        return any(_state_has_image(v, depth + 1) for v in state)
    return False


def has_images(payload: object) -> bool:
    """Whether a JSON request carries images, looking only where the APIs put
    them: chat/Responses content parts, SystemOne ``images`` and ``state``,
    llama-server's ``multimodal_data``. Anything else (a JSON schema in
    ``response_format`` or ``tools``, say) is never taken for an image."""
    if not isinstance(payload, dict):
        return False
    if payload.get("images") or payload.get("multimodal_data"):
        return True
    prompts = payload.get("prompt")
    for prompt in prompts if isinstance(prompts, list) else [prompts]:
        if isinstance(prompt, dict) and prompt.get("multimodal_data"):
            return True
    for key in ("messages", "input"):
        items = payload.get(key)
        for item in items if isinstance(items, list) else []:
            if _is_image_part(item):
                return True
            content = item.get("content") if isinstance(item, dict) else None
            if isinstance(content, list) and any(_is_image_part(p) for p in content):
                return True
    return "state" in payload and _state_has_image(payload["state"])


_CONTEXT_ERROR = re.compile(
    rb"exceed[^\"]{0,40}context|context (size|length|window)|maximum context|input_too_long", re.I)


def is_context_error(status: int, body: bytes) -> bool:
    """An instance refused the prompt as too long (another may have more context)."""
    return status in (400, 413, 422) and bool(_CONTEXT_ERROR.search(body))


def context_exceeded(error: object, n_ctx: int | None) -> dict | None:
    """llmctl's ``context_exceeded`` error (1.22) for an engine's error object
    when it says the context ran out (too long a prompt, or a shared pool
    that filled up while answering); None for any other error. Keeps the
    engine's message, and its ``n_ctx`` / ``n_prompt_tokens`` when given."""
    err = error.get("error", error) if isinstance(error, dict) else error
    msg = err.get("message") if isinstance(err, dict) else err
    if not isinstance(msg, str) or not _CONTEXT_ERROR.search(msg.encode()):
        return None
    out = {"message": msg, "type": "invalid_request_error", "param": None,
           "code": "context_exceeded", "n_ctx": None, "n_prompt_tokens": None}
    if isinstance(err, dict):
        out["n_ctx"] = err.get("n_ctx") or None
        out["n_prompt_tokens"] = err.get("n_prompt_tokens") or None
    out["n_ctx"] = out["n_ctx"] or n_ctx
    return {"error": out}


def rewrite_context_body(status: int, body: bytes, n_ctx: int | None) -> bytes | None:
    """A JSON error reply as ``400 context_exceeded``; None if it's another error."""
    if status < 400 or not _CONTEXT_ERROR.search(body):
        return None
    try:
        doc = json.loads(body)
    except ValueError:
        return None
    new = context_exceeded(doc, n_ctx)
    return json.dumps(new).encode() if new else None


def rewrite_context_events(chunk: bytes, n_ctx: int | None) -> bytes:
    """SSE ``data: {"error": …}`` events in a stream chunk, as ``context_exceeded``."""
    if b'"error"' not in chunk or not _CONTEXT_ERROR.search(chunk):
        return chunk
    lines = chunk.split(b"\n")
    for n, line in enumerate(lines):
        if line.startswith(b"data:") and b'"error"' in line:
            try:
                doc = json.loads(line[5:].strip())
            except ValueError:
                continue
            new = context_exceeded(doc, n_ctx)
            if new:
                lines[n] = b"data: " + json.dumps(new).encode()
    return b"\n".join(lines)


# ----------------------------------------------------------------- registry --

@dataclass
class NodeRecord:
    name: str
    url: str
    priority: int
    version: str
    models: list[dict]
    last_seen: float = field(default_factory=time.monotonic)
    instance: str | None = None     # the node's gateway process; see heartbeat()
    pins: list = field(default_factory=list)     # its pins, for sets (1.48)
    capacity: dict | None = None    # its free memory, for sets (1.48)
    gpus: list = field(default_factory=list)     # each card's memory (1.53)
    ram: dict | None = None         # the system's memory (1.53); None on a Jetson
    drained: dict | None = None     # `llmctl node drain` (1.49)
    # Where it may answer, best first; `url` is the one in use. The registry
    # probes them (Gateway.probe_table) and says what it found with probed().
    addresses: list[str] = field(default_factory=list)
    answered: bool = False          # `url` has answered a probe
    misses: int = 0                 # probes in a row that no address answered

    @property
    def reachable(self) -> bool:
        """One missed probe is not an outage, unless it never answered."""
        return self.misses < (PROBE_MISSES if self.answered else 1)

    def public(self, now: float) -> dict:
        return {"node": self.name, "url": self.url, "priority": self.priority,
                "version": self.version, "age": round(now - self.last_seen, 1),
                "models": self.models, "pins": self.pins, "capacity": self.capacity,
                "gpus": self.gpus, "ram": self.ram,
                "drained": self.drained, "reachable": self.reachable}


class RegistryTable:
    """The registry's view of the cluster: one record per node, in memory.
    Nodes repopulate it within one heartbeat after a restart."""

    def __init__(self, version: str):
        self.version = version
        self._nodes: dict[str, NodeRecord] = {}
        self._lock = threading.Lock()

    def _expire(self, now: float) -> None:
        for name in [n for n, r in self._nodes.items() if now - r.last_seen > NODE_TIMEOUT]:
            del self._nodes[name]

    def heartbeat(self, payload: dict, peer_ip: str,
                  proxied: bool = False) -> tuple[int, dict]:
        """``proxied``: the heartbeat came through a reverse proxy, so
        ``peer_ip`` is the proxy's and the node's own ``lan`` address is used."""
        if payload.get("protocol") != PROTOCOL:
            return 409, {"error": {"code": "protocol_mismatch", "message":
                         f"registry speaks cluster protocol {PROTOCOL} (llmctl {self.version}), "
                         f"node sent {payload.get('protocol')}; redeploy llmctl on both."}}
        try:
            name = str(payload["node"])
            port = int(payload["port"])
            priority = int(payload.get("priority", 0))
            models = list(payload.get("models", []))
        except (KeyError, TypeError, ValueError):
            return 400, {"error": {"code": "invalid_heartbeat",
                                   "message": "node, port, priority and models are required"}}
        if payload.get("advertise"):
            addresses = [str(payload["advertise"])]
        else:
            seen = (proxied and payload.get("lan")) or f"http://{peer_ip}:{port}"
            own = payload.get("addresses")
            addresses = list(dict.fromkeys([str(seen), *(
                a for a in (own if isinstance(own, list) else [])
                if isinstance(a, str) and a.startswith("http://"))]))
        instance = str(payload["instance"]) if payload.get("instance") else None
        now = time.monotonic()
        with self._lock:
            self._expire(now)
            old = self._nodes.get(name)
            # A new address from the same gateway process is that machine
            # moving networks (a laptop), not another one under its name.
            moved = instance is not None and old is not None and old.instance == instance
            # The address in use stays until a probe finds a better one.
            same = old is not None and old.url in addresses
            url = old.url if same else addresses[0]
            if old is not None and not same and not moved:
                return 409, {"error": {"code": "node_name_taken", "message":
                             f"node name \"{name}\" is in use by {old.url}; "
                             "give this machine another name (`llmctl node set --name`)."}}
            node_version = str(payload.get("version", "?"))
            pins = payload.get("pins")
            capacity, gpus, ram = (payload.get(k) for k in ("capacity", "gpus", "ram"))
            self._nodes[name] = NodeRecord(name, url, priority, node_version, models, now,
                                           instance, pins if isinstance(pins, list) else [],
                                           capacity if isinstance(capacity, dict) else None,
                                           [g for g in gpus if isinstance(g, dict)]
                                           if isinstance(gpus, list) else [],
                                           ram if isinstance(ram, dict) else None,
                                           payload.get("drained") if isinstance(
                                               payload.get("drained"), dict) else None,
                                           addresses, same and old.answered,
                                           old.misses if same else 0)
            others = [r.public(now) for r in self._nodes.values() if r.name != name]
            versions = {r.name: r.version for r in self._nodes.values()}
        warnings = []
        if len(set(versions.values()) | {self.version}) > 1:
            warnings.append("llmctl versions differ: registry " + self.version + ", "
                            + ", ".join(f"{n} {v}" for n, v in sorted(versions.items())))
        return 200, {"protocol": PROTOCOL, "registry_version": self.version,
                     "node_url": url, "nodes": others, "warnings": warnings}

    def targets(self) -> list[tuple[str, list[str]]]:
        """Each node and the addresses to probe, best first."""
        with self._lock:
            self._expire(time.monotonic())
            return [(r.name, list(r.addresses)) for r in self._nodes.values()]

    def probed(self, name: str, url: str | None) -> tuple[NodeRecord, str, bool] | None:
        """``name`` answered at ``url`` (None: at none of its addresses). The
        record, with its address and ``reachable`` from before, or None when
        the node left or changed addresses meanwhile."""
        with self._lock:
            r = self._nodes.get(name)
            if r is None or (url is not None and url not in r.addresses):
                return None
            before = r.url, r.reachable
            if url is None:
                r.misses += 1
            else:
                r.url, r.answered, r.misses = url, True, 0
            return r, *before

    def goodbye(self, name: str) -> None:
        with self._lock:
            self._nodes.pop(name, None)

    def snapshot(self) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            self._expire(now)
            return [r.public(now) for r in sorted(self._nodes.values(),
                                                  key=lambda r: (r.priority, r.name))]


# ---------------------------------------------------------------- node view --

class ClusterView:
    """What a node knows about the other nodes, from its last heartbeat."""

    def __init__(self) -> None:
        self._nodes: list[dict] = []
        self._ok_at: float | None = None
        self.error: str | None = None
        self.warnings: list[str] = []
        self.node_url: str | None = None
        self._lock = threading.Lock()

    def update(self, reply: dict) -> None:
        with self._lock:
            self._nodes = list(reply.get("nodes", []))
            self._ok_at = time.monotonic()
            self.error = None
            self.warnings = list(reply.get("warnings", []))
            self.node_url = reply.get("node_url")

    def fail(self, error: str) -> None:
        with self._lock:
            self.error = error

    @property
    def age(self) -> float | None:
        return None if self._ok_at is None else time.monotonic() - self._ok_at

    def nodes(self) -> list[dict]:
        with self._lock:
            if self._ok_at is None or time.monotonic() - self._ok_at > VIEW_TTL:
                return []
            return list(self._nodes)

    def instances(self) -> list[Instance]:
        out = []
        for n in self.nodes():
            for m in n.get("models", []):
                info = dict(m.get("llmctl", {}))
                out.append(Instance(id=m["id"], node=n["node"], priority=int(n["priority"]),
                                    local=False, info=info, url=n["url"],
                                    created=int(m.get("created", 0)),
                                    reachable=n.get("reachable") is not False))
        return out
