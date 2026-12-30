"""Sets: models that run together, across the cluster (docs/sets.md).

A *set* is a name and a list of *roles*. A role is the name clients call,
with the pin that serves it on each node that can (``ws:aio``,
``orin:qwen4-strata``). Roles are cluster-wide and unique by name: two sets
that list ``chat`` share one running copy, and a role that needs other
settings is another role.

The registry keeps the definitions and which sets are active
(:class:`Store`, ``sets.json`` in its state dir) and works out where each
role runs (:func:`plan`) from the nodes' heartbeats: their pins, their free
memory and the roles their launches serve. Each node keeps which of its
launches serve which roles for which sets (:class:`Serving`,
``set-roles.json``); the gateway adds a launch's roles to the names it
answers to, so a client's call for ``chat`` reaches whichever copy runs.

This module holds the logic (no sockets); ``gateway.py`` wires it to HTTP
and ``cli.py`` to the ``set`` and ``role`` commands.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from llm_runner import gpu
from llm_runner.backends import FILLS_MEMORY, LLAMA, SGLANG, VLLM
from llm_runner.process import base_name

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# Free memory a node keeps after a placement (MiB): a start never fills it to the byte.
MARGIN_MIB = 512
# The same for system memory, where a model keeps part of itself there.
RAM_MARGIN_MIB = 2048
# The registry's loop (Gateway.run_sets_loop): a pass every LOOP_EVERY seconds,
# none in the first WARM_UP after the registry starts (until every node has
# sent a heartbeat). A node gone less than GRACE (a gateway restart in a
# deploy) keeps its roles; a node back less than SETTLE doesn't get them back
# yet (no flapping through a reboot), unless it was there when the registry
# started or was just undrained; a start that failed on a node isn't tried there
# again for RETRY_AFTER.
LOOP_EVERY = 5.0
WARM_UP = 30.0
GRACE = 120.0
SETTLE = 60.0
RETRY_AFTER = 300.0
# The most copies `set scale` takes: a typo shouldn't fill the cluster.
MAX_INSTANCES = 32
# `llmctl node drain`: how long the other nodes get to take a drained node's
# roles before it stops its set models anyway.
DRAIN_WITHIN = 120.0

# What a node calls on itself for the registry (gateway.py).
NODE_PATH = "/node/v1/roles/"
REGISTRY_PATH = "/registry/v1/sets"


class SetError(Exception):
    pass


def check_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise SetError(f"{what} name {name!r}: letters, digits, '.', '_' and '-', "
                       "starting with a letter or digit.")
    return name


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise SetError(f"Can't read {path}: {e}; fix or delete it.") from e
    if not isinstance(data, dict):
        raise SetError(f"{path} isn't what llmctl writes; fix or delete it.")
    return data


# ------------------------------------------------------------------ node --

class Serving:
    """This node's launches that serve roles: ``{"launches": {launch: {"roles":
    {role: [set, ...]}, "manual": bool}}}``. ``manual``: a person started it
    and a set took it over, so it keeps running when the sets let it go."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._cache: tuple[float | None, dict] = (None, {})

    def load(self) -> dict[str, dict]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return {}
        if self._cache[0] != mtime:
            try:
                launches = _read(self.path).get("launches") or {}
            except SetError:
                launches = {}
            self._cache = (mtime, launches if isinstance(launches, dict) else {})
        return {k: {"roles": {r: list(s) for r, s in v.get("roles", {}).items()},
                    "manual": bool(v.get("manual"))} for k, v in self._cache[1].items()}

    def _save(self, launches: dict) -> None:
        _write(self.path, {"launches": launches})

    def of(self, launch: str) -> dict | None:
        return self.load().get(launch)

    def roles(self, launch: str) -> list[str]:
        return sorted((self.of(launch) or {}).get("roles", {}))

    def add(self, launch: str, role: str, set_name: str, *, manual: bool = False) -> None:
        """``launch`` serves ``role`` for ``set_name``. ``manual`` counts only
        when the launch served nothing yet."""
        with self._lock:
            launches = self.load()
            entry = launches.setdefault(launch, {"roles": {}, "manual": manual})
            sets = entry["roles"].setdefault(role, [])
            if set_name not in sets:
                sets.append(set_name)
            self._save(launches)

    def release(self, role: str, set_name: str, *, manual_too: bool = False,
                launch: str | None = None) -> list[str]:
        """``set_name`` lets ``role`` go on every launch, or on ``launch`` only
        (one of its copies). Returns the launches that now serve nothing and
        were started by a set (``manual_too``: or by hand, on a drained node):
        they can stop."""
        with self._lock:
            launches = self.load()
            freed = []
            for name, entry in list(launches.items()):
                sets = entry["roles"].get(role)
                if sets is None or set_name not in sets or launch not in (None, name):
                    continue
                sets.remove(set_name)
                if not sets:
                    del entry["roles"][role]
                if not entry["roles"]:
                    del launches[name]
                    if manual_too or not entry["manual"]:
                        freed.append(name)
            self._save(launches)
            return freed

    def own(self, launch: str) -> bool:
        """``launch``, started by hand, belongs to its sets now: it stops when
        they let it go. False if it serves no set here."""
        with self._lock:
            launches = self.load()
            entry = launches.get(launch)
            if entry is None:
                return False
            entry["manual"] = False
            self._save(launches)
            return True

    def forget(self, launch: str) -> dict | None:
        """``launch`` was stopped by hand: it serves nothing any more."""
        with self._lock:
            launches = self.load()
            entry = launches.pop(launch, None)
            if entry is not None:
                self._save(launches)
            return entry


class Drain:
    """``llmctl node drain``: this node takes no set models, and hands its own
    to other nodes, stopping them itself after ``within`` seconds anyway.
    ``drained.json``: ``{"since": epoch, "within": s, "reason": str|None}``."""

    def __init__(self, path: Path):
        self.path = path

    def get(self) -> dict | None:
        try:
            d = _read(self.path)
        except SetError:
            return None
        return d if d.get("since") is not None else None

    def set(self, within: float, reason: str | None = None) -> dict:
        d = {"since": time.time(), "within": float(within), "reason": reason}
        _write(self.path, d)
        return d

    def clear(self) -> bool:
        try:
            self.path.unlink()
            return True
        except FileNotFoundError:
            return False

    def overdue(self, now: float | None = None) -> bool:
        d = self.get()
        return d is not None and (now or time.time()) - d["since"] >= d.get("within", 0)


def sets_of(entry: dict | None) -> list[str]:
    """The sets a launch serves (from its :class:`Serving` entry)."""
    return sorted({s for sets in (entry or {}).get("roles", {}).values() for s in sets})


# -------------------------------------------------------------- registry --

class Store:
    """The registry's sets and roles: ``{"roles": {role: {"pins": [{"node",
    "pin"}]}}, "sets": {set: {"roles": [...], "active": bool, "off": [...]}}}``.
    A scaled set also has ``instances`` and ``per_role`` ({role: n}).
    ``off``: roles held off in that set (a person stopped them) until the next
    ``set start``. ``aside``: ``{role: [node]}``, nodes where a person stopped
    the role's model (`llmctl stop`, gpuq's standby standing aside): the role
    isn't started there again until its pin is started there by someone, or
    ``set start``."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()

    def load(self) -> dict:
        data = _read(self.path)
        roles = data.get("roles") if isinstance(data.get("roles"), dict) else {}
        sets = data.get("sets") if isinstance(data.get("sets"), dict) else {}
        return {"roles": {r: {"pins": [{"node": p["node"], "pin": p["pin"]}
                                        for p in v.get("pins", [])]}
                          for r, v in roles.items()},
                "sets": {s: {"roles": list(v.get("roles", [])), "active": bool(v.get("active")),
                             "off": list(v.get("off", [])), **_scale_of(v)}
                         for s, v in sets.items()},
                "aside": {r: list(n) for r, n in (data.get("aside") or {}).items()
                          if isinstance(n, list)}}

    def save(self, data: dict) -> None:
        _write(self.path, data)


def _scale_of(v: dict) -> dict:
    """A set's ``instances`` and ``per_role``, as stored: only what isn't 1."""
    def n(x) -> int:
        return x if isinstance(x, int) and 1 <= x <= MAX_INSTANCES else 1
    out: dict = {"instances": n(v.get("instances"))} if n(v.get("instances")) > 1 else {}
    per = {r: n(x) for r, x in (v.get("per_role") or {}).items() if r in v.get("roles", [])}
    return {**out, "per_role": per} if per else out


def parse_pins(specs: list[str]) -> list[dict]:
    """``["ws:aio", "orin:qwen4-strata"]`` → ``[{"node", "pin"}]``, one pin per node."""
    out, seen = [], set()
    for s in specs:
        node, sep, pin = str(s).partition(":")
        if not sep or not node or not pin:
            raise SetError(f"{s!r}: give NODE:PIN, e.g. ws:aio.")
        if node in seen:
            raise SetError(f"{node} is named twice; a role has one pin per node.")
        seen.add(node)
        out.append({"node": node, "pin": pin})
    if not out:
        raise SetError("A role needs a pin on at least one node.")
    return out


def apply_op(data: dict, req: dict) -> str:
    """Change ``data`` (a :meth:`Store.load`) as ``req`` asks; returns what was
    done, in words. Start and stop also need placement (the gateway's)."""
    op = req.get("op")
    roles, sets = data["roles"], data["sets"]

    def a_set(must_exist: bool = True) -> str:
        name = check_name(req.get("set"), "Set")
        if must_exist and name not in sets:
            raise SetError(f"No set {name}. `llmctl set ls` lists them.")
        return name

    def role_names(key: str = "roles") -> list[str]:
        names = [check_name(r, "Role") for r in req.get(key) or []]
        missing = [r for r in names if r not in roles]
        if missing:
            raise SetError(f"No role {', '.join(missing)}. `llmctl role put ROLE NODE:PIN…` "
                           "makes one.")
        return names

    if op == "role-put":
        name = check_name(req.get("role"), "Role")
        pins = parse_pins(req.get("pins") or [])
        new = name not in roles
        roles[name] = {"pins": pins}
        return f"{'Made' if new else 'Changed'} role {name}: " + \
            ", ".join(f"{p['node']}:{p['pin']}" for p in pins)
    if op == "role-rm":
        name = check_name(req.get("role"), "Role")
        if name not in roles:
            raise SetError(f"No role {name}.")
        users = sorted(s for s, v in sets.items() if name in v["roles"])
        if users:
            raise SetError(f"Role {name} is in {', '.join(users)}; take it out first "
                           f"(`llmctl set rm SET {name}`).")
        del roles[name]
        return f"Removed role {name}."
    if op == "set-new":
        name = a_set(must_exist=False)
        if name in sets and not req.get("replace"):
            raise SetError(f"There is already a set {name}.")
        names = role_names()
        if not names:
            raise SetError("A set needs at least one role.")
        old = sets.get(name, {})
        sets[name] = {"roles": names, "active": old.get("active", False), "off": [],
                      **_scale_of({**old, "roles": names})}
        return f"Set {name}: {', '.join(names)}."
    if op == "set-add":
        name, names = a_set(), role_names()
        sets[name]["roles"] += [r for r in names if r not in sets[name]["roles"]]
        return f"Set {name}: {', '.join(sets[name]['roles'])}."
    if op == "set-rm":
        name = a_set()
        names = [check_name(r, "Role") for r in req.get("roles") or []]
        sets[name]["roles"] = [r for r in sets[name]["roles"] if r not in names]
        sets[name]["off"] = [r for r in sets[name]["off"] if r not in names]
        scale = _scale_of(sets[name])
        for k in ("instances", "per_role"):
            sets[name].pop(k, None)
        sets[name].update(scale)
        return f"Set {name}: {', '.join(sets[name]['roles']) or '(no roles)'}."
    if op == "scale":
        name = a_set()
        per = req.get("per_role") or {}
        for n in [req.get("instances"), *per.values()]:
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_INSTANCES:
                raise SetError(f"How many copies: 1 to {MAX_INSTANCES}, not {n!r} (`llmctl set "
                               f"stop {name}` stops the set, `set rm` takes a role out).")
        for role in per:
            if role not in sets[name]["roles"]:
                raise SetError(f"{role} isn't in set {name}.")
        for k in ("instances", "per_role"):
            sets[name].pop(k, None)
        n = req["instances"]
        sets[name].update(_scale_of({"roles": sets[name]["roles"], "instances": n,
                                     "per_role": {r: x for r, x in per.items() if x != n}}))
        return (f"Set {name}: {n} cop{'y' if n == 1 else 'ies'} of each role"
                + "".join(f", {x} of {r}" for r, x in per.items() if x != n)
                + ("." if sets[name]["active"] else " once it starts."))
    if op == "set-delete":
        name = a_set()
        if sets[name]["active"]:
            raise SetError(f"Set {name} is running; `llmctl set stop {name}` first.")
        del sets[name]
        return f"Deleted set {name}."
    if op == "start":
        name = a_set()
        sets[name]["active"], sets[name]["off"] = True, []
        for r in sets[name]["roles"]:
            data.setdefault("aside", {}).pop(r, None)
        return f"Started set {name}."
    if op == "stop":
        name = a_set()
        sets[name]["active"], sets[name]["off"] = False, []
        return f"Stopped set {name}."
    if op == "off":
        name = a_set()
        names = [check_name(r, "Role") for r in req.get("roles") or []]
        sets[name]["off"] += [r for r in names if r not in sets[name]["off"]]
        return f"Set {name}: {', '.join(names)} held off until `llmctl set start {name}`."
    if op == "aside":
        node = check_name(req.get("node"), "Node")
        names = [r for r in req.get("roles") or [] if r in roles]
        for r in names:
            nodes = data.setdefault("aside", {}).setdefault(r, [])
            if node not in nodes:
                nodes.append(node)
        return f"{', '.join(names) or 'Nothing'} won't start on {node} again until " \
            "`llmctl set start`."
    raise SetError(f"Unknown operation {op!r}.")


def wanted(data: dict) -> dict[str, list[str]]:
    """``{role: [active sets that want it]}``, roles held off left out."""
    out: dict[str, list[str]] = {}
    for s, v in sorted(data["sets"].items()):
        if v["active"]:
            for r in v["roles"]:
                if r not in v["off"] and r in data["roles"]:
                    out.setdefault(r, []).append(s)
    return out


def instances(data: dict) -> dict[str, int]:
    """``{role: copies wanted}``: sets that share a role share its copies, so
    it's the most any active set asks for, not their sum."""
    return {role: max(data["sets"][s].get("per_role", {}).get(
                role, data["sets"][s].get("instances", 1)) for s in names)
            for role, names in wanted(data).items()}


# ------------------------------------------------------------- placement --

@dataclass
class Copy:
    """A launch on a node, as its heartbeat tells it."""
    node: str
    launch: str
    status: str
    roles: dict[str, list[str]]         # role -> sets it serves it for
    pin: str | None                     # the pin it runs as, if any
    priority: int = 0
    manual: bool = False                # started by hand: kept when let go
    gpus: list[int] | None = None       # the cards it's on; None: all of them


@dataclass
class Action:
    kind: str                           # "start" | "adopt" | "release"
    node: str
    role: str
    sets: list[str]
    pin: str | None = None
    launch: str | None = None
    cards: list[int] | None = None      # start: on these, on a node with several GPUs
    again: bool = False                 # start: beside a copy that is up on that node


@dataclass
class Plan:
    actions: list[Action] = field(default_factory=list)
    met: dict[str, Copy] = field(default_factory=dict)
    unplaced: dict[str, str] = field(default_factory=dict)   # role -> why, in words
    waiting: dict[str, str] = field(default_factory=dict)    # role -> what for, in words
    # Of a role that has a copy, but fewer than its sets ask for: why.
    short: dict[str, str] = field(default_factory=dict)
    copies: dict[str, list[Copy]] = field(default_factory=dict)
    home: dict[str, list[str]] = field(default_factory=dict)            # for Memory
    gave: dict[tuple[str, str], float] = field(default_factory=dict)    # for Memory

    def why(self) -> dict[str, str]:
        return {**self.short, **self.unplaced, **self.waiting}


@dataclass
class Memory:
    """What the registry's loop keeps between passes: since when each node is
    in the cluster, when each was last seen, where each role's copies last
    ran, the starts that failed, and when an extra copy was let go on a node
    to make room for a role that ran nowhere (``gave``)."""
    started: float = field(default_factory=time.monotonic)
    present_since: dict[str, float] = field(default_factory=dict)
    last_present: dict[str, float] = field(default_factory=dict)
    home: dict[str, list[str]] = field(default_factory=dict)
    gave: dict[tuple[str, str], float] = field(default_factory=dict)
    failed: dict[tuple[str, str], float] = field(default_factory=dict)
    said: dict[str, str] = field(default_factory=dict)
    drained: set[str] = field(default_factory=set)

    def see(self, nodes: list[dict], now: float) -> None:
        live = {n["node"] for n in nodes}
        warming = now - self.started < WARM_UP      # it's the registry that is new, not they
        drained = {n["node"] for n in nodes if n.get("drained")}
        for n in live:
            self.present_since.setdefault(n, float("-inf") if warming else now)
            self.last_present[n] = now
            if n in self.drained and n not in drained:
                self.present_since[n] = float("-inf")   # given back by a person or a queue
        self.drained = drained | (self.drained - live)
        for n in list(self.present_since):
            if n not in live:
                del self.present_since[n]

    def remember(self, plan: Plan) -> None:
        self.home.update(plan.home)
        self.gave = dict(plan.gave)


def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f} GiB"


def copies(nodes: list[dict]) -> list[Copy]:
    """Every launch in the cluster (``RegistryTable.snapshot()`` rows)."""
    out = []
    for n in nodes:
        as_pin = {launch: p["name"] for p in n.get("pins") or []
                  for launch in p.get("launches") or [p.get("launch")] if launch}
        for m in n.get("models") or []:
            info = m.get("llmctl") or {}
            out.append(Copy(n["node"], m["id"], info.get("status", "unknown"),
                            {r: list(s) for r, s in (info.get("roles") or {}).items()},
                            as_pin.get(m["id"]), int(n.get("priority", 0)),
                            bool(info.get("manual")), info.get("gpus")))
    return out


def cards_of(node: dict) -> dict[int, float | None]:
    """``{card: MiB free}`` of a node: what it reports per GPU (1.53), else one
    card with its ``capacity``. ``None``: it can't tell, so anything fits."""
    out = {int(g["index"]): g.get("free_mib") for g in node.get("gpus") or []
           if isinstance(g.get("index"), int)}
    return out or {0: (node.get("capacity") or {}).get("free_mib")}


@dataclass
class _Spot:
    """Where a role fits on a node. ``wait``: a model there that must finish
    loading first."""
    pin: dict
    cards: list[int]
    wait: str | None = None


_UP = ("ready", "loading", "starting", "evaluating", "restarting", "unknown")
_LOADING = ("loading", "starting", "restarting")


def _best_first(copies_: list[Copy]) -> list[Copy]:
    """By their node's priority; among equals one per node before the next."""
    left, out = list(copies_), []
    while left:
        c = min(left, key=lambda c: (c.priority, sum(o.node == c.node for o in out), c.node,
                                     c.launch))
        left.remove(c)
        out.append(c)
    return out


def plan(data: dict, nodes: list[dict], memory: Memory | None = None,
         now: float | None = None, *, trim: bool = False) -> Plan:
    """Where each wanted role runs, and what to start, take over or let go.

    A role wants as many copies as its sets ask for (:func:`instances`, mostly
    one), each on a GPU of its own. Launches on live nodes that serve it count,
    then ones that run one of its pins (taken over: *adopt*). The first copy
    of every role goes before the second of any; biggest first, each to the
    first node by priority that has its pin and room for it, spread out over
    equal ones. While a Strata model loads on a card, a role that has room
    there waits for it: Strata sizes itself to the memory it finds.

    A role without a copy is ``unplaced`` or ``waiting``; one with fewer than
    it wants is ``short``. Nothing is stopped to make room, but for an extra
    copy: when a role runs nowhere, another role's spare copy gives way.

    With ``memory`` (the registry's loop) it also waits for a node gone less
    than GRACE before replacing its copies, moves a copy to a better node
    that has been back SETTLE (starting it there, or taking over its pin
    running there), and lets go of the worst copies above what's wanted once
    the others are ready. Without it (`set start`) it only starts and takes
    over; ``trim`` (`set scale`): and lets go of what's above."""
    out = Plan()
    now = time.monotonic() if now is None else now
    want, count = wanted(data), instances(data)
    aside = data.get("aside") or {}
    live = sorted(nodes, key=lambda n: (int(n.get("priority", 0)), n["node"]))
    by_node = {n["node"]: n for n in live}
    drained = {n["node"] for n in live if n.get("drained")}
    every = [c for c in copies(live) if c.status in _UP]
    mine: dict[str, list[Copy]] = out.copies    # role -> its copies, the planned ones too
    # A model still loading hasn't taken all its memory yet: count what its
    # pin needs, or the next pass sees the room it is about to fill.
    # All of it per card: (node, GPU number).
    Card = tuple[str, int]
    cards = {n["node"]: cards_of(n) for n in live}
    reserved: dict[Card, float] = {}
    filling: dict[Card, str] = {}   # card -> the model sizing itself to its free memory
    partly: dict[Card, float] = {}  # of reserved: what such a model may have taken already
    ram_taken: dict[str, float] = {}    # node -> system memory of what loads or starts there
    loading: dict[Card, str] = {}   # card -> a model that hasn't got all its memory there

    def on_cards(c: Copy) -> set[int]:
        there = set(cards[c.node])
        return there if c.gpus is None else there & set(c.gpus) or there

    def reserve(table: dict[Card, float], node: str, on: list[int] | set[int],
                mib: float, backend: str | None) -> None:
        # llama.cpp splits a model by the cards' free memory, vllm and sglang evenly.
        free = {i: max((cards[node][i] or 0) - reserved.get((node, i), 0), 1) for i in on}
        for i in on:
            share = free[i] / sum(free.values()) if backend == LLAMA else 1 / len(on)
            table[(node, i)] = table.get((node, i), 0) + mib * share

    for c in every:
        if c.status in _LOADING and c.pin:
            pin, on = _pin_of(by_node.get(c.node), c.pin), on_cards(c)
            need, backend = pin.get("vram_mib") or 0, pin.get("backend")
            reserve(reserved, c.node, on, need, backend)
            ram_taken[c.node] = ram_taken.get(c.node, 0) + (pin.get("ram_mib") or 0)
            loading.update({(c.node, i): c.launch for i in on})
            if backend in FILLS_MEMORY:
                filling.update({(c.node, i): c.launch for i in on})
                reserve(partly, c.node, on, need, backend)

    def pins_of(role: str) -> dict[str, str]:
        return {p["node"]: p["pin"] for p in data["roles"][role]["pins"]}

    def size(role: str) -> int:
        return max([_pin_of(by_node.get(nd), p).get("vram_mib") or 0
                    for nd, p in pins_of(role).items()] or [0])

    def taken(role: str, node: str) -> set[int]:
        """The cards there that have a copy of ``role``: a second one on the
        same card would only share its speed."""
        return {i for c in mine.get(role, []) if c.node == node for i in on_cards(c)}

    def tried(role: str, node: str) -> bool:
        t = memory.failed.get((role, node)) if memory else None
        return t is not None and now - t < RETRY_AFTER

    def settled(node: str) -> bool:
        return memory is None or now - memory.present_since.get(node, now) >= SETTLE

    def giving(node: str) -> bool:
        """An extra copy was let go there for a role that hasn't started yet."""
        return any(nd == node and now - t < RETRY_AFTER for (_, nd), t in out.gave.items())

    def room(role: str, n: dict, pin_name: str, why: list[str],
             freed: list[Copy] | None = None) -> _Spot | None:
        """Where ``role`` has room on node ``n``; else None, and why. The room
        is kept for it, unless it's a guess with ``freed`` gone."""
        node = n["node"]
        pin = _pin_of(n, pin_name)
        if node in drained:
            why.append(f"{node} is drained")
            return None
        if not pin:
            why.append(f"{node} has no pin {pin_name}")
            return None
        used = taken(role, node)
        if used >= set(cards[node]):
            why.append(f"{node} has a copy" + (" on every GPU" if len(used) > 1 else ""))
            return None
        if node in aside.get(role, []):
            why.append(f"{node}: stopped there by hand")
            return None
        if tried(role, node):
            why.append(f"{node}: the last start failed")
            return None
        if any(c.node == node and base_name(c.launch) == pin["model"] and c.pin != pin_name
               for c in every):
            why.append(f"{node} runs {pin['model']} with other settings")
            return None
        back: dict[int, float] = {}
        ram_back = 0.0
        for c in freed or []:
            p = _pin_of(n, c.pin or "")
            ram_back += p.get("ram_mib") or 0
            for i in on_cards(c):
                back[i] = back.get(i, 0) + (p.get("vram_mib") or 0) / len(on_cards(c))
        ram, ram_need = (n.get("ram") or {}).get("free_mib"), pin.get("ram_mib") or 0
        if ram is not None and ram_need:
            ram += ram_back - ram_taken.get(node, 0)
            if ram < ram_need + RAM_MARGIN_MIB:
                why.append(f"{node} has {_gib(max(ram, 0))} of RAM free, needs "
                           f"{_gib(ram_need + RAM_MARGIN_MIB)}")
                return None
        need = (pin.get("vram_mib") or 0) + MARGIN_MIB
        # A model that is filling a card has taken part of its memory by now,
        # how much isn't known: count none of it twice. Too much hope only
        # costs the wait, this isn't started before it's ready.
        free = {i: None if mib is None else
                mib - reserved.get((node, i), 0) + partly.get((node, i), 0) + back.get(i, 0)
                for i, mib in cards[node].items() if i not in used}
        calm = {i: mib for i, mib in free.items() if (node, i) not in filling}
        total = len(cards[node])
        on = _fit(pin, calm, need, total) or _fit(pin, free, need, total)
        if on is None:
            amounts = " + ".join(_gib(max(mib or 0, 0)) for mib in free.values())
            why.append(f"{node} has {amounts} free, needs {_gib(need)}")
            return None
        # A model llama.cpp splits is divided by what is free when it starts: not
        # beside one that is still taking its memory.
        busy = loading if len(on) > 1 and pin.get("backend") == LLAMA else filling
        wait = next((busy[(node, i)] for i in on if (node, i) in busy), None)
        # In partly it's a guess too, and it only waits: it claims nothing.
        if freed is None and not any((node, i) in partly for i in on):
            reserve(reserved, node, on, need, pin.get("backend"))
            ram_taken[node] = ram_taken.get(node, 0) + ram_need
        return _Spot(pin, on, wait)

    def start(role: str, node: str, spot: _Spot) -> None:
        pin, up = spot.pin, {c.launch for c in every if c.node == node}
        launch, k = pin["model"], 2
        while launch in up:             # the name `run --again` gives it
            launch, k = f"{pin['model']}~{k}", k + 1
        on = spot.cards if len(cards[node]) > 1 else None
        out.actions.append(Action("start", node, role, list(want[role]), pin=pin["name"],
                                  launch=launch, cards=on, again=launch != pin["model"]))
        c = Copy(node, launch, "starting", {role: list(want[role])}, pin["name"],
                 int(by_node[node].get("priority", 0)), gpus=on)
        every.append(c)
        mine[role].append(c)
        loading.update({(node, i): launch for i in spot.cards})
        if pin.get("backend") in FILLS_MEMORY:
            filling.update({(node, i): launch for i in spot.cards})

    def adoptable(role: str) -> list[Copy]:
        """What runs one of its pins and doesn't serve it, on cards without a copy."""
        pins = pins_of(role)
        return _best_first([c for c in every if role not in c.roles and c.pin is not None
                            and c.node not in drained and pins.get(c.node) == c.pin
                            and not on_cards(c) & taken(role, c.node)
                            and not (mine[role] and giving(c.node))])

    def adopt(role: str, c: Copy) -> None:
        out.actions.append(Action("adopt", c.node, role, list(want[role]), launch=c.launch,
                                  pin=c.pin))
        c.roles[role] = list(want[role])
        mine[role].append(c)

    def let_go(role: str, c: Copy) -> None:
        out.actions.append(Action("release", c.node, role, c.roles[role], launch=c.launch,
                                  pin=c.pin))

    for role in want:
        mine[role] = _best_first([c for c in every if role in c.roles and c.node not in drained])
    # A role that got its copy, or isn't wanted any more, needs no room now.
    out.gave = {k: t for k, t in (dict(memory.gave) if memory else {}).items()
                if k[0] in want and not mine[k[0]]}

    firsts: list[str] = []
    extras: list[tuple[int, str]] = []      # (which copy it would be, role)
    back: list[tuple[str, Copy]] = []       # copies that may move, once the rest are placed
    for role, sets in want.items():
        n, serving = count[role], list(mine[role])
        ready = [c for c in serving if c.status == "ready"]
        if serving:
            out.met[role] = (ready or serving)[0]
        # Copies on a drained node are on their way out: let go once another is ready.
        leaving = _best_first([c for c in every if role in c.roles and c.node in drained])
        if ready:
            for c in leaving:
                let_go(role, c)
        for c in serving[:n]:
            missing = [s for s in sets if s not in c.roles.get(role, [])]
            if missing:
                out.actions.append(Action("adopt", c.node, role, missing, launch=c.launch,
                                          pin=c.pin))
        while len(mine[role]) < n and (found := adoptable(role)):
            adopt(role, found[0])
            out.met.setdefault(role, found[0])
        if leaving and not mine[role]:
            out.met[role] = leaving[0]      # still there until another is ready
        away = [nd for nd in (memory.home.get(role, []) if memory else [])
                if nd not in by_node and
                now - memory.last_present.get(nd, float("-inf")) < GRACE]
        out.home[role] = ([c.node for c in mine[role]] + away)[:n]
        if leaving and not mine[role]:
            away = []                       # it must leave now, whoever comes back
        if not out.home[role]:
            del out.home[role]
        missing_n = n - len(mine[role])
        if away and missing_n > 0:
            gone = now - memory.last_present[away[0]]
            (out.short if mine[role] else out.waiting)[role] = \
                f"waiting for {away[0]} to come back (gone {gone:.0f} s)"
            missing_n -= min(len(away), missing_n)
        have = len(mine[role])
        for k in range(have + 1, have + missing_n + 1):
            if k == 1:
                firsts.append(role)
            else:
                extras.append((k, role))
        if len(serving) > n:                # a move is under way, or it was scaled down
            if (memory is not None or trim) and all(c.status == "ready" for c in serving[:n]):
                for c in serving[n:]:
                    let_go(role, c)
                mine[role] = serving[:n]
        elif memory is not None and len(serving) == n:
            back.append((role, serving[-1]))

    def spread(role: str) -> list[dict]:
        pins = pins_of(role)
        return sorted((n for n in live if n["node"] in pins),
                      key=lambda n: (int(n.get("priority", 0)),
                                     sum(c.node == n["node"] for c in mine[role]), n["node"]))

    def absent(role: str) -> list[str]:
        return [f"{nd} is not in the cluster" for nd in pins_of(role) if nd not in by_node]

    def give_way(role: str) -> bool:
        """``role`` runs nowhere: let go of other roles' extra copies on a node
        where that makes room. Once per node until it has run, so a pin that
        won't start doesn't cost a copy every few minutes."""
        released = {(a.node, a.launch) for a in out.actions if a.kind == "release"}
        for n in spread(role):
            node = n["node"]
            t = out.gave.get((role, node))
            if t is not None:
                if now - t < RETRY_AFTER and not tried(role, node):
                    out.waiting[role] = f"waiting for an extra copy on {node} to make room"
                    return True
                continue
            spare: list[Copy] = []

            def others(r: str, c: Copy) -> bool:
                return any(o is not c and r in o.roles and o.status == "ready" and
                           o.node not in drained and o not in spare and
                           (o.node, o.launch) not in released for o in every)
            for c in reversed(_best_first([c for c in every if c.node == node])):
                if c.pin and c.roles and not c.manual and c.status == "ready" and \
                        (node, c.launch) not in released and \
                        all(r in want and others(r, c) for r in c.roles):
                    spare.append(c)
            for go in [[c] for c in spare] + [spare[:k] for k in range(2, len(spare) + 1)]:
                if not room(role, n, pins_of(role)[node], [], freed=go):
                    continue
                names = ", ".join(sorted({r for c in go for r in c.roles}))
                out.waiting[role] = f"waiting for an extra copy of {names} on {node} to make room"
                if memory is not None:      # else the loop does it, seconds from now
                    out.gave[(role, node)] = now
                    for c in go:
                        for r in sorted(c.roles):
                            let_go(r, c)
                            mine[r] = [o for o in mine[r] if o is not c]
                return True
        return False

    def put(role: str, nth: int) -> None:
        """Copy number ``nth`` of ``role``: take over what this pass started
        for another role, or start it."""
        found = adoptable(role)
        if found:
            adopt(role, found[0])
            return
        why: list[str] = []
        for n in spread(role):
            node = n["node"]
            if nth > 1 and giving(node):
                why.append(f"{node} makes room for another role")
                continue
            if nth > 1 and not settled(node):
                why.append(f"{node} has just come back")
                continue
            spot = room(role, n, pins_of(role)[node], why)
            if spot and spot.wait:
                (out.waiting if nth == 1 else out.short)[role] = \
                    f"waiting for {spot.wait} to load on {node}"
                return
            if spot:
                start(role, node, spot)
                return
        text = "; ".join(why + absent(role)) or "no node has a pin for it"
        if nth > 1:
            out.short[role] = text
        elif role not in out.waiting and not give_way(role):
            out.unplaced[role] = text

    for role in sorted(firsts, key=lambda r: (-size(r), r)):
        put(role, 1)
    # Back to a better node (its pin running there, or room to start it), after
    # the roles that run nowhere: they come first to free memory. Before any
    # extra copy: a role's own place counts for more. Biggest first, as when
    # placing: the small ones mustn't take the room the big one needs.
    for role, worst in sorted(back, key=lambda b: (-size(b[0]), b[0])):
        if worst not in mine[role]:
            continue                        # it just gave way
        pins = pins_of(role)
        for n in spread(role):
            node = n["node"]
            if int(n.get("priority", 0)) >= worst.priority:
                continue
            there = next((c for c in adoptable(role) if c.node == node), None)
            if there is not None:
                adopt(role, there)
                break
            if not settled(node) or giving(node):
                continue
            spot = room(role, n, pins[node], [])
            if spot:                            # it runs elsewhere: it can wait there
                if not spot.wait:
                    start(role, node, spot)
                break
    for nth, role in sorted(extras, key=lambda e: (e[0], -size(e[1]), e[1])):
        if mine[role] and role not in out.short:
            put(role, nth)
    return out


def _fit(pin: dict, free: dict[int, float | None], need: float, total: int) -> list[int] | None:
    """The cards out of ``free`` that ``pin`` starts on, as its ``--gpu`` says
    (gpu.choose); None when it fits on none. ``total``: how many the node has."""
    if not free:
        return None
    if any(mib is None for mib in free.values()):
        return list(free)                       # it can't tell: let it try
    spec, backend = pin.get("gpu") or gpu.AUTO, pin.get("backend")
    if spec != gpu.AUTO and total > 1 and gpu.count_of(spec) is None:
        on = (list(free) if len(free) == total else []) if spec == "all" else \
            [int(i) for i in spec.split(",") if i.isdigit()]
        ok = on and all(i in free for i in on) and sum(free[i] for i in on) >= need
        return on if ok else None
    hf = backend in (VLLM, SGLANG)
    return gpu.choose(free, need, fill=backend in FILLS_MEMORY, count=gpu.count_of(spec),
                      split=hf or backend == LLAMA, equal=hf)


def _pin_of(node: dict | None, name: str) -> dict:
    return next((p for p in (node or {}).get("pins") or [] if p["name"] == name), {})


def status(data: dict, nodes: list[dict], why: dict[str, str] | None = None) -> dict:
    """Each set's state and where each of its roles runs, for ``set ls/show``.
    ``why``: what a role lacks (:meth:`Plan.why`). A set runs when each role
    has a copy that is ready; the others are extras."""
    every, count = copies(nodes), instances(data)
    out = {}
    for s, v in sorted(data["sets"].items()):
        rows = []
        for role in v["roles"]:
            here = sorted((c for c in every if role in c.roles and s in c.roles[role]),
                          key=lambda c: (c.status != "ready", c.priority))
            pins = data["roles"].get(role, {}).get("pins", [])
            row = {"role": role, "pins": pins, "off": role in v["off"],
                   "node": here[0].node if here else None,
                   "launch": here[0].launch if here else None,
                   "status": here[0].status if here else None,
                   "manual": bool(here and here[0].manual),
                   "copies": len(here),
                   # What it should have: the most any running set asks for.
                   "instances": count.get(role) or v.get("per_role", {}).get(
                       role, v.get("instances", 1)),
                   "where": [{"node": c.node, "launch": c.launch, "status": c.status,
                              "manual": c.manual, "gpus": c.gpus} for c in here],
                   "why": (why or {}).get(role) if v["active"] and role not in v["off"]
                   else None}
            rows.append(row)
        if not v["active"]:
            state = "stopped"
        else:
            states = [r["status"] for r in rows if not r["off"]]
            state = ("degraded" if any(st is None for st in states) else
                     "running" if all(st == "ready" for st in states) else "starting")
        out[s] = {"state": state, "active": v["active"], "roles": rows}
    return out
