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

    def release(self, role: str, set_name: str, *, manual_too: bool = False) -> list[str]:
        """``set_name`` lets ``role`` go on every launch. Returns the launches
        that now serve nothing and were started by a set (``manual_too``: or
        by hand, on a drained node): they can stop."""
        with self._lock:
            launches = self.load()
            freed = []
            for name, entry in list(launches.items()):
                sets = entry["roles"].get(role)
                if sets is None or set_name not in sets:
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
                             "off": list(v.get("off", []))} for s, v in sets.items()},
                "aside": {r: list(n) for r, n in (data.get("aside") or {}).items()
                          if isinstance(n, list)}}

    def save(self, data: dict) -> None:
        _write(self.path, data)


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
        sets[name] = {"roles": names, "active": sets.get(name, {}).get("active", False),
                      "off": []}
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
        return f"Set {name}: {', '.join(sets[name]['roles']) or '(no roles)'}."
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
    kind: str                           # "start" | "adopt"
    node: str
    role: str
    sets: list[str]
    pin: str | None = None
    launch: str | None = None
    cards: list[int] | None = None      # start: on these, on a node with several GPUs


@dataclass
class Plan:
    actions: list[Action] = field(default_factory=list)
    met: dict[str, Copy] = field(default_factory=dict)
    unplaced: dict[str, str] = field(default_factory=dict)   # role -> why, in words
    waiting: dict[str, str] = field(default_factory=dict)    # role -> what for, in words


@dataclass
class Memory:
    """What the registry's loop keeps between passes: since when each node is
    in the cluster, when each was last seen, where each role last ran, and
    the starts that failed."""
    started: float = field(default_factory=time.monotonic)
    present_since: dict[str, float] = field(default_factory=dict)
    last_present: dict[str, float] = field(default_factory=dict)
    home: dict[str, str] = field(default_factory=dict)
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
        for role, copy in plan.met.items():
            self.home[role] = copy.node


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


def plan(data: dict, nodes: list[dict], memory: Memory | None = None,
         now: float | None = None) -> Plan:
    """Where each wanted role runs, and what to start, take over or let go.

    A role is met by a launch on a live node that serves it, or that runs one
    of its pins (taken over: *adopt*). The rest go biggest first, each to the
    first node by priority that has its pin and room for it. Nothing is ever
    stopped to make room. While a Strata model loads on a node, a role that
    has room there waits for it: Strata sizes itself to the memory it finds.

    With ``memory`` (the registry's loop) it also waits for a node gone less
    than GRACE before moving its roles, moves a role back to a better node
    that has been back SETTLE (starting it there, or taking over its pin
    running there), and lets go of the worse copies of a role once the best
    one is ready. Without it (`set start`) it only starts and takes over."""
    out = Plan()
    now = time.monotonic() if now is None else now
    want = wanted(data)
    aside = data.get("aside") or {}
    live = sorted(nodes, key=lambda n: (int(n.get("priority", 0)), n["node"]))
    by_node = {n["node"]: n for n in live}
    drained = {n["node"] for n in live if n.get("drained")}
    every = [c for c in copies(live) if c.status in _UP]
    # A model still loading hasn't taken all its memory yet: count what its
    # pin needs, or the next pass sees the room it is about to fill.
    # All of it per card: (node, GPU number).
    Card = tuple[str, int]
    cards = {n["node"]: cards_of(n) for n in live}
    reserved: dict[Card, float] = {}
    filling: dict[Card, str] = {}   # card -> the model sizing itself to its free memory
    partly: dict[Card, float] = {}  # of reserved: what such a model may have taken already
    ram_taken: dict[str, float] = {}    # node -> system memory of what this pass starts

    def reserve(table: dict[Card, float], node: str, on: list[int], mib: float) -> None:
        for i in on:
            table[(node, i)] = table.get((node, i), 0) + mib / len(on)

    for c in every:
        if c.status in _LOADING and c.pin:
            pin = _pin_of(by_node.get(c.node), c.pin)
            on = [i for i in (cards[c.node] if c.gpus is None else c.gpus) if i in cards[c.node]]
            need = pin.get("vram_mib") or 0
            reserve(reserved, c.node, on, need)
            if pin.get("backend") in FILLS_MEMORY:
                filling.update({(c.node, i): c.launch for i in on})
                reserve(partly, c.node, on, need)

    def tried(role: str, node: str) -> bool:
        t = memory.failed.get((role, node)) if memory else None
        return t is not None and now - t < RETRY_AFTER

    def room(role: str, n: dict, pin_name: str, why: list[str]) -> _Spot | None:
        """Where ``role`` has room on node ``n``; else None, and why."""
        node = n["node"]
        pin = _pin_of(n, pin_name)
        if node in drained:
            why.append(f"{node} is drained")
            return None
        if not pin:
            why.append(f"{node} has no pin {pin_name}")
            return None
        if node in aside.get(role, []):
            why.append(f"{node}: stopped there by hand")
            return None
        if tried(role, node):
            why.append(f"{node}: the last start failed")
            return None
        if any(c.node == node and c.launch == pin["model"] for c in every):
            why.append(f"{node} runs {pin['model']} with other settings")
            return None
        ram, ram_need = (n.get("ram") or {}).get("free_mib"), pin.get("ram_mib") or 0
        if ram is not None and ram_need:
            ram -= ram_taken.get(node, 0)
            if ram < ram_need + RAM_MARGIN_MIB:
                why.append(f"{node} has {_gib(max(ram, 0))} of RAM free, needs "
                           f"{_gib(ram_need + RAM_MARGIN_MIB)}")
                return None
        need = (pin.get("vram_mib") or 0) + MARGIN_MIB
        # A model that is filling a card has taken part of its memory by now,
        # how much isn't known: count none of it twice. Too much hope only
        # costs the wait, this isn't started before it's ready.
        free = {i: None if mib is None else
                mib - reserved.get((node, i), 0) + partly.get((node, i), 0)
                for i, mib in cards[node].items()}
        calm = {i: mib for i, mib in free.items() if (node, i) not in filling}
        on = _fit(pin, calm, need, len(free)) or _fit(pin, free, need, len(free))
        if on is None:
            amounts = " + ".join(_gib(max(mib or 0, 0)) for mib in free.values())
            why.append(f"{node} has {amounts} free, needs {_gib(need)}")
            return None
        wait = next((filling[(node, i)] for i in on if (node, i) in filling), None)
        if not any((node, i) in partly for i in on):    # else a guess, and it only waits:
            reserve(reserved, node, on, need)           # it claims nothing
            ram_taken[node] = ram_taken.get(node, 0) + ram_need
        return _Spot(pin, on, wait)

    def start(role: str, node: str, sets: list[str], spot: _Spot) -> None:
        pin = spot.pin
        out.actions.append(Action("start", node, role, list(sets), pin=pin["name"],
                                  launch=pin["model"],
                                  cards=spot.cards if len(cards[node]) > 1 else None))
        if pin.get("backend") in FILLS_MEMORY:
            filling.update({(node, i): pin["model"] for i in spot.cards})

    todo: list[str] = []
    back: list[tuple] = []          # roles that may move back, once the rest are placed
    for role, sets in want.items():
        pins = {p["node"]: p["pin"] for p in data["roles"][role]["pins"]}
        serving = sorted((c for c in every if role in c.roles),
                         key=lambda c: (c.priority, c.node))
        # Copies on a drained node are on their way out: let go once another is ready.
        leaving = [c for c in serving if c.node in drained]
        serving = [c for c in serving if c.node not in drained]
        running = sorted((c for c in every if role not in c.roles and c.pin is not None
                          and c.node not in drained and pins.get(c.node) == c.pin),
                         key=lambda c: (c.priority, c.node))
        if leaving:
            ready = [c for c in serving if c.status == "ready"]
            if ready:
                out.actions += [Action("release", c.node, role, c.roles[role],
                                       launch=c.launch, pin=c.pin) for c in leaving]
            elif not serving and not running:
                out.met[role] = leaving[0]
                todo.append(role)
                continue
        if not serving:
            if running:
                best = running[0]
                out.met[role] = best
                out.actions.append(Action("adopt", best.node, role, list(sets),
                                          launch=best.launch, pin=best.pin))
                continue
            home = memory.home.get(role) if memory else None
            if home and home not in by_node and \
                    now - memory.last_present.get(home, float("-inf")) < GRACE:
                gone = now - memory.last_present[home]
                out.waiting[role] = f"waiting for {home} to come back (gone {gone:.0f} s)"
                continue
            todo.append(role)
            continue
        ready = [c for c in serving if c.status == "ready"]
        best = serving[0]
        out.met[role] = ready[0] if ready else best
        missing = [s for s in sets if s not in best.roles.get(role, [])]
        if missing:
            out.actions.append(Action("adopt", best.node, role, missing, launch=best.launch,
                                      pin=best.pin))
        if memory is None:
            continue
        if len(serving) > 1:
            if best.status == "ready":
                out.met[role] = best
                for c in serving[1:]:
                    out.actions.append(Action("release", c.node, role, c.roles[role],
                                              launch=c.launch, pin=c.pin))
            continue                            # a move is under way
        back.append((role, best, pins, running, sets))

    def size(role: str) -> int:
        sizes = [_pin_of(by_node.get(p["node"]), p["pin"]).get("vram_mib") or 0
                 for p in data["roles"][role]["pins"]]
        return max(sizes or [0])

    for role in sorted(todo, key=lambda r: (-size(r), r)):
        pins = {p["node"]: p["pin"] for p in data["roles"][role]["pins"]}
        why: list[str] = []
        for n in live:
            if n["node"] not in pins:
                continue
            spot = room(role, n, pins[n["node"]], why)
            if spot and spot.wait:
                out.waiting[role] = f"waiting for {spot.wait} to load on {n['node']}"
                break
            if spot:
                start(role, n["node"], want[role], spot)
                break
        else:
            why += [f"{nd} is not in the cluster" for nd in pins if nd not in by_node]
            out.unplaced[role] = "; ".join(why) or "no node has a pin for it"
    # Back to a better node (its pin running there, or room to start it), after
    # the roles that run nowhere: they come first to free memory. Biggest first,
    # as when placing: the small ones mustn't take the room the big one needs.
    for role, best, pins, running, sets in sorted(back, key=lambda b: (-size(b[0]), b[0])):
        for n in live:
            node = n["node"]
            if int(n.get("priority", 0)) >= best.priority or node not in pins:
                continue
            there = next((c for c in running if c.node == node), None)
            if there is not None:
                out.actions.append(Action("adopt", node, role, list(sets), launch=there.launch,
                                          pin=there.pin))
                break
            if now - memory.present_since.get(node, now) < SETTLE:
                continue
            spot = room(role, n, pins[node], [])
            if spot:                            # it runs elsewhere: it can wait there
                if not spot.wait:
                    start(role, node, sets, spot)
                break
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


def status(data: dict, nodes: list[dict]) -> dict:
    """Each set's state and where each of its roles runs, for ``set ls/show``."""
    every = copies(nodes)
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
                   "copies": len(here)}
            rows.append(row)
        if not v["active"]:
            state = "stopped"
        else:
            states = [r["status"] for r in rows if not r["off"]]
            state = ("degraded" if any(st is None for st in states) else
                     "running" if all(st == "ready" for st in states) else "starting")
        out[s] = {"state": state, "active": v["active"], "roles": rows}
    return out
