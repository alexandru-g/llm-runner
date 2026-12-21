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
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# Free memory a node keeps after a placement (MiB): a start never fills it to the byte.
MARGIN_MIB = 512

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

    def release(self, role: str, set_name: str) -> list[str]:
        """``set_name`` lets ``role`` go on every launch. Returns the launches
        that now serve nothing and were started by a set: they can stop."""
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
                    if not entry["manual"]:
                        freed.append(name)
            self._save(launches)
            return freed

    def forget(self, launch: str) -> dict | None:
        """``launch`` was stopped by hand: it serves nothing any more."""
        with self._lock:
            launches = self.load()
            entry = launches.pop(launch, None)
            if entry is not None:
                self._save(launches)
            return entry


def sets_of(entry: dict | None) -> list[str]:
    """The sets a launch serves (from its :class:`Serving` entry)."""
    return sorted({s for sets in (entry or {}).get("roles", {}).values() for s in sets})


# -------------------------------------------------------------- registry --

class Store:
    """The registry's sets and roles: ``{"roles": {role: {"pins": [{"node",
    "pin"}]}}, "sets": {set: {"roles": [...], "active": bool, "off": [...]}}}``.
    ``off``: roles held off in that set (a person stopped them) until the next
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
                             "off": list(v.get("off", []))} for s, v in sets.items()}}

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


@dataclass
class Action:
    kind: str                           # "start" | "adopt"
    node: str
    role: str
    sets: list[str]
    pin: str | None = None
    launch: str | None = None


@dataclass
class Plan:
    actions: list[Action] = field(default_factory=list)
    met: dict[str, Copy] = field(default_factory=dict)
    unplaced: dict[str, str] = field(default_factory=dict)   # role -> why, in words


def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f} GiB"


def copies(nodes: list[dict]) -> list[Copy]:
    """Every launch in the cluster (``RegistryTable.snapshot()`` rows)."""
    out = []
    for n in nodes:
        as_pin = {p.get("launch"): p["name"] for p in n.get("pins") or [] if p.get("launch")}
        for m in n.get("models") or []:
            info = m.get("llmctl") or {}
            out.append(Copy(n["node"], m["id"], info.get("status", "unknown"),
                            {r: list(s) for r, s in (info.get("roles") or {}).items()},
                            as_pin.get(m["id"]), int(n.get("priority", 0))))
    return out


_UP = ("ready", "loading", "starting", "evaluating", "restarting", "unknown")


def plan(data: dict, nodes: list[dict]) -> Plan:
    """Where each wanted role runs, and what to start or take over for it.

    A role is met by a launch on a live node that serves it, or that runs one
    of its pins (taken over: *adopt*). The rest go biggest first, each to the
    first node by priority that has its pin and room for it. Nothing is ever
    stopped to make room."""
    out = Plan()
    want = wanted(data)
    live = sorted(nodes, key=lambda n: (int(n.get("priority", 0)), n["node"]))
    every = [c for c in copies(live) if c.status in _UP]
    todo = []
    for role, sets in want.items():
        pins = {p["node"]: p["pin"] for p in data["roles"][role]["pins"]}
        serving = [c for c in every if role in c.roles]
        running = [c for c in every if c.pin is not None and pins.get(c.node) == c.pin]
        found = sorted(serving or running, key=lambda c: (c.status != "ready", c.priority))
        if not found:
            todo.append(role)
            continue
        best = found[0]
        out.met[role] = best
        missing = [s for s in sets if s not in best.roles.get(role, [])]
        if missing:
            out.actions.append(Action("adopt", best.node, role, missing, launch=best.launch,
                                      pin=best.pin))
    by_node = {n["node"]: n for n in live}
    reserved: dict[str, float] = {}

    def size(role: str) -> int:
        sizes = [_pin_of(by_node.get(p["node"]), p["pin"]).get("vram_mib") or 0
                 for p in data["roles"][role]["pins"]]
        return max(sizes or [0])

    for role in sorted(todo, key=lambda r: (-size(r), r)):
        pins = {p["node"]: p["pin"] for p in data["roles"][role]["pins"]}
        why = []
        for n in live:
            node = n["node"]
            if node not in pins:
                continue
            pin = _pin_of(n, pins[node])
            if not pin:
                why.append(f"{node} has no pin {pins[node]}")
                continue
            other = next((c for c in every if c.node == node and c.launch == pin["model"]), None)
            if other is not None:
                why.append(f"{node} runs {pin['model']} with other settings")
                continue
            need = (pin.get("vram_mib") or 0) + MARGIN_MIB
            cap = n.get("capacity") or {}
            free = cap.get("free_mib")
            if free is not None:
                free -= reserved.get(node, 0)
                if free < need:
                    why.append(f"{node} has {_gib(max(free, 0))} free, needs {_gib(need)}")
                    continue
            reserved[node] = reserved.get(node, 0) + need
            out.actions.append(Action("start", node, role, list(want[role]), pin=pins[node],
                                      launch=pin["model"]))
            break
        else:
            gone = [nd for nd in pins if nd not in by_node]
            why += [f"{nd} is not in the cluster" for nd in gone]
            out.unplaced[role] = "; ".join(why) or "no node has a pin for it"
    return out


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
