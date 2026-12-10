"""Profile discovery shared by every proxy kind: each module of a kind's
``profiles`` package that defines a subclass of the kind's base profile with
an ``id`` is picked up automatically."""
from __future__ import annotations

import importlib
import pkgutil
import sys


def discover(package: str, path, base: type, *, kind: str) -> dict[str, type]:
    """``{id: profile class}`` for ``package`` (its ``__name__``, ``__path__``)."""
    found: dict[str, type] = {}
    for mod in pkgutil.iter_modules(path):
        if mod.name.startswith("_") or mod.name == "base":
            continue
        try:
            m = importlib.import_module(f"{package}.{mod.name}")
        except Exception as e:  # one broken profile must not take the others down
            print(f"{kind}-proxy: skipping profile module {mod.name}: {e}", file=sys.stderr)
            continue
        for obj in vars(m).values():
            if (isinstance(obj, type) and issubclass(obj, base) and obj is not base
                    and "id" in vars(obj)):
                found[obj.id] = obj
    return dict(sorted(found.items()))


def get(profiles: dict[str, type], profile_id: str) -> type:
    if profile_id not in profiles:
        raise KeyError(f"unknown profile {profile_id!r}; known: {', '.join(profiles)}")
    return profiles[profile_id]
