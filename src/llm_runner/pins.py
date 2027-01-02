"""Pins: launches worth keeping, by name (``llmctl pin``).

A profile is a set of ``run`` options for many models, and holds only what the
launch menu shows. A pin is one model with everything it was started with, taken
from a model that runs and was found good. ``llmctl run NAME`` starts it again,
and ``llmctl list`` shows the pins first, in the order they were made.

``pins.json`` in the state dir is that list: ``{"pins": [{"name", "model",
"backend", "args", "vram_mib", "pinned_at"}]}``. ``args`` is the ``llmctl run``
argv (cli._pin_args decides what's in it), ``model`` the name it runs under.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from llm_runner import process as proc

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class PinError(Exception):
    pass


def path() -> Path:
    return proc.STATE_DIR / "pins.json"


def load() -> list[dict]:
    """The pins, in order. A file that can't be read raises, so that a later
    :func:`save` never replaces pins it didn't see."""
    try:
        text = path().read_text()
    except FileNotFoundError:
        return []
    except OSError as e:
        raise PinError(f"Can't read {path()}: {e}") from e
    try:
        found = json.loads(text)["pins"]
        for p in found:
            if not (isinstance(p["name"], str) and isinstance(p["model"], str)
                    and all(isinstance(a, str) for a in p["args"])):
                raise TypeError
        return list(found)
    except (ValueError, KeyError, TypeError) as e:
        raise PinError(f"{path()} isn't a list of pins; fix or delete it.") from e


def save(pins: list[dict]) -> None:
    f = path()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"pins": pins}, indent=2) + "\n")
    tmp.replace(f)


def find(name: str) -> dict | None:
    return next((p for p in load() if p["name"] == name), None)


def put(pin: dict) -> None:
    """Add ``pin`` at the end, or in the place of the one with its name."""
    pins = load()
    at = next((i for i, p in enumerate(pins) if p["name"] == pin["name"]), None)
    if at is None:
        pins.append(pin)
    else:
        pins[at] = pin
    save(pins)


def remove(name: str) -> bool:
    pins = load()
    kept = [p for p in pins if p["name"] != name]
    if len(kept) == len(pins):
        return False
    save(kept)
    return True


def rename(old: str, new: str) -> None:
    pins = load()
    if any(p["name"] == new for p in pins):
        raise PinError(f"There is already a pin '{new}'.")
    for p in pins:
        if p["name"] == old:
            p["name"] = new
    save(pins)


def move(name: str, by: int) -> None:
    """Move a pin ``by`` places in the list (-1: up), as far as it goes."""
    pins = load()
    at = next((i for i, p in enumerate(pins) if p["name"] == name), None)
    if at is None:
        return
    pin = pins.pop(at)
    pins.insert(max(0, min(len(pins), at + by)), pin)
    save(pins)


# How `summary` words the common options; the rest show as typed, without "--".
_WORDS = {
    "--no-vision": lambda _: "no vision",
    "--no-draft": lambda _: "no drafter",
    "--llama-bin": lambda v: f"llama.cpp {Path(v).parent if '/' in v else v}",
    "--strata-build": lambda v: f"Strata {v}",
    "--n-parallel": lambda v: "1 slot" if v == "1" else f"{v} slots",
    "--draft": lambda v: "MTP" if v == "builtin" else f"drafter {Path(v).name}",
    "--spec-draft-n-max": lambda v: f"drafts {v}",
    "--kv-quant": lambda v: f"KV {v}",
    "--cpu-moe": lambda v: f"experts in RAM: {v}",
    "--reasoning-effort": lambda v: f"effort {v}",
    "--extra": lambda v: v,
}


def summary(options: list[tuple[str, str | None]]) -> str:
    """One line on what a pin sets, from its ``(flag, value)`` pairs."""
    first, rest = [], []
    for flag, value in options:
        if flag == "--ctx-size" and (value or "").isdigit():
            n = int(value)
            first.append(f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else f"ctx {n}")
        elif flag in _WORDS:
            rest.append(_WORDS[flag](value))
        else:
            rest.append(f"{flag[2:]} {value}" if value is not None else flag[2:])
    return ", ".join(first + rest) or "defaults"
