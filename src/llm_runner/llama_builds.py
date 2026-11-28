"""Which llama.cpp build runs a llama model on this machine (1.21).

A machine keeps named builds (``llmctl llama add mainline ~/llama.cpp/build``)
and a default (``llmctl llama default mainline``). Each llama launch runs:

1. its own choice, ``run --llama-bin NAME|PATH`` (pinned across restarts), else
2. the ``llama-server`` on the PATH it sets with ``--env PATH=...``, if it sets one
   (how a model was pinned before 1.21), else
3. the machine's default build, else
4. ``llama-server`` on llmctl's PATH (``~/.local/bin`` usually).

It's worked out again at every start (``run``, ``restart``, ``restore``, the
supervisor), so a model without a choice of its own moves to the default at
its next restart, and ``llmctl ps`` can say which models would.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from llm_runner import config as config_mod

BINARY = "llama-server"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
_VERSION = re.compile(r"build (\d+)")


class BuildError(ValueError):
    """An unknown build name, or a path with no llama-server."""


# ------------------------------------------------------------- registry --

def builds() -> dict[str, str]:
    """``{name: llama-server path}`` registered on this machine."""
    data = config_mod.load().get("llama_builds") or {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def default() -> str | None:
    name = config_mod.load().get("llama_default")
    return name if isinstance(name, str) and name in builds() else None


def binary_in(path: str | Path) -> Path:
    """The llama-server ``path`` names: the binary itself, or a directory
    holding it (``bin/``, ``build/bin/``, or a build tree's root)."""
    p = Path(path).expanduser()
    for cand in (p, p / BINARY, p / "bin" / BINARY, p / "build" / "bin" / BINARY):
        if cand.is_file() and os.access(cand, os.X_OK) and cand.name == BINARY:
            return cand.resolve()
    raise BuildError(f"No executable {BINARY} at {p} (or in its bin/ or build/bin/).")


def add(name: str, path: str | Path) -> Path:
    if not NAME.fullmatch(name):
        raise BuildError(f"'{name}': a build name is up to 32 letters, digits, '.', '_' "
                         "and '-', starting with a letter or digit.")
    binary = binary_in(path)
    config_mod.update(llama_builds={**builds(), name: str(binary)})
    return binary


def remove(name: str) -> bool:
    have = builds()
    if name not in have:
        return False
    del have[name]
    cfg = config_mod.load()
    config_mod.update(llama_builds=have or None,
                      llama_default=None if cfg.get("llama_default") == name
                      else cfg.get("llama_default"))
    return True


def set_default(name: str | None) -> None:
    if name is not None and name not in builds():
        raise BuildError(f"No build '{name}'. `llmctl llama list` shows them.")
    config_mod.update(llama_default=name)


# -------------------------------------------------------------- resolve --

def chosen(choice: str) -> Path:
    """A launch's own ``--llama-bin``: a build name, or a path."""
    if choice in builds():
        return binary_in(builds()[choice])
    if "/" in choice or choice.startswith("~"):
        return binary_in(choice)
    raise BuildError(f"No llama.cpp build '{choice}' on this machine "
                     f"(builds: {', '.join(builds()) or 'none'}; or give a path).")


def resolve(choice: str | None, env: dict | None) -> str | None:
    """The llama-server a launch runs (see the module's docstring); None if
    there's none anywhere. Raises :class:`BuildError` for a bad choice."""
    if choice:
        return str(chosen(choice))
    if env and env.get("PATH"):
        found = shutil.which(BINARY, path=env["PATH"])
        if found:
            return str(Path(found).resolve())
    name = default()
    if name:
        try:
            return str(binary_in(builds()[name]))
        except BuildError:
            pass                    # a default that's gone: fall back to PATH
    return on_path()


def on_path() -> str | None:
    """``llama-server`` on llmctl's own PATH."""
    found = shutil.which(BINARY)
    return str(Path(found).resolve()) if found else None


def running(pid: int | None) -> str | None:
    """The binary a running process executes (``/proc/PID/exe``)."""
    if not pid:
        return None
    try:
        exe = os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None
    return exe.removesuffix(" (deleted)")


# -------------------------------------------------------------- version --

_versions: dict[tuple[str, int], str | None] = {}


def version(binary: str | Path | None) -> str | None:
    """``b12818``, ``b12776 unsloth`` (a fork that says so), from the
    binary's ``--version``; None if it can't tell. Kept until the file changes."""
    if not binary:
        return None
    path = str(binary)
    try:
        key = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return None
    if key not in _versions:
        try:
            # No GPU for it: asking a version must not touch the GPU (on ws, GPU
            # work goes through gpuq).
            out = subprocess.run([path, "--version"], capture_output=True, text=True,
                                 timeout=10, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            text = out.stdout + out.stderr
        except (OSError, subprocess.TimeoutExpired):
            text = ""
        m = _VERSION.search(text)
        label = f"b{m.group(1)}" if m else None
        if label and "unsloth" in text.lower():
            label += " unsloth"
        _versions[key] = label
    return _versions[key]


def name_of(binary: str | None) -> str | None:
    """The registered name of ``binary``, if it's one of this machine's builds."""
    if not binary:
        return None
    for name, path in builds().items():
        try:
            if Path(path).resolve() == Path(binary).resolve():
                return name
        except OSError:
            continue
    return None


def label(binary: str | None) -> str | None:
    """How ``ps`` names a build: its version, and its name here if it has one."""
    if not binary:
        return None
    v, n = version(binary), name_of(binary)
    if v and n:
        return f"{v} ({n})"
    return v or n or "?"
