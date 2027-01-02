"""The Strata installs on this machine, by name (1.56).

There are two Stratas: the original (``scripts/build-strata.sh``) and JetBrains'
fork (``llmctl setup strata``). Strata models run on the machine's default:
``strata-bin`` (``llmctl strata default NAME`` sets it), else the newest install
in strata's folder, the original first. ``llmctl strata add NAME PATH`` names
one, and ``run --strata-build NAME`` runs a model on it, kept by pins and
restarts.

An install of the original says ``"flavor": "original"`` in its
build-info.json. Its ``server/strata_server.py`` is llmctl's own
(``strata_original_server.py``), put there again at each start when llmctl has
a newer one.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from llm_runner import backends, config as config_mod

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
ORIGINAL = "original"
_SERVER = Path(__file__).with_name("strata_original_server.py")


class BuildError(ValueError):
    """An unknown build name, or a folder that isn't a Strata install."""


def builds() -> dict[str, str]:
    """``{name: server script}`` registered on this machine."""
    data = config_mod.load().get("strata_builds") or {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def info(server: str | Path) -> dict:
    """The build-info.json of the install a server script belongs to, {} without one."""
    try:
        data = json.loads((backends.strata_root(server) / "build-info.json").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def is_original(server: str | Path) -> bool:
    return info(server).get("flavor") == ORIGINAL


def refresh(server: str | Path) -> None:
    """Give an install of the original llmctl's current server script."""
    server = Path(server)
    if not is_original(server):
        return
    want = _SERVER.read_bytes()
    if server.is_file() and server.read_bytes() == want:
        return
    server.parent.mkdir(parents=True, exist_ok=True)
    tmp = server.with_suffix(".tmp")
    tmp.write_bytes(want)
    tmp.replace(server)


def server_in(path: str | Path) -> Path:
    """The server script ``path`` names: itself, or its install's folder."""
    p = Path(path).expanduser().absolute()
    server = p if p.name == Path(backends.STRATA_SERVER).name else p / backends.STRATA_SERVER
    root = server.parent.parent
    if is_original(server):
        missing = [f for f in ("strata", "terminal/serve/server.py", backends.STRATA_PYTHON)
                   if not (root / f).exists()]
        if missing:
            raise BuildError(f"{root} isn't a whole install of the original Strata: no "
                             f"{', '.join(missing)}. scripts/build-strata.sh makes one.")
        refresh(server)
    elif not server.is_file() or not (root / backends.STRATA_PYTHON).is_file():
        raise BuildError(f"No Strata at {p}: a release of JetBrains' fork has {backends.STRATA_SERVER} and "
                         f"{backends.STRATA_PYTHON}, an install of the original comes from "
                         "scripts/build-strata.sh.")
    return server


def add(name: str, path: str | Path) -> Path:
    if not NAME.fullmatch(name):
        raise BuildError(f"'{name}': a build name is up to 32 letters, digits, '.', '_' "
                         "and '-', starting with a letter or digit.")
    server = server_in(path)
    config_mod.update(strata_builds={**builds(), name: str(server)})
    return server


def remove(name: str) -> bool:
    have = builds()
    if have.pop(name, None) is None:
        return False
    config_mod.update(strata_builds=have or None)
    return True


def set_default(name: str) -> str:
    """Make build ``name`` the one Strata models run on."""
    server = resolve(name)
    config_mod.set_engine_bin(backends.STRATA, Path(server))
    return server


def use_release(server: Path) -> None:
    """A release of JetBrains' fork was just installed: it's the machine's
    Strata, unless that is the original; then it only gets a name."""
    now = backends.find_engine(backends.STRATA)
    if now and is_original(now):
        add("jetbrains", server)
    else:
        config_mod.set_engine_bin(backends.STRATA, server)


def resolve(name: str | None) -> str | None:
    """The server script a launch runs: build ``name``'s, or the machine's own
    (``strata-bin``, else a release found in strata's folder)."""
    if name is None:
        server = backends.find_engine(backends.STRATA)
        if server:
            refresh(server)
        return server
    have = builds()
    if name not in have:
        raise BuildError(f"No Strata build '{name}' on this machine (builds: {', '.join(have) or 'none'}). "
                         f"`llmctl strata add {name} PATH` names one.")
    return str(server_in(have[name]))


def name_of(server: str | Path) -> str | None:
    """The name ``server`` is registered under, None without one."""
    real = Path(server).resolve()
    return next((n for n, p in builds().items() if Path(p).resolve() == real), None)
