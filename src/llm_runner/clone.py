"""Start a model the way another node runs it (``llmctl clone NODE MODEL``).

``GET /node/v1/launches`` on the other gateway (cluster token needed) lists
what is up there and its pins, each as the ``run`` options it was started with
(what a pin holds) and what those options mean on that machine: the model's
folder, the llama.cpp build, the names it answers to, the memory it takes.

:func:`adapt` turns that into options for this machine. What makes the model
behave as it does there is kept. What only says where things are or which
hardware it got isn't: paths into the model's folder are moved to the folder
here, and the port, the cards, vLLM's share of the memory and a llama.cpp build
this machine hasn't got are left to this machine. What can't be carried over
is a *problem*, found before anything is copied.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from llm_runner import backends, registry, sync

LAUNCHES_PATH = "/node/v1/launches"
SINCE = "1.55"

# What a build's name may say besides its number without being a build of its
# own (a patched one, for a model the usual builds can't run).
_PLAIN = {"", "b", "llama", "cpp", "llamacpp", "unsloth", "mainline", "upstream", "latest",
          "cuda", "vulkan", "cpu", "no", "vmm", "novmm", "release"}


def special_build(name: str) -> bool:
    """A name like ``ocr`` says the model needs that very build; ``b12977`` or
    ``unsloth-b13171`` only which release it was."""
    return not {w for w in re.split(r"[^a-z]+", name.lower())} <= _PLAIN


@dataclass
class Adapted:
    args: list[str] = field(default_factory=list)       # run options, without the model
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _move(path: str, folders: list[str], here: Path) -> Path | None:
    """``path`` in the model's folder here, if it lies in the one there."""
    for folder in folders:
        if folder and Path(path).is_relative_to(folder):
            return here / Path(path).relative_to(folder)
    return None


def adapt(entry: dict, pairs: list[tuple[str, str | None]], *, node: str, folder: Path,
          copied: set[str], specs: dict, builds: dict[str, str | None],
          default_build: str | None, arch: str, default_group: str) -> Adapted:
    """``entry`` (the other node's listing) as options for this machine.

    ``pairs``: its options as ``(flag, value)``. ``folder``: the model's folder
    here (it needn't exist yet) and ``copied``: the files it has or will have
    in it. ``builds``: this machine's llama.cpp builds, ``{name: version}``."""
    out = Adapted()
    folders = [f for f in entry.get("folders") or [] if isinstance(f, str)]
    same_arch = entry.get("arch") in (None, arch)

    def there(p: Path) -> bool:
        rel = p.relative_to(folder).as_posix() if p.is_relative_to(folder) else None
        return p.exists() or (rel is not None and any(
            f == rel or f.startswith(rel + "/") for f in copied))

    def path(value: str, flag: str) -> str:
        """An absolute path from there as it is here; a problem if it's nowhere."""
        moved = _move(value, folders, folder)
        if moved is not None and there(moved):
            return str(moved)
        if moved is None and Path(value).exists():
            out.notes.append(f"{flag} uses {value}, this machine's own")
            return value
        out.problems.append(f"{node} starts it with {flag} {value}, a file that isn't here. "
                            f"Copy it yourself and give {flag} with the path here.")
        return value

    docker = False
    for flag, value in pairs:
        if flag in ("--llama-bin", "--strata-build", "--group"):
            continue                                    # below
        if flag == "--gpu" and re.fullmatch(r"\d+(,\d+)*", value or ""):
            n = value.count(",") + 1
            if n == 1:
                continue
            value = f"{n}x"                             # as many, whichever they are
        elif flag == "--gpu-mem":
            out.notes.append(f"--gpu-mem {value} is a share of {node}'s GPU; this machine "
                             "picks its own")
            continue
        elif flag == "--image" and not same_arch:
            out.notes.append(f"{node} is {entry['arch']}: its container image doesn't run "
                             "here, so this machine's own is used")
            docker = True
            continue
        elif flag == "--draft" and value and value == entry.get("drafter"):
            continue                                    # the one found by itself
        elif flag in ("--draft", "--engram") and (value or "").startswith("/"):
            value = path(value, flag)
        elif flag == "--draft" and value != registry.BUILTIN_DRAFT and value \
                and "/" not in value and value not in specs:
            out.problems.append(f"It drafts with another model, {value}, which isn't here: "
                                f"`llmctl sync {node} {value}` first, or --no-draft.")
        elif flag == "--extra":
            try:
                words = shlex.split(value or "")
            except ValueError:
                words = None
            if words is not None and any("/" in w for w in words):
                fixed = []
                for w in words:
                    opt, eq, v = w.partition("=")
                    if w.startswith("/"):
                        w = path(w, "-X")
                    elif opt.startswith("-") and v.startswith("/"):
                        w = opt + eq + path(v, f"-X {opt}")
                    fixed.append(w)
                value = shlex.join(fixed)
        elif flag == "--env":
            v = (value or "").partition("=")[2]
            if v.startswith("/") and not all(Path(p).exists() for p in v.split(":") if p):
                out.notes.append(f"-E {value} names a path that isn't on this machine")
        out.args += [flag] if value is None else [flag, value]
    if docker and "--runtime" not in out.args:
        out.args += ["--runtime", "docker"]

    _build(entry, node, builds, default_build, out)
    _strata_build(entry, node, builds, out)

    # What it answers to, the roles it serves there included: by those names
    # a second copy gets calls too.
    groups = list(dict.fromkeys(g for g in entry.get("groups") or [] if isinstance(g, str)))
    if groups != [g for g in [default_group] if g]:
        out.args += ["--group", ",".join(groups) or "none"]
    if entry.get("dedicated"):
        out.args.append("--dedicated")
    if entry.get("backend") == backends.STRATA and "--extra" in out.args:
        out.notes.append(f"-X is as on {node}, whose memory it was set for")
    return out


def _build(entry: dict, node: str, builds: dict[str, str | None], default: str | None,
           out: Adapted) -> None:
    build = entry.get("build")
    if not isinstance(build, dict):
        return
    name, version = build.get("name"), build.get("version")
    if name and name in builds:
        out.args += ["--llama-bin", name]
        if version and builds[name] and builds[name] != version:
            out.notes.append(f"llama.cpp build {name}: {builds[name]} here, {version} on {node}")
        return
    if (special_build(name) and not build.get("default")) if name else build.get("own"):
        out.problems.append(
            f"{node} runs it on a llama.cpp build of its own, {name or 'not registered'}"
            + (f" ({version})" if version else "") + ", and this machine has no build named so. "
            + (f"Build it and `llmctl llama add {name} PATH`" if name else "Register one")
            + ", or try one you have with --llama-bin NAME.")
        return
    alike = next((n for n, v in builds.items() if version and v == version
                  and not special_build(n)), None)
    if alike:
        out.args += ["--llama-bin", alike]
    elif version != default:
        out.notes.append(f"llama.cpp: {default or 'the default build'} here, "
                         f"{version or name or '?'} on {node}")


def _strata_build(entry: dict, node: str, builds: dict[str, str | None], out: Adapted) -> None:
    """The Strata it was started on by name: the same name here, or a problem."""
    build = entry.get("strata_build")
    if not isinstance(build, dict) or not isinstance(name := build.get("name"), str):
        return
    version = build.get("version")
    if name not in builds:
        out.problems.append(
            f"{node} runs it on a Strata named {name}" + (f" ({version})" if version else "")
            + f", and this machine has none named so. Add it with `llmctl strata add {name} PATH`, "
            "or pick one you have with --strata-build NAME.")
        return
    out.args += ["--strata-build", name]
    if version and builds[name] and builds[name] != version:
        out.notes.append(f"Strata {name}: {builds[name]} here, {version} on {node}")


def unused(rel: str, backend: str, options: dict[str, str | None]) -> bool:
    """A file beside a GGUF that a launch with these options doesn't read: a
    projector, or the other engine's drafter. Besides the time it takes, a
    drafter that comes along would be used by this machine's own launches."""
    if rel.startswith(".dflash2/"):
        return backend != backends.STRATA or "--no-draft" in options
    kind = sync._kind(rel)
    if kind == "draft":
        return (backend == backends.STRATA or "--no-draft" in options
                or options.get("--draft") == registry.BUILTIN_DRAFT)
    return kind == "mmproj" and "--no-vision" in options


def pick(entries: list[dict], name: str) -> list[dict]:
    """The entries ``name`` can mean: a pin's or a launch's own name first, then
    a name it answers to."""
    low = name.lower()
    for match in (lambda e: low in (str(e.get("pin") or "").lower(), str(e["name"]).lower()),
                  lambda e: str(e.get("model") or "").lower() == low,
                  lambda e: low in [g.lower() for g in e.get("groups") or []]):
        hits = [e for e in entries if match(e)]
        if hits:
            return hits
    return []


def sound(e) -> bool:
    return (isinstance(e, dict) and isinstance(e.get("name"), str)
            and isinstance(e.get("backend"), str) and isinstance(e.get("args"), list)
            and all(isinstance(a, str) for a in e["args"]))
