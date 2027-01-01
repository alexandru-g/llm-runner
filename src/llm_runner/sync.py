"""Copy models from another node of the cluster (``llmctl sync NODE``).

The nodes already reach each other's gateways and share the cluster token, so
the files travel that way: no SSH keys, no Hugging Face, and it works for a
model that only exists here (a fine-tune).

On the node that has the models, its gateway answers (cluster token needed):

* ``GET /node/v1/models``: its models and the files each one is made of.
  ``POST`` with ``{"sample": [keys]}`` adds a checksum of a few spots of each
  file of those models, which tells two files of the same size apart.
* ``POST /node/v1/file`` with ``{"model", "path", "tag", "offset"}``: the file
  from ``offset`` on, as frames of up to :data:`FRAME` bytes, each followed by
  its SHA-256. Only files the listing names, never any path.

Here, files are collected in ``.sync/`` in the models dir, which discovery
skips, and move into place once all of a model is there, its main file last.
A frame is written only after its checksum matched, so a copy that stopped
goes on from the last one. Nothing is ever deleted.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from llm_runner import backends, bundle, registry
from llm_runner import labels as labels_mod

MODELS_PATH = "/node/v1/models"
FILE_PATH = "/node/v1/file"
SINCE = "1.54"
FRAME = 4 << 20
DIGEST = hashlib.sha256().digest_size
STAGING = ".sync"
SAMPLE = 64 << 10
# Waits between attempts that brought nothing: about a minute in all, more
# than a gateway restart takes.
RETRIES = (1, 2, 4, 8, 15, 30)
SYNC_TO_DISK = 64                   # frames between fsyncs, so the last isn't a long one

# Kept as they are here: this machine's own, or only text.
_OURS = {bundle.SOURCE_FILE, labels_mod.FILE}
_DOCS = {"license", "notice", ".gitattributes", ".gitignore"}
_SKIP_DIRS = {".cache", ".git"}        # right in the folder: the download's own
# What the other gateway says when it understood, and refused.
_ANSWERS = {"unauthorized", "invalid_json", "file_not_found", "file_changed", "invalid_offset"}


class SyncError(Exception):
    pass


# ----------------------------------------------------------- what a model is --

def _walk(folder: Path, skip: set[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for root, dirs, files in os.walk(folder, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:
            dirs[:] = []
            continue
        seen.add(real)
        top = Path(root) == folder
        dirs[:] = sorted(d for d in dirs if not (top and d in _SKIP_DIRS)
                         and Path(root) / d not in skip)
        out += [Path(root) / f for f in sorted(files)]
    return [p for p in out if p.is_file()]


def files_of(spec, specs: dict) -> tuple[Path, dict[str, Path]]:
    """A model's folder and its files, ``{path in that folder: file}``.

    A directory model is its folder, without subfolders that hold another
    model. A single-file one is its file (all of a split one), the projector
    and drafter it runs with, engram tables, and what llmctl keeps beside it."""
    path = spec.model_path
    if path.is_dir():
        skip: set[Path] = set()
        if not (path / bundle.INSTALLED_MANIFEST).is_file():
            for other in specs.values():
                p = other.model_path
                if p != path and p.is_relative_to(path):
                    skip.add(p if p.is_dir() else p.parent)
        return path, {p.relative_to(path).as_posix(): p for p in _walk(path, skip - {path})}
    folder = path.parent
    found = registry.split_files(path) + [p for p in (spec.mmproj_path, spec.draft_path) if p]
    found += sorted(p for p in folder.iterdir() if registry.is_engram_file(p.name))
    found += [folder / registry.GENERATION_CONFIG, folder / bundle.SOURCE_FILE,
              labels_mod.sidecar(path)]
    out = {p.name: p for p in found if p.is_file()}
    drafter = backends.strata_drafter(path) if path.suffix == ".gguf" else None
    if drafter is not None:
        # Beside the GGUF, wherever in the model folder it is there.
        where = drafter if drafter.is_dir() else drafter.parent
        out.update({f".dflash2/{p.relative_to(where).as_posix()}": p for p in _walk(where, set())})
    return folder, out


def _incomplete(spec) -> bool:
    """A download that hasn't finished: files the model names aren't there."""
    path = spec.model_path
    if not path.is_dir():
        part = registry.split_part(path.stem)
        return part is not None and len(registry.split_files(path)) < part[2]
    for index in path.glob("*.index.json"):
        try:
            names = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        # A repo may list a second set of weights that wasn't downloaded.
        there = [n for n in names if (path / str(n)).is_file()]
        if there and len(there) < len(names):
            return True
    return False


def _tag(st: os.stat_result) -> str:
    return f"{st.st_size}-{st.st_mtime_ns}"


def sample(path: Path) -> str:
    """A checksum of the start, middle and end of a file: enough to see that a
    model was trained or quantized again, without reading all of it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        h.update(str(size).encode())
        for at in sorted({0, max(0, size // 2 - SAMPLE // 2), max(0, size - SAMPLE)}):
            f.seek(at)
            h.update(f.read(SAMPLE))
    return h.hexdigest()


# ------------------------------------------------------- the node that has it --

class Shelf:
    """What this node offers, for its gateway."""

    def __init__(self, base=None):
        self._base = base or registry._resolve_models_dir
        self._lock = threading.Lock()
        self._files: dict[str, dict[str, Path]] = {}

    def models(self, sampled: list[str] = ()) -> list[dict]:
        base = self._base()
        specs = registry.discover_models(base)
        out, known = [], {}
        for key, spec in specs.items():
            folder, files = files_of(spec, specs)
            if not folder.is_relative_to(base):
                continue
            rows = []
            for rel, p in files.items():
                try:
                    st = p.stat()
                    row = {"path": rel, "size": st.st_size, "tag": _tag(st)}
                    if key in sampled:
                        row["sample"] = sample(p)
                except OSError:
                    continue            # gone since the listing
                rows.append(row)
            known[key] = files
            where = folder.relative_to(base).as_posix()
            out.append({"key": key, "backend": spec.backend,
                        "folder": "" if where == "." else where,
                        "main": "" if spec.model_path.is_dir() else spec.model_path.name,
                        "labels": labels_mod.of_spec(spec), "incomplete": _incomplete(spec),
                        "files": rows})
        with self._lock:
            self._files = known
        return out

    def find(self, key: str, rel: str) -> Path | None:
        """A file the listing names, or None."""
        for fresh in (False, True):
            if fresh:
                self.models()
            with self._lock:
                p = self._files.get(key, {}).get(rel)
            if p is not None and p.is_file():
                return p
        return None


def framed_length(n: int) -> int:
    return n + DIGEST * ((n + FRAME - 1) // FRAME)


def send_frames(f, size: int, offset: int, write) -> bool:
    """Write ``f`` from ``offset`` to ``size`` as frames; False if it got shorter."""
    f.seek(offset)
    left = size - offset
    while left:
        data = f.read(min(FRAME, left))
        if len(data) < min(FRAME, left):
            return False
        write(data)
        write(hashlib.sha256(data).digest())
        left -= len(data)
    return True


# --------------------------------------------------------- the node to copy to --

class Source:
    """The other node's gateway."""

    def __init__(self, node: str, url: str, token: str, version: str | None = None):
        self.node, self.token, self.version = node, token, version
        self._url = urllib.parse.urlsplit(url)
        self._conn: http.client.HTTPConnection | None = None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _ask(self, method: str, path: str, body: dict | None = None, *,
             what: str = "hand out models", since: str = SINCE) -> http.client.HTTPResponse:
        from llm_runner.cluster import TOKEN_HEADER
        if self._conn is None:
            kind = http.client.HTTPSConnection if self._url.scheme == "https" \
                else http.client.HTTPConnection
            self._conn = kind(self._url.hostname, self._url.port, timeout=60)
        try:
            self._conn.request(method, path, body=json.dumps(body) if body is not None else None,
                               headers={TOKEN_HEADER: self.token,
                                        "Content-Type": "application/json"})
            r = self._conn.getresponse()
            if r.status == 200:
                return r
            raw = r.read()
        except (OSError, http.client.HTTPException):
            self.close()
            raise
        try:
            err = json.loads(raw)["error"]
            code, message = err["code"], err["message"]
        except (ValueError, KeyError, TypeError):
            code, message = None, f"HTTP {r.status}"
        if code == "gateway_error":
            raise OSError(message)                      # worth another try
        if code not in _ANSWERS:
            # An older gateway passes a path it doesn't know on to a model.
            raise SyncError(f"{self.node}'s gateway can't {what}: it needs llmctl "
                            f"{since} or later" + (f" and runs {self.version}."
                                                   if self.version else "."))
        raise SyncError(f"{self.node}: {message}")

    def models(self, sampled: list[str] = ()) -> list[dict]:
        try:
            r = self._ask("POST", MODELS_PATH, {"sample": list(sampled)}) if sampled else \
                self._ask("GET", MODELS_PATH)
            found = json.loads(r.read())["models"]
            return [m for m in found if _sound(m)]
        except (OSError, http.client.HTTPException) as e:
            raise SyncError(f"Can't reach {self.node} at {self._url.geturl()}: {e}") from e
        except (ValueError, KeyError, TypeError) as e:
            raise SyncError(f"{self.node} sent a listing I can't read.") from e

    def launches(self) -> list[dict]:
        """What is up there and its pins (:mod:`llm_runner.clone`)."""
        from llm_runner import clone
        what = "say how its models run"
        try:
            r = self._ask("GET", clone.LAUNCHES_PATH, what=what, since=clone.SINCE)
            return [e for e in json.loads(r.read())["launches"] if clone.sound(e)]
        except (OSError, http.client.HTTPException) as e:
            raise SyncError(f"Can't reach {self.node} at {self._url.geturl()}: {e}") from e
        except (ValueError, KeyError, TypeError) as e:
            raise SyncError(f"{self.node}'s gateway can't {what}: it needs llmctl {clone.SINCE} "
                            "or later.") from e

    def frames(self, key: str, file: dict, offset: int):
        """The file's frames from ``offset`` on, each checked."""
        r = self._ask("POST", FILE_PATH, {"model": key, "path": file["path"],
                                          "tag": file["tag"], "offset": offset})
        left = file["size"] - offset
        done = False
        try:
            while left:
                n = min(FRAME, left)
                data = r.read(n)
                digest = r.read(DIGEST)
                if len(data) < n or len(digest) < DIGEST:
                    raise OSError("the connection closed")
                if hashlib.sha256(data).digest() != digest:
                    raise OSError("a part arrived damaged")
                left -= n
                yield data
            r.read()
            done = True
        finally:
            if not done:
                self.close()            # what's left of the reply is of no use


def _sound(m: dict) -> bool:
    """A listing entry whose paths stay in the models dir."""
    def ok(p, empty=False) -> bool:
        return isinstance(p, str) and "\\" not in p and "\0" not in p and (
            (empty and p == "") or all(x not in ("", ".", "..") for x in p.split("/")))
    return (isinstance(m.get("key"), str) and ok(m.get("folder"), True)
            and not m["folder"].startswith(".") and ok(m.get("main"), True)
            and isinstance(m.get("files"), list) and bool(m["files"])
            and all(ok(f.get("path")) and isinstance(f.get("size"), int) and f["size"] >= 0
                    and isinstance(f.get("tag"), str) for f in m["files"]))


NEW, MORE, SAME, DIFFERS, INCOMPLETE = "new", "more", "same", "differs", "incomplete"


@dataclass
class Plan:
    """What copying one model takes."""
    model: dict
    folder: Path                                        # where it goes, or is
    state: str
    missing: list[dict] = field(default_factory=list)   # files not here
    changed: list[dict] = field(default_factory=list)   # files here with other content
    extra: list[str] = field(default_factory=list)      # weights here that it hasn't

    @property
    def key(self) -> str:
        return self.model["key"]

    def files(self, replace: bool = False) -> list[dict]:
        return self.missing + (self.changed if replace else [])

    def size(self, replace: bool = False) -> int:
        return sum(f["size"] for f in self.files(replace))


def _kind(name: str) -> str | None:
    """A projector or a drafter: one of each is enough, whatever its name."""
    low = name.lower()
    if "/" in name or not low.endswith(".gguf"):
        return None
    return "mmproj" if "mmproj" in low else \
        "draft" if registry._looks_like_draft(Path(name).stem) else None


def _is_text(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1].lower()
    return name.endswith(".md") or name.split(".")[0] in _DOCS or name in _DOCS


def plan(model: dict, specs: dict, base: Path) -> Plan:
    """Compare a model of the other node with what is here: by name and size,
    and by content where the listing has samples."""
    single = bool(model["main"])
    local = specs.get(model["key"])
    if local is not None and local.model_path.is_dir() == single:
        local = None                                    # another format of that name
    folder = base / model["folder"]
    if local is not None:
        folder = local.model_path.parent if single else local.model_path
    sidecars = _OURS | ({registry.GENERATION_CONFIG} if single else set())
    kinds = set()
    if single and folder.is_dir():
        kinds = {k for k in map(_kind, (p.name for p in folder.iterdir())) if k}
    p = Plan(model, folder, NEW)
    for f in model["files"]:
        here, rel = folder / f["path"], f["path"]
        if here.is_file():
            if rel in sidecars or rel.endswith(labels_mod.FILE) or _is_text(rel):
                continue
            if here.stat().st_size != f["size"] or (
                    "sample" in f and sample(here) != f["sample"]):
                p.changed.append(f)
        elif single and _kind(rel) in kinds:
            continue                                    # it has its own
        elif local is not None and _is_text(rel):
            continue
        else:
            p.missing.append(f)
    if model.get("incomplete"):
        p.state = INCOMPLETE
    elif p.changed:
        p.state = DIFFERS
    elif local is not None or not p.missing:
        p.state = MORE if p.missing else SAME
    if local is not None and not single:
        theirs = {f["path"] for f in model["files"]}
        p.extra = sorted(w.name for s in (".safetensors", ".bin") for w in folder.glob("*" + s)
                         if w.name not in theirs)
    return p


def staging(base: Path, model: dict) -> Path:
    name = "/".join(x for x in (model["folder"], model["main"]) if x)
    return base / STAGING / name.replace("/", "__")


def staged_bytes(base: Path, p: Plan, replace: bool = False) -> int:
    """What an earlier, interrupted copy already brought."""
    d = staging(base, p.model)
    tags = _read_tags(d)
    n = 0
    for f in p.files(replace):
        if tags.get(f["path"]) == f["tag"]:
            for q in (_part(d, f), d / "files" / f["path"]):
                with contextlib.suppress(OSError):
                    n += min(q.stat().st_size, f["size"])
    return n


def _part(d: Path, f: dict) -> Path:
    return d / "parts" / f["path"]


def _read_tags(d: Path) -> dict:
    try:
        tags = json.loads((d / "tags.json").read_text())
    except (OSError, ValueError):
        return {}
    return tags if isinstance(tags, dict) else {}


def copy(source: Source, p: Plan, base: Path, *, replace: bool = False,
         progress=lambda path, n: None, sleep=time.sleep) -> None:
    """Bring ``p``'s files here and put them in place."""
    d = staging(base, p.model)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SyncError(f"{p.key} is being copied by another `llmctl sync`.") from None
        files = p.files(replace)
        tags = _read_tags(d)
        for f in files:
            done, part = d / "files" / f["path"], _part(d, f)
            if tags.get(f["path"]) != f["tag"]:         # new, or it changed over there
                done.unlink(missing_ok=True)
                part.unlink(missing_ok=True)
                tags[f["path"]] = f["tag"]
                _write(d / "tags.json", json.dumps(tags))
            if done.is_file():
                progress(f["path"], f["size"])
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            done.parent.mkdir(parents=True, exist_ok=True)
            _fetch(source, p.key, f, part, progress, sleep)
            part.replace(done)
        _install(p, files, d / "files")
        # Only what this copy made: nothing of the models is in here now.
        shutil.rmtree(d)
    with contextlib.suppress(OSError):
        d.parent.rmdir()


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _write_all(out, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[out.write(view):]


def _fetch(source: Source, key: str, f: dict, part: Path, progress, sleep) -> None:
    with part.open("ab", buffering=0) as out:
        # Whole frames only: a crash can leave a piece of one.
        at = out.tell()
        at = at if at == f["size"] else min(at, f["size"]) // FRAME * FRAME
        out.truncate(at)
        progress(f["path"], at)
        tries = 0
        while at < f["size"]:
            try:
                for i, data in enumerate(source.frames(key, f, at), 1):
                    _write_all(out, data)
                    at += len(data)
                    tries = 0
                    progress(f["path"], len(data))
                    if i % SYNC_TO_DISK == 0:
                        os.fsync(out.fileno())
            except (OSError, http.client.HTTPException) as e:
                if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT, errno.EIO,
                                                          errno.EROFS, errno.EFBIG):
                    raise SyncError(f"Can't write {f['path']}: {e.strerror}.") from e
                if tries == len(RETRIES):
                    raise SyncError(f"Lost {source.node} while copying {f['path']}: {e}.") from e
                sleep(RETRIES[tries])
                tries += 1
        os.fsync(out.fileno())


# The file that makes a folder a model goes in last.
_MARKERS = ("config.json", "model_index.json", "model.toml", "config.pbtxt")


def _install(p: Plan, files: list[dict], src: Path) -> None:
    main = p.model["main"]

    def late(f: dict) -> tuple:
        rel = f["path"]
        return rel == main if main else rel in _MARKERS, rel
    for f in sorted(files, key=late):
        target = p.folder / f["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(src / f["path"], target)
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
            # Its folder is a link to another disk.
            tmp = target.with_name(f".{target.name}.sync")
            shutil.copyfile(src / f["path"], tmp)
            os.replace(tmp, target)
