"""Lifecycle for detached model-server processes (llama-server or vllm).

State is persisted to ``.state/running.json`` under a user-level state dir so
the CLI is stateful across invocations regardless of cwd. Each running entry
tracks its PID, listening port, log path, and the command that started it.

Override location with ``LLM_RUNNER_STATE_DIR`` (otherwise falls back to a
repo-local ``.state/`` if one already exists, else ``$XDG_STATE_HOME/llm-runner``
or ``~/.local/state/llm-runner``).
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llm_runner import config as config_mod
from llm_runner import llama_builds
from llm_runner.backends import (FILLS_MEMORY, GATEWAY, PROXIES, launch_env, with_bind_host,
                                  with_installed_proxy)


def _resolve_state_dir() -> Path:
    env = os.environ.get("LLM_RUNNER_STATE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    repo_local = Path(__file__).resolve().parents[2] / ".state"
    if repo_local.exists():
        return repo_local
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return base / "llm-runner"


STATE_DIR = _resolve_state_dir()
STATE_FILE = STATE_DIR / "running.json"
# Durable "what the user wants running" manifest. Unlike running.json (which is
# reconciled — dead PIDs are pruned), this survives a reboot so `restore` can
# relaunch the last-running set. Kept in sync: `start` upserts, `stop` removes.
AUTOSTART_FILE = STATE_DIR / "autostart.json"
LOG_DIR = STATE_DIR / "logs"


@dataclass
class RunningProcess:
    name: str
    pid: int
    port: int
    started_at: float
    model_path: str
    log_file: str
    cmd: list[str] = field(default_factory=list)
    backend: str = "llama"  # default covers records written before vllm support
    env: dict[str, str] = field(default_factory=dict)  # extra vars set at launch
    # Second name the gateway routes by (e.g. every quant of one model); "" =
    # none, None = not recorded (launched before groups: the default applies).
    group: str | None = None
    # How it runs: None = a host process (also every record written before
    # containers). Else {"kind": "host"|"docker", "image", "digest", "gpus",
    # "network", "container", "cache_dir", "cache_rule"} (see containers.py).
    runtime: dict | None = None
    # Who started it (`run --owner`, e.g. a session's name); None = not given.
    owner: str | None = None
    # `run --dedicated` (1.20): only its own name routes to it, never a group,
    # a label or a prefix.
    dedicated: bool = False
    # `run --llama-bin NAME|PATH` (1.21): the llama.cpp build it runs; None =
    # the machine's default, worked out at each start (llama_builds.resolve).
    llama_bin: str | None = None
    # `run --tool-schemas as-is` (1.35): its tool schemas reach llama.cpp as
    # sent; None = reshaped where its parser needs it (tool_schemas).
    tool_schemas: str | None = None


def _reasoning_was_off(cmd: list[str]) -> bool:
    pairs = list(zip(cmd, cmd[1:]))
    return ("--reasoning-budget", "0") in pairs or ("--reasoning", "off") in pairs


@dataclass
class LaunchSpec:
    """The minimal recipe needed to relaunch a model after a reboot.

    ``cmd`` is the fully-resolved server argv (what actually runs);
    ``run_args`` is the original ``llmctl run`` argv (minus ``--port``, which
    is pinned separately) so the launch can be shown and re-issued with
    overrides. Empty for manifests written before ``run_args`` existed.
    """
    name: str
    cmd: list[str]
    port: int
    model_path: str
    run_args: list[str] = field(default_factory=list)
    backend: str = "llama"
    env: dict[str, str] = field(default_factory=dict)
    group: str | None = None
    # The runtime as chosen (kind, image, digest, gpus, network); the
    # container name and cache dir are worked out again at each start.
    runtime: dict | None = None
    # What the gateway's supervisor does when it crashes (supervisor.py).
    restart: str = "on-failure"
    restart_max: int = 5
    owner: str | None = None
    dedicated: bool = False
    llama_bin: str | None = None
    tool_schemas: str | None = None
    # `llmctl pause`: stopped, but kept here to `resume` with the same launch.
    # Restore, the supervisor and the gateway's routing leave it down.
    paused: bool = False

    def run_cmd(self) -> list[str]:
        """The ``llmctl run …`` argv that reproduces this launch, port pinned.

        Before 1.16 ``run`` turned reasoning off unless ``--reasoning`` was
        given; now it follows the model. A launch recorded with reasoning off
        and no flag for it gets ``--no-reasoning``, so `restart` and `resume`
        bring it back as it ran."""
        args = list(self.run_args)
        if self.backend == "llama" and _reasoning_was_off(self.cmd) and not any(
                a in ("--reasoning", "--no-reasoning") for a in args):
            args.append("--no-reasoning")
        return ["run", *args, "--port", str(self.port)]


# A second launch of a model on one machine (`run --again`): ``ID~2``, and its
# endpoint ``ID~2.ocr``. Not "#", which cuts a URL short.
_COPY = re.compile(r"(.+)~(?:[2-9]|[1-9]\d+)(\.[a-z]+)?")


def copy_of(name: str) -> str | None:
    """The id a second copy stands in for (``ID~2`` → ``ID``), else None."""
    m = _COPY.fullmatch(name)
    return m[1] + (m[2] or "") if m else None


def base_name(name: str) -> str:
    return copy_of(name) or name


def next_copy_name(name: str, up: set[str] | None = None) -> str:
    """``name``, or the first ``name~N`` nothing here has when it is up.
    ``up``: the launches that are, when the caller knows."""
    taken = {p.name for p in list_running()} if up is None else set(up)
    if name not in taken:
        return name
    taken |= {s.name for s in _load_autostart()}
    base, n = base_name(name), 2
    while f"{base}~{n}" in taken:
        n += 1
    return f"{base}~{n}"


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex((config_mod.local_host(), port)) == 0


def _load() -> list[RunningProcess]:
    if not STATE_FILE.exists():
        return []
    try:
        raw = json.loads(STATE_FILE.read_text())
    except json.JSONDecodeError:
        return []
    known = set(RunningProcess.__dataclass_fields__)
    return [RunningProcess(**{k: v for k, v in r.items() if k in known}) for r in raw]


def _record(obj) -> dict:
    """``asdict`` without an unset owner: llmctl before 1.5 can't read the key.
    ``paused``, ``dedicated``, ``llama_bin`` and ``tool_schemas`` are written only
    when set, the same way."""
    d = asdict(obj)
    if d.get("owner") is None:
        d.pop("owner", None)
    if not d.get("paused"):
        d.pop("paused", None)
    if not d.get("dedicated"):
        d.pop("dedicated", None)
    if not d.get("llama_bin"):
        d.pop("llama_bin", None)
    if not d.get("tool_schemas"):
        d.pop("tool_schemas", None)
    return d


def _write_list(path: Path, records: list) -> None:
    """Replace ``path`` whole: the gateway and other commands read it at any
    moment, and a half-written list reads as "nothing runs"."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps([_record(r) for r in records], indent=2))
    os.replace(tmp, path)


def _save(procs: list[RunningProcess]) -> None:
    _write_list(STATE_FILE, procs)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers kill(0) until its parent reaps it, and `run
    # --wait` is the parent of the server it waits on, so a crash looked
    # like a slow start.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state != "Z"


def _load_autostart() -> list[LaunchSpec]:
    if not AUTOSTART_FILE.exists():
        return []
    try:
        raw = json.loads(AUTOSTART_FILE.read_text())
    except json.JSONDecodeError:
        return []
    known = set(LaunchSpec.__dataclass_fields__)
    return [LaunchSpec(**{k: v for k, v in r.items() if k in known}) for r in raw]


def _save_autostart(specs: list[LaunchSpec]) -> None:
    _write_list(AUTOSTART_FILE, specs)


def autostart_list() -> list[LaunchSpec]:
    return _load_autostart()


def autostart_add(*, name: str, cmd: list[str], port: int, model_path: str,
                  run_args: list[str] | None = None,
                  backend: str = "llama",
                  env: dict[str, str] | None = None, group: str | None = None,
                  runtime: dict | None = None, restart: str | None = None,
                  restart_max: int | None = None, owner: str | None = None,
                  dedicated: bool = False, llama_bin: str | None = None,
                  tool_schemas: str | None = None) -> None:
    """Upsert a launch spec into the autostart manifest (keyed by name).

    Ports are pinned, so a port can only be restored to one model: entries
    for other models on the same port are dropped. They are leftovers from
    launches that died without an explicit ``stop`` (crash, failed load,
    external kill) and would otherwise fight over the port at boot."""
    specs = [s for s in _load_autostart() if s.name != name and s.port != port]
    specs.append(LaunchSpec(name=name, cmd=list(cmd), port=port,
                            model_path=model_path, run_args=list(run_args or []),
                            backend=backend, env=dict(env or {}), group=group,
                            runtime=chosen_runtime(runtime),
                            restart=restart or "on-failure", restart_max=restart_max or 5,
                            owner=owner or None, dedicated=bool(dedicated),
                            llama_bin=llama_bin or None, tool_schemas=tool_schemas or None))
    _save_autostart(specs)


# The runtime fields that describe the choice, not one start of it.
# ``gpu_choice`` is the ``--gpu`` that ``gpus`` came from, on a machine with
# several; a restore goes back to the same cards, a `run` chooses again.
_RUNTIME_CHOICE = ("kind", "image", "digest", "gpus", "gpu_choice", "network", "dns",
                   "engine_version")


def chosen_runtime(runtime: dict | None) -> dict | None:
    if not runtime:
        return None
    return {k: runtime[k] for k in _RUNTIME_CHOICE if runtime.get(k) is not None}


def autostart_find(name: str) -> LaunchSpec | None:
    return next((s for s in _load_autostart() if s.name == name), None)


def autostart_pause(name: str, paused: bool = True) -> LaunchSpec | None:
    """Mark ``name``'s manifest entry paused (or not). Returns the entry."""
    specs = _load_autostart()
    spec = next((s for s in specs if s.name == name), None)
    if spec is not None and spec.paused != paused:
        spec.paused = paused
        _save_autostart(specs)
    return spec


def paused_list() -> list[LaunchSpec]:
    return [s for s in _load_autostart() if s.paused]


def autostart_remove(name: str) -> None:
    specs = _load_autostart()
    kept = [s for s in specs if s.name != name]
    if len(kept) != len(specs):
        _save_autostart(kept)


def autostart_sync() -> tuple[list[LaunchSpec], list[LaunchSpec]]:
    """Rewrite the manifest to exactly the live models. Returns ``(kept,
    dropped)``. A live model's existing entry keeps its ``run_args`` (port
    and launch details refreshed from the live record); one without an entry
    gets a legacy-style spec from its resolved argv. Paused entries are
    kept: they are down on purpose."""
    old = {s.name: s for s in _load_autostart()}
    kept = [
        LaunchSpec(name=p.name, cmd=list(p.cmd), port=p.port,
                   model_path=p.model_path,
                   run_args=old[p.name].run_args if p.name in old else [],
                   backend=p.backend, env=dict(p.env), group=p.group,
                   runtime=chosen_runtime(p.runtime),
                   restart=old[p.name].restart if p.name in old else "on-failure",
                   restart_max=old[p.name].restart_max if p.name in old else 5,
                   owner=p.owner, dedicated=p.dedicated, llama_bin=p.llama_bin,
                   tool_schemas=p.tool_schemas)
        for p in list_running()
    ]
    live = {s.name for s in kept}
    kept += [s for s in old.values() if s.paused and s.name not in live]
    dropped = [s for s in old.values() if s.name not in live and not s.paused]
    _save_autostart(kept)
    return kept, dropped


def restore(names: list[str] | None = None,
            host: str | None = None,
            wait: Callable[[RunningProcess], object] | None = None
            ) -> list[tuple[LaunchSpec, str]]:
    """Relaunch manifest models that aren't already running.

    ``names`` restricts the set (default: everything in the manifest).
    ``host``, when given, replaces the listen address each entry recorded.
    Idempotent: a model whose name is already live is left alone. Ports are
    pinned — an entry whose port is taken is reported, not moved.

    The gateway starts first, so calls can go to other nodes meanwhile, then
    the engines that size themselves to the free memory (Strata). ``wait`` is
    called with each of those before the next model starts, and returns once it
    is up (or won't be): a model loading beside it would take its room. Returns
    ``(spec, status)`` pairs for reporting, where status is ``"started …"``,
    ``"already running"``, ``"paused"`` (left down: ``llmctl resume`` starts
    it), or ``"error: …"``.
    """
    live = {p.name for p in list_running()}
    specs = _load_autostart()
    if names:
        by_name = {s.name: s for s in specs}
        specs = []
        for n in names:
            if n in by_name:
                specs.append(by_name[n])
            else:
                specs.append(LaunchSpec(name=n, cmd=[], port=0, model_path=""))
    specs.sort(key=lambda s: 0 if s.backend == GATEWAY else
               1 if s.backend in FILLS_MEMORY else 2)
    results: list[tuple[LaunchSpec, str]] = []
    filling: RunningProcess | None = None
    # A server launched earlier in this loop may not have bound its port yet,
    # so port_in_use() alone can't stop two entries racing for the same port.
    claimed: set[int] = set()
    for spec in specs:
        if not spec.cmd:
            results.append((spec, "error: not in autostart manifest"))
            continue
        if spec.name in live:
            results.append((spec, "already running"))
            continue
        if spec.paused:
            results.append((spec, "paused"))
            continue
        if filling is not None and wait is not None and spec.backend not in PROXIES:
            wait(filling)
            filling = None
            # That took a while: the cluster's sets may have started some of these.
            live = {p.name for p in list_running()}
            if spec.name in live:
                results.append((spec, "already running"))
                continue
        if spec.port in claimed or port_in_use(spec.port):
            results.append((spec, f"error: port {spec.port} is in use"))
            continue
        claimed.add(spec.port)
        try:
            cmd = with_installed_proxy(spec.cmd, spec.backend) if host is None else \
                with_bind_host(spec.cmd, spec.backend, host)
            rec = start(name=spec.name, cmd=cmd, port=spec.port,
                        model_path=spec.model_path, run_args=spec.run_args,
                        backend=spec.backend, env=spec.env, group=spec.group,
                        runtime=spec.runtime, restart=spec.restart,
                        restart_max=spec.restart_max, owner=spec.owner,
                        dedicated=spec.dedicated, llama_bin=spec.llama_bin,
                        tool_schemas=spec.tool_schemas)
            results.append((spec, f"started pid={rec.pid} port={rec.port}"))
            if spec.backend in FILLS_MEMORY:
                filling = rec
        except Exception as e:  # never let one bad spec abort the rest
            results.append((spec, f"error: {e}"))
    return results


def reconcile() -> list[RunningProcess]:
    """Drop dead PIDs from the state file and return the live ones."""
    procs = _load()
    alive = [p for p in procs if _alive(p.pid)]
    if len(alive) != len(procs):
        _save(alive)
    return alive


def list_running() -> list[RunningProcess]:
    return reconcile()


def find(identifier: str) -> RunningProcess | None:
    procs = reconcile()
    if identifier.isdigit():
        pid = int(identifier)
        match = next((p for p in procs if p.pid == pid), None)
        if match:
            return match
    return next((p for p in procs if p.name == identifier), None)


def start(*, name: str, cmd: list[str], port: int, model_path: str,
          run_args: list[str] | None = None,
          backend: str = "llama",
          env: dict[str, str] | None = None, group: str | None = None,
          runtime: dict | None = None, restart: str | None = None,
          restart_max: int | None = None, owner: str | None = None,
          dedicated: bool = False, llama_bin: str | None = None,
                  tool_schemas: str | None = None) -> RunningProcess:
    """Launch ``cmd`` detached. ``env`` is layered over the current environment
    (e.g. VLLM_* tuning knobs) and remembered so restore/restart reproduce it.
    Telemetry is always off, offline mode keeps backends off the hub, and
    vllm/sglang get a CUDA toolchain their JIT can use (``backends.launch_env``);
    those are applied fresh, not remembered.

    ``runtime`` ``{"kind": "docker", "image": …}`` runs ``cmd`` in a container
    (``containers.docker_argv``); ``cmd`` stays the host form either way.

    A host llama launch's ``llama-server`` is chosen here, at every start:
    ``llama_bin``, else its env's PATH, else the machine's default build
    (``llama_builds.resolve``). ``cmd`` keeps the bare name."""
    from llm_runner import containers
    from llm_runner.registry import MODELS_DIR

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{name}-{port}-{int(time.time())}.log"
    runtime = dict(runtime) if runtime else None
    kind = (runtime or {}).get("kind", containers.HOST)
    header: list[str] = []
    if runtime is not None:
        cache_dir, rule, line = containers.prepare_cache(
            state_dir=STATE_DIR, name=name, model_path=model_path, backend=backend,
            runtime=runtime)
        runtime["cache_dir"] = str(cache_dir) if cache_dir else None
        runtime["cache_rule"] = rule
        if line:
            header.append(line)
    else:
        cache_dir = None
    offline = config_mod.is_offline()
    if kind == containers.DOCKER:
        from llm_runner import images
        runtime["container"] = containers.container_name(name, port)
        # The ref when it resolves, else the image ID it was loaded as from
        # an archive (looked up on every start, since a load can come later).
        found = images.local_image(runtime["image"], STATE_DIR)
        runtime["run_image"], runtime["image_id"] = found or (runtime["image"], None)
        containers.stop_container(runtime["container"], timeout=0)   # a leftover
        argv = containers.docker_argv(
            name=name, cmd=cmd, port=port, backend=backend, model_path=model_path,
            env=containers.container_env(offline, backend, env or {},
                                         with_cache=cache_dir is not None),
            runtime=runtime, models_dir=MODELS_DIR, cache_dir=cache_dir)
        popen_env = dict(os.environ)
        header.insert(0, f"llmctl: runtime=docker image={runtime['image']} "
                         f"digest={runtime.get('digest')} container={runtime['container']}"
                         + (f" image_id={runtime['image_id']}" if runtime.get("image_id") else "")
                         + (" (loaded from an archive, run by ID)"
                            if runtime["run_image"] != runtime["image"] else ""))
    else:
        argv = cmd
        if backend == "llama" and cmd and cmd[0] == llama_builds.BINARY:
            exe = llama_builds.resolve(llama_bin, env)       # BuildError for a bad choice
            if exe:
                argv = [exe, *cmd[1:]]
                header.append(f"llmctl: llama-server {exe}"
                              + (f" ({llama_builds.version(exe)})"
                                 if llama_builds.version(exe) else ""))
        # CUDA numbers the fastest card first; llmctl and nvidia-smi go by slot.
        extra: dict[str, str] = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        gpus = (runtime or {}).get("gpus")
        if gpus and gpus != "all":
            extra["CUDA_VISIBLE_DEVICES"] = gpus
        if cache_dir is not None:
            extra["VLLM_CACHE_ROOT"] = str(cache_dir / "vllm")
        popen_env = {**os.environ, **launch_env(offline, backend), **extra, **(env or {})}
        if runtime is not None:
            header.insert(0, "llmctl: runtime=host")
    fh = open(log_file, "ab", buffering=0)
    for line in header:
        fh.write((line + "\n").encode())
    if kind == containers.DOCKER:
        fh.write(("llmctl: " + " ".join(argv) + "\n").encode())
    proc = subprocess.Popen(
        argv,
        env=popen_env,
        stdout=fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    rec = RunningProcess(
        name=name,
        pid=proc.pid,
        port=port,
        started_at=time.time(),
        model_path=model_path,
        log_file=str(log_file),
        cmd=list(cmd),
        backend=backend,
        env=dict(env or {}),
        group=group,
        runtime=runtime,
        owner=owner or None,
        dedicated=bool(dedicated),
        llama_bin=llama_bin or None,
        tool_schemas=tool_schemas or None,
    )
    procs = reconcile()
    procs.append(rec)
    _save(procs)
    # Remember this launch so `restore` can bring it back after a reboot.
    autostart_add(name=name, cmd=cmd, port=port, model_path=model_path,
                  run_args=run_args, backend=backend, env=env, group=group,
                  runtime=runtime, restart=restart, restart_max=restart_max, owner=owner,
                  dedicated=dedicated, llama_bin=llama_bin, tool_schemas=tool_schemas)
    return rec


def stop(identifier: str, *, timeout: float = 10.0,
         keep_autostart: bool = False) -> RunningProcess | None:
    """Stop a model. ``keep_autostart`` is for a planned restart, which
    holds the model first (:func:`hold`) so nothing takes it for a crash."""
    target = find(identifier)
    if target is None:
        return None
    # An explicit stop means "don't autostart this next boot". Done first, so
    # the gateway's supervisor never takes the dying process for a crash.
    if not keep_autostart:
        autostart_remove(target.name)
    # Before any signal: the gateway ends this engine's requests at once and
    # answers new ones 503, instead of relaying a stream the dying engine
    # keeps open and silent for the whole grace.
    own_hold = _mark_stopping(target, timeout)
    try:
        if timeout > 0 and target.backend != GATEWAY:
            # The gateway looks every 250 ms; let it end the streams with an
            # error first. vLLM, sent SIGTERM, ends them itself with [DONE].
            time.sleep(STOP_NOTICE)
        _terminate(target, timeout)
    finally:
        if own_hold:
            _linger(target.name, target.pid)
    procs = [p for p in reconcile() if p.pid != target.pid]
    _save(procs)
    return target


def _mark_stopping(target: RunningProcess, timeout: float) -> bool:
    """Hold ``target`` with its pid, which tells the gateway this engine is
    going down. Joins a hold already there (`llmctl apply`'s); returns
    whether the hold is this stop's own, to release when done."""
    if target.backend == GATEWAY:
        return False
    held = holds()
    if target.name in held and held[target.name].get("by") != "stop":
        held[target.name]["pid"] = target.pid
        _write_holds(held)
        return False
    held[target.name] = {"reason": "llmctl stop", "by": "stop", "group": target.group or None,
                         "pid": target.pid, "until": time.time() + timeout + 60}
    _write_holds(held)
    return True


# From marking an engine stopping to its SIGTERM: one look of the gateway's
# watcher (gateway.WATCH_EVERY_MS), and a margin.
STOP_NOTICE = 0.35

# A stop's hold outlives the engine this long: a SIGKILL'd engine's stream
# ends like a finished one, and the gateway, reading it, must still know why.
STOP_LINGER = 5.0


def _linger(name: str, pid: int) -> None:
    """Let this stop's hold lapse shortly, rather than now (see STOP_LINGER)."""
    held = holds()
    h = held.get(name)
    if h is not None and h.get("by") == "stop" and h.get("pid") == pid:
        h["until"] = time.time() + STOP_LINGER
        _write_holds(held)


def _terminate(target: RunningProcess, timeout: float) -> None:
    """SIGTERM, then SIGKILL after ``timeout`` seconds (at once for 0)."""
    container = (target.runtime or {}).get("container")
    if container:
        # SIGTERM to `docker run` reaches the engine too, but a SIGKILL'd
        # client would leave the container running and holding the GPU.
        from llm_runner import containers
        containers.stop_container(container, timeout=int(timeout))
    _signal_group(target.pid, signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline and _alive(target.pid):
        time.sleep(0.25)
    if _alive(target.pid):
        _signal_group(target.pid, signal.SIGKILL)


# ----------------------------------------------------- planned restarts --
# A model being restarted on purpose (`llmctl apply` swapping its files or
# flags) is "held": the gateway answers 503 model_unavailable for it, not
# 404, and the supervisor leaves it alone. A hold lapses by itself, so one
# left by a killed `apply` can't pin a model down for ever.
HOLD_TTL = 900.0


def _holds_file(state_dir: Path | None) -> Path:
    return (state_dir or STATE_DIR) / "holds.json"


def holds(state_dir: Path | None = None) -> dict[str, dict]:
    """Held models still in their time: ``{name: {reason, group, until}}``."""
    try:
        raw = json.loads(_holds_file(state_dir).read_text())
    except (OSError, ValueError):
        return {}
    now = time.time()
    return {n: h for n, h in raw.items() if isinstance(h, dict) and h.get("until", 0) > now}


def hold(name: str, reason: str, *, group: str | None = None,
         ttl: float = HOLD_TTL, **extra) -> None:
    """``extra``: ``by`` (who holds it: stop, eval) and ``pid`` (the engine
    it's about), and anything that kind of hold wants to say."""
    held = holds()
    held[name] = {"reason": reason, "group": group or None, "until": time.time() + ttl,
                  **{k: v for k, v in extra.items() if v is not None}}
    _write_holds(held)


def release(name: str) -> None:
    held = holds()
    if held.pop(name, None) is not None:
        _write_holds(held)


def _write_holds(held: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _holds_file(None).with_suffix(".tmp")
    tmp.write_text(json.dumps(held, indent=2))
    os.replace(tmp, _holds_file(None))


# --------------------------------------------------------------- events --
def record_event(name: str, event: str, detail: str = "", *,
                 state_dir: Path | None = None, **fields) -> bool:
    """Append one line to ``<state>/events.jsonl`` (``llmctl events``).

    ``fields`` (pid, port, by, reason, log …) go in as keys; None is left
    out. The same event for the same pid twice in a row is written once:
    ``run --wait`` and the gateway's supervisor both see a model get
    ready. Returns whether a line was written."""
    path = (state_dir or STATE_DIR) / "events.jsonl"
    pid = fields.get("pid")
    if pid is not None and _last_event(path, name) == (event, pid):
        return False
    # `llmctl … --node` from elsewhere: who asked (see llm_runner.control).
    fields.setdefault("remote", os.environ.get("LLMCTL_REMOTE"))
    line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": name, "event": event,
            "detail": detail, **{k: v for k, v in fields.items() if v is not None}}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:
        return False
    return True


def _last_event(path: Path, name: str) -> tuple[str, int] | None:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 16384))
            tail = f.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for raw in reversed(tail):
        try:
            e = json.loads(raw)
        except ValueError:
            continue
        if e.get("model") == name:
            return e.get("event"), e.get("pid")
    return None


def last_log(name: str) -> Path | None:
    """The newest log of a model called ``name``, running or not."""
    pattern = re.compile(re.escape(name) + r"-\d+-\d+\.log")
    try:
        logs = [p for p in LOG_DIR.iterdir() if pattern.fullmatch(p.name)]
    except OSError:
        return None
    return max(logs, key=lambda p: p.stat().st_mtime, default=None)


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(os.getpgid(pid), sig)
    except ProcessLookupError:
        pass
