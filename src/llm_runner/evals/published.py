"""What a gateway says about a running model's evals (``llmctl.eval`` in
/v1/models), for routing: the latest result on this node that was measured
with what runs now.

A result counts while its quality fingerprint matches the running model (the
same weights, engine and answer-changing settings), whatever the model is
called now. Its speed counts too while the speed fingerprint also matches.
The thorough tier wins over the light one when both match.
"""
from __future__ import annotations

import json
import threading

from llm_runner.evals import store

# Suites whose items differ by model (the long-context sizes follow its
# context; vision only for models that read images): left out of the speed a
# router compares, so every chat model is timed on the same kind of work.
_NOT_TIMED = {"long_context", "vision"}


def core_seconds(items: list[dict]) -> float | None:
    """Mean seconds per answered item, outside the suites that differ by model."""
    timed = [i["seconds"] for i in items
             if i.get("seconds") is not None and i.get("suite") not in _NOT_TIMED]
    return round(sum(timed) / len(timed), 2) if timed else None


class Published:
    """Per-gateway cache: results.jsonl by its size and mtime, each process's
    fingerprint by its pid and command (neither changes while it runs; a pid
    reused by another model comes with another command)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[int, int] | None = None
        self._by_quality: dict[str, dict[str, dict]] = {}   # quality -> tier -> latest
        self._fps: dict[tuple, dict] = {}
        self._core: dict[str, float | None] = {}

    def _load(self) -> None:
        try:
            st = store.results_file().stat()
            key = (st.st_size, st.st_mtime_ns)
        except OSError:
            key = None
        if key == self._key:
            return
        self._key = key
        by: dict[str, dict[str, dict]] = {}
        for r in store.results() if key else []:
            q = (r.get("fingerprint") or {}).get("quality")
            if q and r.get("score") is not None:
                by.setdefault(q, {})[r.get("tier", "")] = r       # oldest first: latest wins
        self._by_quality = by

    def _fingerprint(self, pid: int, cmd: list[str], model_path: str, backend: str,
                     runtime: dict | None) -> dict:
        key = (pid, tuple(cmd), model_path, backend, json.dumps(runtime, sort_keys=True))
        fp = self._fps.get(key)
        if fp is None:
            engine = store.engine_of(backend, runtime, pid, cmd)
            fp = store.fingerprint_of(cmd, model_path, backend, engine, "", [])
            self._fps[key] = fp
            if len(self._fps) > 256:
                self._fps.pop(next(iter(self._fps)))
        return fp

    def of(self, pid: int, cmd: list[str], model_path: str, backend: str,
           runtime: dict | None) -> dict | None:
        """The ``eval`` block for a running process, or None when nothing
        measured on this node matches it."""
        if not pid:
            return None
        with self._lock:
            self._load()
            if not self._by_quality:
                return None
            fp = self._fingerprint(pid, cmd, model_path, backend, runtime)
            tiers = self._by_quality.get(fp["quality"])
            if not tiers:
                return None
            r = tiers.get("full") or tiers.get("light") or next(iter(tiers.values()))
            was = r["fingerprint"]
            # The speed fingerprint over the node and GPUs it was measured on:
            # results never leave the node, so only the launch settings differ.
            now = store.fingerprint_of(cmd, model_path, backend, was.get("engine", ""),
                                       was.get("node", ""), was.get("gpus", []))
            if r["id"] not in self._core:
                self._core[r["id"]] = core_seconds(store.run_items(r["id"]))
            core = self._core[r["id"]]
        sp = r.get("speed") or {}
        return {
            "run": r["id"], "tier": r.get("tier"), "measured": r.get("started"),
            "measured_as": r.get("name"), "score": r["score"],
            "suites": {n: {"score": s.get("score"), "passed": s.get("passed"),
                           "ran": s.get("ran"),
                           "critical_failed": len(s.get("critical_failed") or [])}
                       for n, s in (r.get("suites") or {}).items()},
            "critical_failed": sum(len(s.get("critical_failed") or [])
                                   for s in (r.get("suites") or {}).values()),
            "not_run": r.get("not_run", 0),
            "speed_current": now["speed"] == was.get("speed"),
            "seconds_per_item": core,
            "decode_tps": sp.get("decode_tps"), "ttft_s": sp.get("ttft_s"),
        }
