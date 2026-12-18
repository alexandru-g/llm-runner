"""Run the eval suites against one running model, straight on its port.

While it runs, the model is held: the gateway sends its traffic to other
models (or answers 503 to a request for it by name), so the eval has it to
itself and nobody waits behind it. Items go one at a time, interleaved across
the suites, so a deadline cuts every suite a little instead of the last ones
entirely.
"""
from __future__ import annotations

import contextlib
import json
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from llm_runner import config as config_mod
from llm_runner import gpu as gpu_mod
from llm_runner import labels as labels_mod
from llm_runner import process as proc
from llm_runner import speedtest as st
from llm_runner import tool_schemas
from llm_runner.evals import checks, decisions, store
from llm_runner.evals.suites import FULL, LIGHT, Suite, all_suites

DEADLINE_S = {LIGHT: 600.0, FULL: None}
# A model that thinks first takes ~10x the time per item (Gemma 4 12B on the
# Orin: ~50 s against ~5 s), so its light tier gets longer.
THINKING_DEADLINE_S = 1800.0
ITEM_CAP_S = {LIGHT: 180.0, FULL: 600.0}
# Extra room to think, for a model that reasons before it answers.
THINKING_TOKENS = {LIGHT: 4096, FULL: 8192}
HOLD_TTL = 300.0
DRAIN_S = 120.0
HOLD_REASON = "llmctl eval"


class EvalError(Exception):
    pass


CHAT, DECIDE = "chat", "decide"


@dataclass
class Plan:
    rec: proc.RunningProcess
    target: st.Target | None          # None for a decision endpoint
    tier: str
    labels: list[str]
    context: int | None
    suites: list[tuple[Suite, list[dict]]]
    skipped: dict[str, str] = field(default_factory=dict)      # suite: why
    thinking: bool = False
    kind: str = CHAT
    # held: the gateway routes around it while the eval runs (chat models,
    # and decision endpoints with --hold: one is often the only copy, so it
    # runs alongside its live traffic by default)
    hold: bool = True
    calibration: dict | None = None
    left_out: int = 0                  # items the calibration was fitted on

    @property
    def items(self) -> int:
        return sum(len(i) for _, i in self.suites)


def _thinks(rec: proc.RunningProcess, labels: list[str]) -> bool:
    cmd = list(rec.cmd)
    off = any(p in zip(cmd, cmd[1:]) for p in (("--reasoning", "off"), ("--reasoning-budget", "0"),
                                               ("--thinking", "off")))
    return "reasoning" in labels and not off


def is_decision_endpoint(rec: proc.RunningProcess) -> bool:
    from llm_runner.backends import DECIDE as DECIDE_BACKEND, DECIDER
    return rec.backend in (DECIDE_BACKEND, DECIDER)


def make_plan(rec: proc.RunningProcess, tier: str, only: list[str] | None = None, *,
              hold: bool | None = None, calibration: dict | None = None) -> Plan:
    if is_decision_endpoint(rec):
        return _decision_plan(rec, tier, only, hold=bool(hold), calibration=calibration)
    if calibration is not None:
        raise EvalError("--calibration is for decision endpoints.")
    t = st.target_of(rec)
    if t.kind != st.TEXT or t.completion:
        raise EvalError(f"{rec.name} isn't a chat model (eval scores chat models).")
    labels = labels_mod.of_launch(rec.name, rec.backend, rec.model_path, rec.cmd)
    if "chat" not in labels:
        raise EvalError(f"{rec.name} isn't labelled chat (labels: {', '.join(labels) or 'none'}).")
    ctx = st.context_size(t)
    known = {s.name: s for s in all_suites()}
    if only:
        unknown = [n for n in only if n not in known]
        if unknown:
            raise EvalError(f"No suite {', '.join(unknown)}. Suites: {', '.join(known)}.")
    plan = Plan(rec, t, tier, labels, ctx, [], thinking=_thinks(rec, labels))
    for name, s in known.items():
        if only and name not in only:
            continue
        if s.needs == DECIDE:
            plan.skipped[name] = "for decision endpoints"
            continue
        if s.needs not in labels:
            plan.skipped[name] = f"not a {s.needs} model"
            continue
        if name == "coding" and checks.sandbox() is None:
            plan.skipped[name] = "no sandbox here (unshare -rn fails)"
            continue
        items = s.items(tier, ctx)
        if not items:
            plan.skipped[name] = "no items for this context size" if name == "long_context" \
                else "no items"
            continue
        plan.suites.append((s, items))
    if not plan.suites:
        raise EvalError(f"No suite applies to {rec.name}: "
                        + "; ".join(f"{k}: {v}" for k, v in plan.skipped.items()))
    return plan


def _decision_plan(rec: proc.RunningProcess, tier: str, only: list[str] | None, *,
                   hold: bool, calibration: dict | None) -> Plan:
    """A decision endpoint (``<model>.decide``): the decision suites only.
    With a calibration, the items it was fitted on are left out, so the
    scores aren't flattered."""
    known = {s.name: s for s in all_suites() if s.needs == DECIDE}
    if only:
        unknown = [n for n in only if n not in known]
        if unknown:
            raise EvalError(f"No decision suite {', '.join(unknown)}. Decision suites: "
                            f"{', '.join(known) or 'none'}.")
    fitted = set((calibration or {}).get("examples") or ())
    plan = Plan(rec, None, tier, [DECIDE], None, [], kind=DECIDE, hold=hold,
                calibration=calibration)
    for name, s in known.items():
        if only and name not in only:
            continue
        items = s.items(tier, None)
        if fitted:
            kept = [i for i in items if decisions.state_hash(i["state"]) not in fitted]
            plan.left_out += len(items) - len(kept)
            items = kept
        if not items:
            plan.skipped[name] = "no items" + (" the calibration wasn't fitted on" if fitted
                                               else "")
            continue
        plan.suites.append((s, items))
    if not plan.suites:
        raise EvalError(f"No decision suite applies to {rec.name}: "
                        + ("; ".join(f"{k}: {v}" for k, v in plan.skipped.items())
                           or "there are none"))
    return plan


def deadline_for(plan: Plan) -> float | None:
    """When the run starts no new item: 10 min light, 30 min light for a
    model that thinks, none for --full."""
    if plan.tier == LIGHT and plan.thinking:
        return THINKING_DEADLINE_S
    return DEADLINE_S[plan.tier]


def _interleave(plan: Plan) -> list[tuple[Suite, dict]]:
    queues = [[(s, i) for i in items] for s, items in plan.suites]
    out = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


# ----------------------------------------------------------------- holds --

class Hold:
    """Keeps the model held while the eval runs (renewed, so a killed eval
    lets go by itself within HOLD_TTL)."""

    def __init__(self, rec: proc.RunningProcess, until: float | None):
        self.rec, self.until = rec, until
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._renew, daemon=True)

    def _take(self) -> None:
        proc.hold(self.rec.name, HOLD_REASON, ttl=HOLD_TTL, by="eval", pid=self.rec.pid,
                  eval_until=self.until)

    def _renew(self) -> None:
        while not self._stop.wait(HOLD_TTL / 3):
            self._take()

    def __enter__(self):
        self._take()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        held = proc.holds().get(self.rec.name)
        if held and held.get("by") == "eval" and held.get("pid") == self.rec.pid:
            proc.release(self.rec.name)
        return False


def drain(t: st.Target, timeout: float = DRAIN_S, say: Callable[[str], None] = lambda s: None) -> bool:
    """Wait for requests already running on the model to finish."""
    deadline = time.monotonic() + timeout
    told = False
    while True:
        n = st.active_requests(t)
        if not n:
            return True
        if time.monotonic() >= deadline:
            return False
        if not told:
            say(f"Waiting for {n} request(s) already running on it to finish...")
            told = True
        time.sleep(1)


# ----------------------------------------------------------------- items --

class _Stream:
    """What a streamed chat reply has said so far."""

    def __init__(self):
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict] = {}
        self.usage: dict = {}
        self.timings: dict = {}
        self.finish = None
        self.first = self.last = None

    def add(self, when: float, ev: dict) -> None:
        if isinstance(ev.get("usage"), dict):
            self.usage = ev["usage"]
        if isinstance(ev.get("timings"), dict):
            self.timings = ev["timings"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            piece = d.get("content")
            think = d.get("reasoning_content") or d.get("reasoning")
            if piece:
                self.content.append(piece)
            if think:
                self.reasoning.append(think)
            for tc in d.get("tool_calls") or []:
                slot = self.calls.setdefault(tc.get("index", len(self.calls)),
                                             {"function": {"name": "", "arguments": ""}})
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            if piece or think or d.get("tool_calls"):
                self.first = self.first or when
                self.last = when
            self.finish = ch.get("finish_reason") or self.finish


def ask(t: st.Target, model: str, item: dict, max_tokens: int, timeout: float,
        reshape: bool = False) -> dict:
    """One streamed request: the reply message, tokens and timings. Stopped
    (``timed_out``) once it runs past ``timeout`` seconds. ``reshape``: send
    the tools as the gateway would to this model (tool_schemas)."""
    body = {"model": model, "messages": item["messages"], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "seed": 1234}
    if item.get("tools"):
        # As the gateway sends them, so the scores are what clients get.
        body["tools"] = (tool_schemas.flatten_tools(item["tools"]) if reshape
                         else None) or item["tools"]
    if item.get("tool_choice"):
        body["tool_choice"] = item["tool_choice"]
    start = time.perf_counter()
    s = _Stream()
    out = {"timed_out": False}
    try:
        with st._request(t, "/v1/chat/completions", body, timeout=min(timeout, 900.0)) as resp:
            for when, ev in st._sse(resp):
                s.add(when, ev)
                if when - start > timeout:
                    out["timed_out"] = True
                    break
    except (st.HTTPFail, TimeoutError, OSError) as e:
        # Silent past the time limit (no headers yet, or no event): timed out.
        # Anything else (an HTTP error, a refused connection) is a failure.
        if getattr(e, "status", None) is not None or time.perf_counter() - start < timeout * 0.95:
            raise
        out["timed_out"] = True
    end = time.perf_counter()
    n_out = s.usage.get("completion_tokens") or s.timings.get("predicted_n")
    out.update({
        "reply": {"content": "".join(s.content),
                  "tool_calls": [s.calls[k] for k in sorted(s.calls)]},
        "reasoning_chars": sum(len(x) for x in s.reasoning),
        "finish": s.finish, "seconds": end - start,
        "ttft": (s.first - start) if s.first else None,
        "prompt_tokens": s.usage.get("prompt_tokens") or s.timings.get("prompt_n"),
        "completion_tokens": n_out,
        "decode_tps": ((n_out - 1) / (s.last - s.first)) if s.first and s.last
        and s.last > s.first and n_out and n_out > 1 else None,
    })
    if s.timings.get("predicted_per_second"):
        out["decode_tps"] = float(s.timings["predicted_per_second"])
    return out


# ------------------------------------------------------------------- run --

def _engine(rec: proc.RunningProcess) -> str:
    return store.engine_of(rec.backend, rec.runtime, rec.pid, list(rec.cmd))


def _gpus() -> list[str]:
    try:
        return [g.name for g in gpu_mod.gpus()]
    except Exception:       # noqa: BLE001 - informational
        return []


def run(plan: Plan, *, deadline_s: float | None,
        on_item: Callable[[int, int, str, dict], None] = lambda *a: None,
        say: Callable[[str], None] = lambda s: None) -> dict:
    """Run the plan with the model held (no new item after ``deadline_s``
    seconds; None: none); save and return the result."""
    rec = plan.rec
    node = config_mod.get_cluster().node_name
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + rec.name
    started = time.time()
    order = _interleave(plan)
    until = started + deadline_s if deadline_s else None
    proc.record_event(rec.name, "eval_start", f"{plan.tier}, {len(order)} items",
                      pid=rec.pid, by="eval")
    with Hold(rec, until) if plan.hold else contextlib.nullcontext():
        if plan.hold and plan.target is not None and not drain(plan.target, say=say):
            say("Requests are still running on it; starting anyway.")
        if plan.kind == DECIDE:
            rows = _decision_rows(plan, order, until, run_id, on_item)
        else:
            rows = _chat_rows(plan, order, until, run_id, on_item)
    result = summarise(plan, rows, run_id, node, started, deadline_s)
    store.save_result(result)
    proc.record_event(rec.name, "eval_end",
                      f"{plan.tier}: score {result['score']:.2f}" if result["score"] is not None
                      else plan.tier, pid=rec.pid, by="eval")
    return result



def _chat_rows(plan: Plan, order: list[tuple[Suite, dict]], until: float | None, run_id: str,
               on_item: Callable[[int, int, str, dict], None]) -> list[dict]:
    rec, t = plan.rec, plan.target
    box = checks.sandbox()
    model = st.served_model(t)
    cap = ITEM_CAP_S[plan.tier]
    extra_tokens = THINKING_TOKENS[plan.tier] if plan.thinking else 0
    rows: list[dict] = []
    reshape = tool_schemas.reshapes(rec.backend, rec.cmd, rec.model_path,
                                    rec.tool_schemas) is not None
    for n, (suite, item) in enumerate(order, 1):
        row = {"suite": suite.name, "id": item["id"], "source": item.get("source"),
               "weight": item.get("weight", 1), "critical": bool(item.get("critical"))}
        left = (until - time.time()) if until else None
        if left is not None and left <= 0:
            row.update(passed=None, reason="not run (deadline)")
        else:
            try:
                cut = left is not None and left < cap       # the deadline comes first
                r = ask(t, model, item, item.get("max_tokens", 1024) + extra_tokens,
                        left if cut else cap, reshape=reshape)
                ok, why = checks.check(item, r["reply"], box)
                if not ok and r["timed_out"] and cut:
                    row.update(passed=None, reason="not finished (deadline)")
                    store.save_item(run_id, row)
                    rows.append(row)
                    on_item(n, len(order), suite.name, row)
                    continue
                if not ok and r["timed_out"]:
                    why = "too slow (stopped at the item's time limit)"
                elif not ok and r["finish"] == "length":
                    why = f"ran out of tokens ({why})"
                answer = r["reply"]["content"][:1500]
                if r["reply"]["tool_calls"]:
                    answer += "\n[tool calls] " + json.dumps(r["reply"]["tool_calls"])[:800]
                row.update(passed=ok, reason=why, answer=answer,
                           **{k: r[k] for k in ("seconds", "ttft", "prompt_tokens",
                                                "completion_tokens", "decode_tps", "finish")})
            except (st.HTTPFail, OSError) as e:
                row.update(passed=False, reason=f"request failed: {e}"[:300])
        store.save_item(run_id, row)
        rows.append(row)
        on_item(n, len(order), suite.name, row)
    return rows


def _decision_rows(plan: Plan, order: list[tuple[Suite, dict]], until: float | None,
                   run_id: str, on_item: Callable[[int, int, str, dict], None]) -> list[dict]:
    """Each item is one request to the endpoint's own port; each of its
    labelled questions one row."""
    url = config_mod.local_url(plan.rec.port, "/v1/systemone")
    cap = ITEM_CAP_S[plan.tier]
    rows: list[dict] = []
    for n, (suite, item) in enumerate(order, 1):
        base = {"suite": suite.name, "source": item.get("source"),
                "weight": item.get("weight", 1), "critical": bool(item.get("critical"))}
        left = (until - time.time()) if until else None
        if left is not None and left <= 0:
            mine = [{**base, "id": f"{item['id']}/{q}", "question": q, "passed": None,
                     "reason": "not run (deadline)"} for q in item["truth"]]
        else:
            try:
                r = decisions.ask(url, item, min(cap, left) if left else cap, plan.calibration)
                mine = [{**base, **row} for row in decisions.score(item, r["reply"], r["seconds"])]
            except decisions.DecisionFail as e:
                mine = [{**base, "id": f"{item['id']}/{q}", "question": q, "passed": False,
                         "reason": f"request failed: {e}"[:300]} for q in item["truth"]]
        for row in mine:
            store.save_item(run_id, row)
            rows.append(row)
            on_item(n, len(order), suite.name, row)
    return rows


def summarise(plan: Plan, rows: list[dict], run_id: str, node: str, started: float,
              deadline_s: float | None) -> dict:
    rec = plan.rec
    suites = {}
    for s, items in plan.suites:
        mine = [r for r in rows if r["suite"] == s.name]
        ran = [r for r in mine if r.get("passed") is not None]
        passed = sum(1 for r in ran if r["passed"])
        lo, hi = store.wilson(passed, len(ran))
        # Weighted: a project suite's items count by their weight (default 1).
        w_all = sum(r.get("weight", 1) for r in ran)
        w_ok = sum(r.get("weight", 1) for r in ran if r["passed"])
        suites[s.name] = {"version": s.version, "items": len(mine), "ran": len(ran),
                          "passed": passed, "score": round(w_ok / w_all, 4) if w_all else None,
                          "ci": [round(lo, 3), round(hi, 3)],
                          "critical_failed": [r["id"] for r in ran
                                              if r.get("critical") and not r["passed"]]}
        if plan.kind == DECIDE:
            # how far the probabilities can be trusted, beside how often it's right
            suites[s.name].update(decisions.metrics(ran))
    scored = [v["score"] for v in suites.values() if v["score"] is not None]
    timed = [r for r in rows if r.get("seconds") is not None]
    decode = [r["decode_tps"] for r in timed if r.get("decode_tps") and
              (r.get("completion_tokens") or 0) >= 32]
    ttft = [r["ttft"] for r in timed if r.get("ttft") is not None]
    busy = sum(r["seconds"] for r in timed)
    n_pass = sum(1 for r in rows if r.get("passed"))
    finished = time.time()
    return {
        "id": run_id, "name": rec.name, "node": node, "tier": plan.tier,
        "started": round(started, 1), "finished": round(finished, 1),
        "seconds": round(finished - started, 1), "deadline_s": deadline_s,
        "not_run": sum(1 for r in rows if r.get("passed") is None),
        "fingerprint": store.fingerprint(rec, _engine(rec), node, _gpus()),
        "labels": plan.labels, "context": plan.context, "thinking": plan.thinking,
        "skipped": plan.skipped, "suites": suites, "kind": plan.kind, "held": plan.hold,
        **({"calibration": {"name": plan.calibration.get("name"),
                            "left_out": plan.left_out}} if plan.calibration else {}),
        "score": round(statistics.mean(scored), 4) if scored else None,
        "speed": {
            "decode_tps": round(statistics.median(decode), 1) if decode else None,
            "ttft_s": round(statistics.median(ttft), 2) if ttft else None,
            "seconds_per_item": round(busy / len(timed), 2) if timed else None,
            "tokens_per_item": round(statistics.mean(r.get("completion_tokens") or 0
                                                     for r in timed), 1) if timed else None,
            "seconds_per_pass": round(busy / n_pass, 2) if n_pass else None,
        },
    }
