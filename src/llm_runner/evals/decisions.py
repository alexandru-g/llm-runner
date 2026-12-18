"""Decision suites: labelled records sent to a decision endpoint (/v1/systemone).

An item is a record (``state``), its ``questions`` (the suite's shared ones,
plus or instead of the item's own) and the right ``answers``: the label for a
choice, true or false for a noul, the level's index or text for a score; the
same records `llmctl decide calibrate` fits on. Each labelled question is
one scored row: right when the top answer is the right one (noul: P(true) on
the right side of 0.5). The rows also keep the probability given to the right
answer, so a suite reports log loss, Brier score and calibration error (ECE)
beside its accuracy.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from typing import Any


class ItemError(ValueError):
    pass


def options(q: dict) -> list:
    """A question's answer keys, in order (noul: true, false)."""
    t, crit = q.get("type"), q.get("criteria")
    if t == "noul":
        return [True, False]
    if t == "score":
        if not isinstance(crit, list) or len(crit) < 2:
            raise ItemError("a score question needs criteria: a list of levels, lowest first")
        return list(range(len(crit)))
    if t == "choice":
        if isinstance(crit, dict) and len(crit) >= 2:
            return [str(k) for k in crit]
        if isinstance(crit, list) and len(crit) >= 2:
            return [str(k) for k in crit]
        raise ItemError("a choice question needs criteria: {label: description} or [label, ...]")
    raise ItemError(f"unknown question type {t!r} (choice, score or noul)")


def truth_index(q: dict, value: Any) -> int:
    """The right answer as the index of its option."""
    t = q.get("type")
    if t == "noul":
        if not isinstance(value, bool):
            raise ItemError(f"a noul answer is true or false, got {value!r}")
        return 0 if value else 1
    keys = options(q)
    if t == "score":
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(keys):
            return value
        if value in q["criteria"]:
            return q["criteria"].index(value)
        raise ItemError(f"a score answer is a level index 0..{len(keys) - 1} or a level's "
                        f"text, got {value!r}")
    if str(value) in keys:
        return keys.index(str(value))
    raise ItemError(f"{value!r} is not one of its labels")


def item(it: dict, shared: dict, name: str, n: int) -> dict:
    """A suite item in the runner's form; raises ItemError."""
    if not isinstance(it, dict) or "state" not in it or not isinstance(it.get("answers"), dict):
        raise ItemError(f"item {n}: needs state and answers")
    questions = {**shared, **(it.get("questions") or {})}
    if not questions:
        raise ItemError(f"item {n}: no questions (the suite's or its own)")
    iid = str(it.get("id") or f"{name}-{n:02d}")
    truth = {}
    for qid, value in it["answers"].items():
        if qid not in questions:
            raise ItemError(f"{iid}: an answer for {qid!r}, which isn't a question")
        try:
            truth[qid] = truth_index(questions[qid], value)
        except ItemError as e:
            raise ItemError(f"{iid}: {qid}: {e}") from None
    if not truth:
        raise ItemError(f"{iid}: no answers")
    return {"id": iid, "source": name, "kind": "decide",
            "light": bool(it.get("light") or it.get("tier") == "light"),
            "weight": it.get("weight", 1), "critical": bool(it.get("critical")),
            "state": it["state"], "questions": questions, "truth": truth}


def state_hash(state: Any) -> str:
    """How a calibration file names the records it was fitted on."""
    blob = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- asking --

class DecisionFail(Exception):
    pass


def ask(url: str, it: dict, timeout: float, calibration: dict | None = None) -> dict:
    """One request to a decision endpoint: its reply and how long it took."""
    body: dict = {"state": it["state"], "questions": it["questions"]}
    if calibration is not None:
        body["calibration"] = calibration
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                                 method="POST", headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read()).get("error") or {}
        except ValueError:
            err = {}
        raise DecisionFail(f"{e.code} {err.get('code') or ''}: "
                           f"{err.get('message') or e.reason}"[:300]) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise DecisionFail(str(e)[:300]) from None
    return {"reply": out, "seconds": time.perf_counter() - start}


def _probs(q: dict, a: dict) -> list[float]:
    if q["type"] == "noul":
        p = float(a.get("noul", 0.5))
        return [p, 1.0 - p]
    probs = a.get("probabilities") or {}
    return [float(probs.get(str(k), 0.0)) for k in options(q)]


def score(it: dict, reply: dict, seconds: float) -> list[dict]:
    """The item's rows, one per labelled question. ``seconds`` is shared out
    over them, so a suite's seconds per row is the time per question."""
    answers = reply.get("answers") or {}
    per = seconds / len(it["truth"])
    rows = []
    for qid, right in it["truth"].items():
        q = it["questions"][qid]
        a = answers.get(qid)
        row = {"id": f"{it['id']}/{qid}", "question": qid, "seconds": per}
        if not isinstance(a, dict):
            rows.append({**row, "passed": False, "reason": "no answer"})
            continue
        p = _probs(q, a)
        top = max(range(len(p)), key=p.__getitem__)
        keys = options(q)
        ok = top == right
        rows.append({**row, "passed": ok,
                     "reason": None if ok else f"answered {keys[top]!r} ({p[top]:.2f}), "
                                               f"right is {keys[right]!r} ({p[right]:.2f})",
                     "p_right": p[right], "p_top": p[top],
                     "brier": sum((v - (1.0 if i == right else 0.0)) ** 2
                                  for i, v in enumerate(p)),
                     "calibrated": a.get("calibrated"),
                     "answer": json.dumps({k: v for k, v in a.items() if k != "debug"})[:600]})
    return rows


def metrics(rows: list[dict]) -> dict:
    """``log_loss`` (mean, natural log), ``brier`` and ``ece`` (expected
    calibration error of the top probability, 10 bins) over answered rows."""
    done = [r for r in rows if r.get("p_right") is not None]
    if not done:
        return {}
    n = len(done)
    bins = [[0, 0.0, 0] for _ in range(10)]
    for r in done:
        b = bins[min(int(r["p_top"] * 10), 9)]
        b[0] += 1
        b[1] += r["p_top"]
        b[2] += bool(r["passed"])
    return {"log_loss": round(sum(-math.log(max(r["p_right"], 1e-15)) for r in done) / n, 4),
            "brier": round(sum(r["brier"] for r in done) / n, 4),
            "ece": round(sum(abs(c - k_right) for k, c, k_right in bins if k) / n, 4)}
