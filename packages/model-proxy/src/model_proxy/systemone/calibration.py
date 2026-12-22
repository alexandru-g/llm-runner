"""Calibration: a client's own correction of a model's probabilities.

A client runs labelled examples through every decision model it may reach
(``systemone-proxy calibrate``) and keeps the result, a small JSON file. Sent
back with a request as ``calibration``, it replaces the vendor's temperature
(and any yes/no floor) with a correction fitted on the client's data, so a
probability means the same on every model: 0.8 is right about 80% of the time
on data like the examples.

The file::

    {"format": "systemone-calibration/1", "name": "doc-types", "created": "...",
     "models": {"<model_key>": {"model": "<profile id>", "questions": {
         "<question fingerprint>": {"question": "<id>", "type": "choice",
                                    "method": "temperature", "t": 1.7,
                                    "n": 300, "before": {...}, "after": {...}}}}}}

Each answer's raw scores (``raw``) are the model's log-probabilities over the
offered labels at temperature 1, before any vendor arithmetic: one per option
for choice and score, ``[log P(true), log P(false)]`` for noul.

* choice, score: temperature scaling, ``p = softmax(raw / t)``.
* noul: Platt scaling, ``p = sigmoid(a · (raw[0] - raw[1]) + b)``.

Standard library only, like the rest of the proxy.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from model_proxy.core.errors import invalid
from model_proxy.systemone.questions import Question
from model_proxy.systemone.readout import argmax, expected_index

FORMAT = "systemone-calibration/1"
MIN_EXAMPLES = 20          # below this a question is not fitted
FEW_EXAMPLES = 100         # below this the report says the fit is rough
FOLDS = 5


# ------------------------------------------------------------ identity --

def question_fingerprint(q: Question) -> str:
    """What a calibration is fitted to: the question's type, instructions and
    options. A choice's ``[label, ...]`` and ``{label: null, ...}`` are the
    same question."""
    crit = q.raw.get("criteria")
    if q.type == "choice" and isinstance(crit, list):
        crit = {str(k): None for k in crit}
    blob = json.dumps({"type": q.type, "instructions": q.instructions, "criteria": crit},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def model_key(model_id: str, mode: str, meta: dict | None, fingerprint: str | None = None) -> str:
    """Which weights a calibration belongs to: the profile, how it is served
    (``profile`` or ``native``), llama-server's quant type and size, and the
    GGUF's fingerprint, so another quant or another version of the same model
    needs its own entry. Without the fingerprint (a file the proxy can't
    read, or a key made before 1.50) versions of one quant look the same."""
    meta = meta or {}
    ftype = str(meta.get("ftype") or "unknown")
    size = meta.get("size")
    return (f"{model_id}/{mode}/{ftype}" + (f"/{size}" if isinstance(size, int) else "")
            + (f"/{fingerprint}" if fingerprint else ""))


def no_entry(models: dict, key: str) -> str:
    """Why a calibration doesn't cover this model, for a warning or a 422."""
    why = f"has no entry for this model ({key})"
    kind = key.split("/")[:3]                    # profile, mode, quant
    near = [k for k in models if k.split("/")[:3] == kind]
    if near:
        why += (f"; it was fitted on another version of it, or before the key told versions "
                f"apart ({', '.join(near)}): run `calibrate` again")
    return why


# ----------------------------------------------------------- arithmetic --

def log_softmax(v: list[float]) -> list[float]:
    m = max(v)
    s = math.log(sum(math.exp(x - m) for x in v)) + m
    return [x - s for x in v]


def _softmax(v: list[float]) -> list[float]:
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def probabilities(qtype: str, raw: list[float], params: dict) -> list[float]:
    """The calibrated distribution: over the options for choice and score,
    ``[P(true), P(false)]`` for noul."""
    if qtype == "noul":
        p = _sigmoid(params["a"] * (raw[0] - raw[1]) + params["b"])
        return [p, 1.0 - p]
    t = max(float(params["t"]), 1e-3)
    return _softmax([x / t for x in raw])


# ---------------------------------------------------------------- apply --

def check(cal: Any) -> dict:
    """A request's ``calibration`` field, or a 422."""
    if not isinstance(cal, dict) or cal.get("format") != FORMAT:
        raise invalid(f"calibration must be a calibration file (\"format\": \"{FORMAT}\"), "
                      "as `systemone-proxy calibrate` writes it")
    if not isinstance(cal.get("models"), dict):
        raise invalid("calibration.models must be an object")
    return cal


def require(body: Any, key: str, questions: tuple[Question, ...]) -> None:
    """A request's ``calibration`` checked before any work: a 422 for a bad
    one, and for ``calibration_required`` when this model or one of the
    questions has no entry."""
    c = body.get("calibration") if isinstance(body, dict) else None
    if c is None:
        if isinstance(body, dict) and body.get("calibration_required") is True:
            raise invalid("calibration_required, but the request has no calibration")
        return
    check(c)
    if body.get("calibration_required") is not True:
        return
    entry = c["models"].get(key)
    fitted = entry.get("questions") if isinstance(entry, dict) else None
    if not isinstance(fitted, dict):
        raise invalid(f"calibration_required, but the calibration {no_entry(c['models'], key)}")
    missing = [q.qid for q in questions
               if (fitted.get(question_fingerprint(q)) or {}).get("type") != q.type]
    if missing:
        raise invalid(f"calibration_required, but these questions aren't calibrated (or "
                      f"changed since): {', '.join(missing)}")


def apply(cal: dict, key: str, questions: tuple[Question, ...], raws: dict[str, list[float]],
          answers: dict[str, dict]) -> tuple[dict, list[dict]]:
    """Replace each covered answer by its calibrated one (in place). Returns
    the response's ``calibration`` summary and the warnings."""
    name = cal.get("name")
    entry = cal["models"].get(key)
    summary = {"name": name, "model_key": key, "applied": 0}
    if not isinstance(entry, dict) or not isinstance(entry.get("questions"), dict):
        for a in answers.values():
            a["calibrated"] = False
        return summary, [{"code": "uncalibrated", "message":
                          f"the calibration {name!r} {no_entry(cal['models'], key)}; "
                          "the answers carry the vendor's probabilities"}]
    fitted = entry["questions"]
    known_ids = {v.get("question") for v in fitted.values() if isinstance(v, dict)}
    warnings = []
    for q in questions:
        params = fitted.get(question_fingerprint(q))
        if not isinstance(params, dict) or params.get("type") != q.type:
            answers[q.qid]["calibrated"] = False
            stale = q.qid in known_ids
            warnings.append({"code": "calibration_stale" if stale else "uncalibrated",
                             "question": q.qid, "message":
                             f"question {q.qid!r} changed since the calibration was made"
                             if stale else f"the calibration has no entry for question {q.qid!r}"})
            continue
        answers[q.qid] = calibrated_answer(q, raws[q.qid], params, answers[q.qid])
        summary["applied"] += 1
    return summary, warnings


def calibrated_answer(q: Question, raw: list[float], params: dict, vendor: dict) -> dict:
    """The vendor's answer with calibrated numbers. Confidence is the same
    formula for every model: the top probability (max(p, 1 - p) for noul)."""
    p = probabilities(q.type, raw, params)
    out = dict(vendor)
    if q.type == "noul":
        out["noul"], out["confidence"] = p[0], max(p[0], p[1])
        if "threshold" in out:
            out["decision"] = bool(p[0] >= out["threshold"])
    else:
        keys = q.keys
        out["probabilities"] = dict(zip(keys, p))
        out["confidence"] = max(p)
        if q.type == "choice":
            out["choice"] = keys[argmax(p)]
        else:
            out["score"] = expected_index(p)
    out["calibrated"] = True
    if "debug" in out:                       # keep it last
        out["debug"] = out.pop("debug")
    return out


# ------------------------------------------------------------------ fit --

def fit(qtype: str, raws: list[list[float]], truth: list[int]) -> dict:
    """``truth[i]`` is the right option's index (noul: 0 for true, 1 for false)."""
    if qtype == "noul":
        a, b = _platt([r[0] - r[1] for r in raws], [t == 0 for t in truth])
        return {"method": "platt", "a": a, "b": b}
    return {"method": "temperature", "t": 1.0 / _best_beta(raws, truth)}


def _nll_beta(beta: float, raws: list[list[float]], truth: list[int], eps: float) -> float:
    """Log loss against smoothed targets: the right option 1 - eps, the
    others eps shared."""
    total = 0.0
    for r, y in zip(raws, truth):
        z = [beta * x for x in r]
        m = max(z)
        lse = math.log(sum(math.exp(v - m) for v in z)) + m
        k = len(z)
        if k < 2:
            continue
        rest = eps / (k - 1)
        total -= sum(((1.0 - eps) if i == y else rest) * (v - lse) for i, v in enumerate(z))
    return total


def _best_beta(raws: list[list[float]], truth: list[int]) -> float:
    """The inverse temperature that minimises the log loss. The loss is convex
    in beta, so a golden-section search over log beta finds it. The targets
    are smoothed as Platt's are (eps = 1 / (n + 2)), so a set the model gets
    all right doesn't push it to certainty."""
    eps = 1.0 / (len(truth) + 2)
    lo, hi = math.log(1e-2), math.log(1e2)
    g = (math.sqrt(5) - 1) / 2
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = _nll_beta(math.exp(c), raws, truth, eps), _nll_beta(math.exp(d), raws, truth, eps)
    for _ in range(80):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = _nll_beta(math.exp(c), raws, truth, eps)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = _nll_beta(math.exp(d), raws, truth, eps)
    return math.exp((lo + hi) / 2)


def _platt(z: list[float], y: list[bool]) -> tuple[float, float]:
    """Platt scaling with his smoothed targets (so a separable set doesn't
    run off to infinity): Newton's method with a backtracking line search."""
    pos = sum(y)
    neg = len(y) - pos
    hi, lo = (pos + 1) / (pos + 2), 1 / (neg + 2)
    t = [hi if v else lo for v in y]

    def loss(a: float, b: float) -> float:
        s = 0.0
        for zi, ti in zip(z, t):
            f = a * zi + b
            # log(1 + e^f) - t·f, written to stay finite
            s += (f if f > 0 else 0.0) + math.log1p(math.exp(-abs(f))) - ti * f
        return s

    a, b = 1.0, math.log((pos + 1) / (neg + 1))
    cur = loss(a, b)
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for zi, ti in zip(z, t):
            p = _sigmoid(a * zi + b)
            d, w = p - ti, max(p * (1 - p), 1e-12)
            ga += d * zi
            gb += d
            haa += w * zi * zi
            hab += w * zi
            hbb += w
        haa += 1e-9
        hbb += 1e-9
        det = haa * hbb - hab * hab
        if det <= 0:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step = 1.0
        while step > 1e-8:
            na, nb = a - step * da, b - step * db
            new = loss(na, nb)
            if new <= cur:
                break
            step /= 2
        else:
            break
        if abs(cur - new) < 1e-10:
            a, b, cur = na, nb, new
            break
        a, b, cur = na, nb, new
    return a, b


# -------------------------------------------------------------- metrics --

def metrics(qtype: str, probs: list[list[float]], truth: list[int]) -> dict:
    """How good a set of answers is: ``accuracy`` (the top option is right;
    noul: P(true) ≥ 0.5 matches), ``log_loss`` (mean, natural log), ``brier``
    (mean squared error over the options) and ``ece`` (expected calibration
    error of the top probability, 10 bins)."""
    n = len(truth)
    if not n:
        return {}
    right, nll, brier = 0, 0.0, 0.0
    bins = [[0, 0.0, 0] for _ in range(10)]      # count, confidence sum, right
    for p, y in zip(probs, truth):
        top = argmax(p)
        ok = top == y
        right += ok
        nll -= math.log(max(p[y], 1e-15))
        brier += sum((v - (1.0 if i == y else 0.0)) ** 2 for i, v in enumerate(p))
        b = bins[min(int(p[top] * 10), 9)]
        b[0] += 1
        b[1] += p[top]
        b[2] += ok
    ece = sum(abs(c / k - r / k) * k for k, c, r in bins if k) / n
    return {"accuracy": right / n, "log_loss": nll / n, "brier": brier / n, "ece": ece}


def cross_validated(qtype: str, raws: list[list[float]], truth: list[int],
                    folds: int = FOLDS) -> list[list[float]]:
    """Each example's calibrated probabilities from a fit that didn't see it,
    so the report's "after" numbers aren't flattered by the fit."""
    n = len(truth)
    folds = max(2, min(folds, n))
    out: list[list[float]] = [[] for _ in range(n)]
    for k in range(folds):
        held = [i for i in range(n) if i % folds == k]
        train = [i for i in range(n) if i % folds != k]
        params = fit(qtype, [raws[i] for i in train], [truth[i] for i in train])
        for i in held:
            out[i] = probabilities(qtype, raws[i], params)
    return out
