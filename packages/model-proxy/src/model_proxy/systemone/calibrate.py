"""``systemone-proxy calibrate``: fit a calibration from labelled examples.

Runs every example on each decision model the target reaches (through an
llmctl gateway: every copy of a label, group or model, once per distinct
model key; or one decision endpoint directly), fits a correction per model
and question (:mod:`calibration`) and writes the calibration file a client
sends back with its requests. An existing file is updated: the models run
now replace their entries, the others are kept.

Examples are JSON Lines, one record per line::

    {"state": {...}, "questions": {...}, "answers": {"type": "contract", "urgent": true}}

``questions`` may be left out of a line when ``--questions FILE`` gives
them. An answer is the right label for a choice, true or false for a noul,
and the level's index (or its text) for a score. A question with no answer
on a line is still asked, but that line doesn't count for it.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_proxy.core.errors import ApiError
from model_proxy.systemone import calibration as cal
from model_proxy.systemone.questions import Limits, Question, parse_question

_ANY = Limits(max_questions=1 << 30, max_choice=1 << 30, max_score=1 << 30)


def _log(msg: str) -> None:
    print(f"calibrate: {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------ examples --

@dataclass
class Example:
    state: Any
    questions: dict                      # as sent
    truth: dict[str, int]                # qid → the right option's index
    parsed: dict[str, Question] = field(default_factory=dict)


def state_hash(state: Any) -> str:
    """A record's name in a calibration's ``examples`` (llmctl's eval uses
    the same)."""
    import hashlib
    blob = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def truth_index(q: Question, value: Any) -> int:
    """An example's answer as the index of the right option."""
    if q.type == "noul":
        if not isinstance(value, bool):
            raise ValueError(f"{q.qid}: a noul answer is true or false, got {value!r}")
        return 0 if value else 1
    if q.type == "score":
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(q.keys):
            return value
        texts = [o.desc for o in q.options]
        if value in texts:
            return texts.index(value)
        raise ValueError(f"{q.qid}: a score answer is a level index 0..{len(q.keys) - 1} "
                         f"or a level's text, got {value!r}")
    if value in q.keys:
        return q.keys.index(value)
    raise ValueError(f"{q.qid}: {value!r} is not one of its labels")


def load_examples(path: Path, questions: dict | None) -> list[Example]:
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            qs = rec.get("questions", questions)
            if not isinstance(qs, dict) or not qs:
                raise ValueError("no questions (on the line or from --questions)")
            if "state" not in rec:
                raise ValueError("no state")
            answers = rec.get("answers") or {}
            if not isinstance(answers, dict):
                raise ValueError("answers must be an object {question id: answer}")
            parsed = {str(k): parse_question(str(k), v, _ANY) for k, v in qs.items()}
            unknown = set(answers) - set(parsed)
            if unknown:
                raise ValueError(f"answers for unknown questions: {', '.join(sorted(unknown))}")
            truth = {k: truth_index(parsed[k], v) for k, v in answers.items()}
        except (ValueError, ApiError) as e:
            msg = e.message if isinstance(e, ApiError) else str(e)
            raise SystemExit(f"{path}:{n}: {msg}") from None
        out.append(Example(rec["state"], qs, truth, parsed))
    if not out:
        raise SystemExit(f"{path}: no examples")
    return out


# ----------------------------------------------------------- endpoints --

class Client:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str) -> Any:
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return json.loads(r.read())

    def decide(self, body: dict) -> dict:
        """POST /v1/systemone; an error reply raises ApiError, a lost
        connection is retried twice."""
        data = json.dumps(body, ensure_ascii=False).encode()
        for attempt in range(3):
            req = urllib.request.Request(self.url + "/v1/systemone", data=data, method="POST",
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                try:
                    err = json.loads(e.read()).get("error") or {}
                except ValueError:
                    err = {}
                raise ApiError(e.code, str(err.get("code") or "error"),
                               str(err.get("message") or e.reason)) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == 2:
                    raise ApiError(502, "unreachable", str(e)) from None
                time.sleep(2 * (attempt + 1))
        raise AssertionError("unreachable")


def endpoints(client: Client, target: str | None) -> list[str | None]:
    """The ``model`` values that pin each copy the target reaches
    (``id@node``), or ``[None]`` for a decision endpoint called directly."""
    listing = client.get("/v1/models")
    top = listing.get("llmctl")
    if not isinstance(top, dict):                       # one systemone-proxy
        return [None]
    data = [m for m in listing.get("data") or []
            if (m.get("llmctl") or {}).get("api") == "systemone"]
    by_id = {m["id"]: m for m in data}
    if not target:
        names = list(by_id)
    else:
        name, _, node = target.partition("@")
        if node:
            return [target]
        if name in by_id:
            names = [name]
        else:
            entry = (top.get("labels") or {}).get(name) or (top.get("groups") or {}).get(name)
            if isinstance(entry, dict) and entry.get("api") != "systemone":
                entry = (entry.get("by_api") or {}).get("systemone")
            names = list((entry or {}).get("models") or [])
            if not names:
                names = [i for i in by_id if i.startswith(name)]
    if not names:
        raise SystemExit(f"no decision endpoint matches {target!r}; running: "
                         + (", ".join(sorted(by_id)) or "none"))
    out = []
    for i in names:
        nodes = (by_id.get(i, {}).get("llmctl") or {}).get("nodes") or []
        out += [f"{i}@{n['node']}" for n in nodes if n.get("node")] or [i]
    return out


# ------------------------------------------------------------------ run --

@dataclass
class Observed:
    """One model's answers to one question, over the examples."""
    qid: str
    qtype: str
    raws: list[list[float]] = field(default_factory=list)
    vendor: list[list[float]] = field(default_factory=list)
    truth: list[int] = field(default_factory=list)


def _vendor_probs(q: Question, a: dict) -> list[float]:
    if q.type == "noul":
        return [float(a["noul"]), 1.0 - float(a["noul"])]
    probs = a.get("probabilities") or {}
    return [float(probs.get(k, 0.0)) for k in q.keys]


def run_model(client: Client, pin: str | None, examples: list[Example],
              concurrency: int = 1) -> tuple[str, str, dict[str, Observed], int]:
    """Every example on one copy: its model key, profile id, what it said
    per question fingerprint, and how many examples failed."""
    def ask(ex: Example) -> dict:
        body = {"state": ex.state, "questions": ex.questions, "debug": True}
        if pin:
            body["model"] = pin
        return client.decide(body)

    first = ask(examples[0])                       # fails fast on limits, images, ...
    key, model = first.get("model_key") or "", first.get("model") or ""
    if not key:
        raise ApiError(500, "no_model_key", "the endpoint reports no model_key: its "
                       "systemone-proxy predates calibration; upgrade it")
    seen: dict[str, Observed] = {}
    failed = 0

    def record(ex: Example, out: dict) -> None:
        for qid, truth in ex.truth.items():
            q = ex.parsed[qid]
            a = (out.get("answers") or {}).get(qid) or {}
            raw = (a.get("debug") or {}).get("raw")
            if not raw:
                continue
            o = seen.setdefault(cal.question_fingerprint(q), Observed(qid, q.type))
            o.raws.append([float(v) for v in raw])
            o.vendor.append(_vendor_probs(q, a))
            o.truth.append(truth)

    record(examples[0], first)
    done = 1
    with ThreadPoolExecutor(max(1, concurrency)) as pool:
        futures = [(ex, pool.submit(ask, ex)) for ex in examples[1:]]
        for ex, fut in futures:
            try:
                record(ex, fut.result())
            except ApiError as e:
                failed += 1
                _log(f"{pin or model}: an example failed ({e.code}: {e.message})")
            done += 1
            if done % 10 == 0 or done == len(examples):
                _log(f"{pin or model}: {done}/{len(examples)}")
    return key, model, seen, failed


def fit_model(model: str, seen: dict[str, Observed], today: str) -> tuple[dict, list[str]]:
    """A model's calibration entry, and notes for the report."""
    questions, notes = {}, []
    for fp, o in seen.items():
        n = len(o.truth)
        if n < cal.MIN_EXAMPLES:
            notes.append(f"{o.qid}: {n} labelled examples, fewer than {cal.MIN_EXAMPLES}; "
                         "not calibrated")
            continue
        params = cal.fit(o.qtype, o.raws, o.truth)
        before = cal.metrics(o.qtype, o.vendor, o.truth)
        after = cal.metrics(o.qtype, cal.cross_validated(o.qtype, o.raws, o.truth), o.truth)
        questions[fp] = {"question": o.qid, "type": o.qtype, **params, "n": n,
                         "fitted": today, "before": _round(before), "after": _round(after)}
        if n < cal.FEW_EXAMPLES:
            notes.append(f"{o.qid}: only {n} labelled examples; the fit is rough")
    return {"model": model, "questions": questions}, notes


def _round(m: dict) -> dict:
    return {k: round(v, 4) for k, v in m.items()}


def report(models: dict[str, dict]) -> str:
    rows = [("model", "question", "n", "fit", "accuracy", "ece", "log loss")]
    for key, entry in models.items():
        for q in entry["questions"].values():
            b, a = q["before"], q["after"]
            fit_ = f"t={q['t']:.3g}" if q["method"] == "temperature" else \
                f"a={q['a']:.3g} b={q['b']:.3g}"
            rows.append((key, q["question"], str(q["n"]), fit_, f"{a['accuracy']:.1%}",
                         f"{b['ece']:.3f} → {a['ece']:.3f}",
                         f"{b['log_loss']:.3f} → {a['log_loss']:.3f}"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def calibrate(url: str, target: str | None, examples: list[Example], out: Path,
              name: str | None = None, concurrency: int = 1) -> dict:
    client = Client(url)
    pins = endpoints(client, target)
    existing = json.loads(out.read_text()) if out.exists() else None
    if existing is not None:
        try:
            cal.check(existing)
        except ApiError:
            raise SystemExit(f"{out} exists and isn't a calibration file; not overwriting it")
    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    result = existing or {"format": cal.FORMAT, "name": name or out.stem.split(".")[0],
                          "created": now.isoformat(timespec="seconds"), "models": {}}
    if name:
        result["name"] = name
    fresh: dict[str, dict] = {}
    for pin in pins:
        _log(f"{pin or url}: {len(examples)} examples")
        try:
            key, model, seen, failed = run_model(client, pin, examples, concurrency)
        except ApiError as e:
            _log(f"{pin or url}: skipped ({e.code}: {e.message})")
            continue
        if key in fresh:
            _log(f"{pin}: the same weights as one already run ({key}); its entry stands")
            continue
        if failed:
            _log(f"{pin}: {failed} examples failed and are left out")
        entry, notes = fit_model(model, seen, today)
        for note in notes:
            _log(f"{key}: {note}")
        fresh[key] = entry
    if not fresh:
        raise SystemExit("no model could be calibrated")
    result["models"].update(fresh)
    # the records it was fitted on (hashes of their states): `llmctl eval
    # --calibration` leaves them out, so the scores aren't flattered
    result["examples"] = sorted(set(result.get("examples") or ())
                                | {state_hash(ex.state) for ex in examples})
    result["updated"] = now.isoformat(timespec="seconds")
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(report(fresh))
    print(f"\nwrote {out} ({len(result['models'])} models)")
    return result
