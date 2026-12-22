"""Calibration: fitting from labelled examples, and applying a fit to answers."""
from __future__ import annotations

import json
import math
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import FakeBackend
from model_proxy.core import gguf
from model_proxy.core.errors import ApiError
from model_proxy.systemone import calibrate as calibrate_cmd
from model_proxy.systemone import calibration as cal
from model_proxy.systemone import profiles
from model_proxy.systemone.profiles.base import Built, Profile, Row
from model_proxy.systemone.questions import Limits, parse_question
from model_proxy.systemone.readout import softmax_t
from model_proxy.systemone.service import DecisionService

ANY = Limits(max_questions=99, max_choice=99, max_score=99)
CHOICE = {"type": "choice", "instructions": "Which kind?", "criteria": {"a": "A", "b": "B", "c": None}}
NOUL = {"type": "noul", "instructions": "It is urgent.", "threshold": 0.7}
SCORE = {"type": "score", "instructions": "How bad?", "criteria": ["fine", "meh", "bad"]}


def q(qid, spec):
    return parse_question(qid, spec, ANY)


# ------------------------------------------------------------------ fit --

def _sample(p, rng):
    r, acc = rng.random(), 0.0
    for i, v in enumerate(p):
        acc += v
        if r < acc:
            return i
    return len(p) - 1


def test_temperature_fit_recovers_the_true_temperature():
    rng = random.Random(1)
    raws, truth = [], []
    for _ in range(3000):
        z = cal.log_softmax([rng.gauss(0, 3) for _ in range(4)])
        raws.append(z)
        truth.append(_sample(softmax_t(z, 2.5), rng))       # the model is overconfident
    params = cal.fit("choice", raws, truth)
    assert params["method"] == "temperature" and params["t"] == pytest.approx(2.5, rel=0.1)
    before = cal.metrics("choice", [softmax_t(z, 1.0) for z in raws], truth)
    after = cal.metrics("choice", cal.cross_validated("choice", raws, truth), truth)
    assert after["ece"] < before["ece"] / 3 and after["log_loss"] < before["log_loss"]
    assert after["accuracy"] == pytest.approx(before["accuracy"])    # same ranking


def test_platt_fit_recovers_slope_and_bias():
    rng = random.Random(2)
    raws, truth = [], []
    for _ in range(4000):
        d = rng.gauss(0, 2.5)
        raws.append(cal.log_softmax([d, 0.0]))
        p = 1 / (1 + math.exp(-(0.5 * d - 0.8)))
        truth.append(0 if rng.random() < p else 1)
    params = cal.fit("noul", raws, truth)
    assert params["method"] == "platt"
    assert params["a"] == pytest.approx(0.5, abs=0.07) and params["b"] == pytest.approx(-0.8, abs=0.12)


def test_temperature_on_a_set_all_right_stays_finite():
    raws = [cal.log_softmax([0.0, -2.0, -3.0]), cal.log_softmax([-1.0, 0.0, -4.0])] * 20
    t = cal.fit("choice", raws, [0, 1] * 20)["t"]
    p = softmax_t(raws[0], t)[0]
    assert 0.9 < p < 0.995          # sharper than the model, but not certain


def test_platt_on_a_separable_set_stays_finite():
    raws = [cal.log_softmax([d, 0.0]) for d in (-3, -2, -1, 1, 2, 3)]
    p = cal.fit("noul", raws, [1, 1, 1, 0, 0, 0])
    assert math.isfinite(p["a"]) and math.isfinite(p["b"]) and p["a"] > 0


def test_metrics():
    m = cal.metrics("choice", [[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]], [0, 1, 1])
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["log_loss"] == pytest.approx(-(math.log(0.9) + math.log(0.4) + math.log(0.8)) / 3)
    assert m["brier"] == pytest.approx((0.02 + 0.72 + 0.08) / 3)
    assert m["ece"] == pytest.approx((0.1 + 0.6 + 0.2) / 3)       # each in its own bin


# ------------------------------------------------------------- identity --

def test_question_fingerprint():
    a = q("x", {"type": "choice", "instructions": "Which?", "criteria": ["a", "b"]})
    b = q("y", {"type": "choice", "instructions": "Which?", "criteria": {"a": None, "b": None}})
    c = q("x", {"type": "choice", "instructions": "Which one?", "criteria": ["a", "b"]})
    assert cal.question_fingerprint(a) == cal.question_fingerprint(b)    # the id doesn't count
    assert cal.question_fingerprint(a) != cal.question_fingerprint(c)
    t = q("t", {**NOUL, "threshold": 0.2})
    assert cal.question_fingerprint(t) == cal.question_fingerprint(q("t", NOUL))


def test_model_key():
    assert cal.model_key("h2o-lightning-4b", "native", {"ftype": "Q8_0", "size": 4471435264}) == \
        "h2o-lightning-4b/native/Q8_0/4471435264"
    assert cal.model_key("quyet", "profile", {}) == "quyet/profile/unknown"
    assert cal.model_key("h2o", "native", {"ftype": "Q8_0", "size": 1}, "ab12") == \
        "h2o/native/Q8_0/1/ab12"


def test_two_versions_of_one_quant_have_different_fingerprints(tmp_path):
    """v1.4.1 and v2.0 of a model: the same name, quant and size."""
    size = (32 << 20) + 512 * (64 << 10) * 2             # past the head: sampled
    old, new, copy = tmp_path / "a" / "m.gguf", tmp_path / "b" / "m.gguf", tmp_path / "c.gguf"
    for p, fill in ((old, b"\1"), (new, b"\2"), (copy, b"\1")):
        p.parent.mkdir(exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"GGUF" + bytes((32 << 20) - 4))     # the same metadata
            f.write(fill * (size - (32 << 20)))
    assert gguf.fingerprint(old) == gguf.fingerprint(copy) != gguf.fingerprint(new)
    with open(copy, "r+b") as f:                         # the template changed, not the weights
        f.seek(1000)
        f.write(b"x")
    assert gguf.fingerprint(old) != gguf.fingerprint(copy)
    assert gguf.fingerprint(tmp_path / "gone.gguf") is None


def test_a_split_gguf_is_fingerprinted_whole(tmp_path):
    parts = [tmp_path / f"m-0000{i}-of-00002.gguf" for i in (1, 2)]
    for p in parts:
        p.write_bytes(b"GGUF" + bytes(100))
    before = gguf.fingerprint(parts[0])
    parts[1].write_bytes(b"GGUF" + bytes(99) + b"x")
    assert before != gguf.fingerprint(parts[0])
    parts[1].unlink()
    assert gguf.fingerprint(parts[0]) is None


@pytest.mark.parametrize("old", ["tiny/profile/Q8_0/1", "tiny/profile/Q8_0/1/aaaa"])
def test_a_calibration_of_another_version_is_not_applied(old):
    svc = _svc()
    svc.model_key = "tiny/profile/Q8_0/1/bbbb"
    out = svc.decide({**BODY, "calibration": _file(key=old)})
    assert out["calibration"]["applied"] == 0 and out["answers"]["c"]["calibrated"] is False
    [w] = out["warnings"]
    assert w["code"] == "uncalibrated" and "another version" in w["message"] and old in w["message"]
    with pytest.raises(ApiError, match="another version"):
        svc.decide({**BODY, "calibration": _file(key=old), "calibration_required": True})


def test_serving_puts_the_fingerprint_in_the_key(tmp_path, monkeypatch, capsys):
    import types
    from model_proxy.core import server
    from model_proxy.systemone import cli
    monkeypatch.setattr(server, "serve", lambda *a: None)
    backend = types.SimpleNamespace(meta=lambda: {"ftype": "Q8_0", "size": 1})
    args = types.SimpleNamespace(host="", port=0)
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF")
    svc, spec = _svc(), {"model": {}}
    cli._serve_keyed(svc, spec, backend, "tiny", "profile", str(path), args)
    assert svc.model_key == f"tiny/profile/Q8_0/1/{gguf.fingerprint(path)}"
    assert spec["model"]["model_key"] == svc.model_key
    cli._serve_keyed(svc, spec, backend, "tiny", "profile", "/gone.gguf", args)
    assert svc.model_key == "tiny/profile/Q8_0/1"
    out = capsys.readouterr()
    assert "can't read the GGUF" in out.out + out.err


# ------------------------------------------------------- profiles' raw --

def _bare(cls):
    p = cls.__new__(cls)
    p.n_ctx = None
    return p


@pytest.mark.parametrize("pid", sorted(profiles.all_profiles()))
def test_raw_matches_each_profiles_own_answer(pid):
    """raw is the profile's label log-probabilities at temperature 1, in the
    answer's own order: the same ranking as its answer, P(true) first."""
    prof = _bare(profiles.get(pid))
    choice = q("c", CHOICE)
    lp = {"main": [-2.0, -0.2, -3.5], "forward": [-2.0, -0.2, -3.5], "reverse": [-3.4, -0.3, -2.2]}
    raw = prof.raw(choice, lp)
    a = prof.answer(choice, lp)
    assert sum(math.exp(v) for v in raw) == pytest.approx(1.0)
    assert choice.keys[max(range(3), key=raw.__getitem__)] == a["choice"]
    noul = q("n", {"type": "noul", "instructions": "x"})
    for main in ([-0.05, -4.0], [-4.0, -0.05]):
        raw, a = prof.raw(noul, {"main": main}), prof.answer(noul, {"main": main})
        assert (raw[0] > raw[1]) == (a["noul"] > 0.5), (pid, main, raw, a)


def test_xor_raw_averages_both_orders():
    xor = _bare(profiles.get("xor-26b-a4b"))
    choice = q("c", CHOICE)
    f, r = [math.log(0.7), math.log(0.2), math.log(0.1)], [math.log(0.5), math.log(0.3), math.log(0.2)]
    raw = xor.raw(choice, {"forward": f, "reverse": r})
    assert [math.exp(v) for v in raw] == pytest.approx([(0.7 + 0.2) / 2, (0.2 + 0.3) / 2,
                                                        (0.1 + 0.5) / 2])


# --------------------------------------------------------------- apply --

def _file(key="tiny/profile/Q8_0/1", questions=None):
    return {"format": cal.FORMAT, "name": "kinds", "models": {key: {"model": "tiny", "questions":
            questions if questions is not None else {
                cal.question_fingerprint(q("c", CHOICE)): {"question": "c", "type": "choice",
                                                           "method": "temperature", "t": 2.0},
                cal.question_fingerprint(q("n", NOUL)): {"question": "n", "type": "noul",
                                                         "method": "platt", "a": 0.5, "b": -1.0},
                cal.question_fingerprint(q("s", SCORE)): {"question": "s", "type": "score",
                                                          "method": "temperature", "t": 0.5}}}}}


class Tiny(Profile):
    """A profile with no tokenizer: one row per question, a vendor temperature
    of 1.5 and a yes/no floor at 0.8 (as h2o has)."""
    id, name, upstream = "tiny", "Tiny", "tests"
    temperatures = {"choice": 1.5, "score": 1.5, "noul": 1.5}
    limits = ANY

    def __init__(self):
        self.n_ctx = None

    def build(self, req):
        return Built([Row(x.qid, [1, 2, 3], list(range(10, 10 + len(x.options))))
                      for x in req.questions])

    def answer(self, q_, logprobs, **kw):
        p = softmax_t(logprobs["main"], 1.5)
        if q_.type == "noul":
            y = p[0] if max(p) >= 0.8 else (0.8 if p[0] >= 0.5 else 0.2)
            out = {"type": "noul", "noul": y, "confidence": max(y, 1 - y)}
            if q_.threshold is not None:
                out.update(threshold=q_.threshold, decision=y >= q_.threshold)
            return out
        keys = q_.keys
        out = {"type": q_.type, "confidence": max(p), "probabilities": dict(zip(keys, p))}
        if q_.type == "choice":
            out["choice"] = keys[p.index(max(p))]
        else:
            out.update(score=sum(i * v for i, v in enumerate(p)), legend={"0": "fine"})
        return out


LPS = {"c": [math.log(0.5), math.log(0.3), math.log(0.2)], "n": [math.log(0.6), math.log(0.4)],
       "s": [math.log(0.2), math.log(0.5), math.log(0.3)]}


def _svc():
    rows = [{10 + i: v for i, v in enumerate(LPS[k])} for k in ("c", "n", "s")]
    svc = DecisionService(Tiny(), FakeBackend(rows), n_ctx=4096)
    svc.model_key = "tiny/profile/Q8_0/1"
    return svc


BODY = {"state": "x", "questions": {"c": CHOICE, "n": NOUL, "s": SCORE}}


def test_a_calibrated_request():
    out = _svc().decide({**BODY, "calibration": _file()})
    assert out["calibration"] == {"name": "kinds", "model_key": "tiny/profile/Q8_0/1", "applied": 3}
    assert out["model_key"] == "tiny/profile/Q8_0/1" and out["warnings"] == []
    c, n, s = (out["answers"][k] for k in "cns")
    assert c["calibrated"] is n["calibrated"] is s["calibrated"] is True
    want = softmax_t(LPS["c"], 2.0)
    assert list(c["probabilities"].values()) == pytest.approx(want)
    assert c["choice"] == "a" and c["confidence"] == pytest.approx(max(want))
    # P(true) from the raw scores, the vendor's floor gone: 0.6 vs 0.4 at a=0.5, b=-1
    p = 1 / (1 + math.exp(-(0.5 * math.log(0.6 / 0.4) - 1.0)))
    assert n["noul"] == pytest.approx(p) and 0.2 < p < 0.8
    assert n["confidence"] == pytest.approx(1 - p) and n["decision"] is False
    want = softmax_t(LPS["s"], 0.5)
    assert s["score"] == pytest.approx(want[1] + 2 * want[2]) and s["legend"] == {"0": "fine"}


def test_without_a_calibration_nothing_changes():
    out = _svc().decide(BODY)
    assert "calibration" not in out and "model_key" not in out
    assert "calibrated" not in out["answers"]["c"]
    assert out["answers"]["n"]["noul"] == 0.8                      # the vendor's floor


def test_debug_has_the_raw_scores_and_the_model_key():
    out = _svc().decide({**BODY, "debug": True})
    assert out["model_key"] == "tiny/profile/Q8_0/1"
    assert out["answers"]["n"]["debug"]["raw"] == pytest.approx(cal.log_softmax(LPS["n"]))


def test_another_model_or_question_is_left_alone_with_a_warning():
    out = _svc().decide({**BODY, "calibration": _file(key="other/profile/Q4_K_M/2")})
    assert out["calibration"]["applied"] == 0
    assert [w["code"] for w in out["warnings"]] == ["uncalibrated"]
    assert all(a["calibrated"] is False for a in out["answers"].values())
    assert out["answers"]["n"]["noul"] == 0.8

    changed = {**BODY, "questions": {**BODY["questions"], "c": {**CHOICE, "instructions": "Kind?"},
                                     "new": {"type": "noul", "instructions": "y"}}}
    rows = [{10 + i: v for i, v in enumerate(LPS[k])} for k in ("c", "n", "s", "n")]
    svc = DecisionService(Tiny(), FakeBackend(rows), n_ctx=4096)
    svc.model_key = "tiny/profile/Q8_0/1"
    out = svc.decide({**changed, "calibration": _file()})
    assert [(w["code"], w["question"]) for w in out["warnings"]] == [
        ("calibration_stale", "c"), ("uncalibrated", "new")]
    assert out["calibration"]["applied"] == 2
    assert out["answers"]["c"]["calibrated"] is False and out["answers"]["s"]["calibrated"] is True


def test_calibration_required():
    out = _svc().decide({**BODY, "calibration": _file(), "calibration_required": True})
    assert out["calibration"]["applied"] == 3
    for body, msg in (({**BODY, "calibration_required": True}, "has no calibration"),
                      ({**BODY, "calibration": _file(key="other"), "calibration_required": True},
                       "no entry for this model"),
                      ({**BODY, "questions": {**BODY["questions"], "x": NOUL | {"instructions": "z"}},
                        "calibration": _file(), "calibration_required": True},
                       "aren't calibrated .*: x")):
        svc = _svc()
        with pytest.raises(ApiError, match=msg) as e:
            svc.decide(body)
        assert e.value.status == 422 and svc.backend.calls == []      # before any work


@pytest.mark.parametrize("bad", [{"models": {}}, {"format": "x", "models": {}},
                                 {"format": cal.FORMAT, "models": []}, "file"])
def test_a_bad_calibration_is_a_422(bad):
    with pytest.raises(ApiError) as e:
        _svc().decide({**BODY, "calibration": bad})
    assert e.value.status == 422


# ----------------------------------------------------------- calibrate --

def test_examples(tmp_path):
    f = tmp_path / "ex.jsonl"
    f.write_text(json.dumps({"state": "s", "answers": {"c": "b", "n": False, "s": "bad"}}) + "\n\n"
                 + json.dumps({"state": "t", "questions": {"n": NOUL}, "answers": {"n": True}}) + "\n")
    ex = calibrate_cmd.load_examples(f, {"c": CHOICE, "n": NOUL, "s": SCORE})
    assert [e.truth for e in ex] == [{"c": 1, "n": 1, "s": 2}, {"n": 0}]
    f.write_text(json.dumps({"state": "s", "answers": {"c": "z"}}) + "\n")
    with pytest.raises(SystemExit, match="ex.jsonl:1: c: 'z' is not one of its labels"):
        calibrate_cmd.load_examples(f, {"c": CHOICE})


class _Endpoint(BaseHTTPRequestHandler):
    """A decision endpoint whose model is overconfident: it answers at
    temperature 1 what is really true at temperature 2.5."""
    def log_message(self, *a):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "tiny"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        z = body["state"]["z"]
        p = softmax_t(z, 1.0)
        self._send(200, {"model": "tiny", "model_key": "tiny/profile/Q8_0/1", "answers": {"c": {
            "type": "choice", "choice": "abc"[p.index(max(p))], "confidence": max(p),
            "probabilities": dict(zip("abc", p)), "debug": {"raw": cal.log_softmax(z)}}},
            "warnings": []})


def test_calibrate_end_to_end(tmp_path, capsys):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rng = random.Random(3)
        lines = []
        for _ in range(400):
            z = [rng.gauss(0, 3) for _ in range(3)]
            lines.append(json.dumps({"state": {"z": z}, "answers": {
                "c": "abc"[_sample(softmax_t(z, 2.5), rng)]}}))
        ex = tmp_path / "ex.jsonl"
        ex.write_text("\n".join(lines))
        out = tmp_path / "kinds.calib.json"
        out.write_text(json.dumps({"format": cal.FORMAT, "name": "kinds",
                                   "models": {"old/profile/x": {"model": "old", "questions": {}}}}))
        examples = calibrate_cmd.load_examples(ex, {"c": CHOICE})
        calibrate_cmd.calibrate(f"http://127.0.0.1:{srv.server_address[1]}", None, examples, out,
                                concurrency=4)
    finally:
        srv.shutdown()
    result = json.loads(out.read_text())
    assert set(result["models"]) == {"old/profile/x", "tiny/profile/Q8_0/1"}   # the old one kept
    [entry] = result["models"]["tiny/profile/Q8_0/1"]["questions"].values()
    assert entry["question"] == "c" and entry["n"] == 400
    assert entry["t"] == pytest.approx(2.5, rel=0.2)
    assert entry["after"]["ece"] < entry["before"]["ece"]
    assert "tiny/profile/Q8_0/1" in capsys.readouterr().out
    assert len(result["examples"]) == 400
    assert calibrate_cmd.state_hash(examples[0].state) in result["examples"]
    # llmctl's eval names records the same way (tests/test_eval.py has the same value)
    assert calibrate_cmd.state_hash({"b": 1, "a": "é"}) == "aa58fba8483623be"


def test_endpoints_through_a_gateway():
    class G:
        def get(self, path):
            return {"llmctl": {"labels": {"decide": {"api": "openai", "by_api": {
                        "systemone": {"models": ["h2o.decide", "quyet.decide"]}}}}, "groups": {}},
                    "data": [{"id": "h2o.decide", "llmctl": {"api": "systemone", "nodes": [
                                 {"node": "orin"}, {"node": "ws"}]}},
                             {"id": "quyet.decide", "llmctl": {"api": "systemone",
                                                               "nodes": [{"node": "ws"}]}},
                             {"id": "chat", "llmctl": {"api": "openai", "nodes": [{"node": "ws"}]}}]}
    assert calibrate_cmd.endpoints(G(), "decide") == ["h2o.decide@orin", "h2o.decide@ws",
                                                      "quyet.decide@ws"]
    assert calibrate_cmd.endpoints(G(), "quyet") == ["quyet.decide@ws"]
    assert calibrate_cmd.endpoints(G(), "h2o.decide@ws") == ["h2o.decide@ws"]
    with pytest.raises(SystemExit, match="no decision endpoint matches 'nope'"):
        calibrate_cmd.endpoints(G(), "nope")
