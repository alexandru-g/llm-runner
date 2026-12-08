"""Routing by eval scores (1.32): what a gateway publishes per model
(``llmctl.eval``), and how X-Llmctl-Route / -Suites / -Min-Score order and
filter the instances a request may go to."""
from __future__ import annotations

import json

import pytest

from llm_runner import labels as labels_mod
from llm_runner import process as proc
from llm_runner.cluster import Instance, Route, Unroutable, parse_route, pick, rank, routing_maps
from llm_runner.evals import published, store

from test_gateway import _call, env  # noqa: F401  (fixture)


def _inst(id, node="ws", priority=0, status="ready", score=None, ran=80, secs=None,
          speed_current=True, suites=None, labels=("chat",), local=True):
    info = {"api": "openai", "status": status, "labels": list(labels)}
    if score is not None:
        table = suites or {"all": {"score": score, "passed": round(score * ran), "ran": ran}}
        info["eval"] = {"score": score, "suites": table, "seconds_per_item": secs,
                        "speed_current": speed_current}
    return Instance(id=id, node=node, priority=priority, local=local, info=info)


def _ids(cands):
    return [c.id for c in cands]


# ---------------------------------------------------------------- headers --

def test_route_headers_parse():
    assert parse_route(None, None, None) == Route()
    r = parse_route("Best", "helpdesk, tools", "70%")
    assert (r.mode, r.suites, r.min_score, r.floors) == ("best", ("helpdesk", "tools"), 0.7, ())
    r = parse_route(None, None, "helpdesk=0.8,tools=90")
    assert r.floors == (("helpdesk", 0.8), ("tools", 0.9)) and r.min_score is None
    for bad in (("quickest", None, None), (None, None, "high"), (None, None, "-3")):
        with pytest.raises(Unroutable) as e:
            parse_route(*bad)
        assert e.value.status == 400 and e.value.code == "invalid_route"


# ------------------------------------------------------------------- rank --

def test_best_fastest_and_priority():
    a = _inst("a", priority=0)                                  # never evaluated
    b = _inst("b", node="orin", priority=1, score=0.70, secs=2.0)
    c = _inst("c", node="lab", priority=9, score=0.90, secs=9.0)
    assert _ids(rank([a, b, c])) == ["a", "b", "c"]             # an id or group: priority
    assert _ids(rank([a, b, c], Route("best"))) == ["c", "b", "a"]
    assert _ids(rank([a, b, c], Route("fastest"))) == ["b", "c", "a"]
    assert _ids(rank([a, b, c], Route("priority"), by_label=True)) == ["a", "b", "c"]


def test_balanced_takes_the_fastest_of_the_ones_as_good_as_the_best():
    best = _inst("best", score=0.84, secs=20.0)
    close = _inst("close", node="orin", priority=1, score=0.80, secs=3.0)   # within its interval
    worse = _inst("worse", node="lab", priority=9, score=0.50, secs=1.0)
    never = _inst("never", node="aaa")
    assert _ids(rank([never, worse, best, close], by_label=True)) == \
        ["close", "best", "worse", "never"]
    # More items, narrower interval: 0.80 of 800 is clearly below 0.84.
    close = _inst("close", node="orin", priority=1, score=0.80, ran=800, secs=3.0)
    assert _ids(rank([close, best], by_label=True)) == ["best", "close"]


def test_status_and_preferences_come_before_scores():
    loading = _inst("loading", status="loading", score=0.99, secs=1.0)
    ready = _inst("ready", score=0.5, secs=50.0)
    assert _ids(rank([loading, ready], Route("best"))) == ["ready", "loading"]
    evaluating = _inst("ev", status="evaluating", score=0.99)
    assert _ids(rank([evaluating, ready], by_label=True)) == ["ready", "ev"]
    good = _inst("good", score=0.9, secs=1.0)
    assert _ids(rank([good, ready], Route("best"), names=["ready"])) == ["ready", "good"]


def test_a_stale_speed_doesnt_count():
    a = _inst("a", score=0.8, secs=1.0, speed_current=False)
    b = _inst("b", node="orin", score=0.8, secs=5.0)
    assert _ids(rank([a, b], Route("fastest"))) == ["b", "a"]


def test_a_far_slower_free_copy_doesnt_take_a_spill():
    from llm_runner.cluster import too_slow_to_spill
    ws = _inst("q", score=0.93, secs=2.9)
    orin = _inst("q", node="orin", priority=1, score=0.91, secs=14.3)
    near = _inst("q", node="lab", priority=2, score=0.9, secs=5.0)
    assert too_slow_to_spill(ws, orin)                 # ~5x slower: wait for ws
    assert not too_slow_to_spill(ws, near)             # under 2x: spill
    assert not too_slow_to_spill(orin, ws)             # faster: spill
    # Without both speeds (never measured, or stale), spill as before.
    assert not too_slow_to_spill(_inst("q"), orin)
    assert not too_slow_to_spill(ws, _inst("q", node="orin", score=0.9, secs=14.3,
                                           speed_current=False))


def test_scores_on_chosen_suites_and_floors():
    helpdesk_good = _inst("helpdesk-good", score=0.6, suites={
        "helpdesk": {"score": 0.9, "passed": 18, "ran": 20},
        "math": {"score": 0.3, "passed": 3, "ran": 10}})
    math_good = _inst("math-good", node="orin", score=0.7, suites={
        "helpdesk": {"score": 0.5, "passed": 10, "ran": 20},
        "math": {"score": 0.9, "passed": 9, "ran": 10}})
    no_helpdesk = _inst("no-helpdesk", node="lab", score=0.95, suites={
        "math": {"score": 0.95, "passed": 19, "ran": 20}})
    insts = [helpdesk_good, math_good, no_helpdesk]
    assert _ids(rank(insts, Route("best"))) == ["no-helpdesk", "math-good", "helpdesk-good"]
    assert _ids(rank(insts, Route("best", ("helpdesk",)))) == ["helpdesk-good", "math-good", "no-helpdesk"]
    assert _ids(rank(insts, parse_route(None, None, "helpdesk=0.8"))) == ["helpdesk-good"]
    # A floor alone keeps the priority order (here: by node name).
    assert _ids(rank(insts, parse_route(None, "helpdesk", "0.4"))) == ["math-good", "helpdesk-good"]
    with pytest.raises(Unroutable) as e:
        rank(insts, parse_route(None, None, "helpdesk=0.95"))
    assert e.value.code == "no_model_meets_floor" and "no-helpdesk@lab helpdesk not run" in e.value.message
    assert "helpdesk-good@ws helpdesk 90%" in e.value.message


def test_pick_routes_a_label_balanced_and_an_id_by_priority():
    a = _inst("a")
    b = _inst("b", node="orin", priority=1, score=0.8, secs=2.0)
    assert _ids(pick([a, b], "chat", "openai")) == ["b", "a"]
    assert _ids(pick([a, b], "chat", "openai", route=Route("priority"))) == ["a", "b"]
    maps = routing_maps([a, b])
    assert maps["labels"]["chat"]["models"] == ["b", "a"]
    twin_a = _inst("m")
    twin_b = _inst("m", node="orin", priority=1, score=0.8, secs=2.0)
    assert [c.node for c in pick([twin_a, twin_b], "m", "openai")] == ["ws", "orin"]
    assert [c.node for c in pick([twin_a, twin_b], "m", "openai",
                                 route=Route("fastest"))] == ["orin", "ws"]


# -------------------------------------------------------------- published --

def _result(cmd, model_path, *, run_id, tier="light", name="x", score=0.8, node="ws",
            engine="llama test"):
    fp = store.fingerprint_of(cmd, model_path, "llama", engine, node, ["gpu"])
    return {"id": run_id, "name": name, "node": node, "tier": tier, "started": 1.0,
            "fingerprint": fp, "score": score, "not_run": 0,
            "suites": {"helpdesk": {"score": score, "passed": 8, "ran": 10, "critical_failed": ["p1"]},
                       "long_context": {"score": 1.0, "passed": 2, "ran": 2,
                                        "critical_failed": []}},
            "speed": {"decode_tps": 40.0, "ttft_s": 0.2}}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(proc, "STATE_DIR", tmp_path)
    monkeypatch.setattr(store, "engine_of", lambda *a: "llama test")

    def write(*rows):
        for r in rows:
            store.save_result(r)
    return write


def test_published_follows_the_fingerprint(results):
    cmd = ["llama-server", "--model", "/m/x.gguf", "--ctx-size", "8192"]
    results(_result(cmd, "/m/x.gguf", run_id="r1"))
    for row in ({"suite": "helpdesk", "seconds": 2.0}, {"suite": "helpdesk", "seconds": 4.0},
                {"suite": "long_context", "seconds": 60.0}, {"suite": "helpdesk", "seconds": None}):
        store.save_item("r1", row)
    pub = published.Published()
    ev = pub.of(10, cmd, "/m/x.gguf", "llama", None)
    assert ev["run"] == "r1" and ev["score"] == 0.8 and ev["speed_current"]
    assert ev["seconds_per_item"] == 3.0                # long context isn't timed
    assert ev["suites"]["helpdesk"] == {"score": 0.8, "passed": 8, "ran": 10, "critical_failed": 1}
    assert ev["critical_failed"] == 1
    # Another context size: the scores and the speed hold (1.36).
    ev = pub.of(11, cmd[:-1] + ["65536"], "/m/x.gguf", "llama", None)
    assert ev["run"] == "r1" and ev["speed_current"]
    # Other slots: the scores hold, the speed doesn't.
    ev = pub.of(13, cmd + ["--parallel", "4"], "/m/x.gguf", "llama", None)
    assert ev["run"] == "r1" and not ev["speed_current"]
    # Another temperature: nothing holds.
    assert pub.of(12, cmd + ["--temp", "0.1"], "/m/x.gguf", "llama", None) is None
    assert pub.of(0, cmd, "/m/x.gguf", "llama", None) is None      # not running
    # A thorough run beats a later light one.
    results(_result(cmd, "/m/x.gguf", run_id="r2", tier="full", score=0.7),
            _result(cmd, "/m/x.gguf", run_id="r3", score=0.9))
    assert pub.of(10, cmd, "/m/x.gguf", "llama", None)["run"] == "r2"


# ---------------------------------------------------------------- gateway --

def test_the_gateway_publishes_scores_and_routes_by_them(env, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(proc, "STATE_DIR", tmp_path)
    monkeypatch.setattr(store, "engine_of", lambda *a: "llama test")
    monkeypatch.setattr(labels_mod, "of_instance", lambda *a, **k: ["chat"])
    glm = next(r for r in env["records"] if r["name"] == "glm-ocr")
    store.save_result(_result(glm["cmd"], glm["model_path"], run_id="g1", name="glm-ocr"))

    status, out = _call(env["port"], "GET", "/v1/models")
    by_id = {m["id"]: m for m in out["data"]}
    assert by_id["glm-ocr"]["llmctl"]["eval"]["run"] == "g1"
    assert by_id["glm-ocr"]["llmctl"]["nodes"][0]["eval"]["score"] == 0.8
    assert by_id["gemma-4-26b-q4"]["llmctl"]["eval"] is None
    assert out["llmctl"]["labels"]["chat"]["models"][0] == "glm-ocr"

    ask = {"model": "chat", "messages": []}
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask)
    assert status == 200 and out["who"] == "glm"             # balanced: the measured one
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask,
                        {"X-Llmctl-Route": "priority"})
    assert out["who"] == "gemma"
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask,
                        {"X-Llmctl-Min-Score": "helpdesk=0.9"})
    assert status == 404 and out["error"]["code"] == "no_model_meets_floor"
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask,
                        {"X-Llmctl-Route": "soon"})
    assert status == 400 and out["error"]["code"] == "invalid_route"
    status, out = _call(env["port"], "POST", "/m/chat/v1/chat/completions", ask,
                        {"X-Llmctl-Min-Score": "0.5"})
    assert status == 404                                     # /m/ takes ids and groups
    status, out = _call(env["port"], "POST", "/m/glm-ocr/v1/chat/completions", ask,
                        {"X-Llmctl-Min-Score": "0.5"})
    assert status == 200 and out["who"] == "glm"
    assert json.loads(json.dumps(out))                       # plain JSON through


def test_a_result_from_before_1_36_holds_at_another_context():
    """Results saved before 1.36 have only the full speed fingerprint; the
    command is tried at the context they were measured at."""
    cmd = ["llama-server", "--model", "/m/x.gguf", "--ctx-size", "32768", "--parallel", "1"]
    was = store.fingerprint_of(cmd, "/m/x.gguf", "llama", "llama b1", "ws", ["4090"])
    old = {k: v for k, v in was.items() if k != "speed_any_context"}
    bigger = ["llama-server", "--model", "/m/x.gguf", "--ctx-size=65536", "--parallel", "1"]
    assert store.same_speed(bigger, "/m/x.gguf", "llama", was)
    assert store.same_speed(bigger, "/m/x.gguf", "llama", old, context=32768)
    assert not store.same_speed(bigger, "/m/x.gguf", "llama", old)       # context unknown
    slots = bigger[:-1] + ["4"]
    assert not store.same_speed(slots, "/m/x.gguf", "llama", was)
    assert not store.same_speed(slots, "/m/x.gguf", "llama", old, context=32768)
