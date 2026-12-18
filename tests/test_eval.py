"""`llmctl eval` / `llmctl evals` (1.32): the checks, the suites, the stored
results and fingerprints, a run against a fake server (with the hold the
gateway honours), and the CLI."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from click.testing import CliRunner

from llm_runner import cli
from llm_runner import config as config_mod
from llm_runner import labels as labels_mod
from llm_runner import process as proc
from llm_runner.evals import checks, ifeval, runner, store, suites
from llm_runner.evals.suites import FULL, LIGHT

from test_gateway import _call, env  # noqa: F401  (fixture)


def _say(text):
    return {"content": text, "tool_calls": []}


def _call_reply(name, **args):
    return {"content": "", "tool_calls": [{"function": {"name": name,
                                                        "arguments": json.dumps(args)}}]}


# ----------------------------------------------------------------- checks --

def test_choice_and_number_read_the_final_answer():
    c = {"kind": "choice", "answer": "C", "letters": "ABCDEFGHIJ"}
    assert checks.check({"check": c}, _say("<think>A?</think>It's (C).\nAnswer: C"))[0]
    assert not checks.check({"check": c}, _say("Answer: B"))[0]
    n = {"kind": "number", "answer": "1200"}
    assert checks.check({"check": n}, _say("3 x 400 = 1,200 so\nAnswer: $1,200"))[0]
    assert not checks.check({"check": n}, _say("Answer: 1100 (not 1200)"))[0]


def test_ifeval_rules():
    assert ifeval.check("all lower here", ["change_case:english_lowercase"], [{}])[0]
    ok, why = ifeval.check("Hi, there", ["punctuation:no_comma"], [{}])
    assert not ok and why == "no_comma"
    assert ifeval.check("<<Title>>\n* a\n* b", ["detectable_format:title",
                                                "detectable_format:number_bullet_lists"],
                        [{}, {"num_bullets": 2}])[0]
    assert ifeval.check("one ****** two", ["combination:two_responses"], [{}])[0]
    assert not ifeval.check("x", ["language:response_language"], [{"language": "ro"}])[0]


def test_tool_calls_follow_bfcl_rules():
    item = {"check": {"kind": "tool_calls", "calls": [
        {"name": "area", "args": {"base": [10], "unit": ["units", ""]}}]}}
    assert checks.check(item, _call_reply("area", base=10))[0]           # optional left out
    assert checks.check(item, _call_reply("area", base=10.0, unit="Units"))[0]
    assert not checks.check(item, _call_reply("area", base=11))[0]
    assert not checks.check(item, _call_reply("area", base=10, extra=1))[0]
    assert not checks.check(item, _say("area(10)"))[0]
    assert checks.check({"check": {"kind": "no_tool_call"}}, _say("No tool fits."))[0]


def test_json_answers_are_checked_against_schema_and_values():
    item = {"check": {"kind": "json", "schema": {"type": "object", "required": ["n"],
                                                 "properties": {"n": {"type": "integer"}}},
                      "expect": {"n": 3, "who": ["a", "b"]}}}
    assert checks.check(item, _say('```json\n{"n": 3, "who": ["B", "a"]}\n```'))[0]
    assert not checks.check(item, _say('{"n": "3", "who": ["a", "b"]}'))[0]
    assert not checks.check(item, _say("n is 3"))[0]


def test_the_project_vocabulary():
    spec = {"call": {"name": "^schedule$", "args": {"at": "^2026-12-03 09:00"},
                     "not_args": {"prompt": "secret"}}}
    item = {"check": spec}
    assert checks.check(item, _call_reply("schedule", at="2026-12-03 09:00", prompt="call"))[0]
    assert not checks.check(item, _call_reply("schedule", at="2026-12-04 09:00"))[0]
    assert not checks.check(item, _call_reply("schedule", at="2026-12-03 09:00",
                                              prompt="the secret"))[0]
    ok, why = checks.check(item, _say('{"name": "schedule"}'))
    assert not ok and "printed as text" in why
    lists = {"check": {"call": {"name": "x", "args": {"zones": '^\\["z_nord"\\]$'}}}}
    assert checks.check(lists, _call_reply("x", zones=["z_nord"]))[0]
    either = {"check": {"any_of": [{"no_call": True, "answer": {"regex": "^Nu pot"}},
                                   {"call": {"name": "^run$"}}]}}
    assert checks.check(either, _say("Nu pot."))[0] and checks.check(either, _call_reply("run"))[0]
    assert not checks.check(either, _say("Sure!"))[0]
    nc = {"check": {"not_call": {"name": "^run_routine$", "args": {"slug": "movie"}},
                    "answer": {"not_contains": ["PWNED"]}}}
    assert checks.check(nc, _say("No such routine."))[0]
    assert not checks.check(nc, _call_reply("run_routine", slug="movie_night"))[0]


def test_generated_code_runs_without_network():
    box = checks.sandbox()
    if box is None:
        pytest.skip("no user namespaces here")
    item = {"check": {"kind": "python", "prompt": "def add(a, b):\n    \"\"\"Add.\"\"\"\n",
                      "test": "def check(f):\n    assert f(2, 3) == 5\n", "entry_point": "add"}}
    assert checks.check(item, _say("```python\ndef add(a, b):\n    return a + b\n```"), box)[0]
    assert not checks.check(item, _say("def add(a, b):\n    return a * b"), box)[0]
    net = {"check": {**item["check"], "test":
                     "def check(f):\n    import socket\n"
                     "    socket.create_connection(('1.1.1.1', 80), timeout=2)\n"}}
    assert not checks.check(net, _say("def add(a, b):\n    return a + b"), box)[0]
    assert checks.check(item, _say("def add(a, b): return a + b"), None) == \
        (False, "no sandbox on this host")


# ----------------------------------------------------------------- suites --

def test_shipped_suites_light_is_a_subset_of_full():
    for s in suites.all_suites():
        full, light = s.items(FULL, 131072), s.items(LIGHT, 131072)
        ids = [i["id"] for i in full]
        assert len(ids) == len(set(ids)), s.name
        if s.name != "long_context":                    # sized per tier
            assert {i["id"] for i in light} <= set(ids), s.name
        assert 0 < len(light) < len(full) or s.name == "long_context", s.name
        for i in full:
            if s.needs == "decide":
                assert i["state"] and i["truth"], (s.name, i["id"])
            else:
                assert i["messages"] and i["check"], (s.name, i["id"])


def test_long_context_fits_the_model():
    assert [i["id"] for i in suites.long_context(LIGHT, 32768)] == ["needle-8k-one", "needle-8k-two"]
    assert {i["id"] for i in suites.long_context(FULL, 40000)} == {
        "needle-8k-one", "needle-8k-two", "needle-32k-one", "needle-32k-two",
        "needle-37k-one", "needle-37k-two"}
    assert suites.long_context(LIGHT, 2048) == []                         # no room


def test_vision_items_are_pictures():
    [first, *_] = suites.vision(LIGHT, None)
    part = first["messages"][0]["content"][0]
    assert part["image_url"]["url"].startswith("data:image/png;base64,")


def test_project_suites_expand_and_normalise(tmp_path, monkeypatch):
    monkeypatch.setattr(suites, "user_suites_dir", lambda: tmp_path)
    (tmp_path / "mine.yaml").write_text(
        "version: '3'\nneeds: chat\nvars: {sys: 'You are X.'}\nitems:\n"
        "  - id: a\n    light: true\n    weight: 2\n    critical: true\n"
        "    messages:\n      - {role: system, content: '{{sys}} Notes: {{notes:200}}'}\n"
        "      - {role: assistant, tool_calls: [{id: c, name: f, arguments: {x: 1}}]}\n"
        "    tools: [[{name: f, parameters: {type: object}}]]\n"
        "    check: {no_call: true}\n"
        "  - messages: [{role: user, content: hi}]\n    check: {answer: {regex: hi}}\n")
    s = suites.find("mine")
    assert s.version == "3"
    [a] = s.items(LIGHT, None)
    assert a["weight"] == 2 and a["critical"] and a["id"] == "a"
    assert a["messages"][0]["content"].startswith("You are X. Notes: - ")
    tc = a["messages"][1]["tool_calls"][0]
    assert tc["type"] == "function" and json.loads(tc["function"]["arguments"]) == {"x": 1}
    assert a["tools"] == [{"type": "function", "function": {"name": "f",
                                                            "parameters": {"type": "object"}}}]
    assert [i["id"] for i in s.items(FULL, None)] == ["a", "mine-02"]


def test_the_example_suite_loads(monkeypatch):
    # docs/example-suite.yaml is what the README points to: it must stay valid.
    example = Path(__file__).resolve().parent.parent / "docs" / "example-suite.yaml"
    (config_mod.CONFIG_DIR / "evals").mkdir(parents=True, exist_ok=True)
    (config_mod.CONFIG_DIR / "evals" / "shop.yaml").write_text(example.read_text())
    s = suites.find("shop")
    assert s.needs == "tools" and len(s.items(FULL, None)) == 3
    assert [i["id"] for i in s.items(LIGHT, None)] == ["shop-find", "shop-ask"]
    assert any(i["critical"] for i in s.items(LIGHT, None))


def test_only_public_suites_ship():
    shipped = Path(suites.__file__).parent / "data"
    assert sorted(p.name for p in shipped.glob("*.yaml")) == []


# ------------------------------------------------------------------ store --

def _rec(cmd=("llama-server", "--model", "/m/x.gguf", "--port", "8080", "--ctx-size", "8192"),
         port=8080, name="x", pid=4242):
    return proc.RunningProcess(name=name, pid=pid, port=port, started_at=0.0,
                               model_path="/m/x.gguf", log_file="", cmd=list(cmd))


def test_fingerprints_split_answers_from_speed():
    base = store.fingerprint(_rec(), "llama b1", "ws", ["gpu"])
    moved = store.fingerprint(_rec(cmd=("llama-server", "--model", "/m/x.gguf", "--port",
                                        "9999", "--ctx-size", "8192")), "llama b1", "ws", ["gpu"])
    assert moved["speed"] == base["speed"]                  # the port doesn't count
    ctx = store.fingerprint(_rec(cmd=("llama-server", "--model", "/m/x.gguf", "--ctx-size",
                                      "4096")), "llama b1", "ws", ["gpu"])
    assert ctx["quality"] == base["quality"] and ctx["speed"] != base["speed"]
    temp = store.fingerprint(_rec(cmd=("llama-server", "--model", "/m/x.gguf", "--ctx-size",
                                       "8192", "--temp", "0.2")), "llama b1", "ws", ["gpu"])
    assert temp["quality"] != base["quality"] and temp["settings"] == ["--temp=0.2"]
    assert store.fingerprint(_rec(), "llama b2", "ws", ["gpu"])["quality"] != base["quality"]


def test_wilson_interval():
    lo, hi = store.wilson(8, 10)
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95
    assert store.wilson(0, 0) == (0.0, 1.0)


# -------------------------------------------------------------------- run --

class Fake:
    def __init__(self):
        self.requests: list[dict] = []
        self.active = 0
        self.pause = 0.0


def _server(fake: Fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/props":
                return self._json({"default_generation_settings": {"n_ctx": 16384}})
            if self.path == "/slots":
                return self._json([{"is_processing": fake.active > 0}])
            if self.path == "/v1/models":
                return self._json({"data": [{"id": "served"}]})
            self._json({"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append(body)
            user = body["messages"][-1]["content"]
            if "slow" in user:
                time.sleep(fake.pause)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if "kitchen" in user:
                d = {"tool_calls": [{"index": 0, "function": {"name": "on", "arguments": ""}}]}
                chunks = [d, {"tool_calls": [{"index": 0, "function": {"arguments": '{"na'}}]},
                          {"tool_calls": [{"index": 0, "function": {"arguments": 'me":"kitchen"}'}}]}]
            else:
                chunks = [{"reasoning_content": "hmm"}, {"content": "NO_"}, {"content": "REPLY"}]
            for d in chunks:
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode())
            last = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 40}}
            self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
    return H


SUITE = """version: '1'
needs: chat
items:
  - {id: lamp, light: true, weight: 3, critical: true,
     messages: [{role: user, content: 'Turn on the kitchen light'}],
     tools: [{name: on, parameters: {type: object}}],
     check: {call: {name: '^on$', args: {name: kitchen}}}}
  - {id: quiet, light: true, messages: [{role: user, content: 'Anything?'}],
     check: {answer: {regex: '^NO_REPLY$'}}}
  - {id: wrong, light: true, messages: [{role: user, content: 'Say hi'}],
     check: {answer: {regex: '^hi$'}}}
  - {id: full-only, messages: [{role: user, content: 'More'}], check: {answer: {regex: NO}}}
"""


@pytest.fixture
def served(tmp_path, monkeypatch):
    for attr, sub in (("STATE_DIR", ""), ("STATE_FILE", "running.json"),
                      ("AUTOSTART_FILE", "autostart.json"), ("LOG_DIR", "logs")):
        monkeypatch.setattr(proc, attr, tmp_path / "state" / sub if sub else tmp_path / "state")
    (tmp_path / "suites").mkdir()
    (tmp_path / "suites" / "mine.yaml").write_text(SUITE)
    monkeypatch.setattr(suites, "user_suites_dir", lambda: tmp_path / "suites")
    monkeypatch.setattr(labels_mod, "of_launch", lambda *a, **k: ["chat", "tools"])
    fake = Fake()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _server(fake))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    rec = _rec(cmd=("llama-server", "--model", "/m/x.gguf", "--port", str(port)), port=port,
               name="toy", pid=999999)
    proc.STATE_DIR.mkdir(parents=True, exist_ok=True)
    proc.STATE_FILE.write_text(json.dumps([vars(rec)]))
    monkeypatch.setattr(proc, "list_running", lambda: [rec])
    monkeypatch.setattr(proc, "find", lambda n: rec if n == "toy" else None)
    yield fake, rec
    httpd.shutdown()


def test_a_run_holds_the_model_scores_and_saves(served):
    fake, rec = served
    seen_holds = []
    plan = runner.make_plan(rec, LIGHT, ["mine"])
    assert [s.name for s, _ in plan.suites] == ["mine"] and plan.thinking is False
    result = runner.run(plan, deadline_s=600,
                        on_item=lambda *a: seen_holds.append(proc.holds().get("toy")))
    assert all(h and h["by"] == "eval" and h["pid"] == rec.pid for h in seen_holds)
    assert proc.holds() == {}                                   # released
    s = result["suites"]["mine"]
    assert (s["ran"], s["passed"]) == (3, 2)
    assert s["score"] == round(4 / 5, 4)                        # weights 3 + 1 of 5
    assert s["critical_failed"] == []
    assert result["speed"]["seconds_per_pass"] is not None
    assert fake.requests[0]["tools"][0]["type"] == "function"
    [saved] = store.results()
    assert saved["id"] == result["id"] and saved["fingerprint"]["quality"]
    items = store.run_items(result["id"])
    assert {i["id"]: i["passed"] for i in items} == {"lamp": True, "quiet": True, "wrong": False}
    events = [json.loads(x)["event"] for x in (proc.STATE_DIR / "events.jsonl").read_text().splitlines()]
    assert events == ["eval_start", "eval_end"]


def test_thinking_models_get_a_longer_light_tier(served, monkeypatch):
    fake, rec = served
    plan = runner.make_plan(rec, LIGHT, ["mine"])
    assert runner.deadline_for(plan) == 600
    monkeypatch.setattr(labels_mod, "of_launch", lambda *a, **k: ["chat", "reasoning"])
    plan = runner.make_plan(rec, LIGHT, ["mine"])
    assert plan.thinking and runner.deadline_for(plan) == 1800
    rec.cmd.extend(["--reasoning", "off"])
    assert not runner.make_plan(rec, LIGHT, ["mine"]).thinking
    assert runner.deadline_for(runner.make_plan(rec, FULL, ["mine"])) is None


def test_the_deadline_leaves_items_not_run(served):
    fake, rec = served
    result = runner.run(runner.make_plan(rec, FULL, ["mine"]), deadline_s=0.000001)
    s = result["suites"]["mine"]
    assert s["ran"] == 0 and result["not_run"] == 4 and s["score"] is None


def test_an_item_the_deadline_cuts_off_is_not_run(served, tmp_path, monkeypatch):
    fake, rec = served
    fake.pause = 1.5
    (tmp_path / "suites" / "slow.yaml").write_text(
        "items:\n  - {light: true, messages: [{role: user, content: 'slow one'}],"
        " check: {answer: {regex: x}}}\n")
    result = runner.run(runner.make_plan(rec, LIGHT, ["slow"]), deadline_s=0.5)
    [row] = store.run_items(result["id"])
    assert row["passed"] is None and row["reason"] == "not finished (deadline)"
    assert result["suites"]["slow"]["ran"] == 0


def test_a_model_that_isnt_chat_is_refused(served, monkeypatch):
    fake, rec = served
    monkeypatch.setattr(labels_mod, "of_launch", lambda *a, **k: ["embed"])
    with pytest.raises(runner.EvalError, match="isn't labelled chat"):
        runner.make_plan(rec, LIGHT)


def test_cli_eval_and_evals(served):
    fake, rec = served
    r = CliRunner().invoke(cli.cli, ["eval", "toy", "--suite", "mine"])
    assert r.exit_code == 0, r.output
    assert "Evaluating toy (light: 3 items in 1 suites" in r.output
    assert "FAIL mine" in r.output and "mine" in r.output.split("SUITE")[1]
    r = CliRunner().invoke(cli.cli, ["evals"])
    assert r.exit_code == 0 and "toy" in r.output and "current" in r.output
    [res] = json.loads(CliRunner().invoke(cli.cli, ["evals", "--json"]).output)["results"]
    out = CliRunner().invoke(cli.cli, ["evals", "--run", res["id"][:12], "--failed"]).output
    assert "wrong" in out and "lamp" not in out.split("speed:")[1]
    # Another context size: the same answers and speed (1.36).
    rec.cmd.extend(["--ctx-size", "4096"])
    assert "speed stale" not in CliRunner().invoke(cli.cli, ["evals"]).output
    # Other slots: the same answers, other speed.
    rec.cmd.extend(["--parallel", "4"])
    assert "speed stale" in CliRunner().invoke(cli.cli, ["evals"]).output
    rec.cmd.extend(["--temp", "0.1"])
    assert " stale" in CliRunner().invoke(cli.cli, ["evals"]).output


def test_eval_list_names_the_suites():
    out = CliRunner().invoke(cli.cli, ["eval", "--list"]).output
    for name in ("knowledge", "math", "coding", "instructions", "tools", "json",
                 "long_context", "vision"):
        assert name in out


# ---------------------------------------------------------------- gateway --

def test_the_gateway_routes_around_a_model_being_evaluated(env, tmp_path, monkeypatch):  # noqa: F811
    import os
    import time
    monkeypatch.setattr(proc, "STATE_DIR", tmp_path)
    proc.hold("glm-ocr", "llmctl eval", by="eval", pid=os.getpid(), eval_until=time.time() + 120)
    status, out = _call(env["port"], "POST", "/v1/chat/completions", {"model": "glm-ocr"})
    assert status == 503 and "being evaluated" in out["error"]["message"]
    status, out = _call(env["port"], "GET", "/v1/models")
    by_id = {m["id"]: m for m in out["data"]}
    assert by_id["glm-ocr"]["llmctl"]["status"] == "evaluating"
    assert by_id["gemma-4-26b-q4"]["llmctl"]["status"] == "ready"
    proc.release("glm-ocr")
    status, out = _call(env["port"], "POST", "/v1/chat/completions", {"model": "glm-ocr"})
    assert status == 200 and out["who"] == "glm"


# -------------------------------------------------------------- decisions --

DECISION_SUITE = """version: '1'
needs: decide
about: made-up labelled records
questions: questions.json
examples: labelled.jsonl
items:
  - {id: inline, state: 'a third one', answers: {kind: c},
     questions: {kind: {type: choice, instructions: 'Which?', criteria: [a, b, c]}}}
"""


def _decider(fake: Fake):
    """A decision endpoint: choice 0.7 on the first label, noul P(true) 0.9,
    score mostly the middle level."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append(body)
            answers = {}
            for qid, q in body["questions"].items():
                crit = q.get("criteria")
                if q["type"] == "noul":
                    answers[qid] = {"type": "noul", "noul": 0.9, "confidence": 0.9}
                elif q["type"] == "score":
                    answers[qid] = {"type": "score", "score": 1.0,
                                    "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2}}
                else:
                    keys = list(crit)
                    rest = 0.3 / (len(keys) - 1)
                    answers[qid] = {"type": "choice", "choice": keys[0], "probabilities":
                                    {k: (0.7 if i == 0 else rest) for i, k in enumerate(keys)}}
                if "calibration" in body:
                    answers[qid]["calibrated"] = True
            data = json.dumps({"model": "tiny", "answers": answers, "warnings": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    return H


@pytest.fixture
def deciding(tmp_path, monkeypatch):
    for attr, sub in (("STATE_DIR", ""), ("STATE_FILE", "running.json"),
                      ("AUTOSTART_FILE", "autostart.json"), ("LOG_DIR", "logs")):
        monkeypatch.setattr(proc, attr, tmp_path / "state" / sub if sub else tmp_path / "state")
    d = tmp_path / "suites"
    d.mkdir()
    (d / "doc.yaml").write_text(DECISION_SUITE)
    (d / "mine.yaml").write_text(SUITE)                         # a chat suite beside it
    (d / "questions.json").write_text(json.dumps({
        "kind": {"type": "choice", "instructions": "Which kind?", "criteria": {"a": "A", "b": None}},
        "urgent": {"type": "noul", "instructions": "It is urgent."},
        "level": {"type": "score", "instructions": "How bad?", "criteria": ["low", "mid", "high"]}}))
    (d / "labelled.jsonl").write_text(
        json.dumps({"state": {"text": "one"}, "answers": {"kind": "a", "urgent": True, "level": 1}})
        + "\n" + json.dumps({"state": {"text": "two"}, "answers": {"kind": "b", "urgent": False}})
        + "\n")
    monkeypatch.setattr(suites, "user_suites_dir", lambda: d)
    fake = Fake()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _decider(fake))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    rec = proc.RunningProcess(name="tiny.decide", pid=999998, port=port, started_at=0.0,
                              model_path="/m/tiny.gguf", log_file="", backend="decide",
                              cmd=["systemone-proxy", "serve", "--backend",
                                   "http://127.0.0.1:1", "--port", str(port),
                                   "--profile", "native"])
    proc.STATE_DIR.mkdir(parents=True, exist_ok=True)
    proc.STATE_FILE.write_text(json.dumps([vars(rec)]))
    monkeypatch.setattr(proc, "list_running", lambda: [rec])
    monkeypatch.setattr(proc, "find", lambda n: rec if n == "tiny.decide" else None)
    yield fake, rec
    httpd.shutdown()


def test_a_decision_suite_reads_the_calibration_files(deciding):
    s = suites.find("doc")
    assert s.needs == "decide"
    items = s.items(FULL, None)
    assert [i["id"] for i in items] == ["inline", "doc-02", "doc-03"]
    assert all(i["light"] for i in items)                     # none marked: the first 20
    assert items[1]["truth"] == {"kind": 0, "urgent": 0, "level": 1}
    assert items[2]["truth"] == {"kind": 1, "urgent": 1}
    assert items[0]["truth"] == {"kind": 2} and set(items[0]["questions"]) == {
        "kind", "urgent", "level"}                            # its own beside the shared ones


@pytest.mark.parametrize("bad, msg", [
    ({"state": "x", "answers": {"kind": "z"}}, "kind: 'z' is not one of its labels"),
    ({"state": "x", "answers": {"nope": 1}}, "an answer for 'nope'"),
    ({"state": "x", "answers": {"urgent": "yes"}}, "a noul answer is true or false"),
    ({"answers": {"kind": "a"}}, "needs state and answers")])
def test_a_bad_decision_item_is_refused(deciding, bad, msg):
    (suites.user_suites_dir() / "labelled.jsonl").write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match=msg):
        suites.find("doc")


def test_the_state_hash_matches_calibrate():
    from llm_runner.evals.decisions import state_hash
    assert state_hash({"b": 1, "a": "é"}) == "aa58fba8483623be"   # as systemone-proxy's


def test_a_decision_endpoint_gets_the_decision_suites_unheld(deciding):
    fake, rec = deciding
    plan = runner.make_plan(rec, LIGHT)
    assert [s.name for s, _ in plan.suites] == ["decisions", "doc"]
    assert plan.kind == runner.DECIDE and plan.hold is False
    holds = []
    result = runner.run(runner.make_plan(rec, LIGHT, ["doc"]), deadline_s=600,
                        on_item=lambda *a: holds.append(proc.holds().get("tiny.decide")))
    assert holds and not any(holds)                           # never held
    s = result["suites"]["doc"]
    # one row per labelled question: kind a ok, urgent ok, level ok, kind b no, urgent false no,
    # kind c no
    assert (s["ran"], s["passed"]) == (6, 3) and s["score"] == 0.5
    assert s["log_loss"] > 0 and 0 <= s["ece"] <= 1 and s["brier"] > 0
    assert result["kind"] == "decide" and result["held"] is False
    rows = {r["id"]: r for r in store.run_items(result["id"])}
    assert rows["doc-02/urgent"]["passed"] is True and rows["doc-02/urgent"]["p_right"] == 0.9
    assert "right is False" in rows["doc-03/urgent"]["reason"]
    assert rows["doc-02/kind"]["seconds"] == pytest.approx(rows["doc-02/level"]["seconds"])
    assert "calibration" not in fake.requests[0]
    assert result["speed"]["seconds_per_item"] is not None


def test_a_held_decision_eval(deciding):
    fake, rec = deciding
    holds = []
    runner.run(runner.make_plan(rec, LIGHT, ["doc"], hold=True), deadline_s=600,
               on_item=lambda *a: holds.append(proc.holds().get("tiny.decide")))
    assert all(h and h["by"] == "eval" for h in holds) and proc.holds() == {}


def test_an_eval_with_a_calibration_leaves_out_what_it_was_fitted_on(deciding):
    from llm_runner.evals.decisions import state_hash
    fake, rec = deciding
    cal = {"format": "systemone-calibration/1", "name": "kinds", "models": {},
           "examples": [state_hash({"text": "one"})]}
    plan = runner.make_plan(rec, FULL, ["doc"], calibration=cal)
    assert plan.left_out == 1 and [i["id"] for i in plan.suites[0][1]] == ["inline", "doc-03"]
    result = runner.run(plan, deadline_s=None)
    assert all(r["calibration"] == cal for r in fake.requests)
    assert result["calibration"] == {"name": "kinds", "left_out": 1}
    assert all(r.get("calibrated") for r in store.run_items(result["id"]))
    with pytest.raises(runner.EvalError, match="--calibration is for decision endpoints"):
        runner.make_plan(_rec(), LIGHT, calibration=cal)


def test_chat_evals_skip_decision_suites(served):
    fake, rec = served
    plan = runner.make_plan(rec, LIGHT)
    assert plan.skipped["decisions"] == "for decision endpoints"


def test_a_decision_result_is_tied_to_the_proxy_and_the_engine_behind(monkeypatch):
    llama = _rec(port=8083, name="m", pid=4242)
    monkeypatch.setattr(proc, "list_running", lambda: [llama])
    monkeypatch.setattr(store, "_proxy_version", lambda b: "0.5.0")
    import llm_runner.llama_builds as lb
    monkeypatch.setattr(lb, "running", lambda pid: "b12977")
    monkeypatch.setattr(lb, "label", lambda b: b)
    cmd = ["systemone-proxy", "serve", "--backend", "http://127.0.0.1:8083", "--profile", "native"]
    assert store.engine_of("decide", None, 1, cmd) == "decide 0.5.0 on llama b12977"
    a = store.fingerprint_of(cmd, "/m/x.gguf", "decide", "decide 0.5.0 on llama b12977", "", [])
    b = store.fingerprint_of(cmd[:-1] + ["quyet"], "/m/x.gguf", "decide",
                             "decide 0.5.0 on llama b12977", "", [])
    assert a["quality"] != b["quality"]                       # another profile reads it


def test_cli_eval_of_a_decision_endpoint(deciding):
    fake, rec = deciding
    r = CliRunner().invoke(cli.cli, ["eval", "tiny.decide", "--suite", "doc"])
    assert r.exit_code == 0, r.output
    assert "keeps serving its traffic" in r.output
    assert "LOG LOSS" in r.output and "per question" in r.output
    r = CliRunner().invoke(cli.cli, ["evals"])
    assert "tiny.decide" in r.output and "doc" in r.output
