"""Soonest routing: what a request looks like, what a node knows about its
copies, the choice, and gateways in front of engines with a line and a cache."""
from __future__ import annotations

import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler

import pytest
from click.testing import CliRunner

from llm_runner import cli
from llm_runner import config as config_mod
from llm_runner import soonest as so
from llm_runner.cluster import Instance, Unroutable, parse_route
from test_cluster import TOKEN, _node, _rec, _serve

KEY = b"k"


def user(text):
    return {"role": "user", "content": text}


def bot(text, **kw):
    return {"role": "assistant", "content": text, **kw}


def ask(*messages, path="/v1/chat/completions", session=None, key=KEY, **body):
    return so.ask_of({"messages": list(messages), **body}, path, key, session)


# ------------------------------------------------------------ fingerprints --

SYSTEM = {"role": "system", "content": "You are terse."}


def test_a_longer_chat_starts_with_the_shorter_ones_marks():
    a = ask(SYSTEM, user("hi"))
    b = ask(SYSTEM, user("hi"), bot("hello"), user("more"))
    assert [m for m, _ in b.marks[:2]] == [m for m, _ in a.marks]
    assert len(b.marks) == 4 and b.size == b.marks[-1][1] == len("You are terse.hihellomore")
    # Another start changes every mark after it.
    c = ask({**SYSTEM, "content": "You are verbose."}, user("hi"))
    assert not {m for m, _ in c.marks} & {m for m, _ in b.marks}


def test_what_counts_as_the_same_message():
    base = ask(user("hi"), bot("hello")).marks
    assert ask(user([{"type": "text", "text": "hi"}] and "hi"), bot("hello")).marks == base
    assert ask({"role": "user", "content": [{"type": "text", "text": "hi"}]},
               bot("hello")).marks == base
    # Reasoning is dropped by clients and templates, in either shape.
    assert ask(user("hi"), bot("hello", reasoning_content="hmm")).marks == base
    assert ask(user("hi"), bot([{"type": "thinking", "thinking": "hmm"},
                                {"type": "text", "text": "hello"}])).marks == base
    call = {"id": "1", "function": {"name": "f", "arguments": "{}"}}
    with_call = ask(user("hi"), bot("hello", tool_calls=[call])).marks
    assert with_call != base
    assert ask(user("hi"), bot("hello", tool_calls=[{**call, "id": "2"}])).marks == with_call
    # Text can't move from one message to the next unnoticed.
    assert ask(user("ab"), user("c")).marks[-1] != ask(user("a"), user("bc")).marks[-1]


def test_images_count_by_their_bytes():
    def pic(data):
        return user([{"type": "text", "text": "what?"},
                     {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}])
    assert ask(pic("AAAA")).marks == ask(pic("AAAA")).marks != ask(pic("BBBB")).marks
    assert ask(pic("A" * 100_000)).size == so.IMAGE_CHARS + len("what?")


def test_tools_and_system_prompt_are_one_mark():
    tools = [{"type": "function", "function": {"name": "f"}}]
    a = ask(SYSTEM, user("hi"), tools=tools)
    assert len(a.marks) == 2 and a.marks[0][1] > len(SYSTEM["content"])
    assert a.marks[0] != ask(SYSTEM, user("hi")).marks[0]


def test_other_endpoints():
    plain = so.ask_of({"prompt": "x" * 9000, "max_tokens": 5}, "/v1/completions", KEY)
    assert [n for _, n in plain.marks] == [4000, 8000, 9000] and plain.limit == 5
    longer = so.ask_of({"prompt": "x" * 9500}, "/v1/completions", KEY)
    assert longer.marks[:2] == plain.marks[:2] and longer.limit is None
    assert so.ask_of({"prompt": [1, 2, 3]}, "/v1/completions", KEY).marks == ()
    r = so.ask_of({"instructions": "Be brief.", "input": "hi", "max_output_tokens": 9},
                  "/v1/responses", KEY)
    assert len(r.marks) == 2 and r.limit == 9
    emb = so.ask_of({"input": ["a", "b"]}, "/v1/embeddings", KEY)
    assert not emb.writes and emb.marks == ()
    assert so.works("/m/x/v1/chat/completions?a=1") and not so.works("/m/x/tokenize")


@pytest.mark.parametrize("body", [
    None, [], {}, {"messages": None}, {"messages": "x"}, {"messages": [None, 3, "x", []]},
    {"messages": [{"role": None, "content": {"a": 1}}]}, {"input": 5},
    {"messages": [{"role": "user", "content": [None, {"type": 3}, {"type": "text"}]}]},
    {"messages": [{"role": "user", "content": "\ud800"}], "max_tokens": "many"},
    {"messages": [{"role": "assistant", "tool_calls": [None, {"function": 3}]}]},
    {"prompt": "\ud800"}, {"prompt": None}])
def test_any_body_makes_an_ask(body):
    for path in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
        a = so.ask_of(body, path, KEY)
        assert so.from_wire(json.loads(json.dumps(a.wire()))) == a


def test_nothing_readable_leaves_the_gateway():
    a = ask(SYSTEM, user("the secret plan"), session="alice")
    text = json.dumps(a.wire())
    assert "secret" not in text and "alice" not in text and "terse" not in text
    assert ask(SYSTEM, user("the secret plan"), key=b"other").marks != a.marks


def test_a_very_long_chat_keeps_both_ends():
    turns = [user(str(n)) for n in range(1000)]
    a, b = ask(SYSTEM, *turns), ask(SYSTEM, *turns, bot("ok"), user("more"))
    assert len(a.marks) == so.MARKS_FIRST + so.MARKS_LAST
    assert a.marks[0] == b.marks[0] and a.marks[-1] in b.marks


def test_a_wire_ask_is_checked():
    a = so.from_wire({"size": -1, "marks": [["a", 1], ["b"], [3, 3], "x"], "session": 4,
                      "limit": True})
    assert a == so.Ask(0, (("a", 1),), None, None, True)
    assert so.from_wire("x") == so.Ask()
    assert so.valid({"calls": 0, "line": "x"}) is None and so.valid(None) is None
    assert so.valid({"calls": 0, "line": -1, "tokens": 1, "cached": 0, "crowd": 1}) is None
    ok = so.valid({"calls": 1, "line": 2, "tokens": 3, "cached": 1, "crowd": 0, "read": -5})
    assert ok["crowd"] == 1.0 and ok["read"] is None and ok["chat"] is False


# -------------------------------------------------------------- the ledger --

class Node:
    """A ledger with a clock to turn, and one launch."""

    def __init__(self, slots=1, room=4, backend="strata"):
        self.now, self.how = 0.0, (backend, slots, room)
        self.ledger = so.Ledger(lambda: self.now)
        self.pid = 1

    def begin(self, a, ahead=None):
        return self.ledger.begin("m", self.pid, *self.how, a, ahead)

    def load(self, a, outside=False):
        return self.ledger.load("m", self.pid, *self.how, a, outside)

    def serve(self, a, cached=0, prompt=None, out=100, read=10_000, write=100):
        """One whole call, and the reply llama-server or Strata would give."""
        prompt = round(a.size / 4) if prompt is None else prompt
        c = self.begin(a)
        took = (prompt - cached) / read + out / write
        self.now += took
        self.ledger.end(c, True, {"prompt_tokens": prompt, "completion_tokens": out},
                        {"prefill_ms": (prompt - cached) / read * 1000,
                         "prefill_tokens": prompt - cached, "cached_tokens": cached,
                         "decode_ms": out / write * 1000, "decode_tokens_per_s": write})
        return took


LONG = user("x" * 400_000)               # 100,000 tokens


def test_it_learns_sizes_and_speeds():
    n = Node()
    n.serve(ask(LONG))
    at = n.load(ask(LONG, bot("ok"), user("y" * 400)))
    assert at["chat"] and at["read"] == pytest.approx(10_000) and at["write"] == 100
    assert at["cached"] == 100_000 and at["tokens"] == pytest.approx(100_100, abs=5)
    assert at["line"] == 0 and at["calls"] == 0 and at["answer"] == 100
    other = n.load(ask(user("z" * 400)))
    assert not other["chat"] and other["cached"] == 0


def test_a_shared_system_prompt_counts_for_its_length_only():
    n = Node()
    system = {"role": "system", "content": "s" * 40_000}
    n.serve(ask(system, LONG))
    at = n.load(ask(system, user("something else" * 100)))
    assert at["cached"] == 10_000 and not at["chat"]


def test_the_line():
    n = Node()
    n.serve(ask(LONG))                                 # answers take 1 s
    new = ask(user("z" * 400_000))
    n.begin(new)
    assert n.load(new)["line"] == pytest.approx(11.0, abs=0.01)     # 10 s reading, 1 writing
    n.begin(ask(LONG, bot("ok"), user("a")))           # cached: a second
    assert n.load(new)["line"] == pytest.approx(12.0, abs=0.01)
    n.now += 4
    assert n.load(new)["line"] == pytest.approx(8.0, abs=0.01)
    assert n.ledger.counts("m", 1) == {"running": 1, "waiting": 1}


def test_a_long_answer_is_expected_to_go_on():
    n = Node()
    n.serve(ask(user("hi" * 200)))
    c = n.begin(ask(user("hi" * 200)))
    n.now += 60
    later = n.load(ask(user("x")))["line"]
    assert later > 30                                  # not "any moment now"
    n.ledger.end(c, True)
    n.begin(ask(user("hi" * 200), max_tokens=6100))    # its limit ends it at 61 s
    n.now += 60
    assert n.load(ask(user("x")))["line"] == pytest.approx(1.0, abs=0.1)


def test_slots_share_the_line():
    n = Node(slots=2, backend="llama")
    n.serve(ask(user("a" * 400)))
    first = n.begin(ask(user("a" * 400)))
    assert n.load(ask(user("b")))["line"] == 0
    n.begin(ask(user("b" * 400)))
    assert 0 < n.load(ask(user("c")))["line"] < 2
    third = n.begin(ask(user("c" * 400)))
    assert third.started is None
    n.now += 1
    n.ledger.end(first, True)
    assert third.started == n.now                      # its turn
    # Work the ledger didn't see takes a slot too.
    one = Node()
    assert one.load(ask(user("c")))["line"] == 0 < one.load(ask(user("c")), True)["line"]


def test_only_as_many_ahead_as_expected():
    n = Node()
    a = ask(user("hi"))
    n.begin(a, ahead=0)
    with pytest.raises(so.Behind):
        n.begin(a, ahead=0)
    n.begin(a, ahead=1)
    n.begin(a)                                         # doesn't ask: waits
    assert n.ledger.counts("m", 1) == {"running": 1, "waiting": 2}
    paged = Node(slots=None, backend="vllm")           # nothing to wait for
    paged.begin(a)
    paged.begin(a, ahead=0)


def test_a_restarted_engine_has_nothing():
    n = Node()
    n.serve(ask(LONG))
    old = n.begin(ask(LONG))
    n.pid = 2
    at = n.load(ask(LONG, bot("ok"), user("a")))
    assert at["cached"] == 0 and not at["chat"] and at["calls"] == 0
    n.ledger.end(old, True)                            # the old engine's last call
    assert n.load(ask(LONG, bot("ok"), user("a")))["cached"] == 0
    n.ledger.forget(set())
    assert n.ledger.counts("m", 2) == {"running": 0, "waiting": 0}


def test_it_corrects_itself():
    """An engine that keeps one chat, when it said four."""
    n = Node(room=4)
    a, b = ask(LONG), ask(user("y" * 400_000))
    a2 = ask(LONG, bot("ok"), user("more"))
    n.serve(a)
    n.serve(b)
    assert n.load(a2)["cached"] == 100_000
    n.serve(a2, cached=0)                              # it wasn't there
    assert n.load(ask(user("y" * 400_000), bot("ok"), user("?")))["cached"] == 0
    assert n.load(ask(LONG, bot("ok"), user("more"), bot("ok"), user("?")))["chat"]
    # One flaw doesn't last: what is found again makes room again.
    n.serve(ask(LONG, bot("ok"), user("more"), bot("ok"), user("?")), cached=100_000)
    n.serve(b)
    assert n.load(a2)["cached"] > 0


def test_a_chat_is_kept_once():
    n = Node(room=2)
    chat = [LONG]
    n.serve(ask(user("other" * 1000)))
    for turn in range(5):
        n.serve(ask(*chat), cached=100_000 if turn else 0)
        chat += [bot("ok"), user(f"turn {turn}")]
    assert n.load(ask(user("other" * 1000), bot("ok"), user("go on")))["chat"]


def test_a_failed_call_teaches_nothing():
    n = Node()
    n.ledger.end(n.begin(ask(LONG)), False)
    at = n.load(ask(LONG, bot("ok"), user("a")))
    assert not at["chat"] and at["seconds"] is None and at["calls"] == 0


def test_a_named_session():
    n = Node()
    n.serve(ask(LONG, session="s1"))
    rewritten = ask(user("w" * 400_000), session="s1")
    assert n.load(rewritten)["chat"] and n.load(rewritten)["cached"] == 100_000
    assert not n.load(ask(user("w" * 400_000), session="s2"))["chat"]
    n.serve(rewritten, cached=0)                       # the engine had to read it all
    assert n.load(ask(user("w" * 400_000), session="s1"))["cached"] == 100_000


def test_speeds_without_engine_times():
    """vLLM says how many tokens, not how long they took."""
    n = Node(slots=None, room=32, backend="vllm")
    c = n.begin(ask(LONG))
    c.first = 10.0
    n.now = 12.0
    n.ledger.end(c, True, {"prompt_tokens": 100_000, "completion_tokens": 100,
                           "prompt_tokens_details": {"cached_tokens": 0}})
    at = n.load(ask(LONG, bot("ok"), user("a")))
    assert at["read"] == pytest.approx(10_000) and at["write"] == pytest.approx(50)
    assert at["cached"] == 100_000


# -------------------------------------------------------------- the choice --

def copy(id="m", node="a", priority=0, **info):
    return Instance(id, node, priority, False, {"status": "ready", **info})


def load(**kw):
    return {"calls": 0, "line": 0.0, "tokens": 1000, "cached": 0, "chat": False,
            "read": 10_000.0, "write": 100.0, "answer": 100.0, "seconds": 1.0, "crowd": 1.0,
            **kw}


def pick(*pairs, a=None):
    copies = [c for c, _ in pairs]
    return so.choose(copies, {id(c): at for c, at in pairs}, a or so.Ask(size=3500))


A, B = copy(node="a"), copy(node="b", priority=1)


@pytest.mark.parametrize("mine, other, node, why", [
    # The table in docs/scaling.md: a 180,000-token chat, at 10,000 tokens/s.
    (dict(tokens=180_000, cached=179_000, chat=True, line=5, calls=1),
     dict(tokens=180_000), "a", so.CACHED),
    (dict(tokens=180_000, cached=179_000, chat=True, line=40, calls=1),
     dict(tokens=180_000), "b", so.FREE),
    (dict(tokens=3000, line=5, calls=1), dict(tokens=3000), "b", so.FREE),
    (dict(tokens=3000, line=5, calls=1), dict(tokens=3000, line=9, calls=2), "a", so.SHORTEST),
    # Near enough: priority decides...
    (dict(tokens=3000), dict(tokens=3000, write=110.0), "a", so.FREE),
    # ...but not against a free copy, or the one that has the chat.
    (dict(tokens=3000, line=0.2, calls=1), dict(tokens=3000), "b", so.FREE),
    (dict(tokens=3000), dict(tokens=3000, cached=2900, chat=True), "b", so.CACHED),
    # A slow copy only when the line is long.
    (dict(line=1, calls=1), dict(read=1000.0, write=20.0), "a", so.SHORTEST),
    (dict(line=20, calls=4), dict(read=1000.0, write=20.0), "b", so.FREE)])
def test_the_choice(mine, other, node, why):
    got = pick((A, load(**mine)), (B, load(**other)))
    assert (got.copy.node, got.why) == (node, why)


def test_calls_behind_count():
    """Each call for itself would wait for the fast copy; the ones after it
    would wait for all of them."""
    fast, slow = load(line=3.0, calls=4), load(write=20.0)       # 4 s here, 5 s there
    assert pick((A, load(line=3.0, calls=0)), (B, slow)).copy is A
    assert pick((A, fast), (B, slow)).copy is B


def test_a_chat_stays_with_its_model():
    x, y = copy("x", "a"), copy("y", "b")
    x2 = copy("x~2", "a", groups=["x"], copy_of="x")
    held = load(tokens=5000, cached=4900, chat=True, line=60, calls=3)
    got = pick((y, load(tokens=5000)), (x, held), (x2, load(tokens=5000, line=30, calls=2)))
    assert got.copy is x2                              # its model, not its copy at any price
    assert pick((y, load(tokens=5000)), (x, held)).copy is x


def test_a_prompt_too_long_for_a_copy():
    small, big = copy(node="a", request_context=8000), copy(node="b", request_context=256_000)
    got = pick((small, load(tokens=20_000)), (big, load(tokens=20_000, line=30, calls=2)))
    assert got.copy is big
    assert pick((small, load(tokens=20_000))).copy is small      # nothing better: it will say


def test_unknown_speeds_come_from_the_others():
    got = pick((A, load(read=None, write=None, answer=None, tokens=50_000, line=1)),
               (B, load(tokens=50_000)))
    assert got.copy is B and got.finish == pytest.approx(6.0)
    measured = copy(node="b", priority=1, eval={"speed_current": True, "decode_tps": 5})
    assert pick((A, load()), (measured, load(write=None))).finish == pytest.approx(1.1)


def test_a_node_that_does_not_say():
    a = so.Ask(size=3500)
    assert so.guess({}, a)["line"] == 0
    assert so.guess({"load": {"running": 1, "waiting": 1}, "parallel": 1}, a)["line"] == 6.0
    assert so.guess({"parallel": 4}, a, busy=True)["line"] > 0
    assert so.guess({"backend": "vllm", "load": {"running": 9, "waiting": 0}}, a)["line"] == 0


def test_calls_that_only_take_a_while():
    e = so.Ask(writes=False)
    assert pick((A, load(line=2.0, calls=2)), (B, load()), a=e).copy is B
    assert pick((A, load()), (B, load(seconds=0.9)), a=e).copy is A


def test_the_route_header():
    assert parse_route("Soonest", None, None).mode == "soonest"
    with pytest.raises(Unroutable):
        parse_route("sooner", None, None)


# ------------------------------------------------------------ the gateways --

class _Engine(BaseHTTPRequestHandler):
    """llama-server with one slot: a line, a cache of one chat, real timings.
    A prompt token (4 characters) takes 10 µs to read, an answer `ms`."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.server
        if self.path == "/slots":
            return self._reply(200, [{"is_processing": s.slot.locked()}])
        if self.path == "/props":
            return self._reply(200, {"total_slots": 1,
                                     "default_generation_settings": {"n_ctx": 262144}})
        return self._reply(200, {"status": "ok"})

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if getattr(s, "broken", False):
            return self._reply(503, {"error": {"message": "no"}})
        texts = [m["content"] for m in body.get("messages", [])]
        with s.slot:
            had = 0
            for x, y in zip(texts, getattr(s, "cache", [])):
                if x != y:
                    break
                had += len(x) // 4
            s.cache = texts
            n = sum(len(t) // 4 for t in texts)
            read, write = (n - had) * 10e-6, body.get("ms", 5) / 1000
            time.sleep(read + write)
            s.seen.append((body.get("model"), n, had))
        self._reply(200, {"who": s.label, "usage": {
            "prompt_tokens": n, "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": had}},
            "timings": {"prompt_ms": read * 1000, "prompt_n": n - had, "cache_n": had,
                        "predicted_ms": write * 1000, "predicted_per_second": 20 / write}})


def _engine(label):
    e = _serve(_Engine, label)
    e.slot, e.seen, e.cache = threading.Lock(), [], []
    return e


class Reply:
    def __init__(self, status, headers, body):
        self.status, self.who, self.body = status, (body or {}).get("who"), body
        self.why, self.model = headers.get(so.WHY_HEADER), headers.get("X-Llmctl-Model")


def _post(g, model, *messages, path="/v1/chat/completions", headers=None, **body):
    conn = http.client.HTTPConnection("127.0.0.1", g.port, timeout=10)
    conn.request("POST", path, json.dumps({"model": model, "messages": list(messages), **body}),
                 {"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    out = Reply(resp.status, resp.headers, json.loads(resp.read() or b"null"))
    conn.close()
    return out


@pytest.fixture
def pair(tmp_path):
    """A registry and two nodes, each with a copy of `chatty` serving the role
    `chat` of a set."""
    e1, e2 = _engine("n1"), _engine("n2")
    lab, s0 = _node(tmp_path, "lab", 5, [], serve=True)
    url = f"http://127.0.0.1:{lab.port}"
    n1, s1 = _node(tmp_path, "n1", 0, [_rec("chatty", e1.server_address[1])], url)
    n2, s2 = _node(tmp_path, "n2", 1, [_rec("chatty", e2.server_address[1])], url)
    out = {"lab": lab, "n1": n1, "n2": n2, "e1": e1, "e2": e2, "tmp": tmp_path}

    def beat():
        for _ in range(2):
            for g in (lab, n1, n2):
                g.heartbeat_once()
    out["beat"] = beat
    for g in (n1, n2):
        # Each gateway of a real cluster keeps its state in its own directory.
        g.local.serving.path = tmp_path / f"{g.node}-roles.json"
        g.local.serving.add("chatty", "chat", "notes")
        g.local.ask_props(g.local.models()[0])
    time.sleep(0.1)
    beat()
    yield out
    for s in (e1, e2, s0, s1, s2):
        s.shutdown()


def _busy(pair, g, model, ms, **kw):
    """Start a call that takes `ms`, and wait until its engine works on it."""
    t = threading.Thread(target=_post, args=(g, model, user("hold")), kwargs={"ms": ms, **kw})
    t.start()
    until = time.monotonic() + 2
    while not (pair["e1"].slot.locked() or pair["e2"].slot.locked()):
        assert time.monotonic() < until
        time.sleep(0.002)
    return t


def test_a_chat_comes_back_to_its_copy(pair):
    lab, text = pair["lab"], "x" * 400_000             # 1 s to read
    first = _post(lab, "role:chat", user(text))
    assert (first.who, first.why) == ("n1", so.FREE)
    # The other copy, while the first is held up: the chat lives there now.
    other = "y" * 400_000
    hold = _busy(pair, lab, "chatty@n1", 300)
    second = _post(lab, "chat", user(other))
    hold.join()
    assert second.who == "n2"
    for g in (lab, pair["n1"], pair["n2"]):            # whichever gateway takes the call
        again = _post(g, "role:chat", user(other), bot("ok"), user(f"via {g.node}"))
        assert (again.who, again.why) == ("n2", so.CACHED)
    assert pair["e2"].seen[-1][2] >= 100_000           # and nothing was read twice


def test_the_metrics_and_the_list(pair):
    lab, text = pair["lab"], "x" * 400_000
    _post(lab, "role:chat", user(text))
    _post(lab, "role:chat", user(text), bot("ok"), user("more"))
    until = time.monotonic() + 2                       # counted just after the reply
    while 'why="cached"' not in (text := lab.metrics.render()) and time.monotonic() < until:
        time.sleep(0.01)
    assert 'llmctl_soonest_calls_total{model="chatty",node="n1",why="free"} 1' in text
    assert 'llmctl_soonest_calls_total{model="chatty",node="n1",why="cached"} 1' in text
    for kind in ("expected", "real"):
        assert f'llmctl_soonest_cached_tokens_total{{model="chatty",node="n1",kind="{kind}"}} ' \
               "100000" in text
    assert "llmctl_soonest" in text and "llmctl_soonest_calls_total{" not in \
        pair["n1"].metrics.render()                    # counted where the call came in
    hold = _busy(pair, pair["n1"], "chatty@n1", 300)
    pair["beat"]()
    nodes = {n["node"]: n for n in lab.model_list()[0]["llmctl"]["nodes"]}
    hold.join()
    assert nodes["n1"]["load"] == {"running": 1, "waiting": 0, "last_hour": 2}
    assert nodes["n2"]["load"] == {"running": 0, "waiting": 0, "last_hour": 0}


def test_many_at_once_use_both_copies(pair):
    lab = pair["lab"]
    t0 = time.monotonic()
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda n: _post(lab, "role:chat", user(f"q{n}"), ms=100), range(8)))
    took = time.monotonic() - t0
    assert all(r.status == 200 for r in got)
    assert {pair["e1"].label: len(pair["e1"].seen), "n2": len(pair["e2"].seen)} \
        == {"n1": 4, "n2": 4}
    assert took < 0.75                                 # one copy would take 0.8


def test_a_crowd_through_every_gateway(pair):
    gates = [pair["lab"], pair["n1"], pair["n2"]]
    with ThreadPoolExecutor(30) as ex:
        got = list(ex.map(lambda n: _post(gates[n % 3], "role:chat", user(f"q{n}"), ms=30),
                          range(30)))
    assert all(r.status == 200 for r in got)
    assert abs(len(pair["e1"].seen) - len(pair["e2"].seen)) <= 6
    for g in gates[1:]:
        m = g.local.models()[0]
        assert g.local.ledger.counts("chatty", m.pid) == {"running": 0, "waiting": 0}


def test_who_is_routed_soonest(pair):
    lab, n1 = pair["lab"], pair["n1"]
    # By id: priority, as 1.x promises, unless asked otherwise.
    assert _post(lab, "chatty", user("hi")).why is None
    assert _post(lab, "chatty", user("hi"), headers={"X-Llmctl-Route": "soonest"}).why == so.FREE
    assert _post(lab, "role:chat", user("hi"), headers={"X-Llmctl-Route": "priority"}).why is None
    assert _post(lab, "role:chat", user("hi"), path="/m/chat/v1/chat/completions").why == so.FREE
    assert _post(lab, "chatty@n2", user("hi"),
                 headers={"X-Llmctl-Route": "soonest"}).why == so.ONLY
    assert _post(lab, "role:chat", user("hi"), headers={"X-Llmctl-Route": "x"}).status == 400
    config_mod.update(gateway_route="soonest")         # this machine's gateway, at once
    assert _post(lab, "chatty", user("hi")).why == so.FREE
    assert _post(lab, "chatty", user("hi"), headers={"X-Llmctl-Route": "priority"}).why is None
    config_mod.update(gateway_route=None)
    assert _post(lab, "chatty", user("hi")).why is None
    # One copy left: nothing to choose, so nothing changes.
    pair["n2"].local.serving.release("chat", "notes")
    pair["beat"]()
    assert _post(lab, "role:chat", user("hi")).why is None
    assert n1.spill


def test_a_copy_that_fails(pair):
    lab = pair["lab"]
    pair["e1"].broken = True
    got = _post(lab, "role:chat", user("hi"))
    assert (got.status, got.who) == (200, "n2")
    pair["e2"].broken = True
    assert _post(lab, "role:chat", user("hi")).status == 503
    pair["e1"].broken = pair["e2"].broken = False
    assert _post(lab, "role:chat", user("hi")).who == "n1"


def test_an_older_node_is_judged_by_its_heartbeat(pair, monkeypatch):
    lab, n1 = pair["lab"], pair["n1"]
    monkeypatch.setattr(so, "LOAD_PATH", "/node/v1/unheard-of")     # both answer 404
    assert _post(lab, "role:chat", user("hi")).who == "n1"
    hold = _busy(pair, lab, "chatty@n1", 300)
    t0 = time.monotonic()
    got = _post(lab, "role:chat", user("hi"))          # n1 says busy; n2 it is
    assert got.who == "n2" and time.monotonic() - t0 < 0.25
    hold.join()
    assert n1.local.ledger.counts("chatty", n1.local.models()[0].pid)["running"] == 0


def test_a_slow_answer_does_not_hold_the_call_up(pair, monkeypatch):
    lab, n1 = pair["lab"], pair["n1"]
    real = n1.local.loads
    monkeypatch.setattr(n1.local, "loads", lambda *a: time.sleep(1) or real(*a))
    t0 = time.monotonic()
    assert _post(lab, "role:chat", user("hi")).status == 200
    assert time.monotonic() - t0 < 0.5


def test_the_load_needs_the_token(pair):
    def asked(headers, body=b'{"models": ["chatty"], "ask": {}}'):
        conn = http.client.HTTPConnection("127.0.0.1", pair["n1"].port, timeout=5)
        conn.request("POST", so.LOAD_PATH, body, headers)
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    assert asked({})[0] == 401
    assert asked({"X-Llmctl-Token": "guess"})[0] == 401
    status, out = asked({"X-Llmctl-Token": TOKEN})
    assert status == 200 and out["loads"]["chatty"]["calls"] == 0
    for bad in (b"", b"[]", b"{", b'{"models": 3}'):
        assert asked({"X-Llmctl-Token": TOKEN}, bad)[0] == 400


def test_a_client_cannot_claim_a_place_in_line(pair):
    """X-Llmctl-Ahead means something from another gateway only."""
    n1 = pair["n1"]
    hold = _busy(pair, n1, "chatty@n1", 200)
    assert _post(n1, "chatty@n1", user("hi"), headers={so.AHEAD_HEADER: "0"}).status == 200
    hold.join()


def test_two_copies_on_one_machine(tmp_path):
    """`run --again`: the copy that was chosen gets the call, also over a hop."""
    e1, e2 = _engine("one"), _engine("two")
    lab, s0 = _node(tmp_path, "lab", 5, [], serve=True)
    n1, s1 = _node(tmp_path, "n1", 0, [_rec("chatty", e1.server_address[1]),
                                       _rec("chatty~2", e2.server_address[1])],
                   f"http://127.0.0.1:{lab.port}")
    n1.local.serving.path = tmp_path / "n1-roles.json"
    for name in ("chatty", "chatty~2"):
        n1.local.serving.add(name, "chat", "notes")
    for m in n1.local.models():
        n1.local.ask_props(m)
    time.sleep(0.1)
    for _ in range(2):
        for g in (lab, n1):
            g.heartbeat_once()
    try:
        text = "x" * 400_000
        for g in (n1, lab):
            assert _post(g, "role:chat", user(g.node + text)).who == "one"
            t = threading.Thread(target=_post, args=(g, "role:chat", user(g.node + text),
                                                     bot("ok"), user("?")), kwargs={"ms": 300})
            t.start()
            time.sleep(0.1)
            # Its copy is busy for less time than the other would need to read it.
            got = _post(g, "role:chat", user(g.node + text), bot("ok"), user("and?"))
            t.join()
            assert (got.who, got.why, got.model) == ("one", so.CACHED, "chatty")
        assert e2.seen == []
    finally:
        for s in (e1, e2, s0, s1):
            s.shutdown()


# ---------------------------------------------------------------- commands --

def test_config_route():
    def run(*args):
        r = CliRunner().invoke(cli.cli, ["config", "route", *args])
        return r.exit_code, r.output.strip()
    assert run() == (0, "default")
    assert run("soonest")[0] == 0 and run() == (0, "soonest")
    assert config_mod.load()["gateway_route"] == "soonest"
    assert run("fastest")[0] == 2
    assert run("default")[0] == 0 and "gateway_route" not in config_mod.load()


def test_ps_all_shows_calls(pair, monkeypatch):
    lab = pair["lab"]
    hold = _busy(pair, pair["n1"], "chatty@n1", 300)
    pair["beat"]()
    monkeypatch.setattr(cli, "_gateway_record", lambda: type("R", (), {"port": lab.port})())
    out = CliRunner().invoke(cli.cli, ["ps", "--all"]).output
    hold.join()
    assert "CALLS/H" in out and "CARD" not in out and "GPU" not in out     # one card each
    assert next(x for x in out.splitlines() if " n1 " in x).split("8192")[1].split()[0] == "-"
    for to in ("n1", "n1", "n2"):                       # lab forwards; the node counts
        _post(lab, f"chatty@{to}", user("hi"))
    time.sleep(0.05)
    pair["beat"]()
    out = CliRunner().invoke(cli.cli, ["ps", "--all"]).output
    assert "75% (3)" in next(x for x in out.splitlines() if " n1 " in x)     # + the held one
    assert "25% (1)" in next(x for x in out.splitlines() if " n2 " in x)


def test_ps_all_shows_cards_once_a_model_has_one(pair, monkeypatch):
    lab, real = pair["lab"], cli._gateway_get

    def on_cards(port, path):
        data = real(port, path)
        if path == "/v1/models":
            data["data"][0]["llmctl"]["nodes"][0]["gpus"] = [0, 1]
        return data
    monkeypatch.setattr(cli, "_gateway_get", on_cards)
    monkeypatch.setattr(cli, "_gateway_record", lambda: type("R", (), {"port": lab.port})())
    out = CliRunner().invoke(cli.cli, ["ps", "--all"]).output
    lines = out.splitlines()                   # the gateway's own log comes first
    top = next(i for i, x in enumerate(lines) if x.startswith("  MODEL"))
    head, _, n1, n2 = lines[top:top + 4]
    at = head.index("CARD")
    assert n1[at:].startswith("0,1  -") and n2[at:].startswith("     -")
    assert head.index("CALLS/H") == at + 5 and "CARD = the GPUs" in out


def test_calls_text():
    def texts(*hours):
        return cli._calls_texts([{"running": 0, "last_hour": h} for h in hours])
    assert texts(7) == ["100% (7)"] and texts(0) == ["-"] and texts(0, 0) == ["-", "-"]
    assert texts(3, 0) == ["100% (3)", "0% (0)"]
    assert texts(999, 1) == [">99% (999)", "<1% (1)"]
    assert cli._calls_texts([{"last_hour": 4}, {"running": 1}, None]) == ["4", "", ""]  # older
