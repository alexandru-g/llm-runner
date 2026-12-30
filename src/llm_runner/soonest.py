"""Which copy of a model finishes a call soonest (docs/scaling.md, part 3).

    finish = waiting in line
           + reading the tokens it doesn't have cached
           + writing the answer
           + the network round trip

and what that costs the calls behind it (:data:`BEHIND`).

- :func:`ask_of` turns a request into what the choice needs: its size and a
  running fingerprint of its conversation (no text).
- :class:`Ledger`, on the machine that runs the copies, knows each launch's
  calls, the chats its engine still has cached and its speeds, all learned
  from the calls that pass through and their replies.
- :func:`choose` compares the copies.

Everything here is in memory: a restarted gateway costs each chat one re-read.
"""
from __future__ import annotations

import heapq
import hmac
import json
import threading
import time
from dataclasses import dataclass, field

LOAD_PATH = "/node/v1/load"
# On a hop: "I expect this many calls ahead of mine". If there are more by now
# and the call would have to wait, the node answers `busy` and the caller
# chooses again.
AHEAD_HEADER = "X-Llmctl-Ahead"
SESSION_HEADER = "X-Llmctl-Session"
WHY_HEADER = "X-Llmctl-Why"
CACHED, FREE, SHORTEST, ONLY = "cached", "free", "shortest-line", "only"

ASK_WITHIN = 0.15            # s a gateway waits for the other nodes' loads
ROUNDS = 10                  # times a call chooses again before it just queues
TIE_SHARE, TIE_SECONDS = 1.10, 0.5

MARK_BYTES = 8
MARKS_FIRST, MARKS_LAST = 2, 126       # of a long conversation, the ends are enough
CHUNK = 4000                           # chars between marks in a plain prompt
IMAGE_CHARS = 4000                     # an image counts as this much text
TOKENS_PER_CHAR = 1 / 3.5              # until replies say better
READ_SPEED, WRITE_SPEED = 1000.0, 30.0           # tokens/s, when nobody knows
ANSWER_TOKENS, CALL_SECONDS = 500.0, 3.0         # likewise
# Measured on 54,882 calls: one that has been writing for t seconds needs, on
# average, a whole mean answer more plus about this share of t.
STILL_WRITING = 0.6
# How much each other call in progress slows one down, by engine: Strata's
# slots share one stream of work, vLLM and SGLang batch well.
CROWDING = {"strata": 1.0, "llama": 0.5, "vllm": 0.1, "sglang": 0.1}
# Chats an engine is taken to keep when it doesn't say (it pages its cache).
PAGED_CHATS = 32
# What a call costs the ones that come after it, counted beside its own finish:
# they wait while it is served. As many are taken to come as are there now.
# Without this every call queues on the fastest copy (scripts/replay_routing.py;
# also counting the chat it pushes out of the cache made no difference).
BEHIND = 1.0
MISS_TOKENS = 500            # an expected hit smaller than this proves nothing

# Requests that put an engine to work, by the end of their path. The others
# (/tokenize, /props, ...) aren't counted as calls.
_WORK = ("/chat/completions", "/completions", "/completion", "/responses", "/messages",
         "/embeddings", "/embedding", "/rerank", "/reranking", "/score", "/classify",
         "/systemone", "/decisions", "/ocr")
# The ones that write an answer to a prompt (the rest just take a while).
_WRITES = ("/chat/completions", "/completions", "/completion", "/responses", "/messages")


def works(path: str) -> bool:
    return path.partition("?")[0].rstrip("/").endswith(_WORK)


# ---------------------------------------------------------------- the ask --

@dataclass(frozen=True)
class Ask:
    """A request, as far as choosing a copy goes."""
    size: int = 0                                # characters
    marks: tuple[tuple[str, int], ...] = ()      # (fingerprint so far, size so far)
    limit: int | None = None                     # the most tokens it may answer
    session: str | None = None                   # X-Llmctl-Session, fingerprinted
    writes: bool = True                          # it has a prompt and an answer

    def wire(self) -> dict:
        return {"size": self.size, "marks": [list(m) for m in self.marks],
                "limit": self.limit, "session": self.session, "writes": self.writes}


def _count(x: object) -> int | None:
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def from_wire(doc: object) -> Ask:
    """An :class:`Ask` from another gateway; whatever is malformed is left out."""
    d = doc if isinstance(doc, dict) else {}
    marks = []
    for m in (d.get("marks") if isinstance(d.get("marks"), list) else [])[
            :MARKS_FIRST + MARKS_LAST]:
        if isinstance(m, list) and len(m) == 2 and isinstance(m[0], str) \
                and _count(m[1]) is not None:
            marks.append((m[0][:64], m[1]))
    session = d.get("session")
    return Ask(_count(d.get("size")) or 0, tuple(marks), _count(d.get("limit")),
               session[:64] if isinstance(session, str) else None, d.get("writes") is not False)


def _parts(content: object) -> tuple[list, int]:
    """A message's content in one shape (a plain string and its one text part
    are the same), and its size in characters. Reasoning is left out: clients
    and chat templates drop it from earlier turns."""
    if content is None:
        return [], 0
    if isinstance(content, str):
        return [content], len(content)
    if not isinstance(content, list):
        text = json.dumps(content)
        return [text], len(text)
    out: list = []
    size = 0
    for p in content:
        kind = p.get("type") if isinstance(p, dict) else None
        if isinstance(p, str) or (isinstance(kind, str) and isinstance(p.get("text"), str)
                                  and "reasoning" not in kind):
            text = p if isinstance(p, str) else p["text"]
            out.append(text)
            size += len(text)
        elif isinstance(kind, str) and ("reasoning" in kind or "thinking" in kind):
            continue
        elif isinstance(kind, str) and "image" in kind:
            out.append(p)                       # by its bytes: the whole data URL
            size += IMAGE_CHARS
        else:
            text = json.dumps(p)
            out.append(text)
            size += len(text)
    return out, size


def _message(m: object) -> tuple[bytes, int]:
    if not isinstance(m, dict):
        text = json.dumps(m)
        return text.encode(), len(text)
    parts, size = _parts(m.get("content", m.get("output")))
    calls = []
    for c in m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else []:
        fn = c.get("function") if isinstance(c, dict) else None
        calls.append([fn.get("name"), fn.get("arguments")] if isinstance(fn, dict) else c)
    if m.get("type") == "function_call":        # /v1/responses
        calls.append([m.get("name"), m.get("arguments")])
    if calls:
        size += len(json.dumps(calls))
    return json.dumps([m.get("role") or m.get("type"), parts, calls]).encode(), size


def _is_system(m: object) -> bool:
    return isinstance(m, dict) and m.get("role") in ("system", "developer")


def ask_of(payload: object, path: str, key: bytes, session: str | None = None) -> Ask:
    """What ``payload``, a request to ``path``, looks like. ``key`` (the
    cluster token) makes the fingerprints useless to anyone without it."""
    path = path.partition("?")[0].rstrip("/")
    if session:
        session = hmac.new(key, b"session:" + session.encode(), "sha256").digest()[
            :MARK_BYTES].hex()
    if not isinstance(payload, dict) or not path.endswith(_WRITES):
        return Ask(writes=False, session=None)
    limits = [n for k in ("max_completion_tokens", "max_tokens", "max_output_tokens",
                          "n_predict") if (n := _count(payload.get(k)))]
    h = hmac.new(key, b"chat:", "sha256")
    marks: list[tuple[str, int]] = []
    size = 0

    def mark() -> None:
        marks.append((h.copy().digest()[:MARK_BYTES].hex(), size))

    prompt = payload.get("prompt")
    if "messages" not in payload and "input" not in payload:
        if isinstance(prompt, str):
            for at in range(0, len(prompt), CHUNK):
                piece = prompt[at:at + CHUNK]
                h.update(piece.encode("utf-8", "replace"))
                size += len(piece)
                mark()
        elif prompt is not None:                # tokens, or several prompts
            size = len(json.dumps(prompt))
    else:
        items = payload.get("messages", payload.get("input"))
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        items = items if isinstance(items, list) else []
        head = [payload[k] for k in ("tools", "functions", "system", "instructions")
                if payload.get(k)]
        n = 0
        while n < len(items) and _is_system(items[n]):
            n += 1
        if head:
            text = json.dumps(head)
            h.update(text.encode())
            size += len(text)
        for m in items[:n]:
            data, chars = _message(m)
            h.update(len(data).to_bytes(4, "big") + data)
            size += chars
        if head or n:
            mark()
        for m in items[n:]:
            data, chars = _message(m)
            h.update(len(data).to_bytes(4, "big") + data)
            size += chars
            mark()
    if len(marks) > MARKS_FIRST + MARKS_LAST:
        marks = marks[:MARKS_FIRST] + marks[-MARKS_LAST:]
    return Ask(size, tuple(marks), min(limits) if limits else None, session)


# ------------------------------------------------------------- the ledger --

@dataclass
class _Chat:
    marks: frozenset
    last: str | None
    session: str | None
    size: int                    # characters


@dataclass(eq=False)
class Call:
    """One call to a launch, from the moment it is taken until its reply ends."""
    launch: "_Launch"
    ask: Ask
    tokens: float
    cached: float
    chat: _Chat | None           # the chat its cached part comes from
    taken: float
    started: float | None = None        # when it left the line, as far as we know
    first: float | None = None          # the first byte of a streamed reply
    others: int = 0                     # calls in progress beside it at the start


@dataclass(eq=False)
class _Launch:
    pid: int | None
    backend: str = ""
    slots: int | None = None
    room: int = 1                       # chats the engine is taken to keep...
    most: int = 1                       # ...and the most it says it can
    calls: list[Call] = field(default_factory=list)          # oldest first
    chats: list[_Chat] = field(default_factory=list)         # most recent first
    per_char: float | None = None       # tokens per character
    read: float | None = None           # tokens/s, alone on the engine
    write: float | None = None
    answer: float | None = None         # tokens
    seconds: float | None = None        # a whole call, line excluded

    def tokens(self, chars: float) -> float:
        return chars * (self.per_char or TOKENS_PER_CHAR)

    def match(self, ask: Ask) -> tuple[_Chat | None, int, bool]:
        """The chat that shares the longest start with ``ask``, how much of
        it (characters), and whether ``ask`` carries that chat on."""
        best: tuple[_Chat | None, int, bool] = (None, 0, False)
        for chat in self.chats:
            if ask.session and chat.session == ask.session:
                return chat, min(chat.size, ask.size), True
            shared = max((size for m, size in ask.marks if m in chat.marks), default=0)
            goes_on = any(m == chat.last for m, _ in ask.marks[:-1])
            if (goes_on, shared) > (best[2], best[1]) and shared:
                best = (chat, shared, goes_on)
        return best

    def crowd(self, others: int) -> float:
        return 1 + CROWDING.get(self.backend, 0.5) * others

    def left(self, call: Call, now: float) -> float:
        """Seconds ``call`` still needs once it has left the line."""
        spent = max(0.0, now - (call.started if call.started is not None else now))
        if not call.ask.writes:
            mean = self.seconds or CALL_SECONDS
            return max(mean - spent, STILL_WRITING * spent, 0.0)
        speed = self.write or WRITE_SPEED
        reading = max(0.0, call.tokens - call.cached) / (self.read or READ_SPEED)
        if call.first is not None and call.started is not None:
            reading = min(reading, max(0.0, call.first - call.started))
        mean = (self.answer or ANSWER_TOKENS) / speed
        most = call.ask.limit / speed if call.ask.limit else float("inf")
        if spent < reading:
            return reading - spent + min(mean, most)
        writing = spent - reading
        return max(0.0, min(mean + STILL_WRITING * writing, most - writing))

    def line(self, now: float, outside: bool = False) -> float:
        """Seconds until a call taken now would start. ``outside``: the engine
        is busy with something that didn't come through here."""
        if self.slots is None:                   # it takes what comes, until it says no
            return (self.seconds or CALL_SECONDS) if outside else 0.0
        ends = [self.left(c, now) for c in self.calls]
        if outside:
            ends.insert(0, self.seconds or CALL_SECONDS)
        heap = sorted(ends[:self.slots])
        if len(heap) < self.slots:
            return 0.0
        for more in ends[self.slots:]:
            heapq.heapreplace(heap, heap[0] + more)
        return heap[0]


def _learn(old: float | None, new: float, weight: float = 0.2) -> float:
    return new if old is None else old + weight * (new - old)


class Behind(Exception):
    """More calls got in line than the caller of :meth:`Ledger.begin` chose by."""


class Ledger:
    """What this machine knows about the calls to its own models."""

    def __init__(self, clock=time.monotonic):
        self._lock = threading.Lock()
        self._launches: dict[str, _Launch] = {}
        self._clock = clock

    def _of(self, name: str, pid: int | None, backend: str, slots: int | None,
            room: int) -> _Launch:
        """The launch's entry: a new one when its engine is another process."""
        at = self._launches.get(name)
        if at is None or at.pid != pid:
            at = self._launches[name] = _Launch(pid, backend, slots, room, room)
        if at.most != room:                      # the engine has told us meanwhile
            at.room = at.most = room
        at.slots = slots
        return at

    def forget(self, names: set[str]) -> None:
        """Drop the launches that aren't among ``names`` any more."""
        with self._lock:
            for gone in set(self._launches) - names:
                del self._launches[gone]

    def begin(self, name: str, pid: int | None, backend: str, slots: int | None, room: int,
              ask: Ask, ahead: int | None = None) -> Call:
        """Take a call. Raises :class:`Behind` when it would have to wait
        behind more calls than ``ahead``, the number its gateway chose by."""
        with self._lock:
            at = self._of(name, pid, backend, slots, room)
            now = self._clock()
            if ahead is not None and slots is not None and len(at.calls) >= slots \
                    and len(at.calls) > ahead:
                raise Behind
            chat, chars, _ = at.match(ask)
            tokens = at.tokens(ask.size)
            call = Call(at, ask, tokens, min(at.tokens(chars), tokens), chat, now)
            at.calls.append(call)
            self._start(at, now)
            return call

    @staticmethod
    def _start(at: _Launch, now: float) -> None:
        """The oldest calls, as many as there are slots, are being worked on."""
        running = at.calls if at.slots is None else at.calls[:at.slots]
        for c in running:
            if c.started is None:
                c.started, c.others = now, len(running) - 1

    def end(self, call: Call, ok: bool, usage: dict | None = None,
            timings: dict | None = None) -> None:
        """Its reply is over: ``ok`` when the engine answered 200 (whether or
        not the client stayed). Learn from what the reply says."""
        with self._lock:
            now, at = self._clock(), call.launch
            if call in at.calls:
                at.calls.remove(call)
            self._start(at, now)
            if not ok:
                return
            self._measure(at, call, now, usage or {}, timings or {})
            if not call.ask.writes or not (call.ask.marks or call.ask.session):
                return
            self._check(at, call, usage or {}, timings or {})
            self._remember(at, call.ask)

    def _measure(self, at: _Launch, call: Call, now: float, usage: dict, t: dict) -> None:
        started = call.started if call.started is not None else call.taken
        took = max(1e-3, now - started)
        crowd = at.crowd(call.others)
        prompt = _count(usage.get("prompt_tokens"))
        cached = cached_tokens(usage, t)
        answer = _count(usage.get("completion_tokens"))
        if prompt is None and _number(t.get("prefill_tokens")) is not None:
            prompt = int(t["prefill_tokens"] + (_number(t.get("cached_tokens")) or 0))
        read_ms, write_ms = _number(t.get("prefill_ms")), _number(t.get("decode_ms"))
        speed = _number(t.get("decode_tokens_per_s"))
        if answer is None and speed and write_ms:
            answer = round(speed * write_ms / 1000)
        # The engine's own times leave the line out; ours can only guess at it.
        whole = (read_ms + write_ms) / 1000 if read_ms is not None and write_ms is not None \
            else took
        at.seconds = _learn(at.seconds, whole / crowd, 0.1)
        if answer is not None:
            at.answer = _learn(at.answer, answer, 0.1)
        if prompt and call.ask.size >= 200:
            at.per_char = _learn(at.per_char, prompt / call.ask.size)
        fresh = _number(t.get("prefill_tokens"))
        if fresh is None and prompt is not None:
            fresh = prompt - (cached or 0)
        reading = read_ms / 1000 if read_ms is not None else \
            call.first - started if call.first is not None else None
        # Short prompts measure the overhead, not the reading.
        if fresh and fresh >= 200 and reading and reading > 0:
            at.read = _learn(at.read, fresh / reading * crowd)
        if not speed and answer and answer >= 20 and call.first is not None \
                and now > call.first:
            speed = answer / (now - call.first)
        if speed and (answer is None or answer >= 20):
            at.write = _learn(at.write, speed * crowd)

    @staticmethod
    def _check(at: _Launch, call: Call, usage: dict, t: dict) -> None:
        """Did the engine have what we expected? If not, it keeps fewer chats
        than we thought: only those more recent than the one it lost."""
        real = cached_tokens(usage, t)
        if real is None or call.chat not in at.chats or call.cached < MISS_TOKENS:
            return
        newer = at.chats.index(call.chat)
        if real < call.cached / 2:
            at.room = max(1, min(at.room, newer))
            at.chats.remove(call.chat)
        elif newer == at.room - 1 and at.room < at.most:
            at.room += 1                        # the oldest was still there

    @staticmethod
    def _remember(at: _Launch, ask: Ask) -> None:
        known = {m for m, _ in ask.marks}
        at.chats = [c for c in at.chats if not (
            (c.last in known) if c.last else c.session == ask.session)
            and not (ask.session and c.session == ask.session)]
        at.chats.insert(0, _Chat(frozenset(known), ask.marks[-1][0] if ask.marks else None,
                                 ask.session, ask.size))
        del at.chats[at.room:]

    def counts(self, name: str, pid: int | None) -> dict:
        """``{running, waiting}`` calls that came through a gateway."""
        with self._lock:
            at = self._launches.get(name)
            n = len(at.calls) if at is not None and at.pid == pid else 0
            running = n if at is None or at.slots is None else min(n, at.slots)
            return {"running": running, "waiting": n - running}

    def load(self, name: str, pid: int | None, backend: str, slots: int | None, room: int,
             ask: Ask, outside: bool = False) -> dict:
        """What :func:`choose` needs to know about a launch for ``ask``."""
        with self._lock:
            at = self._of(name, pid, backend, slots, room)
            now = self._clock()
            _, chars, goes_on = at.match(ask)
            tokens = at.tokens(ask.size)
            running = len(at.calls) if slots is None else min(len(at.calls), slots - 1)
            return {"calls": len(at.calls), "line": round(at.line(now, outside), 3),
                    "tokens": round(tokens), "cached": round(min(at.tokens(chars), tokens)),
                    "chat": goes_on, "read": at.read, "write": at.write, "answer": at.answer,
                    "seconds": at.seconds, "crowd": at.crowd(max(0, running))}


def _number(x: object) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def cached_tokens(usage: dict | None, timings: dict | None) -> int | None:
    """How much of the prompt the engine says it had cached."""
    n = _number((timings or {}).get("cached_tokens"))
    if n is None:
        details = (usage or {}).get("prompt_tokens_details")
        n = _number(details.get("cached_tokens")) if isinstance(details, dict) else None
    return None if n is None else int(n)


def waited(took: float, timings: dict | None) -> float | None:
    """Seconds a call that took ``took`` spent in line, by the engine's times."""
    t = timings or {}
    read, write = _number(t.get("prefill_ms")), _number(t.get("decode_ms"))
    return None if read is None or write is None else max(0.0, took - (read + write) / 1000)


# -------------------------------------------------------------- the choice --

@dataclass(frozen=True)
class Choice:
    copy: object                 # a cluster.Instance
    why: str
    finish: float                # seconds from now
    line: float
    cached: int


def guess(info: dict, ask: Ask, busy: bool = False) -> dict:
    """A load for a copy whose node didn't say (an older llmctl, no answer in
    time): its last heartbeat's counts, and nothing cached. ``busy``: it has
    just turned this call away."""
    at = info.get("load") if isinstance(info.get("load"), dict) else {}
    n = (_count(at.get("running")) or 0) + (_count(at.get("waiting")) or 0)
    # vLLM and SGLang without a limit of their own take what comes.
    slots = _count(info.get("parallel")) or (
        256 if info.get("backend") in ("vllm", "sglang") else 1)
    ahead = max(n, slots) if busy else n
    return {"calls": n, "line": max(0, ahead - slots + 1) / slots * CALL_SECONDS,
            "tokens": round(ask.size * TOKENS_PER_CHAR), "cached": 0, "chat": False,
            "read": None, "write": None, "answer": None, "seconds": None, "crowd": 1.0,
            "guessed": True}


def valid(load: object) -> dict | None:
    """A load as another node sent it, or None when it isn't one."""
    if not isinstance(load, dict):
        return None
    needed = {k: _number(load.get(k)) for k in ("calls", "line", "tokens", "cached", "crowd")}
    if any(v is None or not 0 <= v < float("inf") for v in needed.values()):
        return None
    speeds = {k: v if (v := _number(load.get(k))) and 0 < v < float("inf") else None
              for k in ("read", "write", "answer", "seconds")}
    return {**needed, **speeds, "calls": int(needed["calls"]), "cached": int(needed["cached"]),
            "crowd": max(1.0, needed["crowd"]), "chat": load.get("chat") is True}


def _mean(values: list) -> float | None:
    known = [v for v in values if v]
    return sum(known) / len(known) if known else None


def choose(copies: list, loads: dict[int, dict], ask: Ask) -> Choice:
    """The copy to send ``ask`` to, among ``copies`` (in their usual order:
    the first is where the call would go without this). ``loads`` by the
    copy's ``id()``; each may have ``rtt``, the seconds its node took to say.

    A chat stays with the model that has been answering it, whatever the
    others would do."""
    held = [c for c in copies if loads[id(c)].get("chat")]
    if held:
        base = max(held, key=lambda c: loads[id(c)]["cached"]).base
        copies = [c for c in copies if c.base == base]
    answer = _mean([loads[id(c)].get("answer") for c in copies]) or ANSWER_TOKENS
    if ask.limit:
        answer = min(answer, ask.limit)

    def speed(c, key: str, default: float) -> float:
        ev = c.info.get("eval")
        known = loads[id(c)].get(key)
        if not known and key == "write" and isinstance(ev, dict) and ev.get("speed_current"):
            known = _number(ev.get("decode_tps"))
        return known or _mean([loads[id(o)].get(key) for o in copies]) or default

    def finish(c) -> tuple[float, float]:
        """When the call would be done there, and what that costs in all."""
        at = loads[id(c)]
        wait = at["line"] + (at.get("rtt") or 0.0)
        if not ask.writes:
            own = speed(c, "seconds", CALL_SECONDS) * at["crowd"]
            return wait + own, wait + own + BEHIND * at["calls"] * own
        window = c.info.get("request_context") or c.info.get("context")
        if window and at["tokens"] > window:
            return float("inf"), float("inf")    # it would only say so
        reading = (at["tokens"] - at["cached"]) / speed(c, "read", READ_SPEED)
        own = (reading + answer / speed(c, "write", WRITE_SPEED)) * at["crowd"]
        return wait + own, wait + own + BEHIND * at["calls"] * own

    both = [finish(c) for c in copies]
    ends = [cost for _, cost in both]
    soonest = min(ends)
    # Free copies that are about as good: the one with the chat, else the usual
    # order, so calls don't move about for nothing. With a line everywhere,
    # simply the best: small differences add up for the calls behind.
    near = [(not loads[id(c)].get("chat"), n) for n, c in enumerate(copies)
            if not loads[id(c)]["line"]
            and (ends[n] <= soonest * TIE_SHARE or ends[n] <= soonest + TIE_SECONDS)]
    n = min(near)[1] if near else ends.index(soonest)
    c, at = copies[n], loads[id(copies[n])]
    mostly = at["cached"] >= MISS_TOKENS and at["cached"] * 2 >= at["tokens"]
    why = CACHED if at.get("chat") or mostly else FREE if not at["line"] else SHORTEST
    return Choice(c, why, both[n][0], at["line"], at["cached"])
