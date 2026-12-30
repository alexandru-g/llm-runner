#!/usr/bin/env python3
"""Compare ways of choosing between copies of a model on real traffic.

Reads gateway JSON logs (arrival times and token counts; they hold no text)
and replays the calls to one model against made-up copies, with the code the
gateway uses (llm_runner.soonest):

    uv run python scripts/replay_routing.py --model qwen4 LOG...

Which calls belong to one chat isn't in the log, so it is guessed: same client,
after the previous reply, with a prompt that has grown a little. Clients mostly
wait for a reply before they send more, so a chat's next call, and any call
sent right after another reply to the same client, comes as long after that
reply as it really did. The first line says how it really went: a replay with
one copy should come close to it. "spill" is what the gateway does without
soonest: the first free copy, unless it is over twice as slow as a busy one
before it; "any free" is that without the exception.
"""
from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import statistics as st
import sys
from dataclasses import dataclass, field

from llm_runner import soonest
from llm_runner.cluster import SPILL_MAX_SLOWDOWN, Instance, order

CHARS = 3.5


@dataclass
class Job:
    at: float
    tokens: int
    out: int
    chat: int
    turn: int
    took: float = 0.0            # as it really went
    after: "Job | None" = None                   # the chat's previous call
    cause: "Job | None" = None                   # the call whose reply it waited for
    gap: float = 0.0                             # seconds after that reply
    then: "list[Job]" = field(default_factory=list)


def read(paths: list[str], model: str, node: str | None) -> list[Job]:
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if '"tokens_in": ' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if model in (r.get("model") or "") and r.get("tokens_in") \
                        and r["status"] == 200 and node in (None, r.get("served_by")):
                    end = dt.datetime.fromisoformat(r["ts"]).timestamp()
                    rows.append((end - r["duration_ms"] / 1000, end, r["tokens_in"],
                                 r.get("tokens_out") or 0, r.get("client")))
    rows.sort()
    jobs, open_, ended, chats = [], {}, {}, 0
    for start, end, n_in, n_out, client in rows:
        mine = open_.setdefault(client, [])
        mine[:] = [x for x in mine if start - x[0] < 1800]
        # What it waited for: the last reply to this client, if that was just before.
        cause = max((x for x in ended.get(client, []) if x[0] <= start < x[0] + 5),
                    key=lambda x: x[0], default=None)
        fits = [x for x in mine if x[0] <= start and x[1].tokens > 500
                and x[1].tokens < n_in <= x[1].tokens + x[1].out + 20000]
        if fits:
            x = max(fits, key=lambda x: x[1].tokens)
            mine.remove(x)
            cause = cause or x
            job = Job(start, n_in, n_out, x[1].chat, x[1].turn + 1, end - start, x[1])
        else:
            chats += 1
            job = Job(start, n_in, n_out, chats, 0, end - start)
        if cause:
            job.cause, job.gap = cause[1], start - cause[0]
            cause[1].then.append(job)
        ended[client] = [*ended.get(client, [])[-50:], (end, job)]
        mine.append((end, job))
        jobs.append(job)
    return jobs


@dataclass
class Copy:
    """An engine: one queue, some slots, the last few chats in its cache."""
    inst: Instance
    slots: int
    keeps: int
    read: float
    write: float
    free: list[float] = field(default_factory=list)
    cache: list[tuple[int, int]] = field(default_factory=list)      # (chat, tokens), newest first

    def run(self, job: Job, now: float) -> tuple[float, float, float, int]:
        if len(self.free) < self.slots:
            self.free += [0.0] * (self.slots - len(self.free))
            heapq.heapify(self.free)
        start = max(now, heapq.heappop(self.free))
        had = next((n for c, n in self.cache if c == job.chat), 0)
        self.cache = [(job.chat, job.tokens)] + [x for x in self.cache if x[0] != job.chat]
        del self.cache[self.keeps:]
        reading, writing = (job.tokens - had) / self.read, job.out / self.write
        heapq.heappush(self.free, start + reading + writing)
        return start, reading, writing, had


def ask(job: Job) -> soonest.Ask:
    turns, x = [], job
    while x is not None and len(turns) < 40:
        turns.append((f"{x.chat}:{x.turn}", round(x.tokens * CHARS)))
        x = x.after
    return soonest.Ask(round(job.tokens * CHARS), tuple(reversed(turns)))


def replay(jobs: list[Job], copies: list[Copy], how: str, speedup: float) -> dict:
    clock = [0.0]
    ledger = soonest.Ledger(lambda: clock[0])
    t0 = jobs[0].at
    # (when, tie-break, what, job, ...): arrivals, and replies ending.
    events: list = []
    for n, j in enumerate(jobs):
        if j.cause is None:
            heapq.heappush(events, ((j.at - t0) / speedup, n, "call", j, None))
    n = len(jobs)
    took, long, wait, reread, prompt = [], [], [], 0, 0
    insts = order([c.inst for c in copies])
    by_id = {id(c.inst): c for c in copies}
    working = {id(i): 0 for i in insts}
    while events:
        now, _, what, job, more = heapq.heappop(events)
        clock[0] = now
        if what == "end":
            inst, call, usage, timings, arrived = more
            ledger.end(call, True, usage, timings)
            working[id(inst)] -= 1
            took.append(now - arrived)
            if job.tokens > 20000:
                long.append(now - arrived)
            for more in job.then:
                n += 1
                heapq.heappush(events, (now + more.gap / speedup, n, "call", more, None))
            continue
        q = ask(job)
        if how == "soonest":
            loads = {id(i): ledger.load(i.node, 1, "strata", by_id[id(i)].slots, 5, q)
                     for i in insts}
            inst = soonest.choose(insts, loads, q).copy
        else:                       # the first free one (unless far slower), else the first
            inst = next((i for i in insts if working[id(i)] < by_id[id(i)].slots
                         and (how == "any free" or by_id[id(i)].write * SPILL_MAX_SLOWDOWN
                              >= by_id[id(insts[0])].write)), insts[0])
        copy = by_id[id(inst)]
        working[id(inst)] += 1
        call = ledger.begin(inst.node, 1, "strata", copy.slots, 5, q)
        start, reading, writing, had = copy.run(job, now)
        wait.append(start - now)
        reread += job.tokens - had
        prompt += job.tokens
        n += 1
        heapq.heappush(events, (start + reading + writing, n, "end", job, (
            inst, call, {"prompt_tokens": job.tokens, "completion_tokens": job.out},
            {"prefill_ms": reading * 1000, "prefill_tokens": job.tokens - had,
             "cached_tokens": had, "decode_ms": writing * 1000,
             "decode_tokens_per_s": copy.write}, now)))
    q = st.quantiles(took, n=100)
    return {"mean": st.mean(took), "p50": q[49], "p90": q[89], "p99": q[98], "max": max(took),
            "long": st.mean(long or [0]), "wait": st.mean(wait), "read": reread / prompt}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    p.add_argument("logs", nargs="+")
    p.add_argument("--model", required=True, help="part of the model's id")
    p.add_argument("--node", help="only calls this node answered")
    p.add_argument("--speeds", default="7100,410", metavar="READ,WRITE",
                   help="tokens/s of the fast copy (default: Qwen4 on Strata, an RTX 4090)")
    p.add_argument("--last", type=int, default=20000, help="only the last N calls")
    a = p.parse_args()
    speeds = [float(x) for x in a.speeds.split(",")]
    jobs = read(a.logs, a.model, a.node)[-a.last:]
    kept = set(map(id, jobs))
    for j in jobs:
        if j.after is not None and id(j.after) not in kept:
            j.after = None
        if j.cause is not None and id(j.cause) not in kept:
            j.cause = None
    if len(jobs) < 100:
        sys.exit(f"only {len(jobs)} calls to {a.model} in these logs")
    print(f"{len(jobs)} calls, {len({j.chat for j in jobs})} chats, "
          f"{sum(j.after is not None for j in jobs)} follow-ups")
    q = st.quantiles([j.took for j in jobs], n=100)
    print(f"as it really went: mean {st.mean(j.took for j in jobs):.2f} s, p50 {q[49]:.2f}, "
          f"p90 {q[89]:.2f}, p99 {q[98]:.2f}, {st.mean(j.tokens for j in jobs):,.0f} tokens in, "
          f"{st.mean(j.out for j in jobs):,.0f} out")

    def fleet(kind: str, keeps: int) -> list[Copy]:
        def copy(name: str, node: str, prio: int, read: float, write: float) -> Copy:
            return Copy(Instance(name, node, prio, False, {"status": "ready"}), 1, keeps,
                        read, write)
        fast = copy("m", "a", 0, *speeds)
        return [fast] + {"one": [], "two equal": [copy("m", "b", 0, *speeds)],
                         "fast + slow": [copy("m", "b", 1, speeds[0] / 5, speeds[1] / 4)]}[kind]
    print("long: the mean of calls with over 20,000 tokens; read: the share of prompt "
          "tokens not found in a cache")
    head = ["mean", "p50", "p90", "p99", "max", "long", "wait", "read"]
    print(f"{'copies':<12} {'chats kept':<11} {'load':<5} {'choice':<9} "
          + " ".join(f"{h:>7}" for h in head))
    for speedup in (1, 3):
        for keeps in (1, 4):
            for kind in ("one", "two equal", "fast + slow"):
                for how in ("spill",) if kind == "one" else ("spill", "any free", "soonest"):
                    r = replay(jobs, fleet(kind, keeps), how, speedup)
                    print(f"{kind:<12} {keeps:<11} x{speedup:<4} {how:<9} " + " ".join(
                        f"{r[h]:7.1%}" if h == "read" else f"{r[h]:7.2f}" for h in head))


if __name__ == "__main__":
    main()
