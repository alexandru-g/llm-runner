# More than one copy: instances of a set, and which copy gets a call

Status (2026-12-30): all three are built, in `[Unreleased]`. Nothing has been
tried on a machine with two GPUs, or between two real copies of a model, yet.
Three features that build on each other:

1. **GPUs:** llmctl places models on GPUs, not on machines, so a machine with
   several GPUs is used fully.
2. **Instances:** `llmctl set scale notes 2` keeps two copies of what a set needs
   running, on two GPUs, wherever those are.
3. **Soonest routing:** a call goes to the copy that should finish it first,
   which keeps a chat where its cache is unless the line there is too long.

The case in mind is another GPU machine joining the cluster, perhaps a rented
one, with one GPU or several. To llmctl it's a node like any other: it joins the
same way, has a priority, and gets the calls the others would get.

## What there is today

- A role ran once. The loop treated a second copy as a duplicate and let it go
  ([sets.md](sets.md), section 2).
- A call goes to the ready copy with the best priority. If all its slots are
  busy it spills to a free one, unless that one's eval says it's over twice as
  slow. Many evals are marked stale, and then the check does nothing.
- Several GPUs in one machine mostly didn't work as they should (section 1).
- Nothing knows about chats. A follow-up can spill to a copy that has to read
  the whole chat again.

Measured on ws (Qwen4 on Strata, one slot, 22-30 December, 25,473 calls):

| | |
|---|---|
| Calls that arrived while another ran | 21% |
| Their wait, median / p90 / longest | 1.2 s / 6.8 s / 168 s |
| Calls over 20,000 prompt tokens | 7%, with 65% of all prompt tokens |
| Reading speed, new text | about 8,000-10,000 tokens/s |
| A 9,061-token follow-up, after another chat in between | 15 tokens read, the rest from cache |

So most calls are small and only need a free copy, and a few are large and need
the copy that knows them.

## 1. Machines with several GPUs

What happened before, read from the code (every machine in the cluster has one
GPU, so none of it had shown up):

| | On a machine with several GPUs |
|---|---|
| `run` without `--gpu` | llama.cpp spreads the model over all of them, even if it fits on one. vLLM uses only the first |
| `--gpu 1` with unequal cards | may start on another card: llmctl counts as nvidia-smi does, CUDA puts the fastest first |
| `--gpu 1` with vLLM, SGLang or Omni | the memory share is worked out from card 0 |
| Sets | a node reports only its freest card, so two roles that fit on two cards are refused, and so is a model that needs two |
| The same model twice | two launches under one name, which `stop` and `restart` can't tell apart; a pin refuses |

**Choosing cards.** `--gpu` gets a new default and one new form:

```
--gpu auto      # new default: one card if the model fits on one, else the fewest it needs
--gpu 2x        # any two cards
--gpu 0,1       # these cards, as now
--gpu all       # as now
```

- With several cards that would do, `auto` takes the one with the least free
  memory that still fits, so whole cards stay free for big models. A Strata
  model, which sizes itself to the memory it finds, takes the emptiest.
- With more than one card, llmctl passes what the engine needs:
  `--tensor-parallel-size` for vLLM, `--tp-size` for SGLang; llama.cpp splits by
  itself. Whether Strata can split Qwen4 is to be tried; until then it gets one.
- Two starts in a row don't pick the same card: for three minutes a new launch
  counts for all the memory it was estimated to need.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set on every host launch, so numbers mean the
  same card everywhere, and memory is read from the cards the launch will use.
- On a machine with one card nothing changes. On one with several, a llama.cpp
  model that fits on one card no longer spreads over all; `--gpu all` does that.

**Pins** keep the `--gpu` they were made with. A pin without one means `auto`, so
the same pin can start on any card, and twice on one machine.

**The same model twice on a node.** The second launch is called `ID~2`. That's
its name in `ps`, `logs`, `stop` and `X-Llmctl-Model`: clients still call the id
or the role, and the gateway picks between the two. It has the id as one more
group, so gateways on an older version route to it too. `/v1/models` lists the id
once. By hand, `run` refuses a model that is already up, so nobody starts a
second copy by accident; `run --again` starts one.

**What nodes report.** The heartbeat gets `gpus` (free and total memory per card),
`ram` (free system memory) and, per launch, the cards it's on. `capacity` stays
for older registries, and an older node counts as a machine with one card.

**System memory counts too.** Qwen4 on Strata keeps its engrams in RAM, and
experts can live there as well. Placement never looked at RAM, which was fine
with one big model per machine. Two copies on one machine can run out of it, so
pins record their RAM like their VRAM, and placement checks both.

## 2. Instances of a set

```
llmctl set scale notes 2            # two copies of each of its roles
llmctl set scale notes 2 ocr=1      # but one of ocr
llmctl set scale notes 1            # back to one
llmctl set ls                       # notes  running  chat 2/2 (ws:0, big:1)  ocr 1/1 (ws:0)
```

Stored in `sets.json` as `"instances": 2` and `"per_role": {"ocr": 1}` on the
set. Missing means 1, so today's files keep working.

**Rules**

- **Copies of a role run on different GPUs,** on the pins the role already lists.
  Two on one card would only share its speed. They may be on one machine or on
  several.
- **Priority picks the machine,** and among equal ones copies spread out, so that
  one machine going away doesn't take them all.
- **Sets that share a role share its copies.** With `notes` at 2 and `research`
  at 1, `chat` runs twice, not three times: the number for a role is the largest
  any active set asks for. That's how sharing works today, with 1 and 1.
- **The first copy of every role comes before the second of any.** Placement
  makes one round per copy, biggest role first within a round.
- **Extra copies are a wish, not a need.** If only one fits, the set is
  `running` and shows `chat 1/2` with the reason. It's `degraded` only when a
  role has no copy at all.
- **An extra copy gives way.** When a role has no copy and fits nowhere (its node
  was drained, say), the loop may let go of an extra copy of another role to
  make room, after its open requests. A role's only copy is never stopped for
  another role, as now. A copy gives way once: if the role then doesn't start,
  no other copy is spent on that node until the role has run somewhere.

**The loop**, for a role that wants N copies:

- Fewer than N: take over a running pin, else start on the best node by priority
  that has a pin and a card with room and no copy yet.
- More than N: let go of the worst, once N others are ready.
- A better node has room: start there, then let go of the worst copy when the
  new one is ready. That's today's move back, for N instead of 1.
- A drained or lost node: its copy is replaced elsewhere if possible; the others
  keep serving. The 2-minute grace only delays the replacement.
- In order: first copies, then moves to a better node, then extra copies. So an
  extra copy doesn't take the place a role's own copy would move back to, and
  none starts on a node that came back less than a minute ago.
- While a model loads, its card and the machine's RAM are counted as if it had
  all it needs. A model that llama.cpp splits over cards waits for models still
  loading on them: it is divided by the memory that is free when it starts.

The registry decides all of it, but only a node with this version can run a model
twice or start it on a chosen card. A node that already runs the pin's model with
other settings isn't given a second copy.

## 3. Soonest routing

For each copy that could take the call:

```
finish = waiting in line
       + reading the tokens it doesn't have cached
       + writing the answer
       + the network round trip
```

The lowest wins, once two things are added:

- **What it costs the calls behind it.** They wait while it's served, so its own
  time on that copy counts once more for each call there now. Without this, every
  call queues on the fastest copy because each, taken alone, is right to.
- **Near enough.** Among free copies within 10% or half a second of the best, the
  one with the chat goes first, then priority decides, so calls don't bounce
  between equal copies for nothing. When every copy has a line, the best simply
  wins: for a crowd of short calls, half a second is a lot.

Examples, for two equally fast machines reading 10,000 tokens/s:

| Call | Its chat's copy | The other copy | Goes to |
|---|---|---|---|
| 180,000-token chat, 5 s line at its copy | 5 s wait | 18 s of reading | its copy |
| the same, 40 s line | 40 s wait | 18 s of reading | the other |
| 3,000 tokens, new | 5 s line | free | the other |

How long a running call still needs isn't "the average minus what it has had":
in 54,882 logged calls, one that had been running for 10 s took 9 s more on
average, and after 40 s, 41 s more. So it's taken to need an average answer plus
0.6 of the time it has been writing, up to its `max_tokens`.

A slower machine needs no special rule: its reading and writing times are longer,
so it only wins when the line is long enough. This replaces the "twice as slow"
rule.

### Recognising a chat

Clients send the whole conversation each time, so its start identifies it:

- The gateway makes a running fingerprint: tools and system prompt first, then
  one more per message (role, content, tool calls; an image by its bytes).
  Reasoning is left out, because clients and chat templates drop it.
- Fingerprints are HMACs with the cluster token, 8 bytes each. No text is kept or
  sent, and a fingerprint can't be checked against a guessed text without the
  token.
- A copy's match is its longest known start. A system prompt shared by all chats
  matches too, and counts for exactly its length.
- A plain `/v1/completions` prompt is fingerprinted every 4,000 characters.
- Embeddings and rerank calls have nothing to match: only the line counts.

A client may send `X-Llmctl-Session: ID` if it rewrites its history. A client
that changes the start on every call (a clock in the system prompt) has no cache
to keep, and is routed by load alone, which is right.

### Who knows what

**The node running the copy** keeps the list, because calls arrive through
several gateways and it sees them all. For each launch:

- the last chats: fingerprints, size, when;
- the calls running and waiting;
- reading and writing speed, from recent replies (llama-server's and Strata's
  `timings`; for vLLM and SGLang, `usage` and the time to the first token).

The gateway that takes a call asks the candidates' nodes at once:
`POST /node/v1/load {models, marks}` with the cluster token, 150 ms at most.
It isn't asked when there is one candidate, which is every model today, so that
case costs nothing. A node that doesn't answer in time, or is on an older
version, is judged by its heartbeat and counted as having no cache.

**It checks itself.** Replies say how many tokens came from cache (`cache_n`,
`cached_tokens`). If a copy was expected to have a chat and read it again, its
entry is dropped, and the list gets shorter: the engine keeps only the chats more
recent than that one. The list starts with as many as the engine says it can
(Strata's `conversation_cache`, llama-server's slots and `--cache-ram`), grows
back when the oldest is found after all, and is emptied when the launch restarts. A gateway or node restart costs one re-read
per chat, no more.

**Two calls at once** can both pick the same free copy. The node counts a call
from the moment it is asked to take it. A call says how many it expects ahead of
it (`X-Llmctl-Ahead`); if there are more by then and it would have to wait, it's
answered `busy`, as in spill-over now, and chooses again, up to ten times, a few
milliseconds apart.

The call goes to exactly the copy chosen: on a machine that runs a model twice,
`ID` arriving from another gateway means that copy, not `ID~2`.

### Which copies compete

- **`role:NAME` or a role's name:** all copies of the role, since listing the
  pins declares them interchangeable. A chat stays with the model that has been
  answering it as long as a copy of that model is ready.
- **An id:** copies of that id.
- **A group or label:** the ranking by eval picks the model, as now; then the
  copies of that model compete. With one copy of it, the call is routed as
  without soonest, spill-over included.
- `id@node`: the copies on that node. `--dedicated` and images behave as now.

### Turning it on

[compatibility.md](compatibility.md) promises for 1.x that an id or group is
routed by priority, so this can't simply become the default:

- **Automatic for a role with more than one instance.** `set scale` is where you
  ask for it.
- `X-Llmctl-Route: soonest` for one call, and `llmctl config route soonest` for
  everything that reaches a gateway.
- Any other value of the header works as today. `priority` is the way back.

### Seeing what it does

- Replies carry `X-Llmctl-Node` already; add `X-Llmctl-Why: cached | free |
  shortest-line | only`.
- Metrics: calls per reason, tokens expected and really reused, expected and real
  waiting time. The last two show whether the estimate is any good.
- `llmctl ps --all`: running and waiting per copy, and the cards it's on.

### What a replay says

`scripts/replay_routing.py` runs the gateway's own code over the arrival times
and token counts of a real log. 12,000 Qwen4 calls on ws, 26 to 30 December
(mean time per call, seconds; p90 in brackets). Replayed with one copy they
take 4.5 (9.5); they really took 4.3 (8.1).

| Copies | Load | One copy | Spill-over | Soonest |
|---|---|---|---|---|
| two equal | as it was | 4.5 (9.5) | 3.4 (7.5) | 3.4 (7.4) |
| two equal | three times | 15.6 (37.5) | 4.5 (9.7) | 4.4 (10.2) |
| fast + slow | as it was | 4.5 (9.5) | 4.5 (9.5) | 4.1 (8.9) |
| fast + slow | three times | 15.6 (37.5) | 15.6 (37.5) | 10.8 (28.6) |

These are for an engine that keeps one chat; with four, soonest is 1 to 2% ahead
of spill-over on equal copies and 5 to 25% on unequal ones. The slow copy reads
at a fifth and writes at a quarter of the fast one's speed, so today's rule never
spills to it. What a second equal copy brings comes nearly all from having it:
most of these chats are short, and reading them again is cheap. Which calls
belong to one chat isn't in the log, so that part is a guess.

Spilling to any free copy, however slow, had better means than soonest at triple
load with one chat kept (7.8 against 10.8) and about the same otherwise, but
mostly a worse longest wait.

## Order of work

| Step | What | Useful by itself |
|---|---|---|
| 0 | A working Strata model counts as busy (done, in `[Unreleased]`) | yes |
| 1 | (built) GPUs: `--gpu auto`, card numbers and memory, reports per card, the same model twice | yes: a machine with several GPUs works |
| 2 | (built) `set scale`, placement of N copies on cards | yes: calls spill to the second copy |
| 3 | (built) Soonest routing: load and speeds, chats | yes |

After step 2 another machine can join and take a share of the calls. Without
step 3 a long chat may be read again now and then.

**Tests.** Placement is a pure function, tested as now with made-up nodes, now
with several cards. Routing gets fake engines with a line, a speed and a cache,
and a replay of the arrival times and sizes from the gateway logs (no text) to
compare spill-over with soonest, for one and two copies, before it goes near a
real model. What the engines do on several cards can't be tested here: it needs
an hour or two on a machine with two GPUs before the first real use.

## Not in the first version

- **Draining one card** of a machine. `node drain` stays for the whole machine.
- **Scaling by itself** when the line grows. The numbers from step 3 will show
  whether it's worth it.
- **Moving a cache between machines.**
- **One model across machines.**

## Decided (Alex, 2026-12-30)

- Sets that share a role share its copies: the largest number asked for, not the
  sum.
- An extra copy may be stopped to make room for a role that has none.
- llmctl doesn't treat a rented machine differently: no limits on which calls it
  gets. Whoever adds a machine accepts that it sees them, and it holds the
  cluster token like every node.
- Machines with several GPUs are supported from the start.
