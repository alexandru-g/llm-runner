# Sets: models that run together, across the cluster

Status: built (1.48.0: definitions, placement on `set start`, the stop
prompt; the loop after it). Decisions (Alex, 2026-12-21):

- A set spans the cluster, not one node.
- The registry's gateway (lab) runs the loop that keeps sets running.
- When a node comes back, its roles move back to it automatically.
- Stopping a set's model by hand asks what you meant.
- llmctl knows nothing about gpuq. gpuq stays reserved at normal times, so sets
  run as normal; Alex unreserves it only for GPU work on a project.

## What a set is

A **set** is a name and a list of roles: `notes = [chat, embed, rerank, ocr]`.

A **role** is the name clients call, plus the pin that serves it on each node
that can:

```
role chat     ws: aio              (llama.cpp IQ4_XS 80k, projector on GPU)
              orin: qwen4-strata   (Strata IQ4_XS 256k)
role embed    orin: bge-m3
              lab: bge-m3
```

- **Roles are cluster-wide and unique by name.** Two sets that list `chat`
  share it, and one running copy serves both. A role that needs different
  settings is a different role with its own name (`chat`, `chat-long`). So two
  sets can never want "the same model, set up differently": the problem can't
  arise.
- **A pin stays what it is today:** one model with its exact launch, in each
  node's `pins.json`. A role points at pins by `node:pin`. A pin can serve more
  than one role.
- **Clients call the role's name.** A launch serving a role answers to that name
  as one more group (the gateway adds it in `describe()`, no restart needed).
  The routing the cluster already does (ready first, then the lowest priority
  number) picks the copy. Roles default to the pin's group (`qwen4-35b-a3b`),
  so existing clients keep working. `role:NAME` (1.49.4) is the strict form:
  only a copy serving the role, 404 while none does, where the bare name falls
  back to a label of that name. The launch's OCR or decision endpoint answers
  to its roles too, on its own API (`endpoint_roles`), without being a copy
  of the role for placing.
- **Pins aren't equal across nodes** (ws reads screenshots properly; the Orin's
  Strata reads images at 300 tokens but has 256k context). Later a role can
  state what it needs (`min_ctx`, `vision`) and skip pins that fall short. Not
  in the first version.

## Where things live

| What | Where |
|---|---|
| Sets, roles, which sets are active, roles held off | `sets.json` in the registry's state dir (lab) |
| Pins | each node's `pins.json`, as now |
| Which roles a running launch serves, for which sets; started by hand or not | each node's `set-roles.json`, by launch name, kept across restarts; forgotten when the launch is stopped by hand |
| Each node's pins and free memory | added to its heartbeat (`pins`, `capacity`; since 1.53 `gpus`, per card, and `ram`) |

`capacity` is free and total MiB of the GPU, or of system memory on a Jetson
(unified), from `gpu.readings()`. Pins already record `vram_mib`.

## Commands

```
llmctl set                         # menu, like `llmctl pin`
llmctl set new NAME                # pick running launches across the cluster
llmctl set start|stop NAME
llmctl set scale NAME N [ROLE=N…]  # copies of each role (since 1.53, scaling.md)
llmctl set own NAME [ROLE…]        # what it took over from you is the set's now
llmctl set ls                      # running / degraded / stopped, per role
llmctl set show NAME               # each role: where it runs, its fallbacks, why
llmctl set add|rm NAME ROLE
llmctl set delete NAME
llmctl role ls | put ROLE NODE:PIN… | rm ROLE
```

All of them talk to the registry (`/registry/v1/sets`, cluster token), so they
work the same from any node.

**`set new`** lists every running launch in the cluster (multi-select). For each
pick:

- if it isn't pinned yet, it's pinned on its node, asking for a name (default:
  the model's name), as `llmctl pin` does;
- it becomes a role, named after its group unless that role already exists with
  other pins;
- pins in the same group on other nodes are offered as fallbacks.

## Placement

Run when a set starts, and on every pass of the loop:

1. **Wanted:** every role of every active set, minus roles held off.
2. **Already there:** a role is met if a ready or loading launch on a live node
   serves it, or runs one of its pins (then that launch is *adopted*: the role
   is added to it, and it is marked `manual` if a person started it).
3. **The rest, biggest first:** sort by the largest `vram_mib` among the role's
   pins. For each role, go through live nodes by priority (ws 0, orin 1, lab 9)
   and take the first that has a pin for it and enough free memory: free
   capacity minus what this pass already placed there, with a 512 MiB margin.
   On a node with several GPUs this is per card (`gpu.choose`), and the node is
   told which ones. A pin with `ram_mib` needs that much system memory too.
   While a **Strata** model loads there, a role that has room waits until it's
   ready: Strata sizes its expert cache to the memory it finds free, so what
   loads beside it meanwhile would make it leave that room twice.
4. **Nowhere fits:** the role stays unplaced and the set shows as degraded,
   saying which role and what is short. **A role's only copy is never stopped
   to make room**; an extra copy of a scaled set is (since 1.53).
5. **Extra copies** (`set scale`): after every role has its first and copies have
   moved back to better nodes, each on a card without a copy of that role. What
   can't be placed is said, but doesn't make the set degraded.

Starting goes through a narrow node endpoint, not `--node` remote control (so
`gateway control on` isn't needed): `POST /node/v1/roles/start {pin, role, set}`
runs `llmctl run PIN` there with the role recorded on the launch. Also
`…/roles/adopt`, `…/roles/release` and `…/roles/pin` (for `set new`). They take the cluster token, and only
from the registry's address.

## Stopping

**`set stop NAME`** drops the set from the active list and releases its roles
from their launches. A launch is stopped once no active set holds it, unless
it's `manual` (a person started it; it keeps running, just without the role).
It's stopped after its open requests finish (or 2 minutes). **`set own NAME
[ROLE…]`** clears `manual` on the set's launches, so a set adopted from what was
already running stops and moves them like the ones it started; `set show`
marks the launches still manual "by hand".

**Stopping a set's launch by hand** (`llmctl stop` or `pause`) asks:

```
aio serves chat for sets notes, research.
  1. stop it here; the sets run chat on another node
  2. stop it and hold chat off in notes, research until `llmctl set start`
  3. stop sets notes and research
  4. cancel
```

**Without a terminal** nobody can answer, so it takes option 1. That's what
lets gpuq's standby work unchanged: when the standby `aio` stands aside for a
job, chat moves to the Orin. When gpuq brings `aio` back, the loop adopts it
and chat moves back to ws. A launch stopped by option 1 marks that node
"stood aside" for the role, so the loop doesn't start it there again right
away; the mark clears when the pin is started there again (by anyone) or on
`set start`.

## The loop (registry only)

Every 5 seconds the registry runs placement. It also:

- **Waits for a lost node.** A node is dropped from the table after 15 s
  without a heartbeat. Its roles move only after **2 minutes** gone, so a
  gateway restart during a deploy (models keep running) moves nothing.
- **Warms up after its own restart.** The registry's table is empty after a
  restart; it doesn't place anything for 30 s, until every node has sent a
  heartbeat. Otherwise the first node to report would get everyone's roles.
- **Gives up on crashes.** A node's supervisor restarts a crashed launch. Once
  it gives up (`crashed`), the role counts as unmet on that node and moves.
- **Moves roles back.** A role running on a node with a worse priority than a
  live node that has a pin for it and room: start it on the better node, once
  that node has been back **1 minute** (no flapping through a reboot). It goes
  at once to a node just undrained, and to one that was already there when the
  registry itself restarted. When the
  new copy is ready the gateway prefers it already; the old copy's role is
  released and the old copy is stopped after its open requests finish.
- **Removes duplicates.** Two copies of a role (a node came back from a network
  blip, or restored its launches after a reboot), or more than the set is scaled
  to: keep the better node's, release the other the same way.
- **Doesn't hammer a failing node.** A start that failed on a node isn't tried
  there for 5 minutes; a role that fits nowhere is tried every pass, and said
  once until its reason changes.
- **Says what it did.** Every start, take-over, let-go, wait and failure is an
  `llmctl events` entry on the registry, as `role:NAME` (`set_start`,
  `set_adopt`, `set_release`, `set_waiting`, `set_unplaced`, `set_short` (fewer
  copies than asked), `…_failed`), and a
  `sets` line in its log. A Grafana panel is still to do.

If lab is down, sets keep running where they are, but nothing moves. That's
the same as the registry itself today.

## Draining a node

`llmctl node drain [--within S | --now] [--reason TEXT]` on a machine takes it
out of the sets for a while, e.g. while a GPU queue lends its GPU to other
work, without stopping the sets. `llmctl node undrain` ends it.

- The flag is a file in the node's state dir (`drained.json`), so it lasts
  through a reboot or a registry restart, and goes out with every heartbeat.
  The node's gateway tells the registry as soon as it changes, and the loop
  makes a pass at once.
- Placement treats a drained node as unavailable: no starts, no take-overs,
  no moving back.
- Its set models are handed over the way roles move back: each role starts
  on another node (or its pin running there is taken over), and the copy on
  the drained node is let go once that one is ready, after its open
  requests. On a drained node a model started by hand is stopped too:
  freeing the node is the point.
- After `--within` seconds (default 120) the node's own gateway stops
  whatever still serves a set, even with nowhere else to go (the set shows
  degraded, and it's in the node's `llmctl events`). This doesn't need the
  registry. `--now` stops them from the command itself.
- Models outside sets, and the gateway, keep running.
- After `undrain` the node has been in the cluster all along, so roles move
  back at the next pass, when there's room (no settling time).
- A role that runs nowhere is placed before any role moves back, so a move
  back never takes the memory a missing role needs.

## What `ps` and the gateway show

- `llmctl ps`: a `SETS` column (`notes,research`), `*` after a manual launch.
- `/v1/models` `llmctl` block: `roles` and `sets`, beside `groups`.
- `llmctl registry status`: active sets and their state below the node list.

## Building it

**First release:**

- `sets.json` and its API on the registry.
- Heartbeat `pins` and `capacity`.
- The node role endpoints, and `LaunchSpec.roles`/`manual`.
- Role names as groups in `describe()`.
- The `set` and `role` commands, with placement on `set start`. Running it
  again fixes a degraded set by hand.
- The stop prompt.

**Second release:**

- The 15-second loop: grace period, warm-up, moving back, duplicates, "stood
  aside" marks.
- Events.

Tests use fake nodes in one process: a `RegistryTable` and gateways on
loopback with sandboxed state, as the cluster tests do now. Nothing touches
real launches.
