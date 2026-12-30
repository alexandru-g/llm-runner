---
name: llmctl-client
description: Use a local LLM served by llmctl on the home cluster (lab, ws, orin) from any project: chat, tool calls, JSON output, reasoning, embeddings, reranking, OCR of images and PDFs, image generation, decision or CV models. Use whenever code or an agent needs a locally served model, calls the llmctl gateway (http://lab:9000/v1 or any node's :9000), has to pick or name a model, get one started, size its VRAM or context, or handle its errors (404 model_not_found, 503, context_exceeded). Read it before writing client code against a local model.
---

# Calling local models through llmctl

The home cluster serves local models with llmctl. Every machine runs a gateway on
port 9000 that reaches every running model on every machine, with an
OpenAI-compatible API.

**Read the client guide before writing client code:** `gateway-client-guide.md`,
next to this file. It is the reference for `/v1/models`, naming, capabilities,
endpoints, errors and retries, and it is installed together with llmctl, so it
matches the version that's deployed. This skill adds only the cluster and its rules.
For decision models, the SystemOne request format is in `systemone-client-guide.md`,
with calibrating on your own labelled data (`llmctl decide calibrate`) and scoring
the models on it (`llmctl eval`); for documents to text (`POST /v1/ocr`), `ocr-client-guide.md`. Both are next to this
file (the guide's links to them point into the llm-runner repo).

## The cluster

| Machine | Address | What it is |
|---|---|---|
| lab | 192.168.8.213 | Always on; the cluster registry. The default base URL: `http://lab:9000/v1` |
| ws | 192.168.8.232 (hostname `pc`) | Workstation, one RTX 4090 (24 GB), shared through the gpuq queue |
| orin | 192.168.8.115 | Jetson AGX Orin, 64 GB unified memory: big contexts fit, generation is slower |

- No API key on the LAN (any string works as the client's `api_key`).
- On ws itself, `http://127.0.0.1:9000/v1` saves a hop.
- What runs changes all the time: always read `GET /v1/models`; don't hardcode
  models, ports or machines.

## Getting a model you need

Two different situations:

**A project's normal runtime** (its service, pipeline, app or scheduled runs) only
ever calls the gateway. It never starts, queues or stops models, and never uses
gpuq. It relies on models the user keeps running:
- If the user runs an llmctl **set** for the project, call its **roles** as
  `"model": "role:NAME"` (`role:chat`, `role:embed`, `role:ocr`, ...): whichever
  machine serves the role now answers, and the cluster moves roles between
  machines on its own. Ask the user for the role names (`llmctl set show NAME`
  lists them; a model serving one has `llmctl.roles` in `/v1/models`). A role's
  OCR or decision endpoint answers to the same name on its own API: `role:ocr`
  on `/v1/ocr`, `role:decider` on `/v1/systemone`. `role:NAME` never falls back
  to another model: while the role isn't running you get 404 `model_not_found`
  (retry as the guide says). The bare role name works too, but when the role
  isn't running it may reach any model with a label of that name.
- Otherwise call them by group or id from `/v1/models` (not `dedicated` ones).
- If the project needs a model that isn't kept running, or a different context or
  quant, ask the user to have it served. Say which model, the context, how many
  parallel requests and on which machine if it matters.

**Development and testing by an agent** (trying a model, evals, tests, a benchmark)
may get a temporary model on ws through gpuq:
1. **Look first:** `GET /v1/models`. If it's running and not `dedicated` to someone
   else, use it.
2. **Size it:** `llmctl run MODEL --ctx-size N --dedicated --estimate --json` gives
   the VRAM (`mib`) and the exact `run_args`. `llmctl list --json` lists the models
   on disk.
3. **Queue it:** `gpuq serve --vram <mib + ~1G> -- llmctl run MODEL …` (the
   `gpu-queue` skill has the details). Never run `llmctl run`, llama-server or vLLM
   yourself on ws. gpuq makes the model `--dedicated`: call it as **`<name>@ws`**,
   `<name>` being what `gpuq serve` prints. Without `@ws`, your calls go to orin
   whenever it shares a model with that name, and yours sits idle: check that
   the reply's `X-Llmctl-Node` is `ws`. Stop it (`gpuq stop <job>`) when you're done.
   An OCR or decision model's endpoint starts with it and is dedicated too: call
   `<name>.ocr@ws` on `/v1/ocr` or `<name>.decide@ws` on `/v1/systemone`, in
   full. The labels (`ocr`, `decide`) and prefixes don't reach it.
4. orin and lab aren't self-service even for development: ask the user.

Nothing built for the runtime may depend on a gpuq-served model, its name, or gpuq
itself. In both cases, expect models to go away (stopped, evicted, restarted) and
handle 404 `model_not_found` and 503s as the guide's retry table says.

## Rules

- Don't change what other clients rely on: no `llmctl label`, `config`, `apply`,
  `restart`, `stop`, `pause` or `rm` on models you didn't start, and no edits to
  llmctl's state or model folders.
- A model with labels removed (no `chat`/`tools`, say) is kept out of label routing
  on purpose; call it by exact id, and don't add the labels back.
- Don't download new models or install engines and llama.cpp builds; ask the user
  (disks are nearly full).
- Tool schemas with a top-level `oneOf`/`anyOf`: a llama.cpp bug drops their
  arguments on models whose parser tags each argument (Qwen3.5-4, GLM, ...). The
  gateway reshapes them for those models (one object with all the parameters;
  `llmctl.tool_schemas` in /v1/models says which), so the model may send a mix the
  schema forbids: check calls against the full schema. Talking to a model's port
  directly skips this; keep schemas flat there.
- Don't send `X-Llmctl-Hop`, `X-Llmctl-Token`, `X-Llmctl-Spill` or
  `X-Llmctl-Ahead`; they're for gateway-to-gateway calls. The routing headers
  `X-Llmctl-Route`, `X-Llmctl-Suites` and `X-Llmctl-Min-Score` are for clients:
  they pick a copy by eval scores (the guide's "Choosing by eval scores"). A
  plain label like `chat` is already balanced.
- Long chats: send the whole history each time and keep its start the same (no
  clock in the system prompt), so the engine's cache is used. A set's role with
  several copies sends a chat back to the copy that has it cached (llmctl
  1.53+); for other names add `X-Llmctl-Route: soonest`. Don't pin `@node` for
  the cache's sake. If you rewrite the history, send `X-Llmctl-Session: ID`.
- Don't run `llmctl eval` on models you didn't start: it takes a chat model out of
  routing for up to 30 minutes, and it adds load to a decision endpoint, which keeps
  serving. Ask the user. To score decision models on your own labelled data, give
  the user the suite file and its labelled records: an eval reads suites on the
  machine that runs the endpoint (`<config dir>/evals/` there), not on yours.
  `llmctl decide calibrate` runs from anywhere (it goes through the gateway).
- If llmctl can't do what you need (a bug, a missing option, a model that won't
  load or a capability that doesn't work), stop and tell the user what you tried and
  what you need. Don't work around llmctl by starting engines directly.
