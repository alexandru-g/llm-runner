# Calling models through the llmctl gateway

This guide is for code (or an agent) that calls local models through llmctl:
how to reach them, find and name them, what they can do, how to get one
started, and how to handle errors in a client that runs for a long time. One
gateway per machine reaches every running model on every machine in the
cluster.

## The short version

- **One base URL:** `http://<machine>:9000/v1`. Any machine works:
  - `lab` (192.168.8.213) is always on and a good default;
  - `ws` (192.168.8.232, hostname `pc`; the RTX 4090) and `orin`
    (192.168.8.115; a Jetson AGX Orin) work too. Calling the machine that runs
    the model saves a hop.
- **The API is OpenAI's:** `/v1/chat/completions`, `/v1/completions`,
  `/v1/embeddings`, `/v1/responses`, ... Use any OpenAI client.
- **Discover models:** `GET /v1/models` lists every model running anywhere in
  the cluster.
- **Pick a model:** put its name in the request's `"model"` field. A model's
  name is its llmctl instance name, such as
  `"gemma-4-26b-a4b-it-ud-q4_k_m"`, or its group name, such as
  `"gemma-4-26b-a4b-it"`.
- **No API key** is needed on the LAN. From outside it (for example
  through `https://llmctl.peppark.net/v1`), send the key you were given as
  the client's `api_key`; it goes out as `Authorization: Bearer <key>`.

The gateway chooses the machine and forwards the request. The response is the
model server's own response, streamed through unchanged.

**The gateway never starts a model.** A name that isn't running gets 404
`model_not_found`. See [Getting a model running](#getting-a-model-running).

```python
from openai import OpenAI

client = OpenAI(base_url="http://lab:9000/v1", api_key="unused")
print([m.id for m in client.models.list().data])
reply = client.chat.completions.create(
    model="gemma-4-26b-a4b-it",            # a group: the best quant on any machine
    messages=[{"role": "user", "content": "Hello"}],
)
```

## Migrating from per-model ports

| Before | After |
|---|---|
| `base_url = "http://orin:8080/v1"` for Gemma | `base_url = "http://lab:9000/v1"` |
| `model` ignored, or any string (llama-server serves only one model) | `model` **must** name the model, because several are running |
| One client per model | One client; change only `model` |
| A machine going down breaks the client | The gateway uses another copy if one is running |
| `http://orin:8082/completion` (llama-server native) | `http://lab:9000/m/quyet-1.0-large.q8_0/completion` |
| `http://orin:8090/v1/systemone` (decision endpoint) | `http://lab:9000/v1/systemone` with `"model": "quyet"` |

The per-model ports still work. Calling a port directly skips routing,
failover and spill-over.

## Finding models: `GET /v1/models`

This is the standard OpenAI list, plus an `llmctl` block on each entry:

```json
{"object": "list", "data": [
  {"id": "gemma-4-26b-a4b-it-ud-q4_k_m", "object": "model", "created": 1791646300,
   "owned_by": "llmctl",
   "llmctl": {
     "node": "ws", "local": false, "status": "ready",
     "api": "openai", "backend": "llama", "group": "gemma-4-26b-a4b-it",
     "context": 4096, "vision": true, "embeddings": false, "decision": false,
     "parallel": 1, "path_prefix": "/m/gemma-4-26b-a4b-it-ud-q4_k_m",
     "nodes": [
       {"node": "ws",   "priority": 0, "local": false, "status": "ready", "port": 8080, "context": 4096,  "vision": true},
       {"node": "orin", "priority": 1, "local": true,  "status": "ready", "port": 8080, "context": 32768, "vision": true}]}},
  {"id": "quyet-1.0-large.q8_0.decide", "llmctl": {"api": "systemone", "decision": true, "...": "..."}}
]}
```

| Field | Meaning |
|---|---|
| `id` | The model's exact name. Two machines running the same file report the same id. |
| `llmctl.node` | Where a call goes right now: the first entry of `nodes`. |
| `llmctl.local` | Whether the machine you asked also runs this model. |
| `llmctl.status` | `ready`, `loading` or `down`, for the best copy. A running model that hasn't answered yet is `loading` (vLLM and Omni don't listen until they've loaded), and one too busy to answer its health check stays `ready` for up to 60 s. `evaluating` (1.32+): `llmctl eval` has it to itself; requests go to other copies, or get a 503 if there's none. |
| `llmctl.api` | `openai` (chat, completions, embeddings), `images` (image generation: `/v1/images/*`, e.g. FLUX.1), `kserve` (CV models: Triton's HTTP API, `/v2/models/<m>/...`), `systemone` (decision endpoints, see below), or `ocr` (OCR endpoints: `/v1/ocr`, llmctl 1.40+). |
| `llmctl.group` | Another name that also reaches this model (see Groups). |
| `llmctl.context`, `vision`, `embeddings`, `decision`, `parallel` | What the best copy can do. Per-machine values are in `nodes`. |
| `llmctl.nodes` | Every copy, best first: ready copies, then lower priority number, then the machine you asked. |
| `llmctl.members` | Present only on a group entry; lists its model ids. |
| `llmctl.dedicated` | Started with `run --dedicated` (llmctl 1.20+): only its exact id reaches it, never a group, label or prefix. If another machine shares a model with the same id, the plain id goes to that one and only `id@node` reaches this one. It's someone's test or private copy, so don't pick it from the list unless you mean to. |
| `llmctl.build` | The llama.cpp build a llama model runs (llmctl 1.21+), e.g. `b12818` or `b12776 unsloth`. Informational. |
| `llmctl.labels` | What it is or can do (llmctl 1.19+): `chat`, `vision`, `reasoning`, `tools`, `embed`, `image`, `decide`, ... and any the operator added. |
| `llmctl.roles`, `sets` | Only on a model a set started or took over (llmctl 1.48+): `roles` maps each role it serves to the sets that want it. A role is a name for a project's model (`chat`), chosen by the operator; ask for the role and you get whichever node runs it now. It works as a group name, and the role is in `groups`; `role:NAME` reaches only the role (see Naming). |
| `llmctl.endpoint_roles` | On an OCR or decision endpoint (llmctl 1.49.4+): the roles of the model behind it, which reach the endpoint on its API (in `groups` too). It isn't one of the role's copies itself. |
| `llmctl.eval` | Its eval scores (llmctl 1.32+), or `null` if it hasn't been evaluated as it runs now. See [Choosing by eval scores](#choosing-by-eval-scores). Each copy in `nodes` has its own. |

A group gets its own entry in the list once two or more different models
belong to it. Every model entry carries its `group` either way.

`GET /v1/models/<id>` returns one entry.

### What a name can rely on (llmctl 1.22+)

Don't work these out from `nodes`: the gateway does it with its own routing
rules (dedicated copies left out of groups and labels, a capability label's
chat models first, `label prefer`, ready copies first).

- Each entry's `llmctl.routing` is what a request for that id (or, on a group
  entry, that group) can rely on:
  `{"context", "vision", "ready", "slots", "context_shared"}`, plus
  `decision_limits` on decision endpoints (see Decision endpoints).
  - `context`: the longest prompt plus answer that fits whichever copy may answer.
  - `vision`: an image request will reach a copy that reads images.
  - `ready`: a request now would be routed.
  - `slots`: requests served at once, across the ready copies.
  - `context_shared`: some copy's slots share one context pool, so a long
    answer can crowd out a parallel one (see Errors).
- The list's top level has `"llmctl": {"groups": {...}, "labels": {...}}`.
  It holds every group, including those with a single member and no entry of
  their own, and every label, with the same fields plus `models` (best first)
  and `api`. A name served on several APIs (a decision model's label on
  `openai` and `systemone`) also has `by_api`.
- Each copy in `nodes` has `parallel`, `request_context` and `context_shared`.
  For llama-server these come from the engine's own `/props`.

### Which copy answered

Every routed reply (streamed ones in their headers, before the first chunk)
says which copy served it, after any failover:

| Header | Value |
|---|---|
| `X-Llmctl-Node` | The node. |
| `X-Llmctl-Model` | The copy's model id (for a group, label or prefix, the member that answered). |
| `X-Llmctl-Context` | That copy's context for one request. |
| `X-Llmctl-Context-Shared` | `1` when that copy's slots share its context pool. |
| `X-Llmctl-Why` | On calls routed `soonest` (1.53+): what decided it. `cached` (it has your chat), `free`, `shortest-line`, or `only` (one copy). |

## Naming the model

The `"model"` field accepts these forms:

| Form | Meaning |
|---|---|
| `"gemma-4-26b-a4b-it-ud-q4_k_m"` | Exactly this model, on whichever machine is best. |
| `"gemma-4-26b-a4b-it"` | The group: any of its members, typically every quant of one model. The best member answers. |
| `"gemma-4-26b"` | A prefix. Unique prefixes work. A prefix matching several quants of one group means the group. |
| `"chat"` | A label (llmctl 1.19+): any running model labelled so (`chat`, `vision`, `embed`, `image`, ...), when no model or group has that name. Never matched by prefix. The node's `llmctl label prefer` order goes first, then eval scores (1.32+, see [Choosing by eval scores](#choosing-by-eval-scores)). A capability (`vision`, `reasoning`, `tools`) goes only to chat models while any has it. Not for `/m/<name>/` paths. |
| `"role:chat"` | A set's role (llmctl 1.49.4+): only a model that serves the role `chat` now, wherever the cluster runs it, never a label or prefix match. On `/v1/ocr` and `/v1/systemone` it reaches the endpoint in front of the role's model. While no copy serves it: 404 `model_not_found` ("is its set running?"). The bare `"chat"` reaches the role too (a role is one of its model's groups), but falls back to the label when the role isn't running. |
| `"quyet@orin"` | Pins a machine. Works with ids, groups, labels, prefixes and `role:` names. |
| no `model` | Allowed only when exactly one model serves that kind of request. |

Recommendations:
- Use the **group name** when any quant will do. It keeps working when quants
  change or a machine is down.
- Use the **exact id** when the quant matters.
- Use **`@node`** only when the machine matters. To reuse the prompt cache in a
  long chat, ask for [`soonest`](#long-chats-and-several-copies) instead (1.53+).
- Always use **`id@node`** for a `dedicated` copy of your own (one you serve
  through gpuq is). With the plain id, your calls go to another machine's
  shared copy whenever there is one, and yours sits idle.

Each machine receives the request under its own exact id, so vLLM accepts it.
The response's `model` field is that machine's id. Models launched by llmctl
older than 0.8 report their GGUF path here until they are restarted.

## Getting a model running

The gateway only routes to models that are already running. A model runs
because someone started it with `llmctl run` on one machine: the operator (the
models that are always up), or a development job that serves it for a while.

- **A project's runtime** (its service, pipeline or app) only calls the
  gateway. It never starts, queues or stops models: it uses the models the
  operator keeps running, by group or id. If it needs one that isn't kept
  running, ask the operator to serve it.
- **Development and testing** may serve a model temporarily, through whatever
  the machine uses to share its GPU (not a bare `llmctl run`). Such a copy is
  usually `dedicated` and goes away when the job ends, so nothing in the
  runtime may depend on it. Call it as `id@node` (see above).

Before asking for a model, size it:

```bash
llmctl list --json                    # the models on disk: key, backend, size, labels
llmctl run MODEL --ctx-size 65536 --dedicated --estimate --json
```

`--estimate` resolves the launch exactly as a start would (profile, defaults,
drafter, slots) and starts nothing. Its JSON has:

- `mib`: the GPU memory the launch takes (llama: from the GGUF's own layout,
  about ±3%; vLLM/SGLang: their `--gpu-mem` share);
- `parts`: weights, KV cache, projector, drafter, compute;
- `context`, `slots`, `kv_type`;
- `run_args`: the exact `llmctl run` arguments, a profile expanded into its
  flags, to start exactly this launch later;
- `binary`: the llama-server build it would run.

Context is cheap on some models and expensive on others (sliding windows,
loops), so estimate the context you'll use instead of guessing.

A model can stop under you: its job ends, the operator stops it, a bigger job
takes the GPU, or the machine restarts. Plan for 404 `model_not_found` at any
time (see [Errors in a long-running client](#errors-in-a-long-running-client)).

## What models can do

`/v1/models` says what each running model can do, in `llmctl.labels` and the
flags beside them. `llmctl list --json` shows the same labels for models that
aren't running.

| Need | How | Which models |
|---|---|---|
| Chat | `POST /v1/chat/completions` | label `chat` |
| Tool calls | OpenAI `tools` / `tool_choice` on chat completions; calls come back in `message.tool_calls` with `finish_reason: "tool_calls"` | label `tools`: the chat template takes tools. llama-server parses them with the template; vLLM needs a `--tool-parser` at launch |
| JSON output | `response_format`: `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}`; llama-server turns the schema into a grammar | any llama chat model; vLLM through its structured-output backend |
| Reasoning | Thinking comes back apart from the answer: `message.reasoning_content` from llama-server, `message.reasoning` from recent vLLM (the same names on `delta` when streaming). Read both | label `reasoning`. On llama it follows the chat template (usually on). vLLM needs a `--reasoning-parser` at launch, or the thinking stays in `content` |
| Reasoning effort | `"chat_template_kwargs": {"reasoning_effort": "low"}` (or `none`, `minimal`, `medium`, `high`, ...) | templates that take it, e.g. Inkling, gpt-oss |
| Images in | OpenAI content parts `image_url` / `input_image` | `llmctl.vision: true` (label `vision`). Elsewhere you get 400 `vision_unavailable` |
| Embeddings | `POST /v1/embeddings` | label `embed` (e.g. bge-m3) |
| Reranking | `POST /v1/rerank` with `model`, `query`, `documents` (the engine's own endpoint) | label `rerank` |
| Image generation | `POST /v1/images/generations`, `/v1/images/edits` | `api: "images"` (label `image`) |
| Documents to text (OCR) | `POST /v1/ocr` with images or PDFs, the same for every OCR model; see [OCR endpoints](#ocr-endpoints) | `api: "ocr"` (label `ocr`) |
| Decisions | `POST /v1/systemone`; see [Decision endpoints](#decision-endpoints-systemone) | `api: "systemone"` (label `decide`) |
| Computer vision | `/v2/models/<name>/infer` (KServe) | `api: "kserve"` (label `cv`) |
| Raw llama-server | `/m/<id>/completion`, `/tokenize`, `/props`, `/slots` | llama models |

Labels are set by the operator as well as detected. A label can be removed on
purpose to keep a model out of label routing (an abliterated model left out of
`chat`, say) while the model can still do it: call such a model by its exact
id. Sampling defaults (temperature, top-p, ...) come from the model's
`generation_config.json` when it has one; a request's own values win.

## How a machine is chosen

The candidate copies are ordered as in `nodes`: ready first, then the lowest
priority number (ws is 0, orin 1, lab 9), then the machine you asked. For a
label, eval scores come before the priority (1.32+; see [Choosing by eval
scores](#choosing-by-eval-scores)). The
gateway then sends the request:

- **Spill-over.** If every slot of the first copy is busy, the request goes to
  the next copy that has a free slot. If every copy is busy, it waits on the
  first. Work moves to a slower machine only when that machine is idle, and
  (llmctl 1.37+) not to one more than twice as slow by their evals' seconds
  per item: then the request waits on the busy copy. Several requests sent
  at once to a one-slot copy are therefore served one after another there,
  not split across machines; `X-Llmctl-Node` says where each one ran.
- **Failover.** If a copy is unreachable, answers 502/503, has just stopped,
  or rejects the prompt as longer than its context, the next copy gets the
  request. This only happens before any of the reply has been sent, so a
  generation never runs twice. A long prompt can therefore succeed through
  the gateway on a machine with a larger context.
- **Images.** A request carrying images goes only to copies with `vision:
  true`. Images are OpenAI content parts with type `image_url` or
  `input_image`, a SystemOne `images` field, or llama-server's
  `multimodal_data`.
- **Prompt cache.** Two calls can land on different machines, so
  llama-server's prompt cache isn't guaranteed to be reused. Pin with `@node`
  if that matters.

## Choosing by eval scores

`llmctl eval` (1.32+) measures a running chat model on general benchmarks
(knowledge, math, coding, instructions, tool calls, JSON, long context, vision)
and on project suites (`helpdesk`, `reports`), and how fast it answers.
Decision endpoints (1.46+) are measured on decision suites: the share of
labelled questions whose top answer is right, with `seconds_per_item` per
question, so `"model": "decide"` routes by score like a chat label. Each machine
keeps its own results. A copy's `llmctl.eval` holds them while it still runs
as it was measured:

```json
"eval": {"score": 0.84, "tier": "light", "run": "20261203-…", "measured": 1796305000,
         "suites": {"helpdesk": {"score": 0.72, "passed": 15, "ran": 20, "critical_failed": 1},
                    "tools": {"…": "…"}},
         "critical_failed": 2, "seconds_per_item": 4.6, "speed_current": true,
         "decode_tps": 46.6, "ttft_s": 0.31}
```

`score` is the mean of the suite scores. `critical_failed` counts failed
items their suite marks critical (a project's must-pass cases). `seconds_per_item` is the mean time
per answer, on the work every chat model gets (long-context and vision items
left out). `speed_current` is false when the copy now runs with other launch
settings than it was timed with (slots, drafter, GPU layers, ...; not the
context size, which leaves it current); its scores still hold
then, its speed doesn't count. A copy started with other weights, engine,
reasoning or sampling settings has no `eval` until it's evaluated again.

Three optional request headers say what matters to you:

| Header | Values | Effect |
|---|---|---|
| `X-Llmctl-Route` | `balanced`, `best`, `fastest`, `priority`, `soonest` (1.53+) | How the copies are ordered (below). |
| `X-Llmctl-Suites` | `helpdesk,tools` | Score on these suites (their mean) instead of the overall score. A copy that didn't run all of them counts as not evaluated. |
| `X-Llmctl-Min-Score` | `0.7` or `70%`, or per suite: `helpdesk=0.8,tools=0.9` | Only copies at or above it. A copy never evaluated never meets a floor. |

- **`best`**: the highest score first.
- **`fastest`**: the fewest seconds per item first (only current speeds).
- **`balanced`**: the fastest of the copies as good as the best one (whose
  score's 95% interval reaches the best score), then the others by score. A
  light eval has about 80 items, so a few points apart is a tie and speed
  decides; a large gap isn't.
- **`priority`**: as before 1.32: ready first, then the node priority.
- **`soonest`**: the copy that should finish this call first
  ([below](#long-chats-and-several-copies)).

A label (`chat`, `tools`, ...) is `balanced` by default; an id or a group is
`priority` by default. In `balanced`, `best` and `fastest`, copies never
evaluated come after evaluated ones; ties keep the priority order. Status
still comes first (ready before loading), then the node's `llmctl label
prefer` list, then the scores. Spill-over and failover then
work through that order as above. With no evals anywhere, nothing changes.

```python
client.chat.completions.create(model="chat", messages=msgs,
    extra_headers={"X-Llmctl-Route": "best", "X-Llmctl-Min-Score": "helpdesk=0.7"})
```

The response says which copy answered (see [Which copy answered](#which-copy-answered)).
If a floor leaves nothing, the answer is 404 `no_model_meets_floor`, with each
copy's scores in the message. Floors and `X-Llmctl-Route` work on `/m/<name>/`
paths too.

## Long chats and several copies

When a model runs more than once, `X-Llmctl-Route: soonest` (1.53+) sends each
call to the copy that should finish it first. It weighs the line at each copy,
how much of your prompt that copy still has cached, and its speed. A set's role
with several copies is routed this way without the header.

A chat keeps its cache by itself: send the whole conversation each time, as
usual, and it goes back to the copy that answered it, unless the line there
takes longer than reading it again elsewhere. To help:

- Keep the start of the conversation the same from call to call. A clock or a
  random id in the system prompt makes every call a new chat, for the engine's
  cache too.
- If your client rewrites its history (summaries, trimmed tool results), send
  the same `X-Llmctl-Session: ID` with each call of a chat. Any string will do.
- Don't pin a `@node` for the cache's sake: a pinned call waits there however
  long the line is.

`X-Llmctl-Why` in the reply says what decided it.

## Streaming and cancelling

`"stream": true` works as usual: server-sent events pass through as they are
generated. Closing the connection cancels the generation on the model server,
or the request if it's still queued. A half-close (`shutdown(SHUT_WR)`) counts
too, so keep the connection open for as long as you want the reply.

When a model is stopped (`llmctl stop`) or restarted by `llmctl apply`, the
gateway ends its requests at once rather than when the engine exits: a stream
in progress gets one last event, `data: {"error": {"code": "model_unavailable",
...}}`, and then ends cleanly; a request without a reply yet gets 503
`model_unavailable`, or goes to another copy of the model if one is running.
The same event ends a stream whose model stops answering mid-reply. Check for
an `error` event, not only for `[DONE]`.

## Endpoints

| Request | Routed by |
|---|---|
| `GET /v1/models`, `GET /v1/models/<id>` | Answered by the gateway itself. |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, any other `/v1/...` with a JSON body | The body's `model`. |
| `POST /v1/images/generations`, `/v1/images/edits` | The body's `model` (a multipart upload: the `X-Model` header), among image models only. |
| `POST /v1/systemone` (alias `/v1/decisions`) | The body's `model`, among decision endpoints only. |
| `POST /v1/ocr`, `GET /v1/ocr/spec` | The body's `model` (an upload: the `model` form field, or the `X-Model` header), among OCR endpoints only. |
| `ANY /v2/models/<name>/...` (`/infer`, `/config`, `/ready`, metadata) | `<name>` in the path, among CV models only (backends `onnx` and `triton`). Each copy gets its exact name in the path; the body (JSON, or KServe's binary tensor extension) passes through as is. |
| `GET /v1/spec` | The `X-Model` header, among decision endpoints. |
| `ANY /m/<name>/<path>` | `<name>`: an exact id, a group, or either with `@node`. `<path>` is passed through as is, for llama-server's `/completion`, `/tokenize`, `/detokenize`, `/props`, `/slots`, `/health`, or a decision endpoint's `/v1/spec`. |
| `GET /health`, `GET /healthz` | The gateway itself: `{"status": "ok", "node": ..., "models": <local count>}`. |
| `GET /readyz` | 200 when every model this machine should serve (its autostart manifest) is ready, 503 otherwise: `{"status": "ready" \| "not_ready", "models": {<id>: "ready" \| "loading" \| "down" \| "missing"}}`. |
| `GET /cluster/v1/status` | This machine's view of the cluster: its nodes, the registry state, warnings. |

A request without a JSON body (for example a multipart upload) takes its
model from the `X-Model` header. The body limit is 256 MiB.

## Decision endpoints (SystemOne)

Decision models (Quyet, Rune, Xor, Bobcat, h2o-lightning) are served as
SystemOne endpoints. They are listed with
`"api": "systemone"` and an id ending in `.decide`, e.g.
`quyet-1.0-large.q8_0.decide`.

- **Call:** `POST /v1/systemone` with the usual SystemOne body plus `"model"`.
  `"quyet"` works as a prefix, and `"decide"` (the label) reaches any
  decision endpoint, so a client needn't name one.
- **Limits** (llmctl 1.45+): a request only goes to endpoints whose model
  takes its size (questions per request, options in a choice question,
  levels in a score question). With `"model": "decide"`, a 93-option choice
  skips Quyet (10 at most) for a model that takes 255. When none fits you
  get `422 invalid_request` naming each endpoint's limits. Each endpoint
  lists its own as `llmctl.decision_limits` (`max_questions`,
  `max_choice_options`, `max_score_levels`; `null` until the gateway has
  read its spec), and a name's `routing` has the largest request one of its
  endpoints takes. The answer's `model` says which model answered: keep
  your thresholds per model, since each is calibrated differently, or
  calibrate them on your data (next point).
- **Calibration** (llmctl 1.45+): a request with a `calibration`
  ([how](../packages/model-proxy/docs/client-guide.md#calibrating-on-your-own-data))
  goes first to endpoints whose `llmctl.model_key` it has an entry for;
  with `"calibration_required": true` only to those, else
  `422 invalid_request`.
- **Spec:** read it from `GET /m/<name>/v1/spec` before writing the client.
- **Request format:** see
  [the SystemOne client guide](../packages/model-proxy/docs/client-guide.md).

Don't call the plain chat endpoint of a decision model (the id without
`.decide`). Its chat output isn't meaningful.

## OCR endpoints

An OCR model (GLM-OCR, Unlimited-OCR-2, Granite Docling) comes with an OCR
endpoint: `"api": "ocr"` and an id ending in `.ocr`. They all take the same
request and give the same reply, so `"model": "ocr"` (the label) is enough:

```bash
curl http://lab:9000/v1/ocr -F model=ocr -F file=@scan.pdf -F pages=1-3
```

```python
r = requests.post("http://lab:9000/v1/ocr", timeout=1800, json={
    "model": "ocr", "documents": [base64.b64encode(pdf_bytes).decode()]}).json()
r["markdown"]                  # the whole document
r["pages"][0]["blocks"]        # type, text, bbox (fractions of the page, or null)
r["warnings"]                  # pages cut short or failed: check it
```

The reply, the block types and the warnings are in
[the OCR client guide](../packages/model-proxy/docs/ocr-client-guide.md). A page
takes 10 to 60 s on the Orin: set a long timeout.

The id without `.ocr` is the model itself, with its own prompt and format.
Prefer the endpoint.

## Errors

The gateway's own errors use the OpenAI shape,
`{"error": {"message", "type", "param", "code"}}`:

| Status | `code` | When |
|---|---|---|
| 400 | `model_required` | No `model`, and several models serve this kind of request. |
| 400 | `model_ambiguous` | The prefix matches several models; the message lists them. |
| 400 | `vision_unavailable` | Images sent, but no copy of that model reads them. |
| 400 | `invalid_json`, `invalid_model` | Malformed body, or `model` isn't a string. |
| 400 | `invalid_route` | A malformed `X-Llmctl-Route` or `X-Llmctl-Min-Score` (1.32+). |
| 404 | `model_not_found` | No such model running, or not on the pinned node. The message lists what is running. |
| 404 | `no_model_meets_floor` | No copy meets `X-Llmctl-Min-Score` (1.32+). The message gives each copy's scores. |
| 401 | `invalid_api_key` | A call from outside the local networks without a valid key. |
| 413 | `body_too_large` | Body over 256 MiB. |
| 502 | `upstream_unavailable` | No copy answered. |
| 503 | `no_models` | Nothing of that kind is running in the cluster. |
| 400 | `context_exceeded` | The context ran out (1.22+). The prompt was too long, or the copy's shared pool filled up while answering. Also sent as a streamed `data: {"error": …}` event when it happens mid-stream. The error has `n_ctx` and, when the engine reports it, `n_prompt_tokens`. |

Any other error is the model server's own response, passed through unchanged.
A `context_exceeded` on a copy with `context_shared` can succeed on retry,
once the parallel requests finish.

## Errors in a long-running client

Models start and stop, gateways restart for upgrades (a second or two), and
GPUs get handed to other work. A client that runs for hours should treat
these as normal:

| What you get | What it means | What to do |
|---|---|---|
| 404 `model_not_found` | Not running (stopped, evicted, never started) | Refresh `/v1/models`; wait and retry, or fall back to another model. Don't retry fast |
| 503 `busy` (header `X-Llmctl-Busy: 1`) | Every slot of every copy is busy | Retry after a short backoff |
| 503 `model_unavailable` | Configured but not answering: loading, restarting, crashed, or being evaluated (`llmctl eval`, up to 30 min; asked by exact id with no other copy) | Retry after `Retry-After` if sent, else back off |
| 503 `no_models` | Nothing of that kind runs anywhere | As for 404 |
| 502 `upstream_unavailable` | No copy answered (an engine or gateway restarting) | Retry with backoff |
| Connection refused or reset | The gateway itself restarting | Retry after a second or two |
| 400 `context_exceeded` | Prompt plus answer don't fit `n_ctx` | Trim the history or lower `max_tokens`. With `X-Llmctl-Context-Shared: 1` a retry can work once parallel requests finish |
| A streamed `data: {"error": …}` event | The model stopped, or the context ran out, mid-reply | The reply is incomplete: retry the whole request |
| 400 `vision_unavailable`, `model_ambiguous`, `invalid_*` | A mistake in the request | Fix it; retrying won't help |

The gateway itself has no rate limits; how many requests run at once is the
model's slots (`llmctl.routing.slots`). More wait in the engine's queue.

A starting point in Python:

```python
import time
import openai

client = openai.OpenAI(base_url="http://lab:9000/v1", api_key="unused",
                       max_retries=0, timeout=600)
RETRY = {404, 502, 503}          # see the table above; everything else is final

def chat(model, messages, tries=8, **kw):
    for attempt in range(tries):
        try:
            return client.chat.completions.create(model=model, messages=messages, **kw)
        except openai.APIStatusError as e:   # e.code is the gateway's `code`
            if e.status_code not in RETRY:
                raise
            wait = float(e.response.headers.get("Retry-After") or min(60, 2 ** attempt))
        except (openai.APIConnectionError, openai.APITimeoutError):
            wait = min(60, 2 ** attempt)
        time.sleep(wait)
    raise RuntimeError(f"{model}: still unavailable after {tries} tries")
```

Log the `X-Llmctl-Node` and `X-Llmctl-Model` headers with each reply
(`client.chat.completions.with_raw_response.create(...)` gives them): they say
which copy answered, which matters when results differ.

## Known engine issues

- **Tool schemas with a top-level `oneOf`/`anyOf`** (llama.cpp b11804 up to at
  least b12977): llama.cpp drops the parameters beside the combinator, and
  calls come back with `{}` arguments. Only the parsers that tag each argument
  separately do this: Qwen3-Coder's format (Qwen3.5/3.8/4, Nemotron Nano 3 and
  fine-tunes of them), GLM's tagged arguments, DeepSeek DSML, MiniCPM5, Ling 3,
  K2 Horizon, Harmony XML and the Muse formats. Gemma 4, Inkling, GPT-OSS and
  the JSON formats keep them.
  Since llmctl 1.34 the gateway reshapes such a schema for those models (since
  1.35 only for them): the alternatives become one object with all their
  parameters, what every alternative requires stays required, and the tool's
  description gets a sentence naming the parameter sets (`Give exactly one of
  these parameter sets: (run_id, measure); or (series).`). Alternatives that
  aren't plain objects (a `$ref`, a string) are sent as they are, and nested
  combinators work anyway. The model may then send a mix the original schema
  forbids, so check calls against your full schema. `llmctl.tool_schemas` in
  `/v1/models` says what a model gets: `null` (as sent: its parser keeps
  them), or `{"parser": "Qwen3-Coder", "reshaped": true}` (`false` when it was
  started with `run --tool-schemas as-is`). `X-Llmctl-Tool-Schemas: as-is`
  turns the reshaping off for one request. Before 1.34, or with `as-is`, keep
  each tool's `parameters` a plain object for those models.
- **Gemma 4 can lose its answer after a stray `<channel|>`** when launched with
  thinking forced off; the reply looks complete (`finish_reason: stop`) but
  is cut short. Details in [known-issues.md](known-issues.md).

## Don'ts

- Don't send `X-Llmctl-Hop`, `X-Llmctl-Token`, `X-Llmctl-Spill` or
  `X-Llmctl-Ahead`. They are for
  gateway-to-gateway calls only: a request with `X-Llmctl-Hop` is rejected
  (401) without the cluster token.
- Don't hardcode per-model ports or machine names. Use `/v1/models` and
  names.
- Don't assume the model list is fixed. Models start and stop; refresh
  `/v1/models` when you get `model_not_found`.
- Don't pick a `dedicated` model from the list unless it's yours: it's
  someone's test or private copy.
- Don't change labels, profiles or other models' launches (`llmctl label`,
  `restart`, `stop`) to suit your client. They're the operator's, and other
  clients route by them.
