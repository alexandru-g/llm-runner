# Compatibility promise

llm-runner follows [semantic versioning](https://semver.org) from 1.0.0. This
page lists what the version number protects, so scripts and clients can pin
against it.

- **Patch** releases (1.0.x) fix bugs. Nothing listed here changes.
- **Minor** releases (1.x.0) add things: new commands, options, JSON keys,
  manifest or serving-file keys, backends. Existing ones keep working.
- **Major** releases (2.0.0) may remove or change what's listed here. The
  release notes name every such change, and a removal is announced as
  deprecated (with a warning on use) in at least one minor release first.

## What's covered

### Command line

- The commands and their options as documented in `llmctl <command> --help`.
- Exit codes:

  | Code | Meaning | Commands |
  |---|---|---|
  | 0 | success (or nothing to do) | all |
  | 1 | other failure (for `apply`: a start failed) | all |
  | 2 | usage error | all |
  | 3 | bad manifest / invalid serving files / bad image archive | `install`, `verify`, `cache export`, `apply`, `images load`, `images save` |
  | 4 | checksum or size mismatch, a listed file missing, an image digest mismatch | `install`, `verify`, `images load`, `images save` |
  | 5 | name conflict | `install` |
  | 6 | source unreachable (`oras`/`skopeo`/docker missing, pull failed, image not on the host) | `install`, `images load`, `images save` |

  `llmctl ps --json` prints `{"models": [...]}`, each with `name`, `pid`,
  `port`, `backend`, `started_at`, `group`, `model_path`, `runtime`,
  `state`, `restarts`, `next_restart_in`, `last_error`, (since 1.5)
  `owner`, and (since 1.6) `groups` for a model with several groups
  (`group` is then the first). `state` is `starting`, `ready`,
  `restarting`, `crashed`, `paused`, (since 1.14) `down`, or null for a
  running model the gateway's supervisor hasn't seen yet. Since 1.14 every
  model that was started and not stopped has a row, so a missing row means
  stopped. Since 1.18 each row also has `vram_mib` (GPU memory of the
  engine and its child processes, in MiB; null when not running, in a
  container, or on a Jetson), and the object has `gpus`: a list of `{index,
  name, total_mib, free_mib, unified}`. On a Jetson the one entry is the
  system's memory (`unified: true`, `free_mib` from MemAvailable). Since
  1.19 each row also has `labels` (a list of names, see below), and since
  1.20 `dedicated` (true or false; `run --json` has it too), since 1.40.3
  `call_as` (the `model` that reaches this copy and no other: `id@node` for a
  dedicated one, else the id; also in `run --json` and its `endpoint`), since 1.26
  `run_args` (the `llmctl run` argv without `--port`, or null; also in
  `run --json`), and since 1.21
  for llama models `llama_bin` (the launch's own choice or null), `build`
  (e.g. `b12818`, from the running binary), `binary` (its path) and
  `build_on_restart` (the build a restart would run, when it differs; else
  null). Non-llama rows have nulls. Since 1.29 `placement`: for a running
  llama model `{gpu_pct, cpu_mib}` (the share of its weights on the GPU, and
  the MiB in system RAM from `--cpu-moe` or `--n-gpu-layers`), else null. Since
  1.41 `pin`: the pin a model runs as, or null.
- (since 1.18) `llmctl list --json` prints `{"models_dir", "models": [...]}`,
  each with `key`, `backend`, `size` (bytes), `last_used` (epoch seconds or
  null), `vision`, `draft`, `decision` and `path`, in the order `--sort` asks.
  Since 1.19 also `labels`. Since 1.41 the object has `pins`, in their own
  order: each with `name` (what `llmctl run` takes), `model` (the name it runs
  under), `backend`, `run_args`, `settings` (one line for people), `vram_mib`
  (when it was pinned, or null; carried over to a clone for a model of the
  same size), `pinned_at`, `on_disk`, `size`, `labels`,
  `state` (the model's, as in `ps --json`, when it runs as this pin, else null)
  and `model_state` (the model's however it runs, else null). In both, a
  running model the supervisor hasn't seen yet is `running`.
- (since 1.19) Labels: the names llmctl detects (`chat`, `vision`,
  `reasoning`, `tools`, `ocr`, `embed`, `rerank`, `image`, `decide`, `cv`)
  keep their meaning; how they're detected may improve. A request's `model`
  that names no running model or group but a label goes to a model with that
  label (see the gateway below).
- Model keys: a GGUF's is its file name; a directory model's is its folder's
  name, and (since 1.24) for one inside a model folder its path joined by '-'
  (`winnow-12b/hf-text` → `winnow-12b-hf-text`; the old name is still
  accepted, and since 1.51 the model folder's name while it holds one model).
  The default group is (since 1.24) the top folder under
  MODELS_DIR.
- (since 1.23) `llmctl run … --estimate --json` prints one object without
  starting anything: `name`, `backend`, `mib` (the estimate, or null),
  `parts` (MiB by part), `notes`, `method`, and when the GPUs are known
  `gpus`, `free_mib`, `total_mib`, `fits_now`, `fits_empty`; for llama also
  `context`, `slots`, `kv_type` and `layout`; (since 1.27) `run_args` (as in
  `ps --json`) and `binary` (the llama-server path, else null). The number may
  change as the calibration improves; the keys won't.
- (since 1.14) `llmctl run --json` prints one object: the `ps --json`
  keys from `name` to `runtime`, plus `log`, `ready` (`true`, `false`, or
  null without `--wait`) and `error`. With `ready: false` the exit code is 1.
  (since 1.40) A decision or OCR model's also has `endpoint`: the `name`,
  `port`, `backend` and API `path` of the proxy started with it.

- `--json` output of `install`, `verify`, `cache export`, `apply`,
  `images`, `images load`, `images save`, (since 1.2) `ps`, (since 1.9)
  `import`, (since 1.14) `run` and (since 1.18) `list`: the keys documented in the README keep
  their names, types and meaning. New keys may appear; parse leniently.

### File formats

- **Bundle manifest** `llmctl-manifest.json`, schema `llmctl-manifest/1`
  (README, "Install a model bundle"). llmctl 1.x reads schema 1. A new
  schema gets a new name; 1.x keeps reading `/1`.
- **Serving files** for `llmctl apply`, `version: 1` (README, "Serving
  files"). New keys may be added; existing keys keep their meaning
  (`restart` and `restart_max` since 1.2, a list for `group` since 1.6,
  `decide` since 1.7, `ocr` and `proxy` since 1.40).
- **`images.json`**, schema `llmctl-images/1`: per backend, `image` (pinned
  by digest), `tag`, `engine_version`, `entrypoint`, `platforms`, `license`,
  and (since 1.1) `by_platform` (per platform, `manifest` and `config`
  digests).
- **`engines.json`** (since 1.10), schema `llmctl-engines/1`: per engine,
  `kind` (`uv-tool` or `venv`), `python`, `packages`, `with`, `venv`,
  `torch_backend`, `dist` and `version`. The pinned versions change between
  releases; that's what the file is for. (Since 1.10 `images.json` may hold an
  entry that isn't a backend name, `triton-igpu`.)
- **Image archive sidecar** `llmctl-image.json`, schema `llmctl-image/1`:
  `ref`, `platform`, and the registry's `index` and `manifest`, base64.
  The images themselves change between releases; that's what the file is
  for.
- **Provenance sidecar** `.llmctl-source.json` of an installed model: the
  keys `source`, `repo_id`, `revision`, `license`, `format`, `files`,
  `sha256`, `manifest_sha256`, `caches`.
  (Since 1.9) an imported model's: `source` (`import`), `origin`, `format`,
  `license`, `revision`, `base_model`, `imported_at`, `onnx_sha256`.
- **CV model folders** (since 1.9): `1/model.onnx` (or `model.toml`'s
  `onnx`), `1/model.plan`, `config.pbtxt`, `spec.toml` (read, never written),
  and `model.toml` with `onnx`, `task`, `version`, `license`, `base_model`,
  `source`, `revision`, `max_batch`, `spec` and `[tensorrt]` `min`, `opt`,
  `max`, `flags`.

### Gateway HTTP API

- The OpenAI-compatible routes the gateway forwards (`/v1/...`), (since
  1.9) Triton's `/v2/models/<name>/...` for CV models, the per-model prefixes
  `/m/<name>/...`, and its error format
  (`{"error": {"code", "message", "type"}}`) with HTTP status codes.
- `/healthz` (the gateway is up) and `/readyz` (200 only when every
  autostart model is ready; 503 when no model is declared or running).
- Since 1.2: a call for a model that is configured on the node but down
  answers **503 `model_unavailable`** (with `Retry-After` when a restart is
  due); a stream whose engine dies ends with an SSE event
  `data: {"error": {"code": "model_unavailable", …}}`. Before 1.2 these
  were 404/502 and a cut stream; 1.2 treats the old behaviour as a bug.
  Since 1.3 the same 503 also covers a model that `llmctl apply` is
  restarting, which used to get a 404 for a moment, and a local engine
  that answers its own 503 while it loads.
- Since 1.3: `llmctl events --json` lines. Each has `ts`, `model`, `event`
  and `detail`, and `pid`, `port`, `by`, `reason`, `log` and (since 1.5)
  `owner` when known.
  The event names are those in the README table. New events and keys may
  be added in a minor release.
- `X-Request-Id` on every reply (the client's, when valid, else a new one),
  and W3C `traceparent` continued to the engines.
- Metrics (since 1.2): `/metrics`, `/metrics/sd` (HTTP SD JSON) and
  `/metrics/backends/<model>`, the `llmctl_*` metric names, types and
  labels listed in the README ("Monitoring and operations"). New metrics
  and label values may appear; the engines' own metrics are theirs.
  Since 1.43 the `llmctl_gpu_*` gauges and `llmctl_model_gpu_memory_bytes`.
- In `GET /v1/models`, each model's `llmctl` object: `backend`, `api`,
  `port`, `path_prefix`, `status` (`ready`, `loading`, `down`, since 1.2
  `restarting`, `crashed`, and since 1.32 `evaluating`: `llmctl eval` holds it), `restarts` (1.2), `group`, `model_path`, `runtime`,
  `image`, `image_digest`, `context`, `vision`, `embeddings`, `decision`,
  `parallel`, `node`, `local`, and `nodes` (each with `node`, `priority`,
  `local`, `status`, `port`, `context`, `vision`, `runtime`, `image`,
  `image_digest`), and since 1.1 `image_id` (in both). Since 1.6 a model in
  several groups also has `groups` (all of them; `group` stays the first).
  Since 1.19 `labels`, and a `model` that is a label (no model or group by
  that name) routes to a running model with it, in the order `llmctl label
  prefer` sets on the gateway asked, else as a group's members.
  Since 1.21 `build` for a llama model (and in each of `nodes`).
  Since 1.22: `routing` (`context`, `vision`, `ready`, `slots`,
  `context_shared`) on every entry, `parallel`, `request_context` and
  `context_shared` in each of `nodes`, and a top-level `llmctl` with `groups`
  and `labels` (each name's routing fields, `models`, `api`, and `by_api`
  for a name on several APIs). Routed replies carry `X-Llmctl-Node`,
  `X-Llmctl-Model`, `X-Llmctl-Context` and `X-Llmctl-Context-Shared`, and an
  engine's "context ran out" (too long a prompt, or a full shared pool) is a
  400 `context_exceeded` error with `n_ctx` (and `n_prompt_tokens` when known),
  also as a mid-stream SSE error event.
  Since 1.20 `dedicated` (and in each of `nodes`): a dedicated model is
  reached only by its exact id (or `id@node`; a shared copy with the same id
  comes first otherwise), never by a group, label, prefix or an empty
  `model`, and is no member of a group entry.
  Since 1.32 `eval` (and in each of `nodes`): `null`, or the latest `llmctl
  eval` result on that node that still holds for the copy, with `score`,
  `tier`, `run`, `measured`, `measured_as`, `suites` (each `score`, `passed`,
  `ran`, `critical_failed`), `critical_failed`, `not_run`, `speed_current`,
  `seconds_per_item`, `decode_tps` and `ttft_s`. The request headers
  `X-Llmctl-Route` (`balanced`, `best`, `fastest`, `priority`),
  `X-Llmctl-Suites` and `X-Llmctl-Min-Score` order and filter the copies a
  request may go to, with the errors 400 `invalid_route` and 404
  `no_model_meets_floor`; with none of them, a label is routed `balanced` and
  an id or group by priority. How `balanced` weighs a score against speed may
  be tuned in a minor release.
  Since 1.34 a request to a llama.cpp model whose tool-call parser drops the
  parameters beside a top-level `oneOf`/`anyOf` has such schemas reshaped into
  one object (since 1.35 only those models; `run --tool-schemas as-is` or
  the request header `X-Llmctl-Tool-Schemas: as-is` turns it off), and
  `tool_schemas` (`null` or `{"parser", "reshaped"}`) says so. Covered: the
  header, the run option, the field's shape, and that the parameters reach
  the model. Not covered: the wording of the sentence added to the
  description, the parser names, or which models get it (it follows
  llama.cpp's parsers, and stops once llama.cpp handles such schemas).
  Since 1.53 `gpus` (the GPU numbers a model runs on; `null`: all of them), and
  a model running twice on one machine (`run --again`) is one entry under its
  id: `nodes` then has a `model` with each copy's own name (`ID~2`), which
  reaches only that copy. Replies carry the copy's name in `X-Llmctl-Model`.
  Also since 1.53 `X-Llmctl-Route: soonest`, `X-Llmctl-Session` and, on calls
  routed that way, `X-Llmctl-Why` (`cached`, `free`, `shortest-line`, `only`;
  more may come); `load` (`running`, `waiting`, and since 1.55
  `last_hour`: calls answered in the last 60 minutes) in `llmctl` and each of `nodes`. A set's role with several copies is routed `soonest` unless the
  request says otherwise; ids, groups and labels only when asked, by the header
  or `llmctl config route`. How the finish is estimated is not covered.
- API keys: `Authorization: Bearer <key>` as configured with `llmctl
  gateway auth`.
- Since 1.17: remote control, `POST /control/v1/exec` and `GET
  /control/v1/status`. Covered: who may (off until `gateway control on`; this
  machine, allowed nodes with the cluster token from their registered address,
  keys made with `--control`), that `--node NAME` runs the command on that node
  with stdout, stderr and the exit code as they are there, and which commands
  and options are refused. The frame format on the upgraded connection is
  llmctl's own and may change in a minor release, with a client and node of the
  same minor version always speaking the same one. More commands may become
  allowed in a minor release.

- Since 1.54: `llmctl sync` copies models between nodes with the cluster token.
  Covered: that it never deletes, and leaves a model that differs alone without
  `--replace`. `/node/v1/models` and `/node/v1/file`, which it uses (and
  `/node/v1/launches`, for `llmctl clone`, since 1.55), are llmctl's
  own and may change in a minor release.

### Cluster protocol

Nodes and the registry speak protocol version 1 (`PROTOCOL` in
`cluster.py`). A 1.x node works with a 1.x registry. A change that breaks
that bumps the protocol version and is a major release.

## What's not covered

- Human-readable output: tables, messages, wording, column order. Use
  `--json` where it exists.
- Log formats, of llmctl and of the engines, except the gateway's JSON
  lines (since 1.2), whose keys are covered: `ts`, `level`, `node`, `event`,
  `msg`, and for `event: "request"` the keys listed in the README. They
  never contain prompt or reply text.
- State files under the state directory (`running.json`, `autostart.json`,
  `usage.json` (1.17), `label-cache.json` (1.19),
  `profiles.json`, `pins.json` (1.41), `images.json`, `supervisor.json`, `events.jsonl`,
  `holds.json`, `cache/`, `evals/` (1.32)) and `config.json`. Use `llmctl ps --json` and `llmctl events
  --json`. Use the commands that manage
  them.
- The exact engine arguments llmctl generates, and the images and engine
  versions it was tested with (`images.json`, the README's install pins).
- Python APIs inside the `llm_runner` package. It's a CLI, not a library.
- The interactive menus and their profiles.
- `systemone-proxy` and `ocr-proxy` (the `model-proxy` package), which have their
  own version.
