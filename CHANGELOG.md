# Changelog

All notable changes to llm-runner (`llmctl`). The format follows
[Keep a Changelog](https://keepachangelog.com), and versions follow
[semantic versioning](https://semver.org); what the version protects is in
[docs/compatibility.md](docs/compatibility.md).

## [Unreleased]

## [1.56.0] - 2027-01-02

### Added

- The original Strata (github.com/Niko1221/Strata) beside JetBrains' fork, for Qwen4:
  `scripts/build-strata.sh` builds it, `llmctl strata add|list|default|rm` names the
  Stratas of a machine and picks the default, and `run --strata-build NAME` runs one
  model on another (kept by pins and restarts, and by `llmctl clone`).

### Changed

- Where no `strata-bin` is set, an install of the original Strata is used before a
  release of JetBrains' fork. `llmctl setup strata` then adds its release as
  `jetbrains` and leaves the default alone.

## [1.55.0] - 2027-01-01

### Security

- `llmctl restart MODEL --node NODE` passed `run` options on unchecked, so a caller
  allowed to control a node could start any program there with `--llama-bin PATH`,
  `-X`, `-E` or `--image`, which `run --node` refuses. Now `restart` refuses them too.

### Added

- `llmctl clone [NODE] [MODEL]`: starts a model here the way another node runs it,
  copying it first if it isn't here. Same options and names, a set's roles included;
  the port, cards, paths and llama.cpp build are this machine's. Without arguments
  you pick from a list; `--dry-run` only shows the plan, `--pin NAME` pins it here.

### Changed

- `llmctl ps --all`: CALLS/H replaces CALLS. It shows each copy's share of its
  model's calls in the last hour and how many it answered, `75% (30)`, instead of
  the calls in progress. `/v1/models` has the number as `load.last_hour`, next to
  `running` and `waiting`. A node on an older llmctl shows nothing there, and its
  model's other copies only their number.
- `llmctl ps --all`: the GPU column is now CARD, and only there when a model in the
  cluster runs on cards picked by number (a machine with several GPUs).

### Fixed

- `stop`, `pause`, `resume`, `restart`, `show`, `logs` and `speedtest` take a pin's
  name, as `run` does; they only knew the model's. When the model runs with other
  settings than the pin's, they say so and leave it alone.
- `llmctl stop` without a name also lists paused models. Away from a terminal it
  still looks at running ones only.
- Grafana dashboard: "Waiting requests" counted every waiting call twice.

## [1.54.0] - 2027-01-01

### Added

- `llmctl sync NODE [MODEL…]`: copies models from another node of the cluster to
  this machine, through the gateways, so without SSH or Hugging Face. Without a
  model it lists what this machine lacks; `--all` takes everything, `--dry-run`
  only compares, and `--replace` also copies models that differ here. Copies are
  checked as they arrive and go on where they stopped. It never deletes. With
  `--node` it copies between two other machines. Both need this version.

### Fixed

- `llmctl config show` printed the values of the trace export's headers, such as
  a collector's API key. It now says only that they're set.

## [1.53.0] - 2026-12-30

### Added

- Machines with several GPUs. `run --gpu auto` (the new default) gives a model
  one card if it fits on one, else the fewest it needs; `--gpu 2x` takes any
  two. vLLM and SGLang get their parallel flag to match. Nodes report each
  card's free memory, and sets place roles card by card. Not yet tried on a
  machine with two GPUs.
- `llmctl set scale NAME N [ROLE=N…]`: several copies of each of a set's roles,
  each on a GPU of its own, on one machine or several. An extra copy that finds
  no room doesn't degrade the set, and gives way when another role runs nowhere.
  `set ls` and `set show` list every copy and say what is missing.
- **Soonest routing.** Between copies of a model, a call goes to the one that
  should finish it first, by its line, how much of the prompt it has cached and
  its speed. A long chat stays where its cache is unless the line there takes
  longer than reading it again. Automatic for a role with several copies; for
  other calls with `X-Llmctl-Route: soonest` or `llmctl config route soonest`.
  Replies say why in `X-Llmctl-Why`, and `X-Llmctl-Session` names a chat whose
  client rewrites its history. New metrics `llmctl_soonest_*`; the request log
  has `why` and `tokens_cached`. Every node should run this version: an older
  one is judged by what its heartbeat says.
- `llmctl ps --all` shows each copy's GPUs and its calls, running and waiting;
  `/v1/models` has them as `load` and `gpus` in `nodes`.
- `run MODEL --again`: another copy of a model that is already up, as `MODEL~2`.
  Calls for `MODEL` reach either one, and `/v1/models` lists it once.
- Sets also check free system RAM, for models that keep part of themselves
  there. Pins made from now on record it (`ram_mib`).

### Changed

- `run` refuses a model that is already up. It used to start a second one under
  the same name, which `stop` and `restart` then couldn't tell apart.
- On a machine with several GPUs, a llama.cpp model that fits on one card no
  longer spreads over all of them; `--gpu all` does that.

### Fixed

- `--gpu N` with cards of different kinds: CUDA numbers the fastest first, so the
  model could start on another card than the one checked. Launches now set
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`, nvidia-smi's order.
- vLLM, SGLang and Omni on `--gpu N` sized themselves by GPU 0's free memory.
- The lists of running and remembered models are replaced whole. They were
  rewritten in place, so another command or the gateway could read half a list
  and take it for "nothing runs".
- Sets count the RAM a loading model will need, not only what it has taken.
- Spill-over: a Strata model counts as busy as soon as all its slots work, like
  llama.cpp's. It only did once a call was already waiting, so the next call
  joined the line even with another copy free.

## [1.52.1] - 2026-12-30

### Fixed

- Grafana dashboard: the draft acceptance panels show Strata models too; they
  only asked for llama.cpp's metrics.
- `llmctl restore` (also at boot) starts a Strata model before the others and
  waits until it's ready. Started together, Strata sized itself beside a model
  still loading and left GPU memory unused, which a set could then fill with
  roles from another node.

## [1.52.0] - 2026-12-27

### Added

- **A laptop away from home is reached over Tailscale**, with nothing to set.
  Nodes report their Tailscale address beside the LAN one, and the registry
  uses the first address where the node answers, checked at every heartbeat.
  The registry and the node both need this version.

### Fixed

- The registry's gateway kept calling a node at an address it couldn't reach (a
  laptop behind a reverse proxy, on another network) before failing over. It
  now skips such a node while another copy of the model can answer, and
  `llmctl registry status` marks it `(no answer)`.

## [1.51.0] - 2026-12-26

### Changed

- **`llmctl download` puts a model in a subfolder for its format** (`gguf/`,
  `checkpoint/` or `cv/`) of the folder named after the repo, as `--into`
  does. Models on disk stay where they are, and new files of a format join the
  ones already right in the folder. `--subdir` still names the exact folder.
  A newly downloaded checkpoint or CV model is therefore listed as
  `qwen3-8b-checkpoint` instead of `qwen3-8b`; `llmctl run qwen3-8b` still
  works while it's the only model in its folder, and clients can keep asking
  for `qwen3-8b`, its group. GGUFs keep their names.

### Fixed

- Strata: the DFlash2 drafter is found when it's one level off from the GGUF
  (`<model>/.dflash2` and `<model>/gguf/`, or the reverse), and `run` says when
  there is none. It was skipped without a word.
- `llmctl speedtest` said "no drafter" for a Strata model that was drafting. It
  now names the drafter Strata reports: DFlash2 or the model's own MTP layer.
- `llmctl update REPO` finds a repo that was downloaded into a format subfolder.

## [1.50.2] - 2026-12-22

### Changed

- Sets move roles back sooner: to a node that came back after 1 minute instead
  of 5, and at once to a node just undrained or one that was up all along
  while the registry restarted (a deploy made it wait the full time again).
  The registry checks every 5 seconds instead of 15.

## [1.50.1] - 2026-12-22

### Fixed

- Sets: a role that goes to a node where a Strata model is loading waits until
  that model is ready. Strata sizes its expert cache to the memory it finds
  free, so a small model that loaded faster made it keep more experts in RAM
  than needed (32% instead of 7%, with 5 GB of the GPU left unused).

## [1.50.0] - 2026-12-22

### Changed

- A calibration no longer applies to another version of the model it was
  fitted on. A decision endpoint's `model_key` now ends with a fingerprint of
  the GGUF, so two versions with the same name, quant and size (h2o-lightning
  4B v1.4.1 and v2.0) have different keys; the same file has the same key on
  every machine. **Calibration files made before this release cover no model
  now**: such a request is answered with the vendor's numbers and an
  `uncalibrated` warning that says why (or refused, with
  `calibration_required`) until `llmctl decide calibrate` is run again.

## [1.49.6] - 2026-12-22

### Fixed

- DFlash drafters for llama.cpp (Unsloth's `dflash-*.gguf`, e.g. Muse Glimmer
  1.5's): `llmctl download` offers them as drafters, not as quants, and `run`
  attaches one found beside the model with `--spec-type draft-dflash`.

## [1.49.5] - 2026-12-22

### Fixed

- `/v1/models` no longer lists a role's name (`ocr`, `decider`) as a model
  of its own when its members are a model and its OCR or decision endpoint: a
  group is listed once two members share an API.

## [1.49.4] - 2026-12-22

### Added

- `"model": "role:NAME"` reaches only what serves the set role NAME, never a
  label or prefix match, and answers 404 `model_not_found` while the role runs
  nowhere (the bare name falls back to a label of that name).
- A role's OCR and decision endpoints answer to the role's name on their own
  API: `role:ocr` on `/v1/ocr`, `role:decider` on `/v1/systemone`.
  `/v1/models` lists the roles behind an endpoint as `llmctl.endpoint_roles`.
- The `llmctl-client` skill tells projects to call their set's roles as
  `role:NAME`.

### Fixed

- `llmctl set start`, `set new`, `set add` and `role put` say where the roles
  they were about run, not every running set's; `set new` of a set that isn't
  started says nothing of where its roles run.

## [1.49.3] - 2026-12-22

### Added

- `llmctl set own NAME [ROLES]` hands a set the models it took over from you
  (started by hand), so they stop and move with the set like the ones it
  started. `llmctl set show` marks the others "by hand", and `set start` says
  when it takes one over.

### Fixed

- The registry's `llmctl events` lists a set's moves as `role:NAME` (the model
  is in the line); they were listed under the model's name.

## [1.49.2] - 2026-12-22

### Fixed

- Sets place roles biggest first when moving them back to a better node too,
  so small roles no longer take the room a big one needs there.
- A set's model that is still loading counts as using its pin's memory, so
  the next pass doesn't start more on that node in the room it is about to
  fill.

## [1.49.1] - 2026-12-21

### Fixed

- `llmctl set start` right after a set's model was stopped by hand no longer
  leaves the role degraded until the next check: when the registry, a
  heartbeat behind, asks a node to take over a model that has just stopped,
  the node starts the role's pin instead.

## [1.49.0] - 2026-12-21

### Added

- Sets keep running: the registry checks the running sets every 15 seconds.
  A node gone 2 minutes has its roles started elsewhere; a role goes back to
  a better node once it has been back 5 minutes with room (at once if its
  pin runs there again), and the old copy is let go when the new one is
  ready; duplicates after a network blip keep the better node's. A model of a
  set stopped by hand, or away from a terminal (a GPU queue standing it
  aside), moves its role elsewhere and doesn't get it back on that node until
  its pin starts there again or `set start`. The registry's `llmctl events`
  shows each move as `role:NAME`.
- `llmctl node drain` takes a machine out of the sets, e.g. to lend its GPU to
  other work: its set models are handed to other nodes (started there, and
  let go here once ready), and whatever still serves a set after 2 minutes
  (`--within`, or `--now`) is stopped anyway. `llmctl node undrain` brings the
  roles back. `llmctl node`, `llmctl registry` and `llmctl set show` show it.

## [1.48.0] - 2026-12-21

### Added

- Sets: the models one project needs, started and stopped as one across the
  cluster (`llmctl set new|start|stop|ls|show|add|rm|delete`). A set lists
  roles (`llmctl role put chat ws:aio orin:qwen4-strata`): the name clients
  call, with a pin per node. `set start` starts each role not running yet,
  biggest first, on the first node by priority with its pin and the memory,
  and uses what already runs; sets share roles by name. A model serving a role
  answers to the role's name. `set stop` stops what no other running set
  needs, after its open requests; models started by hand keep running.
  `llmctl stop`/`pause` of a set's model asks what's meant. The registry keeps
  the sets; heartbeats now carry each node's pins and free memory. See
  docs/sets.md.

## [1.47.4] - 2026-12-21

### Added

- Strata on a Jetson: `scripts/build-strata-jetson.sh` builds the pinned
  release's engine with the Jetson's CUDA 12 toolkit for its GPU and CPU and
  makes it llmctl's strata (JetBrains' arm64 build needs CUDA 13 and has no
  Orin code). `llmctl setup` counts such a build of the tested release as it;
  `setup strata` on a Jetson points to the script instead of downloading.

### Changed

- On a Jetson, `run --backend strata` keeps the whole KV cache resident
  (`--kv-resident 0`; `-X "--kv-resident N"` overrides). On an AGX Orin at
  128k this took decoding from 25–35 to 46–52 tokens/s.

## [1.47.3] - 2026-12-21

### Fixed

- A reranker by its name (`bge-reranker-v2-m3`, `Qwen3-Reranker`, any
  `*rerank*`) starts with rank pooling, llama-server's `--reranking`, so
  `/v1/rerank` answers instead of 501 "Start it with `--reranking`". It used to
  get the embedding default (`--pooling cls`), and one without an embedding name
  (Qwen3-Reranker) started as a chat model. `--pooling` still overrides; a
  reranker's launch is labelled `rerank`, not `embed`.

## [1.47.2] - 2026-12-21

### Fixed

- A gpuq launch of a Strata or LiteRT pin counts as that pin: `--gpu-mem`,
  which gpuq adds and those engines ignore, no longer makes it "changed".

## [1.47.1] - 2026-12-21

### Fixed

- `llmctl pin MODEL NAME --like PIN` with a Strata pin: it refused the GGUFs
  Strata serves (they're found as llama models).

## [1.47.0] - 2026-12-21

### Added

- `strata` backend: Qwen4-35B-A3B and Inkling-2-Mini GGUFs on Strata
  (`run --backend strata`), JetBrains' fork by default. `llmctl setup strata`
  downloads the release pinned in `engines.json`, checks its SHA-256 and
  unpacks it (`--dir`); `config strata-bin`, `config strata-cache` (where
  Strata keeps the bundles it prepares from a GGUF). The DFlash2 drafter in a
  `.dflash2` folder beside the GGUF is used by itself. The gateway reads its
  queue from `/metrics/prometheus` and its slots from `/props`; `speedtest`
  and `eval` treat it like llama-server, an eval tied to the release's build.
- Before a Strata start, an out-of-date prepared bundle (new GGUF, projector,
  or `--no-vision` switched) has its `ple.gguf` link removed, so Strata's
  preparation can run again instead of refusing.

## [1.46.0] - 2026-12-18

### Added

- `llmctl eval` measures decision endpoints (`<model>.decide`). They get the
  decision suites: the shipped `decisions` smoke suite (made-up, clear-cut
  records) and project suites with `needs: decide`, which can read the same
  `questions.json` and labelled JSON Lines as `llmctl decide calibrate`.
  Each labelled question is a scored row (right when the top answer is);
  suites also report log loss, Brier score and calibration error.
  `--calibration FILE` scores calibrated answers and leaves out the records
  the calibration was fitted on (calibration files now list them). Decision
  endpoints aren't held during an eval unless `--hold` is given. Results
  are published in `/v1/models` like chat models', so `"model": "decide"`
  routes by score, and are tied to the proxy's version and the llama.cpp
  build behind it.

## [1.45.0] - 2026-12-18

### Added

- The gateway sends a decision request only to endpoints whose model takes
  its size: questions per request, options in a choice question, levels in a
  score question. Each endpoint's limits come from its `/v1/spec` and are
  listed as `llmctl.decision_limits`; a name's `routing` has the largest
  request it takes. So `"model": "decide"` (the label) works across decision
  models with different limits: a 93-option choice skips Quyet (10 at most).
  When no endpoint fits, the gateway answers `422 invalid_request` naming
  each one's limits. An endpoint on an older node, with no limits listed,
  is assumed to take anything.
- Calibration of decision models on your own data. `llmctl decide calibrate
  <target> --examples labelled.jsonl -o mine.calib.json` (or
  `systemone-proxy calibrate`) runs labelled examples on every model behind
  a name, fits a correction per model and question (a temperature for
  choice and score, Platt scaling for noul) and reports each model's
  accuracy and calibration error before and after. Sent back as
  `calibration` with a `/v1/systemone` request, it replaces the vendor's
  temperature and floor, so 0.8 means the same on every calibrated model
  and one threshold works on all of them; calibrated answers say
  `"calibrated": true` and use the top probability as `confidence`.
  Uncovered models and changed questions answer as before with an
  `uncalibrated` or `calibration_stale` warning; `"calibration_required":
  true` refuses them instead. The gateway tries covered endpoints first
  (only those when required) and lists each endpoint's `model_key`.
- Decision answers carry their raw label scores in `debug.raw`, and debug
  responses the `model_key` of the weights that answered.

## [1.44.2] - 2026-12-18

### Fixed

- OCR with Granite Docling V2 lost the text of every list item and kept only
  its number: the model writes each item's marker inside its `<ldiv>`
  (`<ldiv><marker>1.</marker></ldiv>` and then the text), and the parser only
  knew the bare `<ldiv/>` form. Items now keep their marker and their text
  ("1. The price is ..."), in the blocks and in the Markdown, and a list
  nested in an item follows it. Text already read with this model is missing
  its list items and needs reading again.
- `/v1/ocr` warns (`empty_list_items`) when a list item comes out as only a
  number or bullet, for any model, so a miss like this can't pass silently.

## [1.44.1] - 2026-12-17

### Fixed

- The `litert` backend's GPU backend (`--backend gpu`, the default on a
  Jetson) found no GPU accelerator: `litert-lm-nightly` doesn't ship one on
  Linux. `llmctl setup litert` now installs `ai-edge-litert-nightly`, whose
  WebGPU accelerator (on Vulkan) `litert_server.py` loads before the engine.

## [1.44.0] - 2026-12-17

### Added

- The `litert` backend: Google's LiteRT-LM on `.litertlm` models (TensorRT-RTX
  on an NVIDIA RTX GPU), through llmctl's `litert_server.py`: the model loads
  before the port opens, every request goes to it whatever `model` it names,
  `/health` and `/metrics` (requests running and waiting) answer while a request
  runs, and requests take turns. `.litertlm` files in the models directory are
  discovered (with the `vision` label when they carry an image encoder);
  `llmctl setup litert` installs the tested LiteRT-LM nightly. Tool-call
  arguments come back typed as the request's tool schema says (LiteRT-LM's
  parser returns some as text, `"True"` for a boolean). Its chat template,
  read from the file, gives the `reasoning` and `tools` labels.

### Fixed

- `llmctl eval` reads a LiteRT-LM model's context and `--thinking off`, and the
  label cache works a file's features out again after an llmctl that reads
  more of them (it kept an older, emptier answer).

## [1.43.0] - 2026-12-14

### Added

- GPU metrics on every gateway's `/metrics`: memory total and used, busy
  share, power draw and limit, temperature and core clock of each GPU
  (`llmctl_gpu_*`), and each local model's GPU memory
  (`llmctl_model_gpu_memory_bytes`). A Jetson reports its GPU load, GPU+SoC
  power rail and temperature from sysfs.
- `monitoring/`: a Grafana dashboard (engine speed, prompt cache, drafts,
  gateway calls and latency, model states, GPUs) and the Prometheus scrape
  jobs for the cluster.

## [1.42.0] - 2026-12-11

### Added

- `llmctl pin MODEL NAME --like PIN` clones a pin for another model: the same
  options, a new name. Also in the `llmctl pin` menu.

## [1.41.0] - 2026-12-11

### Added

- **Pins.** `llmctl pin MODEL NAME` keeps how a running model was started, with
  every option and its llama.cpp build, and `llmctl run NAME` starts it again the
  same way. `llmctl list` and the picker of a bare `llmctl run` show the pins
  first. A bare `llmctl pin` opens a menu to pin what runs, and to start, update,
  rename, reorder and remove pins. `list --json` has them as `pins`, and
  `ps --json` the pin a model runs as.

### Changed

- `llmctl setup vllm` installs vLLM 0.35.0 (was 0.29.0) with transformers
  5.25.1. It serves Granite Docling V2 on a desktop GPU too.

## [1.40.3] - 2026-12-10

### Fixed

- **A dedicated model's owner could be calling another copy without knowing.**
  When another node shares a model with the same id, the plain id goes there (so
  that nobody else's calls land on a private copy), and nothing said so. `run
  --dedicated` now prints the name to call, `id@node`, and warns when there is
  such a copy; `run --json` and `ps --json` have it as `call_as`; and the client
  guide and skill say to use it.

## [1.40.2] - 2026-12-10

### Fixed

- `/v1/ocr`: what is filled in a PDF's form fields was missing from the page
  the model saw, without a warning.
- `/v1/ocr`: a client that hung up left the rest of its pages to be read. Now the
  page being read is stopped and the others are dropped.
- `/v1/ocr`: a page the model found no text on looked like a blank one. Unless it
  is blank, it now comes with a `no_text` warning.

## [1.40.1] - 2026-12-10

### Fixed

- Two endpoints (or models) started close together could get the same port: one
  that is still loading doesn't listen yet, so its port looked free. Ports of
  running, paused and autostart instances now count as taken.

## [1.40.0] - 2026-12-10

### Added

- **One API for OCR models: `POST /v1/ocr`.** Images and PDFs in, markdown and
  blocks (with positions, where the model gives them) out, the same for
  GLM-OCR, Unlimited-OCR-2 and Granite Docling V2. `ocr-proxy` renders the
  pages, sends each model its own prompt and reads its own format. Through the
  gateway, `"model": "ocr"` reaches whichever is running, and uploads work
  (`curl -F model=ocr -F file=@scan.pdf`). `llmctl ocr start|spec|profiles`; an
  `ocr:` key in serving files; `api: "ocr"` in `/v1/models`. See the
  [OCR client guide](packages/model-proxy/docs/ocr-client-guide.md).
- `GET /v1/ocr/spec` and `/v1/systemone/spec`: an endpoint's contract.

### Changed

- **`llmctl run` starts a decision or OCR model's endpoint with it.**
  `--no-proxy` (`proxy: false` in a serving file) starts the model alone.
  `run --json` has the endpoint under `endpoint`. `llmctl decide start` on a
  model whose endpoint already runs used to be an error: now it leaves it
  alone, or restarts it with the options given, so scripts that call it after
  `run` keep working.
- `stop`, `pause` and `speedtest` without a name take the one running model
  when only its own endpoint runs beside it.
- The `systemone-proxy` package is now `model-proxy`
  (`packages/model-proxy`; its wheel is `model_proxy-*.whl`) and has both
  commands, `systemone-proxy` and `ocr-proxy`. `install.sh` removes the old
  one. A decision endpoint that was running keeps going on its old code:
  `llmctl restart <model>.decide` after the upgrade.

## [1.39.0] - 2026-12-10

### Added

- Granite Docling V2 (`ibm-granite/granite-docling-v2-2b`, vllm). `run` adds
  the vLLM flags its card asks for (`Model flags:`). The main one keeps
  DocLang's special tokens in the answer, which vLLM otherwise drops. `-X` with
  the same flag replaces one. `--draft builtin` finds its MTP layers
  (`num_mtp_layers`): on orin a dense page takes 55 s instead of 102 s, with
  the same output. A `docling` name is labeled `ocr`, not `chat`.

## [1.38.0] - 2026-12-09

### Added

- Your own profiles can set **Experts in RAM** (`--cpu-moe N|auto`), and
  **Save as profile…** keeps it. They are saved on and for one machine, and a
  long context can need it there. Qwen4-35B-A3B at 256K with f16 KV and MTP
  is about 27.8 GiB, so on a 24 GB card it only fits with some experts in RAM.
  On ws, a `coding` profile does that for long agent sessions. The built-in
  profiles still leave it as it is.
- The Context row offers 262,144. Before, a profile of your own that set it
  wasn't offered at all (`--profile` answered "no profile").

## [1.37.0] - 2026-12-08

### Changed

- Spill-over no longer sends a call to a free copy more than twice as slow
  (by the evals' seconds per item) as the busy one ahead of it; the call
  queues on the busy copy and the slow one stays as a fallback. opencode on
  ws's one-slot Qwen4 standby sent a background request beside its main
  turn, and the main turn (43k tokens) went to orin's copy, 5x slower and
  with nothing cached: 76 s instead of a few seconds after ws freed up.
  Copies without a current eval speed spill as before. New counter
  `llmctl_spill_waits_total{model,node}`.

## [1.36.0] - 2026-12-06

### Fixed

- The estimate missed memory that grows with the context, so a launch could
  look like it fit and then run out. Qwen4-35B-A3B with MTP and vision at 96k
  was estimated at 23,498 MiB, loaded at 24,024, and ran out of memory on the
  first request; on the Orin, 360k left 1.1 GB of RAM where the estimate
  left about 5.6 GB. Now counted, from llama.cpp b12977's own buffer report:
  - a sparse-attention indexer's key cache (Qwen4: 320 MiB per 64k);
  - a model's own MTP layers (`--draft builtin`) only when they draft, in the
    draft context they run in: their KV and indexer for the whole context and
    its compute buffer (`mtp_context`). Without MTP their weights aren't
    loaded and aren't counted;
  - the attention mask (1 MiB per 1k context and micro-batch of 512);
  - `first_image`: a Qwen-VL or Kimi projector warms up on a smaller image
    than the largest it takes (Qwen4: 2,116 of 4,096 tokens), so the first
    big image needs more (Qwen4: 540 MiB). At 88k, Qwen4 on the 4090 handled
    text and crashed on the first 2048×2048 image.
  On the 4090, Qwen4 with MTP and vision now comes out about 400 MiB (2%)
  above what it measures at 64k-96k (the fixed compute allowance is
  calibrated on Inkling and Gemma), so the fit check refuses its 72k and 80k
  launches, which run: `--force` starts them (gpuq does).
- `speedtest` said "no drafter" for a model drafting with its own MTP layers
  (`--draft builtin`), next to the acceptance it measured.

### Changed

- An eval's speed holds for a model running with another context size: only
  the other speed settings (slots, drafter, GPU layers, hardware) make it
  `speed stale`, and `speed_current` false in `llmctl.eval`. A standby often
  serves more context than it was evaluated at (Qwen4 on ws: 64k served, 32k
  evaluated), which doesn't change how fast it answers the eval's prompts, and
  routing then went without its speed. Results saved before this hold too: they
  are checked at the context they were measured at. New results record a
  `speed_any_context` fingerprint.

## [1.35.0] - 2026-12-06

### Changed

- The tool-schema reshaping of 1.34.0 is only for llama.cpp models whose
  tool-call parser drops the parameters, worked out from the chat template as
  llama.cpp picks its parser (b12977): Qwen3-Coder's format (Qwen3.5/3.8/4 and
  fine-tunes), tagged arguments through the autoparser (GLM-4.7), DeepSeek
  DSML, MiniCPM5, Ling 3, K2 Horizon, Harmony XML and the Muse formats. Gemma 4,
  Inkling, GPT-OSS and the JSON formats now get every schema as sent. Checked
  on the CPU with b12977: Gemma 4 E2B calls a `oneOf` tool correctly as sent;
  GLM-4.7-Flash returns `{}` as sent and the right arguments reshaped.

### Added

- `run --tool-schemas reshape|as-is`, and a Tool schemas row in the launch
  menu: only for the models above (anything else is refused, and the row isn't
  shown), reshaping by default, kept across restarts. `/v1/models` carries
  `llmctl.tool_schemas`: `null`, or `{"parser", "reshaped"}`. `apply` takes
  `tool_schemas`. `llmctl eval` follows the model's setting.

## [1.34.0] - 2026-12-04

### Fixed

- Tool calls with a top-level `oneOf`/`anyOf` in their parameters came back as
  `{}` from llama.cpp models (llama.cpp b11804 up to at least b12977 builds the
  grammar from the alternatives alone). The gateway now reshapes such a schema
  for a llama.cpp model into one object with every alternative's parameters,
  keeps what all of them require, and names the allowed sets in the tool's
  description. `X-Llmctl-Tool-Schemas: as-is` turns it off. `llmctl eval` sends
  tools the same way. Checked on b12977 with Qwen3.5-4B on the CPU: `{}` as
  sent, `{"series": [...], "sensitivity": "medium"}` reshaped.

## [1.33.0] - 2026-12-04

### Added

- Split GGUFs (`…-00001-of-00002.gguf`, …) are one model: `list` shows the set
  once, keyed without the suffix, with the size of every file; `rm` deletes
  every file; `--estimate`, the fit check and `ps`'s GPU column count them all.
  `download` offers a split quant as one entry and fetches every file, and
  `--file` takes any file of the set or the quant's name alone (`UD-IQ4_XS`).
- Engrams (Qwen4): the per-layer token embedding table stays in system RAM, as
  llama.cpp keeps it, so the estimate no longer counts it on the GPU (Gemma's
  PLE too). `run --engram NAME|PATH` loads another precision of it (llama.cpp's
  `--ple`), and `download --file engram/…gguf_file` fetches one.
- `run --engram-in auto|ram|disk`: an engram over 4 GiB is read into RAM at the
  start (`--lazy-mode off`) when it fits with 16 GiB of free memory to spare,
  else read from disk as needed; a Jetson always reads it from disk. On ws,
  Qwen4 decoded prose at 125-128 t/s from RAM and 116-120 from a warm disk cache.
- `run --draft builtin` on llama: a GGUF with MTP layers
  (`<arch>.nextn_predict_layers`, Qwen4) drafts with them (`--spec-type
  draft-mtp`, no drafter file). On ws, Qwen4-35B-A3B UD-IQ4_XS wrote code at
  167-184 t/s instead of 127, and prose at the same 125-129 t/s.

### Fixed

- The estimate counted the linear-attention layers of a hybrid model (Qwen3.5,
  Qwen4: `attention.recurrent_layers` or `full_attention_interval`) as if each
  kept the whole context. They keep a small fixed state, now counted as such:
  Qwen4-35B-A3B at 64k came out at 22.3 GiB, against 21.5 GiB measured.

## [1.32.0] - 2026-12-04

### Added

- `llmctl eval NAME [--full]` scores a running chat model on how well it
  answers and how fast. Suites: knowledge (MMLU-Pro), math (GSM8K), coding
  (HumanEval, run with no network), instructions (IFEval), tools (BFCL), json,
  long_context and vision. Your
  own suites go in `<config dir>/evals/*.yaml`. Answers are checked by code.
  The light tier stops starting items after 10 minutes (30 for a model that
  reasons before answering); `--full` runs every item. While it runs the
  model is held: the gateway routes its traffic to other models and answers
  503 to requests for it by name.
- `llmctl evals` lists the results kept on the node, with per-suite scores,
  decode speed, seconds per correct answer, and whether the running model is
  still what was measured (`current`, `speed stale`, `stale`).
- The gateway reports a model being evaluated as `status: "evaluating"` in
  `/v1/models`, so other nodes route around it too.
- Routing by eval scores. `/v1/models` publishes each copy's latest eval that
  still holds as `llmctl.eval` (scores per suite, seconds per item). Clients
  choose with request headers: `X-Llmctl-Route: best | fastest | balanced |
  priority`, `X-Llmctl-Suites: helpdesk,tools` (score on those suites), and
  `X-Llmctl-Min-Score: 0.7` or `helpdesk=0.8,tools=0.9` (floors; 404
  `no_model_meets_floor` when nothing meets them). `balanced` takes the fastest
  of the copies as good as the best within its 95% interval. A label (`chat`)
  is routed `balanced` by default; ids and groups keep the priority order.
  Copies never evaluated go after evaluated ones, so nothing changes until a
  model is evaluated.

## [1.31.0] - 2026-12-03

### Added

- `run --draft builtin` (vllm): draft with the checkpoint's own layers, as its
  `config.json` describes them. MTP layers (Qwen3.5/3.6/3.8, DeepSeek, GLM)
  become `{"method": "mtp"}`, and Inkling 2's DSpark drafter (`mtp_config`,
  `mtp.safetensors`) becomes `{"method": "dspark", "model": <the checkpoint>}`
  with vLLM's required block size (7 for Inkling 2 Mini). The launch menu shows
  a Drafter row for such checkpoints. Off by default: on orin, Inkling 2 Mini
  with the drafter wrote code at 36.9 t/s instead of 23.6, but prose and
  translation came out at 22.6-22.8 t/s instead of 23.6, and random text at 21.5.

## [1.30.0] - 2026-12-03

### Added

- `run --reasoning-effort` works on vllm too: it becomes
  `--default-chat-template-kwargs '{"reasoning_effort":...}'`, the default a
  template that takes an effort (Inkling's) thinks with; requests can still set
  their own. The launch menu shows the Reasoning effort row for vllm targets,
  and serving files' `reasoning_effort` reaches vllm. Combined with `-X
  --default-chat-template-kwargs` it's refused (vllm would keep only one); on
  sglang it's ignored with a warning.

## [1.29.0] - 2026-12-03

### Added

- **`run --cpu-moe N|auto` for mixture-of-experts models bigger than the GPU:**
  keeps the expert weights of the first N layers in system RAM (llama.cpp's
  `--n-cpu-moe`), with the attention, shared weights and KV cache on the GPU.
  `auto` picks the fewest layers that fit the free GPU memory, from the
  estimate and each layer's expert size in the GGUF's tensor index. The
  `--estimate` (new `cpu_mib`), the fit check and the run menu (**Experts in
  RAM**) know about it; bundles take `cpu_moe:`. A dense model is refused
  (use `--n-gpu-layers`).
- **`llmctl ps` shows how much of a llama model is on the GPU:** a GPU column
  after RUNTIME (`100%`, or e.g. `40%` with the rest in system RAM), and
  `placement` (`{gpu_pct, cpu_mib}`) in `ps --json`. It comes from the
  launch's own options: llama.cpp's `--fit` never moves layers in an llmctl
  launch, since llmctl always sets `--n-gpu-layers` and `--ctx-size`. The
  columns before RUNTIME are unchanged.

- **install.sh installs the `llmctl-client` Claude Code skill:** the skill
  (now in `skills/llmctl-client/`), the gateway client guide and the
  SystemOne client guide go to
  `${CLAUDE_CONFIG_DIR:-~/.claude}/skills/llmctl-client/` on every install,
  so agents on any llmctl machine read the guide for the deployed version.
  `./install.sh --skill-only` installs just the skill on a machine that only
  calls the gateway. Release wheelhouses include it too.

### Changed

- **docs/gateway-client-guide.md is now the client reference:** besides
  finding, naming and routing, it covers getting a model started and sizing
  it (`run --estimate --json`; a project's runtime uses only the models the
  operator keeps running), what models can do (tools, JSON output,
  reasoning and its effort, vision, embeddings, rerank, images, decisions, CV),
  a retry policy for long-running clients with a Python starting point, and
  known engine issues. Machine names updated (ws, orin, lab).

## [1.28.0] - 2026-11-30

### Changed

- **The Orin's vLLM image runs a vLLM nightly:** `llmctl/vllm-orin` is now
  built from vLLM commit 09cfb1a6 (0.34.1rc1.dev389), taken from that
  commit's own wheel index on wheels.vllm.ai, so the build stays
  reproducible. It serves models 0.33 can't, such as Inkling 2's official
  checkpoint (`Inkling2LoopForConditionalGeneration`). The host install on
  the Orin stays vLLM 0.33. `llmctl setup vllm --runtime docker --upgrade`
  builds the new image; the 0.33 image is left in place.

## [1.27.0] - 2026-11-30

### Added

- **`run_args` and `binary` in `run --estimate --json`:** the launch the
  estimate resolved, in `ps --json`'s `run_args` shape (a profile recorded as
  the flags it sets), and the llama-server it would run (null for other
  engines and containers). A standby job can then start exactly what was
  estimated, not whatever `--profile last` holds by then.

## [1.26.0] - 2026-11-30

### Added

- **`run_args` in `ps --json` and `run --json`:** the `llmctl run` argv a
  model was started with, minus `--port`, so it can be started again the same
  way (e.g. as a gpuq standby job). Menu choices and profiles are recorded as
  the flags they set. Paused models keep it; it's null for launches recorded
  before llmctl kept their arguments.

### Fixed

- **`run --estimate --profile NAME`** no longer saves the profile's values as
  the model's "last" choices; an estimate starts and saves nothing. A real
  start with `--profile` still remembers them.

## [1.25.0] - 2026-11-30

### Added

- **`llmctl run --reasoning-effort LEVEL`** (none, minimal, low, medium,
  high, xhigh, max): the default effort for a model whose chat template takes
  one, such as Inkling. It passes llama-server's `--reasoning-effort`, and a
  request's own `chat_template_kwargs` still wins. The launch menu has a
  matching "Reasoning effort" row, shown only for such models. It's kept
  across restarts and in the "last" profile, and serving files take
  `reasoning_effort:`.

## [1.24.1] - 2026-11-30

### Fixed

- **Same-named GGUFs in two model folders** (`qwen3.5-4b/gguf/x.gguf`,
  `qwen3.5-4b-0.1.0/gguf/x.gguf`) got the same key, so one was hidden. They
  are now told apart by the model folder (`qwen3.5-4b/x`); flat-layout keys
  are unchanged.

## [1.24.0] - 2026-11-30

### Added

- **One model folder for a model's formats:** `models/<model>/gguf/`,
  `checkpoint/` (vllm, sglang, decider, diffusers) and `cv/` (onnx, triton).
  The top folder is the group every variant joins. `download`, `import` and
  `install` take `--into MODEL-FOLDER` and pick the subfolder by format.

### Changed

- **The default group is the top folder under MODELS_DIR,** not the file's
  own folder. It's the same for the usual layout. For GGUFs in a `gguf/`
  subfolder it's now the model, no longer `gguf`.
- **A directory model inside a model folder is named by its path**
  (`winnow-12b/hf-text` → `winnow-12b-hf-text`). The old name still works,
  with a note.

### Fixed

- **`llmctl rm` of a checkpoint folder** refuses while any model inside it is
  running, for example a GGUF someone put in it. It also deletes the emptied
  model folder after the last variant.

## [1.23.0] - 2026-11-29

### Added

- **`llmctl run … --estimate`:** the GPU memory a launch would take, without
  starting it (`--json` for gpuq and the Stream Deck). It resolves `--profile`
  and the defaults as a start would. For llama it uses the weights, projector,
  drafter, the KV cache from the GGUF's layout (full-attention vs sliding
  layers, slots, `--kv-quant`) and a calibrated compute buffer, and says
  whether it fits the free memory now. Works over `--node`.

## [1.22.0] - 2026-11-28

### Added

- **What a name can rely on, in `/v1/models`:** `llmctl.routing` on every
  entry (`context`, `vision`, `ready`, `slots`, `context_shared`), and
  top-level `llmctl.groups` and `llmctl.labels` maps for every group
  (including single-member ones) and label, worked out with the gateway's own
  routing rules (dedicated copies out, chat-first capabilities, `label
  prefer`). Each copy in `nodes` has `parallel`, `request_context` and
  `context_shared`, from llama-server's `/props`.
- **Which copy answered:** `X-Llmctl-Node`, `X-Llmctl-Model`,
  `X-Llmctl-Context` and `X-Llmctl-Context-Shared` on every routed reply,
  streamed ones included, after any failover.

### Changed

- **`context_exceeded`:** an engine's "context ran out" is now a 400 with code
  `context_exceeded`, `n_ctx` and, when known, `n_prompt_tokens`. That covers
  too long a prompt, and a shared slot pool that fills up while answering,
  which llama-server reports as a 500. It also applies to the error event in
  a stream.

## [1.21.0] - 2026-11-28

### Added

- **llama.cpp builds per machine:** `llmctl llama add NAME PATH`, `llama
  default NAME`, `llama rm`, `llama list`. A llama model runs on its own `run
  --llama-bin NAME|PATH` (kept across restarts; a launch-menu row;
  `llama_bin:` in serving files), else on its `--env PATH`'s llama-server,
  else on the default build, else on PATH. Chosen at every start, so models
  move to a new default when they restart.
- **The build in `llmctl ps`:** a BUILD column (last), with `→` and the build
  a restart would move a model to; `ps -a` shows it per node. `ps --json` has
  `llama_bin`, `build`, `binary` and `build_on_restart`; `/v1/models` has
  `llmctl.build` (and per copy in `nodes`).

## [1.20.0] - 2026-11-28

### Added

- **`llmctl run --dedicated`:** a copy only its own name reaches. No group,
  label, prefix or empty `model` routes to it, it isn't a group member in
  `/v1/models`, and it never takes over for another copy. For tests and models
  one client owns, such as an agent's. Kept across restarts, a row in the
  launch menu, `dedicated: true` in serving files. `dedicated` in `ps --json`,
  `run --json` and `/v1/models` (`llmctl.dedicated`, and per copy in `nodes`);
  `llmctl ps` shows it in GROUPS. Every node must run 1.20 for it to hold.

## [1.19.1] - 2026-11-28

### Fixed

- **A capability label reaches a general model:** a request for `vision`,
  `reasoning` or `tools` goes to the chat models with it while there are any,
  not to an OCR model or a decision model that also reads images (on orin,
  `"vision"` went to glm-ocr instead of Inkling). `llmctl run vision` offers
  the same models.
- **OCR models aren't `chat`:** they're `ocr` (and `vision` with a projector),
  a specialist like `embed` and `rerank`.
- **A removed `vision` stays removed** on a model launched with its projector
  (`llmctl label rm MODEL vision`).

## [1.19.0] - 2026-11-28

### Added

- **Model labels:** what each model is or can do. llmctl detects `chat`,
  `vision`, `reasoning` and `tools` (from the chat template), `ocr`, `embed`,
  `rerank`, `image`, `decide` and `cv`; you add your own (`code`, ...) or take
  a detected one away with `llmctl label add|rm|edit|reset MODEL`, and describe
  new ones with `llmctl label create`. Changes live in the model's folder
  (`.llmctl-labels.json`), shared by its quants. `llmctl label` lists them.
- **A label routes like a group:** a request for `"chat"` goes to a running
  model labelled chat when no model or group has that name (never by prefix);
  `llmctl label prefer chat MODEL...` sets which go first. `llmctl run chat`
  starts the only chat model or lets you pick one, and `llmctl chat chat`
  talks to one.
- **`llmctl download` asks for the labels** of a new model in a checklist, the
  detected ones ticked (`--label` or no terminal skips it).
- **`llmctl list --label NAME`** filters; `labels` in `list --json`, `ps --json`
  and the gateway's `/v1/models` (`llmctl.labels`).
- **`llmctl ps` shows GROUPS and LABELS** as its last columns, and `ps -a` LABELS.

### Changed

- `llmctl list` shows a LABELS column in place of VISION and DECISION (the
  `vision` and `decide` labels; `--json` keeps those keys).

## [1.18.0] - 2026-11-28

### Added

- **`llmctl list --json`:** `{"models_dir", "models": [...]}` with each model's
  key, backend, size in bytes, last use (epoch seconds or null), vision, drafter,
  decision and path, in `--sort` order.
- **GPU memory in `llmctl ps --json`:** `vram_mib` per model (nvidia-smi,
  counting child processes; null in a container or on a Jetson), and `gpus` with
  each GPU's total and free memory. A Jetson reports its shared system memory
  (`unified: true`).
- **A fit check in `llmctl run`** (llama): it refuses to start a model whose
  weights, projector and drafter don't fit in the free GPU memory, saying what
  to change, and warns on a tight fit. `--force` starts it anyway.
- **`--node` shows in `--help`** of the commands that can run remotely.

### Changed

- `--profile last` for a model with no remembered run uses the defaults, with
  a note, instead of failing.

## [1.17.0] - 2026-11-28

### Added

- **Remote control: `--node NAME` runs a command on another machine.** Every
  command that manages models works, interactive ones included: `llmctl run
  --node orin` shows orin's picker and launch menu in your terminal, and `ps`,
  `list`, `stop`, `chat`, `speedtest`, `apply` (the file is sent along) and the
  rest work as on that machine, with stdout, stderr and the exit code kept.
  It's off until `llmctl gateway control on` on the node, then open to the
  nodes in `llmctl gateway control allow` (cluster token, from their registered
  address) and to keys made with `llmctl gateway key add NAME --control`. Set-up
  commands and the options that would run any program there (`-X`, `--env`,
  `--ft`, `--image`) are refused. Events from remote commands carry `remote`.
- **`llmctl list` shows when each model was last used,** and `--sort used` (or
  `-t`) orders it most recent first; `--sort size` orders by size. A model's last
  use is the later of its last request through this machine's gateway (including
  requests another node forwarded here) and its last start by `llmctl run`. The
  gateway keeps the times in `usage.json` in the state dir. Models used before
  this release fall back to their latest start in `events.jsonl`. Requests
  straight to a model's port, such as `speedtest`'s, don't count.

## [1.16.0] - 2026-11-28

### Added

- **The model's own sampling on llama.** `llmctl download` saves the
  `generation_config.json` of the repo a GGUF was quantized from (the card's
  `base_model`) beside it. `run` passes its temperature, top-p, top-k and min-p
  to llama-server as the defaults for requests that set none, with neutral
  values for what it leaves out (top-p 1, top-k off, min-p 0), as vLLM reads it.
  `--sampling server` keeps llama-server's defaults. The launch menu has a
  Sampling row when the file is there, and `apply` takes `sampling`. Nothing
  changes for a model without the file.
- **DSpark drafters.** A `dspark-*.gguf` beside a model is its drafter
  (`llmctl list` shows DRAFT, `run` attaches it) and gets `--spec-type
  draft-dspark`. `--spec-type` now defaults by drafter: `draft-dspark` for
  those, `draft-mtp` otherwise. This needs llama.cpp b12760 or later.
- **`download` reads repos that keep a mainline layout apart.** Where a repo
  has `.gguf_file` copies under a `Mainline_Support/` folder (Unsloth's
  Inkling 2 Mini), `download` offers those for that kind of file and saves them
  as `.gguf`. It also never offers imatrix files. `--file` takes the repo path
  or the saved name. A recheck (`update`) of a file `download` renamed or moved
  out of a repo folder no longer pulls it again.

### Changed

- **Reasoning follows the model on llama.** `run` no longer turns it off by
  default: the chat template decides (llama-server `--reasoning auto`), except
  for decision models, which keep it off. `--reasoning` / `--no-reasoning` turn
  it on or off, as llama-server `--reasoning on` / `off`. Before, off was
  `--reasoning-budget 0`. The launch menu's Reasoning row offers model default,
  on and off. In `apply`, `reasoning: false` now means off; leaving it out means
  the model's default. `restart` and `resume` of a launch recorded with
  reasoning off and no flag for it add `--no-reasoning`, so running models come
  back as they ran.
- The launch menu's "MTP drafter" row is now "Drafter".

## [1.15.0] - 2026-11-26

### Added

- **`llmctl run --no-mmproj-offload`, and an Image encoder row in the launch
  menu (GPU / CPU):** this runs a vision model's projector on the CPU
  (llama-server `--no-mmproj-offload`). Vision stays on, the projector's VRAM
  and compute buffers are freed, and images take longer to encode. It's for
  launches where text fits but an image runs the card out of memory, such as
  Gemma 26B at the default launch on a 24 GB card. `apply` takes it as
  `no_mmproj_offload`. The menu shows the row only for llama models with an
  mmproj, and warns if vision is also off.

## [1.14.0] - 2026-11-26

### Added

- **`llmctl run --json`:** one JSON object on stdout when done (the model as
  `ps --json` shows it, plus `log`, `ready` and `error`), with every message on
  stderr. It's for programs that start models, such as a GPU queue, so they don't
  have to parse `Started …` or read llmctl's state files.

### Changed

- **`llmctl ps` lists every model that was started and not stopped,** running or
  not. One that died and isn't being restarted (the gateway is off, the machine
  booted without `restore`, a failed start, or the seconds before the supervisor's
  next look) shows STATE `down`. Before, it was missing, which looked like a stop.

## [1.13.0] - 2026-11-23

### Added

- **`llmctl stop --timeout SECONDS`:** the grace from SIGTERM to SIGKILL (default
  10 s); `--timeout 0` kills the engine at once. `llmctl apply` keeps the default.
- **A `requests_cut` event** when the gateway ends requests because their model is
  being stopped, with how many.

### Fixed

- **`llmctl chat` sent reference images at full size:** vLLM-Omni generates at the
  first reference's size by default, so editing two photos took 14 minutes on an
  Orin. Chat now shrinks references over about 1 MP before sending them, keeps their
  shape and orientation, and leaves your files alone. A result comes back at the
  shrunk size unless you `/set size`. This adds Pillow as a dependency.
- **`llmctl stop` left streaming clients waiting up to 10 s
  ([#1](https://github.com/alexandru-g/llm-runner/issues/1)):** llama-server keeps a
  stream open and silent after SIGTERM until it is killed, and the gateway went on
  relaying it. `stop` now marks the engine as stopping before its first signal. The
  gateway ends that engine's streams with an SSE `error` event (`model_unavailable`)
  within a quarter of a second, and answers requests without a reply yet, and new
  ones during the grace, 503 `model_unavailable` (or sends them to another copy).
  `stop` then waits 0.35 s before SIGTERM, so the gateway has ended the streams with
  that error first: vLLM, given SIGTERM, ends them itself with `finish_reason:
  "abort"` and `[DONE]`, which clients read as a normal end. `--timeout 0` skips the
  wait. `llmctl apply` restarts do the same for the old instance. The mark names the
  engine's pid, so the new instance is not affected. A model being stopped reads
  "being stopped", with no `Retry-After`.
- **The test suite wrote to the real state dir:** tests that stopped or started fake
  models wrote `events.jsonl` (and could write `holds.json`) under
  `~/.local/state/llm-runner`. Every test now gets its own state dir.

## [1.12.0] - 2026-11-04

### Changed

- **Omni on a Jetson Orin:** when the weights don't fit, `llmctl run` now also turns
  off pinned memory for the offload and tiles the VAE, so Qwen-Image-2512 and
  Edit-2511 start with no extra flags. Other models and hosts launch as before.
  An offload flag in `-X` still replaces all of this.

### Fixed

- **vLLM and Omni models read `down` while they load:** they don't listen until
  they've loaded, so the gateway couldn't tell a load from a failure. A running
  model that hasn't answered yet now reads `loading`, as llama-server does.
  Once it has answered, a refused connection is still `down` at once.
- **A client leaving could keep a model busy for nobody:** the gateway only learned
  a client had left when it next wrote to it, so a request still queued, or a reply
  with nothing to send, kept going and held the model's slot. It now watches the
  client while it waits and hangs up on the model at once, across nodes too, without
  failing over. A request dropped before any reply logs status 499 and code
  `client_left`. A client that half-closes its connection after sending a request
  counts as having left.

### Known issues

- **Gemma 4 can lose its answer after a stray `<channel|>`** on llama-server b11805
  with `--reasoning-budget 0`: the reply stops after a plan, with `finish_reason:
  stop`. See [docs/known-issues.md](docs/known-issues.md).

## [1.11.0] - 2026-11-04

### Added

- **`llmctl chat`:** chat in the terminal with a running model anywhere in the
  cluster, through this machine's gateway. Text models stream their replies
  (reasoning dimmed) and keep the conversation, with `/clear`, `/retry`, `/system`
  and `/set` for any request field. Image pipelines take each message as a prompt
  and save the images on this machine, opening them in the default viewer when run
  from a terminal (`--open`, `--no-open`), and `--image` or `/image` turns prompts into
  edits. With no name, it uses the only model that can chat, or opens a picker
  listing each model's nodes; `NAME@NODE` keeps it to one node. Decision, embedding
  and CV models are left out, and naming one says why. `-m` or piped stdin sends one
  message and exits, with the answer alone on stdout.
- **`llmctl setup vllm` and `setup omni` on a Jetson Orin with JetPack 6:** they
  unpack NVIDIA's `cuda-compat-orin`, which runs PyPI's CUDA 13 wheels on the
  CUDA 12.6 driver with no change to the host, install the versions tested there
  (vLLM 0.33, vLLM-Omni 0.32) and finish with a real operation on the GPU. `llmctl
  run` adds the libraries for vLLM and Omni only. `setup vllm --runtime docker`
  builds the image there from a Dockerfile shipped with llmctl and pins the runtime
  to it. Other hosts keep their versions.

### Fixed

- A model too busy to answer its health check no longer reads as down. vLLM-Omni
  stops answering for about 2.5 s at the end of each image, so `/v1/models`,
  `/readyz` and the metrics flipped to `down`, `llmctl ps` to `starting`, a spurious
  `ready` event was logged, and the time counted towards clearing restarts started
  over. A model that has answered stays ready through up to 60 s of timed-out checks.
  A refused connection still reads as down at once.
- vLLM and Omni are sized from `/proc/meminfo` on a Jetson, where `nvidia-smi`
  reports no memory and vLLM otherwise took its default share of the whole board.
- A `~/.cache/vllm` the user can't write, left by a run as root, no longer stops
  vLLM and Omni at their first compile: they use a cache folder of their own.

## [1.10.0] - 2026-11-02

### Added

- **`llmctl setup`:** with no argument, one row per backend with the version
  found on this host and the one llmctl was tested with. `llmctl setup
  BACKEND` shows a plan and runs it once confirmed (`--yes`, `--dry-run`):
  vllm and sglang as uv tools and vLLM-Omni and ONNX Runtime as venvs under
  `~/.venvs`, at the versions in the new `engines.json` (onnx: the GPU build
  on an NVIDIA host, CPU otherwise or with `--cpu`, a Jetson's wheel index
  with `--index-url`); triton's image, and vllm, sglang and llama's with
  `--runtime docker`, pulled by digest or loaded with `--archive`, plus the
  runtime setting. An engine at another version is left alone unless
  `--upgrade`; `--find-links` installs offline. llama.cpp and decider are
  checked only.
- `images.json` has `triton-igpu` (NGC's Triton 26.02 for Jetson), which a
  Jetson takes instead of `triton` without any configuration.

## [1.9.0] - 2026-11-02

### Added

- **`llmctl speedtest`:** measures a running model on its own port. Text
  models report time to first token, prefill and decode tokens/s, and drafter
  acceptance. Embedding models report inputs and tokens/s, decision endpoints
  report decisions/s, and image pipelines report seconds per image. Prompts
  are fresh random text sized to the requested token counts, so no prompt
  cache helps. Several names, or several models ticked with space in the
  picker, are tested one after another with the same options and compared in
  one table per prompt size. With no name, it opens the picker and then an
  options menu with profiles (`last`, `default`, `quick`, `long`, `load`, and
  your own). It asks before loading a model that is already serving requests
  (`--force` skips that), and `--json` prints the results as JSON.
- **Computer-vision models (backends `onnx` and `triton`):** a folder holding
  an ONNX graph in Triton's layout (`1/model.onnx`, optional `spec.toml`,
  `config.pbtxt` and `model.toml`) is listed as one model with backend `onnx`.
  `run` serves it on ONNX Runtime (llmctl's own server, CUDA or CPU, in an
  ONNX Runtime venv), or with `--backend triton` on Triton in Docker:
  TensorRT on a GPU, with the engine built on the host by trtexec in the
  Triton image, strongly typed (refused if trtexec didn't build it so), and
  cached per graph, TensorRT version, GPU, build shapes and flags (with a
  `build.json` recording its precision), and ONNX Runtime on a host without
  one. Both answer
  Triton's HTTP API (KServe v2, the binary tensor extension, and
  `/v2/models/<m>/config` with `detector_spec` and `model_version`
  parameters), so one client works against either. Triton 26.09 is in
  `images.json`; a Jetson takes NGC's iGPU image through `config runtime`.
- The gateway routes `/v2/models/<name>/...` to CV models only (`llmctl.api`
  `kserve`), by id, group, prefix or `name@node`, across the cluster.
- **`llmctl import`:** copies a fine-tune from a local folder or file into
  `MODELS_DIR`: a CV model (into Triton's layout), a GGUF file or a
  checkpoint folder, recording its licence (required, or from a model card),
  version, base model and origin. `list` shows the licence and version.
- `llmctl download` of a repo of ONNX exports (onnx-community's) fetches one
  graph as a CV model, with a `model.toml` naming it and, for a graph of
  dynamic size, TensorRT build shapes at the preprocessor's size.

### Changed

- Health checks use each backend's own path: Triton's `/v2/health/ready`,
  `/health` for the rest.

## [1.8.0] - 2026-11-01

### Added

- **`llmctl pause` / `llmctl resume`:** `pause` stops a model but keeps its
  autostart entry, marked paused, and `resume` starts it again with the same
  args and port. `llmctl ps` shows it with STATE `paused`. The supervisor and
  `restore` leave it down, `run` doesn't give its port to another model, and the
  gateway answers 503 for it. Its decision endpoint is paused and resumed with
  it. With no name, both pick the only candidate or show a picker. `llmctl stop`
  forgets a paused model.
- `llmctl ls` is an alias for `llmctl list`, and `llmctl start` for `llmctl run`.
- **Image generation (backend `omni`):** diffusers pipelines such as FLUX.1-dev
  and FLUX.1-schnell run on vLLM-Omni (`vllm serve --omni`) and answer
  `POST /v1/images/generations`. A folder with `model_index.json` is listed as
  one model; its `transformer/`, `vae/`, ... folders are no longer listed as
  vllm models of their own. `run` keeps the pipeline on the GPU when it fits
  and otherwise streams the DiT from CPU a block at a time; an offload flag in
  `-X` replaces that. vLLM-Omni lives in its own venv (`~/.venvs/vllm-omni`,
  or `llmctl config omni-bin`); the `vllm` on `PATH` is never used for it.
- `llmctl download` of a diffusers repo skips the single-file weights at its top
  (`flux1-dev.safetensors`, `ae.safetensors`), ~24 GB that the pipeline never reads.
- The gateway routes `/v1/images/*` to image models only (`llmctl.api` `images`
  in `/v1/models`), so a chat call without `"model"` still finds the one chat
  model when an image model runs beside it.

### Fixed

- `llmctl update` of a decider checkpoint looked for its recorded source in the
  parent folder.

## [1.7.1] - 2026-10-29

### Added

- Serving files take `batch_size` and `ubatch_size` (`run --batch-size/--ubatch-size`).
  2048/2048 raised prefill 20–30% for Gemma 26B-A4B on orin.

## [1.7.0] - 2026-10-28

### Added

- **Decision endpoints in serving files:** a model entry's `decide:` (with
  `port`, and optional `profile`, `cache`, `concurrency`, `args`) makes
  `llmctl apply` start `<name>.decide` with its model. It restarts when the
  model restarts or its own keys change, and `--prune` also stops a pruned
  model's endpoint. One file now holds a setup like a client's.

### Fixed

- `llmctl stop NAME` on a model that crashed or failed to start used to say
  "No running model" and leave it in autostart, so the supervisor kept
  restarting it and a reboot brought it back. It now removes it from
  autostart (and stops its decision endpoint), with a `stopped` event.
- vLLM's default `--gpu-mem` (from free VRAM) now leaves 1.5 GiB instead of
  768 MiB. vLLM holds up to ~0.85 GiB more than its share (non-torch memory
  and CUDA graphs), so on a busy 24 GB desktop card a start could run out of
  memory. For a 14B FP8 model on ws, 0.79 becomes 0.75. The share still
  follows free memory, so pin `--gpu-mem` or `--kv-cache-mem` for repeatable
  runs.

## [1.6.0] - 2026-10-28

### Added

- **Several groups per model:** `llmctl run --group assistant,gemma-4-26b-a4b-it`
  (or `group: [assistant, gemma-4-26b-a4b-it]` in a serving file) makes one
  running model answer to each name. Routing, `/m/<group>/`, `/v1/models`
  group entries and spill-over work for every one. `group` stays the first
  name in `ps --json` and `/v1/models`, and `groups` lists them all. Nodes
  before 1.6 route by the first only.
- **Gateway traces into Phoenix:** `llmctl config gateway-otlp URL
  --protocol protobuf` exports OTLP/HTTP protobuf (hand-encoded, standard
  library only), and `--header` adds headers such as Phoenix's API key.
  `llmctl config gateway-otlp-project KEY PROJECT` puts the spans of calls
  made with an API key in a Phoenix project (`openinference.project.name`).
  `'*'` covers every other call, and the project `none` exports none of
  them.
- Gateway spans now carry llama-server's prefill and decode timings
  (`llmctl.prefill_ms`, `prefill_tokens`, `cached_tokens`, `decode_ms`,
  `decode_tokens_per_s`). The README lists every span attribute; there is
  still no content. A test checks that across chat, streams, tools,
  embeddings, `/v1/systemone` and failover.

## [1.5.0] - 2026-10-28

### Added

- **Decision models:** Xevn-4B and iota-decide-4b v0.3 profiles in
  systemone-proxy. Both are ported from the vendors' code with golden
  prompt token ids; iota needs a locally converted GGUF.
- **Natively served decision GGUFs** (llama.cpp b11361+, e.g. vllm-d3-mini):
  `llmctl decide` runs the proxy in native mode, forwarding to llama-server's
  own `/v1/systemone` under the same contract. `systemone-proxy detect`
  prints `native` for such files.
- `llmctl run --batch-size/--ubatch-size` now reach llama-server for every
  model (they used to apply to `--embeddings` only). For non-causal GGUFs
  (vllm-d3) both default to the context size, since each prompt has to fit
  one batch.
- **Owner tags:** `llmctl run --owner TAG`, `$LLMCTL_OWNER`, or `owner:` in
  serving files records who started a model. It shows in `ps` (an OWNER
  column, and `owner` in `--json`), in events, and in `/v1/models`. Restarts,
  `restore`, the supervisor and decision endpoints keep it, and `apply`
  doesn't restart a model over a different tag. An unset owner writes no key,
  so older llmctl versions can still read the state files. llmctl now also
  ignores unknown keys in `running.json`.

### Changed

- **H2O-Lightning-4B profile follows v1.4.1:** a score's confidence is now
  its most likely level's probability, as in the vendor's shim since v1.4.1.
  The prompt, temperatures and yes/no floor are unchanged since v1.2.3. Use
  v1.4.1 weights: mradermacher/h2o-lightning-4b-GGUF holds older ones, and
  its answers differ by up to 0.6 from v1.4.1's. h2oai's own GGUF is served
  natively (llama.cpp b11773+), which skips the 0.801 yes/no floor.

### Fixed

- **Gateway auth with a single bind address:** the bind address now counts as
  local, like loopback, because llmctl's own calls come from it. Before, with
  `gateway auth on`, local networks narrowed to loopback and `config bind
  172.19.0.1`, `llmctl gateway` got 401. Containers on that bridge still need
  a key.
- `install.sh` without uv or pipx (plain venv) now upgrades an existing
  install: offline installs from a newer wheelhouse used to keep the old
  version.

## [1.4.1] - 2026-10-27

### Fixed

- **`llmctl config bind` to a single non-loopback address** (e.g. a Docker
  bridge address, 172.19.0.1): llmctl dialled 127.0.0.1 to reach its own
  listeners, which refuse it on such a bind. `llmctl gateway` reported "not
  answering" and exited 1, and `gateway restart` failed. Worse, the gateway
  couldn't reach local models, and health waits, the supervisor and port
  checks failed too. They now dial the bind address. Loopback is still used
  for 0.0.0.0, `::` and `localhost`. A decision endpoint restarted after a
  bind change follows its llama-server to the new address.

## [1.4.0] - 2026-10-27

### Added

- **DNS for containers.** `llmctl config runtime <backend> docker --dns
  IP[,IP]`, `run --dns`, and `dns:` in serving files (a list or one string)
  pass `--dns` to `docker run`. On a network without egress, `--dns
  127.0.0.1` stops Docker's embedded resolver from answering outside names,
  which would otherwise be a DNS channel out, while container names still
  resolve. The default is unchanged (Docker's resolver). The list is kept
  in each launch's spec, so restarts and `restore` keep it, and changing it
  in a serving file restarts the model.

## [1.3.0] - 2026-10-25

Planned restarts and model events, from the M0.4 runbook runs.

### Fixed

- `llmctl apply` restarting a model no longer makes the gateway answer 404
  `model_not_found` between stopping the old instance and starting the new
  one. The model is held for the restart, and calls get 503
  `model_unavailable` with `Retry-After: 30` until the new instance is
  ready. A held model stays in the autostart manifest, and the supervisor
  leaves it alone.
- A local engine that answers 503 while it loads (llama-server's "Loading
  model") now gives callers the gateway's 503 `model_unavailable` with
  `Retry-After: 10`, as a model that isn't listening yet does.
- The supervisor takes an instance started by someone else (`apply`, `run`)
  as a new one. Before, if the swap happened between two of its checks,
  it counted the new instance as the old, ready one. That skipped the new
  instance's `ready` event, and a failed new instance would have been
  restarted as if it had crashed.

### Added

- `llmctl events` lists more than the supervisor's actions. It now also
  shows `started`, `ready`, `start_failed` and `stopped` from `run`,
  `apply` and `stop`. Events carry `pid`, `port`, `by`, `reason` and `log`
  keys where they apply. A start that fails names its log in a
  `start_failed` event, including one under `apply --no-wait`, which the
  supervisor reports.
- `llmctl logs NAME` shows the last log of a model that isn't running, for
  example one whose start failed.

## [1.2.0] - 2026-10-23

Monitoring and operations: metrics, crash recovery, structured logs and
traces, for a production host watched from another machine.

### Added

- **Metrics.** `GET /metrics` on every gateway, in Prometheus text format,
  without a new dependency:
  - calls by status and error code, latency and time-to-first-token
    histograms;
  - tokens from `usage`, in-flight and queued calls;
  - spills, failovers, node up, each model's state and its restarts.
  `GET /metrics/backends/<model>` re-exports each engine's own metrics with
  `model`, `node` and `backend` labels, and `GET /metrics/sd` lists them for
  Prometheus HTTP service discovery. llama-server now runs with `--metrics`.
- `llmctl gateway metrics-token`: a scrape-only token, so a monitoring host
  needs no key that can run models. Without one, scrapes follow the
  API-key rules of `/v1`.
- **The gateway restarts crashed models.** A model in the autostart
  manifest that dies after it was ready is restarted after 2, 4, 8 … s
  (capped at 60 s). After 5 restarts in 10 minutes it is left down as
  `crashed`. Per model: `run --restart on-failure|never`, `--restart-max N`,
  and `restart:`/`restart_max:` in serving files.
- `llmctl ps` shows STATE and RESTARTS and takes `--json`. `llmctl events
  [-f]` follows the supervisor, and `/v1/models` lists down models as
  `restarting` or `crashed`.
- `scripts/chaos-test.py MODEL`: kills a model mid-stream and checks the
  client gets an error within 10 s and the model serves again within 120 s.
  Measured on ws: error at once, serving again in 5 s (llama.cpp on the
  host) and 7 s (in Docker).
- **JSON logs.** `llmctl config gateway-log json` writes one object per
  line. Each call logs its request id, trace id, model, status, timings and
  tokens, and never prompt or reply text, in any mode.
- **Request ids.** `X-Request-Id` is kept from the client (or made), sent
  to the engine and returned on every reply.
- **Traces.** The gateway continues the client's W3C trace and gives each
  engine a `traceparent`. `llmctl config gateway-otlp URL` exports gateway
  spans over OTLP/HTTP (off by default).

### Changed

- A call for a model that is configured but down answers **503
  `model_unavailable`** with `Retry-After`, instead of 404 `model_not_found`
  (process gone) or 502 `upstream_unavailable` (port refusing). This counts
  as a bug fix within 1.x (docs/compatibility.md).
- A stream whose engine dies ends with an SSE error event and a clean end
  of the response, instead of a cut connection.
- `llmctl stop` takes a model out of the autostart manifest before stopping
  it, so the gateway never restarts a model that was stopped on purpose.

## [1.1.1] - 2026-10-23

### Fixed

- The embedding-mode guess matched name hints as substrings, so a chat model
  whose folder name merely contained "gte", "e5", "bge" or "minilm" (e.g.
  `qwen3.5-4b-imgtest`) started as an embedding model: vLLM `--runner
  pooling`, which also changed its compile-cache key, so a shipped cache
  missed. Hints now match whole name tokens ("embed" as a prefix), and an HF
  folder whose `config.json` declares a text-generating architecture is
  never guessed as an embedding model.

## [1.1.0] - 2026-10-23

Images delivered as files run offline, on either Docker image store.

### Added

- **Images loaded from archives run.** After `docker load`, an image saved
  by digest has no name, so `repo@sha256:<index>` didn't resolve and the
  start failed. llmctl now runs the pinned ref by the image ID the registry
  links it to (index → platform manifest → config). The identity stays the
  index digest, so `ps`, `apply` and compile caches (`cache rule: digest`)
  are unchanged. There is no tag fallback.
- `images.json` lists each shipped image's manifest and config digest per
  platform (`by_platform`), checked against the registry with
  `scripts/pin-images.py`.
- `llmctl images load FILE` checks an archive against that chain, loads it,
  confirms the ID (the config digest on the classic store, the archive's
  manifest digest on the containerd store) and records it.
- `llmctl images save REF|BACKEND -o FILE` writes a `docker save` archive
  that carries the registry's index and manifest (`llmctl-image.json`), so
  images llmctl doesn't ship can be checked offline too. Needs skopeo.
- `llmctl images --protect`: tags images that have no tag
  (`llmctl/<repo>:<digest12>`), since `docker image prune` deletes those;
  `images` warns about them and `images load` tags what it loads.
- `image_id` in `/v1/models` (and per node), the model log and the gateway
  log: what docker ran.

## [1.0.0] - 2026-10-22

The first stable release: llmctl can now run a production host from pinned
images, offline bundles and a serving file, with no network access.

### Added

- **Container runtime.** vLLM, SGLang and llama.cpp servers can run in Docker
  from an image pinned by digest: `llmctl config runtime <backend> docker`, or
  `run --runtime docker [--image repo@sha256:…]`. GPUs come through CDI (or
  `--gpus`), the model is mounted read-only, the port is published on the bind
  address only, and the container runs as the calling user. The image and
  digest show in `ps`, `/v1/models`, the model log and the gateway log. Host
  processes remain the default.
- `llmctl images` and `images.json`: the container images this release was
  tested with, pinned by digest (vLLM v0.29.0, llama.cpp server-cuda b11804).
- `run --gpu all|N[,N…]` picks GPUs, for containers and host processes.
- **Offline bundles.** `llmctl install <dir|oci://…@sha256:…>` verifies every
  file's size and sha256 against `llmctl-manifest.json` (schema
  `llmctl-manifest/1`) and installs atomically, or refuses with nothing left
  behind. Versions install side by side; `--replace` is explicit and refused
  while the model is served. `oci://` pulls with the `oras` CLI.
  `llmctl manifest` writes a manifest for a folder, `llmctl verify` re-hashes an
  installed model, and `list` shows each model's revision and licence.
- **Compile caches.** Container starts keep vLLM's torch.compile, Triton and
  FlashInfer caches per model, mounted at `/cache`. `llmctl cache export` puts
  a warm cache into a bundle; an installed model's first start seeds from it
  when the image digest and GPU architecture match (logged as `cache rule:
  digest`). Qwen3-0.6B: torch.compile 17.4 s → 0.2 s, +0.5 GiB of KV cache.
- **Serving files.** `llmctl apply <file.yaml…>` starts, restarts or (with
  `--prune`) stops models to match YAML files, and leaves unchanged ones
  alone. Fragments merge; every error names the file and line; `--dry-run`
  and `--json` for automation. A rollback is reapplying the previous file.
- `--json` results and fixed exit codes (3 bad manifest, 4 checksum mismatch,
  5 name conflict, 6 source unreachable) for `install`, `verify`,
  `cache export` and `apply`.
- `run --kv-cache-mem SIZE` sets vLLM's `--kv-cache-memory-bytes`, and llmctl
  warns when a hybrid model (Qwen3.5/3.6) starts on vLLM without a fixed KV
  size.
- `install.sh --offline <wheelhouse>`; each release ships wheelhouses for
  Python 3.11 and 3.12 on x86_64 and aarch64 (`scripts/build-release.sh`).
- [docs/compatibility.md](docs/compatibility.md): what 1.x keeps stable.

### Changed

- The gateway's listen backlog is 128 instead of 5, so bursts of new
  connections are queued rather than dropped.
- `restore` waits up to a minute for the Docker daemon when the autostart
  manifest holds container models.
- PyYAML is a new dependency (for `apply`).

### Earlier

Changes before 1.0.0 were not tracked in a changelog; see the git history.
Highlights of the 0.x series: the SGLang backend and uv-installed engines
(0.12), the all-models gateway, clusters through a registry, model groups,
API keys, offline mode, telemetry off, `/healthz` and `/readyz`, launch
profiles, decision endpoints, vLLM and decider support.

[1.42.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.42.0
[1.41.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.41.0
[1.40.3]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.40.3
[1.40.2]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.40.2
[1.40.1]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.40.1
[1.40.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.40.0
[1.39.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.39.0
[1.38.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.38.0
[1.37.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.37.0
[1.36.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.36.0
[1.35.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.35.0
[1.34.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.34.0
[1.33.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.33.0
[1.32.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.32.0
[1.31.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.31.0
[1.30.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.30.0
[1.29.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.29.0
[1.28.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.28.0
[1.27.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.27.0
[1.26.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.26.0
[1.25.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.25.0
[1.24.1]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.24.1
[1.24.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.24.0
[1.23.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.23.0
[1.22.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.22.0
[1.21.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.21.0
[1.20.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.20.0
[1.19.1]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.19.1
[1.19.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.19.0
[1.18.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.18.0
[1.17.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.17.0
[1.16.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.16.0
[1.15.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.15.0
[1.14.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.14.0
[1.13.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.13.0
[1.12.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.12.0
[1.11.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.11.0
[1.10.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.10.0
[1.9.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.9.0
[1.8.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.8.0
[1.7.1]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.7.1
[1.7.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.7.0
[1.6.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.6.0
[1.5.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.5.0
[1.4.1]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.4.1
[1.4.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.4.0
[1.3.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.3.0
[1.2.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.2.0
[1.1.1]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.1.1
[1.1.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.1.0
[1.0.0]: https://github.com/alexandru-g/llm-runner/releases/tag/v1.0.0
