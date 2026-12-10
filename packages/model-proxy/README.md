# model-proxy

Two small servers that sit in front of a model server and give every model of
a kind one API:

| command | API | models | in front of |
|---|---|---|---|
| `systemone-proxy` | `POST /v1/systemone` | calibrated decision models | llama-server |
| `ocr-proxy` | `POST /v1/ocr` | OCR models (GLM-OCR, Unlimited-OCR-2, Granite Docling V2) | llama-server, vLLM |

Each supported model has a **profile**: the vendor's exact prompt, and how to
read what the model writes. Every model of a kind then answers in the same
format, so clients don't change with the model. (The decision profiles also
reproduce the vendor's label readout and temperatures, so the probabilities
match its own server.)

`llmctl run <model>` starts the right one with the model (see the llm-runner
README). They also run on their own:

```bash
ocr-proxy profiles                             # supported models
ocr-proxy spec --profile unlimited-ocr-2       # the client contract for one model
ocr-proxy serve --backend http://127.0.0.1:8080 --profile unlimited-ocr-2 --port 8090

systemone-proxy serve --backend http://127.0.0.1:8080 --port 8090   # profile detected from the GGUF
```

Docs:

- Calling them: [decisions](docs/client-guide.md), [OCR](docs/ocr-client-guide.md).
- Supporting a new model: [a decision model](docs/adding-a-profile.md),
  [an OCR model](docs/adding-an-ocr-profile.md).

Layout: `src/model_proxy/core/` is what both share (HTTP server, errors, image
and GGUF reading, profile discovery), `systemone/` and `ocr/` are the kinds.

Install: `uv tool install ./packages/model-proxy` (or `pipx install`); llm-runner's
`install.sh` does it. Until 0.4 the package was called `systemone-proxy`.
Tests: `uv run pytest` from this directory.
