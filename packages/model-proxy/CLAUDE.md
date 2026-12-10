# model-proxy

Proxies that give every model of a kind one API. `systemone/`: calibrated
decision models behind `POST /v1/systemone`, on llama-server. `ocr/`: OCR
models behind `POST /v1/ocr`, on llama-server or vLLM. Shared code is in
`core/`. One profile per model in `src/model_proxy/<kind>/profiles/`.

- Adding a decision model: follow `docs/adding-a-profile.md` (workflow,
  interface, traps). An OCR model: `docs/adding-an-ocr-profile.md`.
- The client-facing contracts: `docs/client-guide.md` and `systemone-proxy spec`;
  `docs/ocr-client-guide.md` and `ocr-proxy spec`.
- The reply format is the same for every model of a kind. What a model can't
  give is `null` or left out, never a different shape.
- Tests: `uv run pytest -q` from this directory (offline; tokenizers are fetched
  once into the HF cache).
- Never run vendor code from model repos; port it.
- No real documents in tests or fixtures; they hold personal data.
