# Adding an OCR model to ocr-proxy

Read [the client guide](ocr-client-guide.md) first: the reply format is fixed,
and a profile's job is to fill it.

```
client ──POST /v1/ocr──▶ ocr-proxy ──/v1/chat/completions──▶ llama-server or vLLM
         images, PDFs       │ inputs.py: documents → page images
                            │ profile:   page image → chat content; answer → blocks
                            │ blocks.py: blocks → markdown
```

## The profile

One module in `src/model_proxy/ocr/profiles/`, one `OcrProfile` subclass; it is
found by itself. Copy the closest one:

| profile | the model writes | look at it for |
|---|---|---|
| `glm_ocr.py` | plain markdown | `from_markdown` does all the parsing; no boxes |
| `unlimited_ocr.py` | `<BLOCK>type[x0,y0,x1,y1]<FORK>text` | one regex per block, boxes on a 0-1000 grid, HTML tables |
| `granite_docling.py` | DocLang (XML-like, nested) | a tokenizer that survives a cut answer, OTSL tables, engine-specific fields (`extra_body`) |

What to set:

- `id` (stable: clients see it), `name`, `upstream`, `repos`.
- `prompt`: exactly the vendor's, or `None` when the model wants the image alone.
- `max_side`, `dpi`, `max_tokens`: see "Rendering" below.
- `boxes`, `block_types`: what it can give; they are shown in the spec.
- `serving`: the flags the model server must run with, when there are any.
- `matches(files)`: from the GGUF's metadata, the checkpoint's `config.json` and
  the file or folder name. Be strict: an older model of the same family that
  writes another format must not match.
- `parse(text)`: the answer as `Block`s in reading order.
- `problems(text)`: warnings, when the answer isn't in the format at all.

Add tests to `tests/test_ocr.py` (the format with made-up text, a cut answer,
detection) and a row to its `test_the_same_answer_shape_for_every_model`.

llmctl starts the proxy for models labelled `ocr`. If the name has neither
`ocr` nor `docling` in it, teach `src/llm_runner/labels.py` first.

## Traps

- **The answer gets cut.** At the token limit the text ends anywhere, also
  inside a tag or a table row. `parse` must never raise on it.
- **Special tokens may be dropped.** Layout tags are often special tokens, and
  engines strip those by default: `--special` on llama-server,
  `skip_special_tokens: false` on vLLM. If the output looks like the text
  without any structure, that's it.
- **Loops.** Small OCR models repeat a line, or a 200-character unit, until the
  limit. `trim_loop` cuts it before `parse` sees it; don't handle it again.
- **Rendering matters more than you'd think.** Granite Docling at 150 dpi
  scrambled half of a dense page on some renders (44% and 64% character errors)
  and was right on others; from 170 dpi up it was right every time (1.1%).
  Try several `dpi` values a few units apart, on a dense scan, before settling:
  one good result at one size proves little.
- **Batching changes the text.** Reading two pages at once can give slightly
  different words than one at a time. Measure both.
- **Boxes have their own grid** (0-1000, 0-512, pixels) and sometimes their own
  order. Check one by eye: draw it on the page.
