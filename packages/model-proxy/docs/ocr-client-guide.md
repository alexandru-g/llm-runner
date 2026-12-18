# Reading documents with `/v1/ocr`

`POST /v1/ocr` turns images and PDFs into text. The request and the reply are
the same for every OCR model: the proxy renders PDF pages, sends each model
the prompt it was trained on, and turns what it writes (plain markdown,
tagged blocks, DocLang) into one format. A client written against one model
works with the next one.

`llmctl run` starts this endpoint with any supported OCR model. Call it
through the llmctl gateway:

```bash
curl http://lab:9000/v1/ocr -F model=ocr -F file=@scan.pdf -F pages=1-3
```

## Which model

| `model` | reaches |
|---|---|
| `ocr` (the label) | any OCR model that is running; safe, as they all answer the same way |
| a name or group, e.g. `unlimited-ocr-2` | that model |
| left out | the only one running |

Names from `/v1/models` with `"api": "ocr"` (ids ending in `.ocr`) are the
endpoints. The id without `.ocr` is the model behind it: call that one's chat
API only if you want the model's own format.

## Request

JSON:

```python
import base64, requests

pdf = base64.b64encode(open("scan.pdf", "rb").read()).decode()
r = requests.post("http://lab:9000/v1/ocr", timeout=1800, json={
    "model": "ocr",
    "documents": [pdf],
    "pages": "1-3",
})
r.raise_for_status()
reply = r.json()
print(reply["markdown"])
```

| field | |
|---|---|
| `documents` | Required: a list of images (PNG, JPEG, TIFF, WebP, ...) and PDFs. Each is bare base64, a data URI, or an object holding one (OpenAI's `image_url` parts work). URLs are not fetched. |
| `pages` | Which pages to read, counted over all the documents from 1: `[1, 3]`, or `"1-3,7"`. Default: all; at most 100 a request. |
| `dpi` | How PDF pages are rendered, 50-400. Leave it out: each model has the value it reads best at. |
| `include` | What to return: `"markdown"` and `"blocks"` (the default), and `"raw"`, the model's own output. `raw` differs per model, so don't parse it. |

Or `multipart/form-data`: files as parts, and `model`, `pages`, `dpi` and
`include` (comma-separated) as form fields.

## Reply

```json
{
  "model": "unlimited-ocr-2",
  "markdown": "# Invoice 42\n\n| Item | Price |\n| --- | --- |\n| Pens | 3 |",
  "pages": [{
    "page": 1, "document": 1, "document_page": 1,
    "width": 1240, "height": 1754, "finish_reason": "stop",
    "markdown": "# Invoice 42\n\n| Item | ...",
    "blocks": [
      {"type": "heading", "level": 1, "bbox": [0.1, 0.05, 0.6, 0.09], "text": "Invoice 42"},
      {"type": "table", "bbox": [0.1, 0.2, 0.9, 0.4], "text": "| Item | Price |\n...",
       "html": "<table>..."}]
  }],
  "usage": {"pages": 1, "input_tokens": 3970, "output_tokens": 812},
  "warnings": [],
  "latency_ms": 9120
}
```

- `markdown` (top level) is all pages' markdown. A page has its own too.
- `blocks` are in reading order. `type` is one of `heading`, `text`,
  `list_item`, `table`, `formula`, `code`, `picture`, `caption`, `footnote`,
  `page_header`, `page_footer`, `page_number`, `other`.
- `bbox` is `[x0, y0, x1, y1]`, as fractions of the page from its top left;
  multiply by `width` and `height` for pixels. **It is `null` from a model
  that doesn't say where things are** (GLM-OCR), so check before using it.
- A table's `text` is a markdown table; its `html` keeps merged cells.
- A formula's `text` is LaTeX. A picture's `label` says what it shows, when
  the model does.
- `finish_reason` is `"stop"`, or `"length"` when the page was cut short.

## When something goes wrong

A page that fails doesn't lose the others: it has `error` (`code`,
`message`) in place of its content, and there is a `page_failed` warning.
The request fails only when every page did.

**Check `warnings`** before trusting the text:

| code | meaning |
|---|---|
| `page_truncated` | The page hit the output limit; its end is missing. |
| `repetition_cut` | The model started repeating itself; the copies were cut, and whatever came after is missing. |
| `page_failed` | See the page's `error`. |
| `no_text` | The model found no text on a page that isn't blank: a photo, or a page it failed to read. A blank page has empty `markdown` and no warning. |
| `empty_list_items` | Some list items came out as only their number or bullet, so their text may be missing; `raw` has what the model wrote. |
| `unstructured_output`, `unparsed_output` | The model didn't write its own format, so the blocks are plain text. |

| status | code | |
|---|---|---|
| 400 | `bad_request` | Not JSON. |
| 422 | `invalid_request` | A field is wrong, or a document can't be read. The message says which. |
| 422 | `input_too_long` | A page doesn't fit the model's context. |
| 502, 504 | `backend_error`, `backend_timeout` | The model server failed or was too slow. |
| 404, 503 | `model_not_found`, ... | From the gateway: no such endpoint is running. |

## Notes

- **Set a long timeout.** A page takes 10 to 60 seconds on the Orin, and a
  request is answered when all its pages are done. For a long document, send
  a few pages at a time (`pages`) to see progress.
- Hanging up (or timing out) drops the request: the page being read is stopped
  and the rest aren't read. Nothing is kept, so a retry starts over.
- The pages of a request already run in parallel as far as the model can, so
  one worker is enough.
- Results aren't bit-for-bit repeatable: two runs of a hard page can differ in
  a few words, or in where one block ends.
- `GET /v1/ocr/spec` (or `llmctl ocr spec <model>`) gives this contract as
  JSON, with the running model's specifics.
