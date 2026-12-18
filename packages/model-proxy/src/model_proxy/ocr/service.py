"""Request → page images → the model, page by page → blocks and markdown."""
from __future__ import annotations

import re
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait

from model_proxy.core.errors import ApiError, ClientGone, invalid
from model_proxy.ocr import inputs
from model_proxy.ocr.backend import Abort, ChatBackend
from model_proxy.ocr.blocks import Block, to_markdown, trim_loop
from model_proxy.ocr.inputs import Page
from model_proxy.ocr.profiles.base import OcrProfile

INCLUDE = ("markdown", "blocks", "raw")


class OcrService:
    kind = "ocr"
    post_paths = ("/v1/ocr",)
    watches_client = True
    parse_multipart = staticmethod(inputs.parse_multipart)

    def __init__(self, profile: OcrProfile, backend: ChatBackend, *, concurrency: int = 1,
                 max_tokens: int | None = None):
        self.profile = profile
        self.backend = backend
        # Shared by all requests: with more calls in flight than the model has
        # slots, they would only queue there, against the call's timeout.
        self.pool = ThreadPoolExecutor(max(1, concurrency))
        want = max_tokens or profile.max_tokens
        # vLLM refuses a call whose prompt and max_tokens don't fit together;
        # half the context leaves a dense page's image room.
        self.max_tokens = min(want, backend.n_ctx // 2) if backend.n_ctx else want

    @property
    def model_id(self) -> str:
        return self.profile.id

    @property
    def backend_url(self) -> str:
        return self.backend.url

    def handle(self, body, gone: Callable[[], bool] = lambda: False) -> dict:
        t0 = time.monotonic()
        if not isinstance(body, dict):
            raise invalid("the request must be a JSON object")
        include = _include(body.get("include"))
        pages = inputs.load(body, max_side=self.profile.max_side, dpi=self.profile.dpi)
        abort = Abort()
        jobs = [self.pool.submit(self._page, page, include, abort) for page in pages]
        done, failures = [], []
        for page, job in zip(pages, jobs):
            while not wait([job], timeout=0.5).done:
                if gone():
                    # Nobody reads the rest: free the model for the next request.
                    for j in jobs:
                        j.cancel()
                    abort()
                    raise ClientGone
            try:
                done.append(job.result())
            except ApiError as e:
                failures.append(e)
                done.append(_failed(page, e))
            except Exception as e:  # noqa: BLE001 - one page must not lose the others
                traceback.print_exception(e, file=sys.stderr)
                failures.append(ApiError(500, "internal_error", f"{type(e).__name__}: {e}"))
                done.append(_failed(page, failures[-1]))
        if len(failures) == len(pages):
            raise failures[0]
        out = {"model": self.profile.id, "pages": [p for p, _, _ in done]}
        if "markdown" in include:
            out["markdown"] = "\n\n".join(p["markdown"] for p in out["pages"]
                                          if p.get("markdown"))
        out["usage"] = {"pages": len(pages),
                        "input_tokens": sum(u[0] for _, u, _ in done),
                        "output_tokens": sum(u[1] for _, u, _ in done)}
        out["warnings"] = [w for _, _, ws in done for w in ws]
        out["latency_ms"] = round((time.monotonic() - t0) * 1000)
        return out

    def _page(self, page: Page, include, abort: Abort | None = None
              ) -> tuple[dict, tuple[int, int], list[dict]]:
        c = self.backend.chat(self.profile.content(page.data_uri), max_tokens=self.max_tokens,
                              extra=self.profile.extra_body, abort=abort)
        warnings = [{**w, "page": page.number} for w in self.profile.problems(c.text)]
        text = c.text
        if c.finish == "length":
            text, looped = trim_loop(text)
            warnings.append({"code": "repetition_cut", "page": page.number, "message":
                             "the model repeated itself to its token limit; the repeats "
                             "were cut, and anything after them is missing"} if looped else
                            {"code": "page_truncated", "page": page.number, "message":
                             f"the page didn't fit in {self.max_tokens} output tokens"})
        blocks = self._blocks(text, page, warnings)
        if not any(b.text.strip() or b.html for b in blocks) and not inputs.is_blank(page):
            warnings.append({"code": "no_text", "page": page.number, "message":
                             "the model found no text on this page, and the page isn't blank"})
        bare = sum(1 for b in blocks if b.type == "list_item" and _MARKER.fullmatch(b.text.strip()))
        if bare:
            warnings.append({"code": "empty_list_items", "page": page.number, "message":
                             f"{bare} list item(s) came out as only a number or bullet; their "
                             "text may be lost (the raw answer has what the model wrote)"})
        out = _page_info(page)
        out["finish_reason"] = c.finish
        if "markdown" in include:
            out["markdown"] = to_markdown(blocks)
        if "blocks" in include:
            out["blocks"] = [b.to_json() for b in blocks]
        if "raw" in include:
            out["raw"] = c.text
        return out, (c.input_tokens, c.output_tokens), warnings

    def _blocks(self, text: str, page: Page, warnings: list[dict]) -> list[Block]:
        try:
            return self.profile.parse(text)
        except Exception as e:  # noqa: BLE001 - the text is still worth having
            traceback.print_exception(e, file=sys.stderr)
            warnings.append({"code": "unparsed_output", "page": page.number, "message":
                             f"the model's answer could not be read as blocks "
                             f"({type(e).__name__}); it is one text block"})
            return [Block("text", text.strip())]


# a list item's marker alone: "1.", "ii.", "a)", "(3)", "-"
_MARKER = re.compile(r"[-*+•]|\(?\w{1,4}[.)]")


def _page_info(page: Page) -> dict:
    return {"page": page.number, "document": page.document,
            "document_page": page.document_page, "width": page.width, "height": page.height}


def _failed(page: Page, e: ApiError):
    err = e.to_json()["error"]
    return ({**_page_info(page), "error": err}, (0, 0),
            [{"code": "page_failed", "page": page.number, "message": err["message"]}])


def _include(value) -> tuple[str, ...]:
    if value is None:
        return ("markdown", "blocks")
    got = value if isinstance(value, list) else [value]
    if not got or any(v not in INCLUDE for v in got):
        raise invalid(f"`include` must be some of {', '.join(INCLUDE)}")
    return tuple(got)
