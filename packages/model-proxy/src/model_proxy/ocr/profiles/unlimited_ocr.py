"""Unlimited-OCR-2 (Baidu): ``<PAGE>`` then blocks of
``<BLOCK>type<LEVELn>[x0, y0, x1, y1]<FORK>content``, positions on a 0-1000
grid, tables as HTML. The image goes alone: the chat template adds the
prompt, and any other text in the message derails the model."""
from __future__ import annotations

import re

from model_proxy.ocr.blocks import BLOCK_TYPES, Block, Table, from_markdown, table_block
from model_proxy.ocr.profiles.base import ModelFiles, OcrProfile

_HEAD = re.compile(r"\s*([A-Za-z_]+)\s*(?:<LEVEL(\d)>)?\s*(?:\[\s*([\d.,\s]+)\])?\s*\Z")
_TYPES = {"title": "heading", "text": "text", "header": "page_header", "footer": "page_footer",
          "page_header": "page_header", "page_footer": "page_footer",
          "page_number": "page_number", "page_footnote": "footnote", "footnote": "footnote",
          "image": "picture", "figure": "picture", "chart": "picture", "seal": "picture",
          "image_caption": "caption", "figure_caption": "caption", "table_caption": "caption",
          "chart_caption": "caption", "image_footnote": "footnote",
          "table_footnote": "footnote", "table": "table", "equation": "formula",
          "formula": "formula", "interline_equation": "formula", "list": "list_item",
          "list_item": "list_item", "code": "code", "algorithm": "code"}


class UnlimitedOcr2(OcrProfile):
    id = "unlimited-ocr-2"
    name = "Unlimited-OCR-2"
    upstream = "baidu/Unlimited-OCR-2"
    repos = ("AtomicChat/Unlimited-OCR-2-GGUF",)
    prompt = None
    boxes = True
    block_types = tuple(t for t in BLOCK_TYPES if t in {*_TYPES.values(), "other"})
    serving = ("llama-server with --special (tables are control tokens) and --parallel 1 "
               "(one sequence only)")
    notes = ("One page at a time: pages of a request queue.",)

    @classmethod
    def matches(cls, files: ModelFiles) -> bool:
        return "unlimited-ocr-2" in files.names or \
            files.architecture in ("unlimited-ocr2", "unlimited_ocr2")

    def parse(self, text: str) -> list[Block]:
        text = re.sub(r"<｜end▁of▁sentence｜>|<\|end_of_sentence\|>", "", text)
        text = text.replace("<PAGE>", "")
        first, *chunks = text.split("<BLOCK>")
        out = from_markdown(first)              # nothing, unless the form is off
        for i, chunk in enumerate(chunks):
            head, fork, body = chunk.partition("<FORK>")
            if not fork and i == len(chunks) - 1:
                continue                        # cut off inside the block's head
            m = _HEAD.match(head)
            if not m:
                out.append(Block("other", (body or head).strip()))
                continue
            kind = m.group(1).lower()
            btype = _TYPES.get(kind, "other")
            box = _box(m.group(3), 1000)
            body = body.strip()
            if btype == "table" and "<t" in body:
                out.append(table_block(Table.from_html(body), box))
            elif btype == "heading":
                out.append(Block("heading", body, box, level=int(m.group(2) or 1)))
            else:
                out.append(Block(btype, body, box,
                                 label=kind if btype == "picture" and kind != "image" else None))
        return out

    def problems(self, text: str) -> list[dict]:
        if text.strip() and "<BLOCK>" not in text:
            return [{"code": "unstructured_output", "message":
                     "the model answered without its block marks; is llama-server run with "
                     "--special?"}]
        return []


def _box(text: str | None, scale: int):
    v = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text or "")]
    if len(v) != 4:
        return None
    return tuple(min(max(x / scale, 0.0), 1.0) for x in v)
