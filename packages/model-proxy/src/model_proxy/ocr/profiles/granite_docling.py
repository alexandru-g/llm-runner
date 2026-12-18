"""Granite Docling V2 (IBM): DocLang, an XML-like markup. An element opens
with its type, then four location tokens (x0 y0 x1 y1 on a 512 grid), then
its content; tables are OTSL cell tokens, formulas LaTeX. The tags are the
tokenizer's special tokens, so the server has to keep those in the text."""
from __future__ import annotations

import html as htmllib
import re

from model_proxy.ocr.blocks import BLOCK_TYPES, Block, Table, from_markdown, table_block
from model_proxy.ocr.profiles.base import ModelFiles, OcrProfile

_LOC = re.compile(r'<location value="(\d+)"\s*/>')
_CDATA = re.compile(r"<!\[CDATA\[(.*?)(?:\]\]>|\Z)", re.S)
_ATTR = re.compile(r'(\w+)="([^"]*)"')
_TYPES = {"title": "heading", "heading": "heading", "section_header": "heading", "text": "text",
          "paragraph": "text", "caption": "caption", "footnote": "footnote",
          "page_header": "page_header", "page_footer": "page_footer",
          "page_number": "page_number", "formula": "formula", "code": "code",
          "picture": "picture", "chart": "picture", "table": "table", "index": "table",
          "otsl": "table", "list": "list", "list_item": "list_item", "ldiv": "list_item",
          "ordered_list": "list", "unordered_list": "list"}
# elements that only hold others
_WRAPPERS = ("doclang", "group", "content", "body", "page", "section", "inline")
# tags inside an element's text that stand for a character
_BREAKS = {"br": "\n", "page_break": "", "tab": "\t"}


class GraniteDocling(OcrProfile):
    id = "granite-docling-v2"
    name = "Granite Docling V2"
    upstream = "ibm-granite/granite-docling-v2-2b"
    repos = ("ibm-granite/granite-docling-v2-2b", "ibm-granite/granite-docling-v2-500m")
    prompt = "<doclang>"
    # Around 150 dpi a dense scan sometimes came out scrambled (half the page
    # wrong on one render, right on the next); from 170 up it was stable.
    dpi = 200
    max_tokens = 16384
    # llmctl's `run` sets this as the server's default; a server started
    # another way needs it here.
    extra_body = {"skip_special_tokens": False}
    boxes = True
    block_types = tuple(t for t in BLOCK_TYPES if t in {*_TYPES.values(), "list_item", "other"})
    serving = "vLLM, with room for 16k batched tokens (`llmctl run` sets its flags)"
    notes = ("A picture's `label` is its class, e.g. \"stamp\".",)

    @classmethod
    def matches(cls, files: ModelFiles) -> bool:
        return files.architecture == "granite_docling" or \
            re.search(r"granite-docling-v2", files.names) is not None

    def parse(self, text: str) -> list[Block]:
        if "<doclang" not in text and not re.search(r"<(text|heading|table|picture)\b", text):
            return from_markdown(text)
        # CDATA content is literal: its markup characters are text
        text = _CDATA.sub(lambda m: htmllib.escape(m.group(1), quote=False), text)
        return _elements(text)

    def problems(self, text: str) -> list[dict]:
        if text.strip() and "<doclang" not in text:
            return [{"code": "unstructured_output", "message":
                     "the model answered without DocLang tags; the model server must keep "
                     "special tokens (skip_special_tokens false)"}]
        return []


_OPEN = re.compile(r"<([a-z_]+)((?:\s+\w+=\"[^\"]*\")*)\s*>")


def _elements(text: str) -> list[Block]:
    out: list[Block] = []
    pos = 0
    while m := _OPEN.search(text, pos):
        name, attrs = m.group(1), dict(_ATTR.findall(m.group(2)))
        if name in _WRAPPERS:
            pos = m.end()
            continue
        inner, pos = _inner(text, name, m.end())
        out += _element(name, attrs, inner)
    return out


def _inner(text: str, name: str, start: int) -> tuple[str, int]:
    """An element's content and the position after its end tag (the end of the
    text, when the answer was cut inside it)."""
    depth = 1
    for m in re.compile(rf"<(/?){name}(?:\s[^>]*)?>").finditer(text, start):
        if m.group(0).endswith("/>"):
            continue
        depth += -1 if m.group(1) else 1
        if not depth:
            return text[start:m.start()], m.end()
    return text[start:], len(text)


def _take_box(s: str):
    """The first four location tokens as a box, and ``s`` without any."""
    locs = _LOC.findall(s)
    box = tuple(min(max(int(v) / 512, 0.0), 1.0) for v in locs[:4]) if len(locs) >= 4 else None
    return box, _LOC.sub("", s)


def _element(name: str, attrs: dict, inner: str) -> list[Block]:
    btype = _TYPES.get(name, "other")
    if btype == "list":
        return _list(inner)
    caption = []
    if btype in ("picture", "table"):           # its caption sits inside it
        m = re.search(r"<caption\b[^>]*>(.*?)(?:</caption>|\Z)", inner, re.S)
        if m:
            caption = _element("caption", {}, m.group(1))
            inner = inner[:m.start()] + inner[m.end():]
    label = re.search(r'<label value="([^"]*)"\s*/>', inner)
    head = inner
    if btype == "picture":                      # the box is the picture's own
        nested = re.search(r"<(?:text|table|heading|list|formula)\b", inner)
        head = inner[:nested.start()] if nested else inner
    box, rest = _take_box(head)
    if btype == "picture":
        rest = _plain(rest + " " + _LOC.sub("", inner[len(head):]))
        return [Block("picture", rest, box, label=label.group(1) if label else None), *caption]
    if btype == "table":
        return [*caption, table_block(Table.from_otsl(rest, clean=_plain), box)]
    if btype == "heading":
        level = attrs.get("level", "")
        return [Block("heading", _plain(rest), box,
                      level=int(level) if level.isdigit() else 1)]
    return [Block(btype, _plain(rest), box)]


_LIST_PARTS = re.compile(r"<ldiv\s*/>|<ldiv>(.*?)(?:</ldiv>|\Z)|<list\b((?:\s+\w+=\"[^\"]*\")*)\s*>", re.S)


def _list(inner: str) -> list[Block]:
    """A list's items. Each starts at an ldiv, ``<ldiv/>`` or one that holds
    its marker (``<ldiv><marker>1.</marker></ldiv>``); its location tokens and
    text follow, up to the next ldiv. A nested list comes after its item."""
    if "<ldiv" not in inner:                    # the items as elements, or one
        return _elements(inner) or [Block("list_item", _plain(inner), _take_box(inner)[0])]
    items: list[tuple[str, list[str], list[Block]]] = []    # marker, text, nested
    pos = 0
    while True:
        m = _LIST_PARTS.search(inner, pos)
        if items or (m and m.start() > pos):
            text = inner[pos:m.start() if m else len(inner)]
            if items:
                items[-1][1].append(text)
            elif _plain(text):                  # text before the first ldiv
                items.append(("", [text], []))
        if not m:
            break
        if m.group(0).startswith("<list"):
            nested, pos = _inner(inner, "list", m.end())
            if not items:
                items.append(("", [], []))
            items[-1][2].extend(_list(nested))
            continue
        items.append((_plain(m.group(1) or ""), [], []))
        pos = m.end()
    out = []
    for marker, parts, nested in items:
        box, rest = _take_box("".join(parts))
        text = " ".join(x for x in (marker, _plain(rest)) if x)
        if text:
            out.append(Block("list_item", text, box))
        out += nested
    return out


def _plain(s: str) -> str:
    """An element's text: inline tags (bold, handwriting, ...) dropped."""
    s = re.sub(r"<(br|page_break|tab)\s*/>", lambda m: _BREAKS[m.group(1)], s)
    s = re.sub(r"</?[a-z_]+(?:\s+\w+=\"[^\"]*\")*\s*/?>", "", s)
    s = re.sub(r"<[a-z_/]*(?:\s[^<>]*)?\Z", "", s)          # a tag cut at the end
    return htmllib.unescape(s).strip()
