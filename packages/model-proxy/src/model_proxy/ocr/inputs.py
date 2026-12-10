"""A request's documents as page images.

``documents`` (or ``document``) holds images and PDFs, each a data URI, bare
base64, or an object carrying one (``{"type": "image_url", "image_url":
{"url"}}``, ``{"type": "file", "file": {"file_data"}}``, ``{"data"}``, ...).
What a document is, its bytes say. A PDF or a multi-page TIFF is one page
image per page; the pages of all documents count on from 1, in order.

URLs are not fetched: the proxy never makes outbound requests on a client's
behalf. Send the bytes.
"""
from __future__ import annotations

import base64
import io
import re
import threading
from dataclasses import dataclass

from model_proxy.core import images as imagelib
from model_proxy.core.errors import invalid

MAX_PAGES = 100
DEFAULT_DPI = 150
DPI_RANGE = (50, 400)

# the fields documents may come in; the first two are the documented ones
_FIELDS = ("documents", "document", "images", "image", "pdf")
_DATA_URI = re.compile(r"data:[^,]*;base64,", re.I)
_INNER = ("url", "data", "file_data", "image_url", "image", "input_image", "file", "document", "pdf")
# PDFium is not thread-safe
_PDFIUM = threading.Lock()


@dataclass(frozen=True)
class Page:
    number: int                 # 1-based, over all the request's documents
    document: int               # 1-based
    document_page: int          # 1-based, within its document
    data: bytes
    mime: str
    width: int
    height: int

    @property
    def data_uri(self) -> str:
        return f"data:{self.mime};base64," + base64.b64encode(self.data).decode("ascii")


def is_pdf(raw: bytes) -> bool:
    return b"%PDF-" in raw[:1024]


def accept(raw: bytes) -> bool:
    """Whether the proxy can read this file (multipart parts, base64)."""
    return imagelib.sniff(raw) is not None or is_pdf(raw)


def parse_multipart(content_type: str, raw: bytes) -> dict:
    body = imagelib.parse_multipart(content_type, raw, files_field="documents", accept=accept,
                                    require_body=False,
                                    text_fields=("model", "pages", "dpi", "include"))
    # form fields are text
    if isinstance(body.get("dpi"), str) and body["dpi"].isdigit():
        body["dpi"] = int(body["dpi"])
    if isinstance(body.get("include"), str):
        body["include"] = [p.strip() for p in body["include"].split(",") if p.strip()]
    return body


def _bytes(entry, what: str) -> bytes:
    if isinstance(entry, dict):
        for key in _INNER:
            if entry.get(key):
                return _bytes(entry[key], what)
    if not isinstance(entry, str):
        raise invalid(f"{what} must be a data URI, base64, or an object holding one")
    s = entry.strip()
    if re.match(r"https?://", s, re.I):
        raise invalid(f"{what}: URLs are not fetched; send the bytes as base64")
    m = _DATA_URI.match(s)
    raw = imagelib._b64(s[m.end():] if m else s)
    if not raw or not accept(raw):
        raise invalid(f"{what} is not a recognised image or PDF (as a data URI or base64)")
    return raw


def documents(body: dict) -> list[bytes]:
    found = []
    for key in _FIELDS:
        v = body.get(key)
        if v is None:
            continue
        for i, entry in enumerate(v if isinstance(v, list) else [v], 1):
            found.append(_bytes(entry, f"{key}[{i}]" if isinstance(v, list) else key))
    if not found:
        raise invalid("no documents: send `documents`, a list of images and PDFs "
                      "(data URIs or base64)")
    return found


def page_numbers(value, total: int) -> list[int]:
    """The ``pages`` field: None (all), a list of numbers, or "1-3,7"."""
    if value is None:
        picked = list(range(1, total + 1))
    else:
        bad = invalid('`pages` must be a list of page numbers or a string like "1-3,7"')
        picked = []
        if isinstance(value, int) and not isinstance(value, bool):
            value = [value]
        for part in value.split(",") if isinstance(value, str) else \
                value if isinstance(value, list) else [None]:
            m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d*)\s*)?", str(part)) \
                if isinstance(part, (str, int)) and not isinstance(part, bool) else None
            if not m:
                raise bad
            first = int(m.group(1))
            last = first if m.group(2) is None else int(m.group(2) or total)
            picked += range(first, min(last, total + 1) + 1)
        picked = sorted(set(picked))
        if not picked or picked[0] < 1 or picked[-1] > total:
            raise invalid(f"`pages` is outside the request's {total} page(s)")
    if len(picked) > MAX_PAGES:
        raise invalid(f"{len(picked)} pages; one request takes up to {MAX_PAGES} "
                      "(send the rest in another, with `pages`)")
    return picked


def dpi_of(body: dict, default: int = DEFAULT_DPI) -> int:
    v = body.get("dpi")
    v = default if v is None else v
    if isinstance(v, bool) or not isinstance(v, (int, float)) or \
            not DPI_RANGE[0] <= v <= DPI_RANGE[1]:
        raise invalid(f"`dpi` must be a number from {DPI_RANGE[0]} to {DPI_RANGE[1]}")
    return int(v)


def load(body: dict, *, max_side: int, dpi: int = DEFAULT_DPI) -> list[Page]:
    """The pages to read, each image's long side at most ``max_side``; a PDF's
    rendered at ``dpi`` unless the request says."""
    docs = documents(body)
    dpi = dpi_of(body, dpi)
    opened = [_Pdf(raw, n) if is_pdf(raw) and not imagelib.sniff(raw) else _Image(raw, n)
              for n, raw in enumerate(docs, 1)]
    try:
        index = [(d, n, p) for n, d in enumerate(opened, 1) for p in range(1, d.count + 1)]
        out = []
        for number in page_numbers(body.get("pages"), len(index)):
            doc, n, p = index[number - 1]
            data, mime, (w, h) = doc.page(p, dpi, max_side)
            out.append(Page(number, n, p, data, mime, w, h))
        return out
    finally:
        for d in opened:
            d.close()


class _Pdf:
    def __init__(self, raw: bytes, n: int):
        import pypdfium2
        self.what = f"document {n}"
        with _PDFIUM:
            try:
                self.doc = pypdfium2.PdfDocument(raw)
                # or what is filled in a form isn't drawn; before any page is opened
                self.doc.init_forms()
                self.count = len(self.doc)
            except pypdfium2.PdfiumError as e:
                raise invalid(f"{self.what} is not a readable PDF (damaged, or it needs a "
                              f"password): {e}") from None

    def page(self, p: int, dpi: int, max_side: int):
        with _PDFIUM:
            page = self.doc[p - 1]
            try:
                w, h = page.get_size()                 # in points, 1/72 inch
                scale = min(dpi / 72, max_side / max(w, h, 1))
                img = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                page.close()
        return _encode(img)

    def close(self) -> None:
        with _PDFIUM:
            self.doc.close()


class _Image:
    def __init__(self, raw: bytes, n: int):
        from PIL import Image
        self.raw, self.what = raw, f"document {n}"
        try:
            self.img = Image.open(io.BytesIO(raw))
            # only TIFF frames are pages (a GIF's are an animation)
            self.count = getattr(self.img, "n_frames", 1) if self.img.format == "TIFF" else 1
        except Exception as e:  # noqa: BLE001 - PIL raises many types
            raise invalid(f"{self.what}: the image could not be decoded: {e}") from None

    def page(self, p: int, dpi: int, max_side: int):
        from PIL import Image, ImageOps
        try:
            if self.count > 1:
                self.img.seek(p - 1)
            img = ImageOps.exif_transpose(self.img)     # a phone photo's rotation
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                img = Image.alpha_composite(
                    Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
            img = img.convert("RGB")
        except Exception as e:  # noqa: BLE001
            raise invalid(f"{self.what}: the image could not be decoded: {e}") from None
        upright = self.img.getexif().get(0x0112, 1) == 1
        if max(img.size) > max_side:
            f = max_side / max(img.size)
            img = img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))),
                             Image.Resampling.LANCZOS)
        elif self.img.format in ("PNG", "JPEG") and upright and \
                self.img.mode in ("RGB", "L", "1", "P") and "transparency" not in self.img.info:
            return self.raw, f"image/{self.img.format.lower()}", img.size       # as it came
        return _encode(img)

    def close(self) -> None:
        self.img.close()


def is_blank(page: Page) -> bool:
    """Whether a page's image is empty paper. Shrinking it averages specks
    away, and the edges don't count (a scan's shadow); what is left must be
    about one shade. Anything else, however faint, isn't blank."""
    from PIL import Image
    img = Image.open(io.BytesIO(page.data)).convert("L")
    w, h = img.size
    img = img.crop((w // 30, h // 30, w - w // 30, h - h // 30))
    # no more than 4 times: a line of small print must not fade away
    f = min(4, max(1, max(img.size) // 400))
    px = sorted(img.reduce(f).tobytes()) if min(img.size) >= f else sorted(img.tobytes())
    paper = px[len(px) // 2]
    return sum(abs(v - paper) > 48 for v in px) < max(4, len(px) // 20000)


def _encode(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png", img.size
