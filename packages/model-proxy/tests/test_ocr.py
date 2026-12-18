"""The OCR proxy: documents in, one block format out, whatever the model."""
from __future__ import annotations

import base64
import io
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from model_proxy.core.errors import ApiError
from model_proxy.core.server import make_handler
from model_proxy.ocr import inputs, profiles
from model_proxy.ocr.backend import ChatBackend
from model_proxy.ocr.blocks import Table, from_markdown, to_markdown, trim_loop
from model_proxy.ocr.service import OcrService
from model_proxy.ocr.spec import build_spec, render_text


def _img(fmt="PNG", size=(200, 100), **kw) -> bytes:
    buf = io.BytesIO()
    Image.new(kw.pop("mode", "RGB"), size, "white").save(buf, fmt, **kw)
    return buf.getvalue()


def _pdf(pages=2, size=(612, 792)) -> bytes:
    buf = io.BytesIO()
    first, *rest = [Image.new("RGB", size, "white") for _ in range(pages)]
    first.save(buf, "PDF", save_all=True, append_images=rest, resolution=72)
    return buf.getvalue()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


# ------------------------------------------------------------- tables --

def test_otsl_merged_cells():
    t = Table.from_otsl("<ched/>A<ched/>B<lcel/><nl/><fcel/>1<fcel/>2<ecel/><nl/>"
                        "<ucel/><fcel/>3<fcel/>4<nl/>")
    assert t.to_html() == (
        "<table>\n<tr><th>A</th><th colspan=\"2\">B</th></tr>\n"
        "<tr><td rowspan=\"2\">1</td><td>2</td><td></td></tr>\n"
        "<tr><td>3</td><td>4</td></tr>\n</table>")
    assert t.to_markdown().splitlines()[:2] == ["| A | B |  |", "| --- | --- | --- |"]


def test_html_table_spans_and_pipes():
    t = Table.from_html('<table><tr><th colspan=2>H</th></tr><tr><td rowspan="2">a|b</td>'
                        "<td>1</td></tr><tr><td>2</td></tr></table>")
    assert t.merged and t.size == (3, 2)
    assert t.to_markdown().splitlines() == ["| H |  |", "| --- | --- |", "| a\\|b | 1 |", "|  | 2 |"]


def test_markdown_models_become_blocks_and_back():
    md = ("# Title\n\nFirst line\nsecond line\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
          "$$x^2$$\n\n<table><tr><td rowspan=2>m</td><td>n</td></tr><tr><td>o</td></tr></table>")
    blocks = from_markdown(md)
    assert [b.type for b in blocks] == ["heading", "text", "list_item", "list_item", "table",
                                        "formula", "table"]
    assert blocks[0].level == 1 and blocks[1].text == "First line\nsecond line"
    assert "<td>1</td>" in blocks[4].html and blocks[4].text.startswith("| a | b |")
    assert to_markdown(blocks).startswith("# Title\n\nFirst line\nsecond line\n\n- one\n- two\n\n| a")
    assert 'rowspan="2"' in to_markdown(blocks)          # merged cells need the HTML


@pytest.mark.parametrize("text, want, cut", [
    ("intro\n" + "line one\nline two\n" * 20 + "line on", "intro\nline one\nline two", True),
    ("x" * 5 + ("abc" * 150 + "Z") * 4, "x" * 5 + "abc" * 150 + "Z", True),
    ("nothing repeats here, really", "nothing repeats here, really", False),
])
def test_loops_are_cut(text, want, cut):
    assert trim_loop(text) == (want, cut)


# ----------------------------------------------------------- profiles --

UOCR = ("<PAGE><BLOCK>header[10, 20, 500, 40]<FORK>ACME\n<BLOCK>title<LEVEL2>[0,50,1000,100]<FORK>Terms\n"
        "<BLOCK>table[0, 100, 1000, 500]<FORK><table><tr><td>a</td><td>b</td></tr></table>\n"
        "<BLOCK>image[1, 2, 3, 4]<FORK>\n<BLOCK>weird[0,0,0,0]<FORK>other\n<BLOCK>text[5,5")


def test_unlimited_ocr():
    p = profiles.get("unlimited-ocr-2")()
    b = p.parse(UOCR)
    assert [(x.type, x.level) for x in b] == [("page_header", None), ("heading", 2),
                                              ("table", None), ("picture", None), ("other", None)]
    assert b[0].bbox == (0.01, 0.02, 0.5, 0.04) and b[1].text == "Terms"
    assert b[2].text.startswith("| a | b |") and "<td>a</td>" in b[2].html
    assert p.content("data:x") == [{"type": "image_url", "image_url": {"url": "data:x"}}]
    assert p.problems("plain") and not p.problems(UOCR)


LOC = '<location value="0"/><location value="128"/><location value="256"/><location value="512"/>'
DOCLANG = (f'<doclang><page_header><layer value="furniture"/>{LOC}<content>Top</content></page_header>'
           f'<heading level="2">{LOC}Hi &amp; <bold>there</bold></heading>'
           f'<list><ldiv/>{LOC}one<ldiv/>{LOC}two</list>'
           f'<picture><label value="stamp"/>{LOC}</picture>'
           f'<table>{LOC}<caption>{LOC}T1</caption><ched/>X<nl/><fcel/><![CDATA[a<b]]><nl/></table>'
           f'<text>{LOC}cut off he')


def test_granite_docling():
    p = profiles.get("granite-docling-v2")()
    b = p.parse(DOCLANG)
    assert [(x.type, x.text) for x in b] == [
        ("page_header", "Top"), ("heading", "Hi & there"), ("list_item", "one"),
        ("list_item", "two"), ("picture", ""), ("caption", "T1"),
        ("table", "| X |\n| --- |\n| a<b |"), ("text", "cut off he")]
    assert b[0].bbox == (0.0, 0.25, 0.5, 1.0) and b[4].label == "stamp"
    assert b[6].html == "<table>\n<tr><th>X</th></tr>\n<tr><td>a&lt;b</td></tr>\n</table>"
    assert p.content("d")[1] == {"type": "text", "text": "<doclang>"}
    assert p.extra_body == {"skip_special_tokens": False}


def _li(marker, y):
    return (f'<ldiv><marker>{marker}</marker></ldiv><location value="{y}"/><location value="54"/>'
            f'<location value="459"/><location value="{y + 10}"/>')


# the form Granite Docling V2 writes: each item's marker in its ldiv, its text after
MARKED = ('<doclang><heading level="2">' + LOC + 'Part 3 - Price</heading>'
          '<list class="ordered">' + _li("1.", 68) + 'The price is 1 234.50, plus tax.'
          + _li("2.", 90) + 'It <bold>includes</bold> travel.' + _li("3.", 110) + 'As follows:'
          '<list class="ordered">' + _li("i.", 120) + 'the contract' + _li("ii.", 130)
          + 'its annexes</list>' + _li("4.", 140) + 'Paid monthly.</list>'
          '<list class="ordered">' + _li("a)", 150) + 'cut off he')


def test_granite_docling_list_markers():
    b = profiles.get("granite-docling-v2")().parse(MARKED)
    assert [(x.type, x.text) for x in b] == [
        ("heading", "Part 3 - Price"), ("list_item", "1. The price is 1 234.50, plus tax."),
        ("list_item", "2. It includes travel."), ("list_item", "3. As follows:"),
        ("list_item", "i. the contract"), ("list_item", "ii. its annexes"),
        ("list_item", "4. Paid monthly."), ("list_item", "a) cut off he")]
    assert b[1].bbox == (68 / 512, 54 / 512, 459 / 512, 78 / 512)
    assert to_markdown(b).splitlines()[2:5] == [
        "1. The price is 1 234.50, plus tax.", "2. It includes travel.", "3. As follows:"]
    # an item with no text keeps its marker
    assert [x.text for x in profiles.get("granite-docling-v2")().parse(
        f'<doclang><list>{_li("1.", 0)}</list></doclang>')] == ["1."]

def test_detect(tmp_path):
    def gguf(name):
        f = tmp_path / name
        f.write_bytes(b"")
        return f

    def ckpt(name, model_type):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": model_type}))
        return d
    found = {f.name: getattr(profiles.detect(f), "id", None) for f in (
        gguf("GLM-OCR-f16.gguf"), gguf("Unlimited-OCR-2-Q8_0.gguf"),
        ckpt("granite-docling-v2-2b", "granite_docling"),
        ckpt("granite-docling-258M", "idefics3"), gguf("Qwen3-8B-Q4_K_M.gguf"))}
    assert list(found.values()) == ["glm-ocr", "unlimited-ocr-2", "granite-docling-v2", None, None]
    (tmp_path / "unlimited-ocr-2").mkdir()
    (tmp_path / "unlimited-ocr-2" / "checkpoint").mkdir()
    assert profiles.detect(tmp_path / "unlimited-ocr-2" / "checkpoint").id == "unlimited-ocr-2"


# ------------------------------------------------------------- inputs --

def test_pages_of_images_pdfs_and_tiffs():
    tiff = io.BytesIO()
    f1, f2 = Image.new("RGB", (50, 60), "white"), Image.new("RGB", (70, 80), "white")
    f1.save(tiff, "TIFF", save_all=True, append_images=[f2])
    body = {"documents": ["data:application/pdf;base64," + _b64(_pdf(2)),
                          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                              + _b64(_img("JPEG"))}},
                          _b64(tiff.getvalue())]}
    pages = inputs.load({**body, "dpi": 144}, max_side=2000)
    assert [(p.number, p.document, p.document_page, p.width, p.height) for p in pages] == [
        (1, 1, 1, 1224, 1584), (2, 1, 2, 1224, 1584), (3, 2, 1, 200, 100),
        (4, 3, 1, 50, 60), (5, 3, 2, 70, 80)]
    assert pages[2].mime == "image/jpeg" and pages[0].mime == "image/png"   # a JPEG goes as it is
    assert [p.number for p in inputs.load({**body, "pages": "2,4-"}, max_side=2000)] == [2, 4, 5]
    [p] = inputs.load({**body, "pages": 1, "dpi": 72}, max_side=2000)
    assert (p.width, p.height) == (612, 792)
    [p] = inputs.load({"documents": [_b64(_img(size=(3000, 1500)))]}, max_side=1000)
    assert (p.width, p.height) == (1000, 500)


def test_a_profile_sets_the_dpi_unless_the_request_does(ocr):
    url = ocr("granite-docling-v2", ("<doclang></doclang>", "stop"))
    for dpi, width in ((None, 1700), (72, 612)):
        _, d = _post(url, {"documents": [_b64(_pdf(1))], **({"dpi": dpi} if dpi else {})})
        assert abs(d["pages"][0]["width"] - width) <= 1


def _form_pdf() -> bytes:
    """A page with a filled form field that has an appearance (top), one
    without (middle), and nothing else."""
    def stream(text, extra=""):
        return f"<<{extra}/Length {len(text)}>>\nstream\n{text}\nendstream"
    font = "/Font<</F1 4 0 R>>"
    field = "<</Type/Annot/Subtype/Widget/FT/Tx/F 4/P 3 0 R/DA(/F1 24 Tf 0 g)"
    objs = [f"<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[5 0 R 7 0 R]/DR<<{font}>>/DA(/F1 24 Tf 0 g)>>>>",
            "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 300]/Annots[5 0 R 7 0 R]>>",
            "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
            f"{field}/T(a)/V(FILLED)/Rect[50 200 250 240]/AP<</N 6 0 R>>>>",
            stream("/Tx BMC BT /F1 24 Tf 2 10 Td (FILLED) Tj ET EMC",
                   f"/Type/XObject/Subtype/Form/BBox[0 0 200 40]/Resources<<{font}>>"),
            f"{field}/T(b)/V(FILLED)/Rect[50 100 250 140]>>"]
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs, 1):
        at.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{n:010d} 00000 n \n".encode() for n in at)
    return out + (f"trailer\n<</Size {len(objs) + 1}/Root 1 0 R>>\n"
                  f"startxref\n{xref}\n%%EOF\n").encode()


def test_filled_form_fields_are_drawn():
    [page] = inputs.load({"documents": [_b64(_form_pdf())], "dpi": 72}, max_side=2000)
    img = Image.open(io.BytesIO(page.data)).convert("L")
    dark = [sum(v < 100 for v in img.crop((50, y, 250, y + 40)).tobytes()) for y in (60, 160)]
    assert min(dark) > 50, dark
    # only the text: no highlight over the fields, as a form viewer has
    assert img.getpixel((240, 65)) == 255 and img.getpixel((10, 10)) == 255


@pytest.mark.parametrize("body", [
    {}, {"documents": ["https://example.com/a.pdf"]}, {"documents": ["not base64!"]},
    {"documents": [_b64(_img())], "pages": "0"}, {"documents": [_b64(_img())], "pages": [2]},
    {"documents": [_b64(_img())], "pages": "a"}, {"documents": [_b64(_img())], "dpi": 10000},
    {"documents": [_b64(b"%PDF-1.4 broken")]},
])
def test_bad_documents_are_refused(body):
    with pytest.raises(ApiError) as e:
        inputs.load(body, max_side=2000)
    assert e.value.status == 422


# -------------------------------------------------------------- serve --

class _Model(BaseHTTPRequestHandler):
    """A stand-in model server; ``replies`` maps the call number to a reply."""
    replies: list = []
    seen: list = []
    hold = threading.Event()        # clear: calls wait until it's set, or the caller hangs up
    cut = 0

    def _json(self, obj, status=200):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/models":
            return self._json({"data": [{"id": "served", "max_model_len": 4000}]})
        self._json({"status": "ok"})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = len(_Model.seen)
        _Model.seen.append(body)
        while not _Model.hold.wait(0.02):
            try:
                gone = self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
            except BlockingIOError:
                gone = False
            if gone:
                _Model.cut += 1
                self.close_connection = True
                return
        reply = _Model.replies[n % len(_Model.replies)]
        if isinstance(reply, int):
            return self._json({"error": "boom"}, reply)
        text, finish = reply
        self._json({"choices": [{"message": {"content": text}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    def log_message(self, *a):
        pass


def _up(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture
def ocr():
    """``ocr(profile, *replies)`` → the proxy's URL in front of a stand-in model."""
    up = []

    def start(profile, *replies):
        _Model.replies, _Model.seen, _Model.cut = list(replies), [], 0
        _Model.hold.set()
        model, model_url = _up(_Model)
        backend = ChatBackend(model_url)
        backend.wait_ready(5)
        cls = profiles.get(profile)
        proxy, url = _up(make_handler(OcrService(cls(), backend), build_spec(cls)))
        up.extend([model, proxy])
        return url
    yield start
    for s in up:
        s.shutdown()
        s.server_close()


def _post(url, body, ctype="application/json"):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(
                url + "/v1/ocr", raw, {"Content-Type": ctype})) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_same_answer_shape_for_every_model(ocr):
    replies = {"glm-ocr": "# Hi\n\nbody", "unlimited-ocr-2":
               "<PAGE><BLOCK>title<LEVEL1>[0,0,500,100]<FORK>Hi\n<BLOCK>text[0,100,500,200]<FORK>body",
               "granite-docling-v2": f'<doclang><heading level="1">{LOC}Hi</heading>'
                                     f'<text>{LOC}body</text></doclang>'}
    shapes = {}
    for profile, text in replies.items():
        url = ocr(profile, (text, "stop"))
        status, d = _post(url, {"documents": [_b64(_img())]})
        assert status == 200 and d["model"] == profile and d["warnings"] == []
        [page] = d["pages"]
        assert d["markdown"] == page["markdown"] == "# Hi\n\nbody"
        assert [(b["type"], b.get("level"), b["text"]) for b in page["blocks"]] == \
            [("heading", 1, "Hi"), ("text", None, "body")]
        assert all((b["bbox"] is not None) == profiles.get(profile).boxes for b in page["blocks"])
        shapes[profile] = (list(d), list(page))
        body = _Model.seen[0]
        assert body["model"] == "served" and body["max_tokens"] == 2000   # half the context
    assert len({json.dumps(s) for s in shapes.values()}) == 1


def test_one_failed_page_does_not_lose_the_others(ocr):
    url = ocr("glm-ocr", ("page one", "stop"), 500)
    status, d = _post(url, {"documents": [_b64(_pdf(2))], "include": ["blocks", "raw"]})
    assert status == 200 and "markdown" not in d
    assert d["pages"][0]["raw"] == "page one" and d["pages"][1]["error"]["code"] == "backend_error"
    assert [(w["code"], w["page"]) for w in d["warnings"]] == [("page_failed", 2)]
    url = ocr("glm-ocr", 500)
    assert _post(url, {"documents": [_b64(_img())]})[0] == 502


def _text_page(size=(1240, 1754), at=(100, 200), text="Total 42,00", fill=0) -> bytes:
    from PIL import ImageDraw, ImageFont
    img = Image.new("L", size, 250)
    ImageDraw.Draw(img).text(at, text, fill=fill, font=ImageFont.load_default(22))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_no_text_on_a_page_that_is_not_blank_warns(ocr):
    for reply in ("", "<PAGE><BLOCK>image[0,0,1000,1000]<FORK>"):
        url = ocr("unlimited-ocr-2", (reply, "stop"))
        _, d = _post(url, {"documents": [_b64(_text_page()), _b64(_img(size=(1240, 1754)))]})
        assert [p["markdown"] for p in d["pages"]] == ["", ""]
        assert [(w["page"]) for w in d["warnings"] if w["code"] == "no_text"] == [1]
    _, d = _post(ocr("glm-ocr", ("", "stop")), {"documents": [_b64(_img())]})
    assert d["warnings"] == []                      # blank paper, and nothing else to say


def test_list_items_without_text_warn(ocr):
    url = ocr("granite-docling-v2", (MARKED, "stop"), ('<doclang><list>' + _li("1.", 0) + _li("2.", 9)
                                                       + 'two</list></doclang>', "stop"))
    _, d = _post(url, {"documents": [_b64(_pdf(2))]})
    assert [(w["code"], w["page"]) for w in d["warnings"]] == [("empty_list_items", 2)]
    assert "1 list item(s)" in d["warnings"][0]["message"]

def test_blank_pages():
    def blank(raw):
        return inputs.is_blank(inputs.load({"documents": [_b64(raw)]}, max_side=2560)[0])
    assert blank(_img(size=(1240, 1754))) and blank(_img(size=(20, 20)))
    assert not blank(_text_page()) and not blank(_text_page(text="7", at=(900, 1500)))
    assert not blank(_text_page(size=(2480, 3508), fill=120))
    # a speckled scan with a dark edge is still blank
    import random
    rng, img = random.Random(1), Image.new("L", (1240, 1754), 245)
    for _ in range(300):
        img.putpixel((rng.randrange(1240), rng.randrange(1754)), 0)
    for y in range(1754):
        for x in range(15):
            img.putpixel((x, y), 40)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    assert blank(buf.getvalue())


def test_a_client_that_hangs_up_stops_its_pages(ocr):
    import time
    url = ocr("glm-ocr", ("slow", "stop"))
    _Model.hold.clear()
    try:
        body = json.dumps({"documents": [_b64(_pdf(5))]}).encode()
        host, port = url.removeprefix("http://").split(":")
        sock = socket.create_connection((host, int(port)))
        sock.sendall(b"POST /v1/ocr HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body) + body)
        _until(lambda: len(_Model.seen) == 1)
        sock.close()
        _until(lambda: _Model.cut == 1)             # the page being read is stopped
    finally:
        _Model.hold.set()
    status, d = _post(url, {"documents": [_b64(_img())]})         # and the proxy is free
    assert status == 200 and d["markdown"] == "slow"
    time.sleep(0.2)
    assert len(_Model.seen) == 2                    # the other four were never sent


def _until(ok, seconds=10):
    import time
    end = time.monotonic() + seconds
    while not ok():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_cut_answers_warn(ocr):
    url = ocr("glm-ocr", ("text\n" + "again and again\n" * 30, "length"), ("half a", "length"))
    _, d = _post(url, {"documents": [_b64(_pdf(2))]})
    assert [w["code"] for w in d["warnings"]] == ["repetition_cut", "page_truncated"]
    assert d["pages"][0]["markdown"] == "text\nagain and again"


def test_multipart_and_errors(ocr):
    url = ocr("glm-ocr", ("ok", "stop"))
    b = b"--x\r\nContent-Disposition: form-data; name=\"f\"; filename=\"a.pdf\"\r\n" \
        b"Content-Type: application/pdf\r\n\r\n" + _pdf(1) + b"\r\n--x--\r\n"
    status, d = _post(url, b, "multipart/form-data; boundary=x")
    assert status == 200 and d["usage"]["pages"] == 1
    form = "".join(f'--x\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in
                   {"model": "ocr", "pages": "2", "dpi": "72", "include": "blocks, raw"}.items())
    status, d = _post(url, form.encode() + b.replace(_pdf(1), _pdf(3)),
                      "multipart/form-data; boundary=x")
    assert status == 200 and [(p["page"], p["width"]) for p in d["pages"]] == [(2, 612)]
    assert "markdown" not in d and d["pages"][0]["raw"] == "ok"
    assert _post(url, {"documents": [_b64(_img())], "include": "html"})[0] == 422
    assert _post(url, b"{", "application/json")[0] == 400
    spec = json.loads(urllib.request.urlopen(url + "/v1/spec").read())
    assert json.loads(urllib.request.urlopen(url + "/v1/ocr/spec").read()) == spec
    assert spec["model"]["id"] == "glm-ocr" and "POST /v1/ocr" in render_text(spec)
