"""The OCR proxy: documents in, one block format out, whatever the model."""
from __future__ import annotations

import base64
import io
import json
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
        _Model.replies, _Model.seen = list(replies), []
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
