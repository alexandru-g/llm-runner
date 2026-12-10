"""The client contract: ``ocr-proxy spec`` and ``GET /v1/spec``."""
from __future__ import annotations

import json

from model_proxy.ocr import inputs
from model_proxy.ocr.blocks import BLOCK_TYPES
from model_proxy.ocr.profiles.base import OcrProfile

CONTRACT = {
    "endpoint": "POST /v1/ocr",
    "request": {
        "model": "which model (through the gateway; a model, a group, or the label \"ocr\")",
        "documents": "required: list of images (PNG, JPEG, TIFF, WebP, ...) and PDFs, each a "
                     "data URI, bare base64, or an object holding one; URLs are not fetched",
        "pages": f"which pages, counted over all documents from 1: [1, 3] or \"1-3,7\" "
                 f"(default: all; at most {inputs.MAX_PAGES} a request)",
        "dpi": f"how PDF pages are rendered (default: the model's, usually {inputs.DEFAULT_DPI}; "
               f"{inputs.DPI_RANGE[0]}-{inputs.DPI_RANGE[1]})",
        "include": "some of \"markdown\", \"blocks\" (the default two) and \"raw\" "
                   "(the model's own output, which differs per model)",
    },
    "multipart": "multipart/form-data works too: files as parts, and model, pages, dpi and "
                 "include (comma-separated) as form fields",
    "response": {
        "model": "the profile id",
        "markdown": "all pages' markdown",
        "pages": [{
            "page": "number, from 1", "document": "from 1", "document_page": "from 1",
            "width": "of the image the model saw, pixels", "height": "pixels",
            "markdown": "the page", "finish_reason": "\"stop\", or \"length\": cut short",
            "blocks": [{"type": "one of: " + ", ".join(BLOCK_TYPES),
                        "bbox": "[x0, y0, x1, y1] as fractions of the page from its top left, "
                                "or null",
                        "text": "the content; a table as a markdown table, a formula as LaTeX",
                        "level": "headings only: 1 is the title",
                        "html": "tables only: with merged cells",
                        "label": "pictures only, when the model says what it shows"}],
            "error": "instead of the above, for a page that failed while others didn't",
        }],
        "usage": {"pages": "read", "input_tokens": "sum", "output_tokens": "sum"},
        "warnings": [{"code": "page_truncated | repetition_cut | page_failed | no_text | "
                              "unstructured_output | unparsed_output",
                      "page": "number", "message": "text"}],
        "latency_ms": "int",
    },
    "errors": {
        "form": {"error": {"code": "str", "message": "str"}},
        "codes": {"bad_request": "400: not JSON", "invalid_request": "422: a field is wrong",
                  "input_too_long": "422: a page doesn't fit the model's context",
                  "backend_error": "502: the model server failed",
                  "backend_timeout": "504: the model server took too long"},
    },
}


def build_spec(cls: type[OcrProfile] | None) -> dict:
    spec: dict = {"contract": CONTRACT}
    if cls is not None:
        spec["model"] = {
            "id": cls.id, "name": cls.name, "upstream": cls.upstream,
            "positions": "every block has a bbox" if cls.boxes else "none: bbox is null",
            "block_types": list(cls.block_types),
            "dpi": cls.dpi,
            "longest_image_side": cls.max_side,
            "max_output_tokens_per_page": cls.max_tokens,
            "model_prompt": cls.prompt or "none (the image alone)",
            **({"serving": cls.serving} if cls.serving else {}),
            "notes": list(cls.notes),
        }
    return spec


def render_text(spec: dict) -> str:
    def lines(value, indent: str) -> list[str]:
        if isinstance(value, dict):
            out = []
            for k, v in value.items():
                if isinstance(v, (dict, list)) and v:
                    out += [f"{indent}{k}:", *lines(v, indent + "  ")]
                else:
                    out.append(f"{indent}{k}: {v if isinstance(v, str) else json.dumps(v)}")
            return out
        if isinstance(value, list):
            if all(isinstance(v, str) for v in value):
                return [f"{indent}- {v}" for v in value]
            return [line for v in value for line in lines(v, indent)]
        return [f"{indent}{value}"]

    out = []
    if "model" in spec:
        out += [f"# {spec['model']['name']}", "", *lines(spec["model"], ""), ""]
    c = spec["contract"]
    out += [f"# {c['endpoint']} (the same for every OCR model)", ""]
    for key in ("request", "multipart", "response", "errors"):
        out += [f"{key}:", *lines(c[key], "  "), ""]
    return "\n".join(out).rstrip()
