"""GLM-OCR (Z.ai): the page as markdown, without positions."""
from __future__ import annotations

from model_proxy.ocr.blocks import Block, from_markdown
from model_proxy.ocr.profiles.base import ModelFiles, OcrProfile


class GlmOcr(OcrProfile):
    id = "glm-ocr"
    name = "GLM-OCR"
    upstream = "zai-org/GLM-OCR"
    repos = ("ggml-org/GLM-OCR-GGUF", "zai-org/GLM-OCR")
    prompt = "Text Recognition:"
    max_tokens = 8192
    block_types = ("heading", "text", "list_item", "table", "formula", "code")
    notes = ("No positions: every bbox is null.",
             "Can loop on a page's last lines; the loop is cut and the page gets a "
             "`repetition_cut` warning.")

    @classmethod
    def matches(cls, files: ModelFiles) -> bool:
        return "glm-ocr" in files.names or files.architecture == "glm_ocr"

    def parse(self, text: str) -> list[Block]:
        return from_markdown(text)
