"""The OCR profile interface: everything model-specific lives in a profile.

A profile says what to send the model for one page (its vendor's prompt, the
image size it reads well) and turns its answer into blocks
(:class:`~model_proxy.ocr.blocks.Block`). The rest (documents, pages,
markdown, errors) is the same for every model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from model_proxy.core.gguf import general_metadata
from model_proxy.ocr.blocks import Block


@dataclass(frozen=True)
class ModelFiles:
    """What a model's files say it is."""
    name: str                                   # file or folder name, lower case
    general: dict = field(default_factory=dict)  # a GGUF's general.* metadata
    config: dict = field(default_factory=dict)   # a checkpoint's config.json

    @property
    def names(self) -> str:
        """Everything that may hold the model's name, lower case, '-' joined."""
        got = [self.name, *(str(self.general.get(f"general.{k}", ""))
                            for k in ("name", "basename"))]
        return " ".join(got).lower().replace("_", "-").replace(" ", "-")

    @property
    def architecture(self) -> str:
        return str(self.general.get("general.architecture") or
                   self.config.get("model_type") or "").lower()

    @classmethod
    def read(cls, path: str | Path) -> "ModelFiles":
        p = Path(path)
        if p.is_dir():
            try:
                cfg = json.loads((p / "config.json").read_text())
            except (OSError, ValueError):
                cfg = {}
            # a folder named for its format ("checkpoint", "hf") says nothing
            return cls(f"{p.parent.name}-{p.name}".lower(), {},
                       cfg if isinstance(cfg, dict) else {})
        return cls(p.name.lower(), general_metadata(p), {})


class OcrProfile:
    id: ClassVar[str]                       # stable id, e.g. "unlimited-ocr-2"
    name: ClassVar[str]
    upstream: ClassVar[str]                 # where the prompt and format come from
    repos: ClassVar[tuple[str, ...]] = ()
    prompt: ClassVar[str | None] = None     # the text sent after the image
    max_side: ClassVar[int] = 2560          # the page image's long side, pixels
    dpi: ClassVar[int] = 150                # PDF pages, unless the request says
    max_tokens: ClassVar[int] = 8192        # per page
    extra_body: ClassVar[dict] = {}         # more fields of the chat request
    boxes: ClassVar[bool] = False           # whether blocks carry positions
    block_types: ClassVar[tuple[str, ...]] = ()
    serving: ClassVar[str] = ""             # what the model server must be run with
    notes: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def matches(cls, files: ModelFiles) -> bool:
        raise NotImplementedError

    def content(self, data_uri: str) -> list[dict]:
        out: list[dict] = [{"type": "image_url", "image_url": {"url": data_uri}}]
        if self.prompt:
            out.append({"type": "text", "text": self.prompt})
        return out

    def parse(self, text: str) -> list[Block]:
        """The model's answer for one page as blocks in reading order. A cut
        answer (the token limit) must parse too."""
        raise NotImplementedError

    def problems(self, text: str) -> list[dict]:
        """Warnings an answer's form calls for (``{"code", "message"}``)."""
        return []
