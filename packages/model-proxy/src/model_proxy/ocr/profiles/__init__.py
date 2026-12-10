"""OCR profile registry. Every module in this package that defines an
OcrProfile subclass with an ``id`` is picked up automatically."""
from __future__ import annotations

from pathlib import Path

from model_proxy.core import registry
from model_proxy.ocr.profiles.base import ModelFiles, OcrProfile


def all_profiles() -> dict[str, type[OcrProfile]]:
    return registry.discover(__name__, __path__, OcrProfile, kind="ocr")


def get(profile_id: str) -> type[OcrProfile]:
    return registry.get(all_profiles(), profile_id)


def detect(model_path: str | Path) -> type[OcrProfile] | None:
    """The profile for a GGUF file or a checkpoint folder, or None."""
    files = ModelFiles.read(model_path)
    hits = [p for p in all_profiles().values() if p.matches(files)]
    if len(hits) > 1:
        raise RuntimeError(f"{files.name} matches several profiles: {[p.id for p in hits]}")
    return hits[0] if hits else None
