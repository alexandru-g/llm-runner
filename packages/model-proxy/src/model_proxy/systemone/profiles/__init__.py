"""Profile registry. Every module in this package that defines a Profile
subclass with an ``id`` is picked up automatically."""
from __future__ import annotations

from pathlib import Path

from model_proxy.core import registry
from model_proxy.core.gguf import general_metadata
from model_proxy.systemone.profiles.base import Profile


def all_profiles() -> dict[str, type[Profile]]:
    return registry.discover(__name__, __path__, Profile, kind="systemone")


def get(profile_id: str) -> type[Profile]:
    return registry.get(all_profiles(), profile_id)


def detect(gguf_path: str | Path) -> type[Profile] | None:
    """The profile whose model this GGUF is, or None."""
    meta = general_metadata(gguf_path)
    name = Path(gguf_path).name
    hits = [p for p in all_profiles().values() if p.matches(meta, name)]
    if len(hits) > 1:
        raise RuntimeError(f"{name} matches several profiles: {[p.id for p in hits]}")
    return hits[0] if hits else None
