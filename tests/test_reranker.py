"""Rerankers start with rank pooling (llama-server's --reranking), so /v1/rerank
answers: with the embedding default, cls, it answers 501 "Start it with --reranking"."""
from __future__ import annotations

import pytest
from click.testing import CliRunner

from llm_runner import cli, labels, registry
from llm_runner import process as proc

from test_apply import host  # noqa: F401  (fixture)
from test_deck_json import gguf  # noqa: F401  (fixture)


@pytest.mark.parametrize("name,rerank", [
    ("bge-reranker-v2-m3-q8_0", True), ("Qwen3-Reranker-0.6B-Q8_0", True),
    ("jina-reranker-v2-base-multilingual", True), ("bge-m3-q8_0", False),
    ("qwen4-35b-a3b-ud-iq4_xs", False)])
def test_a_reranker_by_its_name(name, rerank):
    assert registry.looks_like_reranker(name) is rerank
    if rerank:          # and it runs in embeddings mode, whatever else its name says
        assert registry.looks_like_embedding_model(name)


@pytest.fixture
def models(gguf):  # noqa: F811
    for folder, name in (("bge-reranker-v2-m3", "bge-reranker-v2-m3-Q8_0.gguf"),
                         ("qwen3-reranker", "Qwen3-Reranker-0.6B-Q8_0.gguf"),
                         ("bge-m3", "bge-m3-Q8_0.gguf")):
        (registry.MODELS_DIR / folder).mkdir()
        with open(registry.MODELS_DIR / folder / name, "wb") as f:
            f.truncate(600 * 1024 ** 2)
    return gguf


def _pooling(name, *args, port):
    r = CliRunner().invoke(cli.cli, ["run", name, "--no-menu", "--port", str(port), *args])
    assert r.exit_code == 0, r.output
    cmd = proc.find(name).cmd
    assert "--embeddings" in cmd
    return cmd[cmd.index("--pooling") + 1], r.output


def test_rerankers_get_rank_pooling(models):
    pooling, out = _pooling("bge-reranker-v2-m3-q8_0", port=8170)
    assert pooling == "rank" and "Detected reranker" in out
    # Not just the bge ones: a Qwen3 reranker started as a chat model before.
    assert _pooling("qwen3-reranker-0.6b-q8_0", port=8171)[0] == "rank"
    # An embedding model keeps cls.
    pooling, out = _pooling("bge-m3-q8_0", port=8172)
    assert pooling == "cls" and "Detected reranker" not in out


def test_an_explicit_pooling_wins(models):
    assert _pooling("bge-reranker-v2-m3-q8_0", "--pooling", "cls", port=8173)[0] == "cls"


def test_a_reranker_launch_is_labelled_rerank_not_embed(models):
    path = str(registry.MODELS_DIR / "bge-reranker-v2-m3" / "bge-reranker-v2-m3-Q8_0.gguf")
    got = labels.of_launch("bge-reranker-v2-m3-q8_0", "llama", path,
                           ["llama-server", "--embeddings", "--pooling", "rank"])
    assert got == ["rerank"]
