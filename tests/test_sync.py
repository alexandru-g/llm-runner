"""`llmctl sync`: models copied from another node's gateway (llm_runner.sync)."""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request

import pytest
from click.testing import CliRunner

from llm_runner import cli, control, registry, sync
from llm_runner import config as config_mod
from llm_runner import gateway as gw
from llm_runner import labels as labels_mod
from llm_runner.cluster import TOKEN_HEADER
from llm_runner.config import Cluster

TOKEN = "t0k"


def put(path, data: bytes | str = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def gguf(path, body: bytes = b"weights"):
    return put(path, b"GGUF" + b"\3\0\0\0" + bytes(16) + body)


@pytest.fixture
def there(tmp_path):
    """The other node's models dir."""
    d = tmp_path / "there"
    f = d / "toy" / "gguf"
    gguf(f / "toy-Q4.gguf", os.urandom(300))
    gguf(f / "toy-Q8.gguf", os.urandom(500))
    gguf(f / "mmproj-F16.gguf")
    gguf(f / "mtp-toy.gguf")
    put(f / "generation_config.json", '{"temperature": 0.5}')
    put(f / ".llmctl-source.json", '{"repo_id": "a/toy", "files": []}')
    put(f / labels_mod.FILE, '{"add": ["notes"], "remove": []}')
    put(f / ".dflash2" / "config.json", "{}")
    put(f / ".dflash2" / "model.safetensors", "d")
    put(f / ".cache" / "huggingface" / "x.lock")
    put(f / "readme-of-mine.txt")
    c = d / "ckpt" / "checkpoint"
    put(c / "config.json", '{"architectures": ["LlamaForCausalLM"]}')
    put(c / "model.safetensors", os.urandom(200))
    put(c / "README.md", "theirs")
    put(c / "sub" / "vocab.txt")
    put(c / "sub" / ".cache" / "jit.log")           # the model's own, unlike the next
    put(c / ".cache" / "huggingface" / "y.lock")
    return d


@pytest.fixture
def here(tmp_path, monkeypatch):
    d = tmp_path / "here"
    d.mkdir()
    monkeypatch.setattr(registry, "MODELS_DIR", d)
    monkeypatch.setattr(cli, "MODELS_DIR", d)
    return d


@pytest.fixture
def node(there, monkeypatch):
    """A gateway with ``there``, known here as node `big`."""
    monkeypatch.setattr(sync, "FRAME", 64)
    state = there.parent / "running.json"
    state.write_text("[]")
    g = gw.Gateway(gw.LocalModels(state), Cluster("big", 1, None, None, TOKEN, True))
    g.shelf = sync.Shelf(lambda: there)
    server = gw.make_server(0, "127.0.0.1", g)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    config_mod.update(node_name="small", cluster_token=TOKEN)

    def node_url(name):
        if name != "big":
            raise LookupError(f"No node {name!r} in the cluster.")
        return url, "1.54.0"
    monkeypatch.setattr(control, "node_url", node_url)
    yield url
    server.shutdown()


def run(*args, **kw):
    return CliRunner().invoke(cli.cli, ["sync", *args], **kw)


def tree(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- the copy --

def test_a_gguf_comes_with_what_it_needs_and_nothing_else(there, here, node):
    r = run("big", "toy-q4")
    assert r.exit_code == 0, r.output
    got = tree(here)
    assert set(got) == {f"toy/gguf/{n}" for n in (
        "toy-Q4.gguf", "mmproj-F16.gguf", "mtp-toy.gguf", "generation_config.json",
        ".llmctl-source.json", ".llmctl-labels.json", ".dflash2/config.json",
        ".dflash2/model.safetensors")}
    assert all(data == (there / p).read_bytes() for p, data in got.items())
    spec = registry.discover_models(here)["toy-q4"]
    assert spec.has_vision and spec.has_draft and "notes" in labels_mod.of_spec(spec)
    # The other quant then brings only itself.
    r = run("big", "toy-q8")
    assert r.exit_code == 0 and set(tree(here)) - set(got) == {"toy/gguf/toy-Q8.gguf"}
    assert "already here" in run("big", "toy-q8").output
    assert not (here / sync.STAGING).exists()


def test_a_checkpoint_comes_whole(there, here, node):
    assert run("big", "ckpt-checkpoint").exit_code == 0
    assert set(tree(here)) == {f"ckpt/checkpoint/{n}" for n in (
        "config.json", "model.safetensors", "README.md", "sub/vocab.txt", "sub/.cache/jit.log")}
    # Edited text isn't a different model.
    put(here / "ckpt" / "checkpoint" / "README.md", "mine, longer")
    assert "already here" in run("big", "ckpt-checkpoint").output


def test_all_a_pattern_and_a_folder_name(there, here, node):
    r = run("big", "toy")
    assert r.exit_code == 0 and {"toy-q4", "toy-q8"} == set(registry.discover_models(here))
    r = run("big", "ck*", "--dry-run")
    assert "ckpt-checkpoint" in r.output and "toy" not in r.output
    r = run("big", "--all")
    assert r.exit_code == 0 and len(registry.discover_models(here)) == 3
    assert "Nothing to copy" in run("big", "--all").output
    r = run("big", "nope")
    assert r.exit_code == 2 and "no model 'nope'" in r.output and "toy-q4" in r.output


def test_dry_run_copies_nothing_and_no_terminal_needs_names(there, here, node):
    r = run("big", "--dry-run")
    assert r.exit_code == 0 and r.output.count("not here") == 3 and tree(here) == {}
    r = run("big")
    assert r.exit_code == 2 and "--all" in r.output and tree(here) == {}


# --------------------------------------------------------- what differs here --

def test_same_size_other_content_differs_and_waits_for_replace(there, here, node):
    run("big", "toy-q4")
    mine = here / "toy" / "gguf" / "toy-Q4.gguf"
    was = mine.read_bytes()
    gguf(there / "toy" / "gguf" / "toy-Q4.gguf", os.urandom(300))      # trained again
    r = run("big", "toy-q4")
    assert r.exit_code == 1 and "--replace" in r.output and mine.read_bytes() == was
    r = run("big", "--all")
    assert r.exit_code == 0 and "toy-q4 differs here" in r.output and mine.read_bytes() == was
    r = run("big", "toy-q4", "--replace")
    assert r.exit_code == 0, r.output
    assert mine.read_bytes() == (there / "toy" / "gguf" / "toy-Q4.gguf").read_bytes() != was


def test_own_labels_projector_and_folder_are_kept(there, here, node):
    """The same quant, right in its folder here, with another projector."""
    src = there / "toy" / "gguf"
    gguf(here / "toy" / "toy-Q4.gguf", (src / "toy-Q4.gguf").read_bytes()[24:])
    gguf(here / "toy" / "mmproj-BF16.gguf", b"mine")
    put(here / "toy" / labels_mod.FILE, '{"add": ["mine"], "remove": []}')
    r = run("big", "toy-q4")
    assert r.exit_code == 0, r.output
    got = tree(here)
    assert "toy/mtp-toy.gguf" in got and "toy/mmproj-F16.gguf" not in got
    assert b"mine" in got[f"toy/{labels_mod.FILE}"]
    assert not any(p.startswith("toy/gguf/") for p in got)


def test_an_unfinished_download_is_not_copied(there, here, node):
    gguf(there / "big" / "big-00001-of-00002.gguf")
    c = there / "ckpt" / "checkpoint"
    put(c / "model.safetensors.index.json", json.dumps(
        {"weight_map": {"a": "model.safetensors", "b": "model-2.safetensors"}}))
    r = run("big", "--all")
    assert r.exit_code == 0 and r.output.count("unfinished download") == 2
    assert set(registry.discover_models(here)) == {"toy-q4", "toy-q8"}
    assert run("big", "big").exit_code == 1


# ---------------------------------------------------------- broken transfers --

def source(url, token=TOKEN):
    return sync.Source("big", url, token, "1.54.0")


def plan_for(src, key, here):
    m = next(m for m in src.models() if m["key"] == key)
    return sync.plan(m, registry.discover_models(here), here)


def test_an_interrupted_copy_goes_on_and_stays_hidden(there, here, node):
    src = source(node)
    p = plan_for(src, "toy-q8", here)
    seen = []

    def stop(path, n):
        seen.append(n)
        if len([x for x in seen if x == 64]) == 3:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        sync.copy(src, p, here, progress=stop)
    assert registry.discover_models(here) == {}
    assert sync.staged_bytes(here, p) == 192
    with sync._part(sync.staging(here, p.model), p.missing[0]).open("ab") as f:
        f.write(b"half a frame")
    first = []
    sync.copy(src, p, here, progress=lambda path, n: first.append(n))
    assert first[0] == 192
    assert (here / "toy/gguf/toy-Q8.gguf").read_bytes() == \
        (there / "toy/gguf/toy-Q8.gguf").read_bytes()


def test_a_file_that_changed_over_there_starts_again(there, here, node):
    src = source(node)
    p = plan_for(src, "toy-q8", here)
    part = sync._part(sync.staging(here, p.model), p.missing[0])
    put(part, bytes(128))
    (part.parents[1] / "tags.json").write_text(json.dumps({"toy-Q8.gguf": "1-1"}))
    assert sync.staged_bytes(here, p) == 0
    sync.copy(src, p, here)
    want = (there / "toy/gguf/toy-Q8.gguf").read_bytes()
    assert (here / "toy/gguf/toy-Q8.gguf").read_bytes() == want
    # Changed between the listing and the copy: refused, not mixed.
    p = plan_for(src, "toy-q4", here)
    gguf(there / "toy/gguf/toy-Q4.gguf", os.urandom(40))
    with pytest.raises(sync.SyncError, match="changed since"):
        sync.copy(src, p, here)
    assert "toy-q4" not in registry.discover_models(here)


def test_damage_and_a_lost_node_are_retried(there, here, node, monkeypatch):
    real, calls = sync.send_frames, []

    def flaky(f, size, offset, write):
        calls.append(offset)
        if len(calls) == 1:                         # one good frame, then a bad one
            n = []

            def bad(data):
                n.append(1)
                write(b"\0" * len(data) if len(n) == 3 else data)
            return real(f, size, offset, bad)
        if len(calls) == 2:
            return False                            # hangs up
        return real(f, size, offset, write)
    monkeypatch.setattr(sync, "send_frames", flaky)
    src, waits = source(node), []
    sync.copy(src, plan_for(src, "toy-q8", here), here, sleep=waits.append)
    assert calls[:3] == [0, 64, 64] and waits == [1, 2]
    assert (here / "toy/gguf/toy-Q8.gguf").read_bytes() == \
        (there / "toy/gguf/toy-Q8.gguf").read_bytes()


def test_gives_up_on_a_node_that_stays_away(there, here, node, monkeypatch):
    src, waits = source(node), []
    p = plan_for(src, "toy-q8", here)

    def gone(*a):
        raise ConnectionRefusedError("refused")
    monkeypatch.setattr(src, "_ask", gone)
    with pytest.raises(sync.SyncError, match="Lost big"):
        sync.copy(src, p, here, sleep=waits.append)
    assert waits == list(sync.RETRIES) and registry.discover_models(here) == {}


def test_no_room(there, here, node, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda p: type("U", (), {"free": 1 << 29})())
    r = run("big", "toy-q4")
    assert r.exit_code == 1 and "Not enough room" in r.output and tree(here) == {}


def test_one_copy_of_a_model_at_a_time(there, here, node):
    import fcntl
    src = source(node)
    p = plan_for(src, "toy-q8", here)
    d = sync.staging(here, p.model)
    d.mkdir(parents=True)
    with (d / "lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(sync.SyncError, match="another"):
            sync.copy(src, p, here)


# ------------------------------------------------------------------- access --

def _post(url, path, body, token=TOKEN):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={TOKEN_HEADER: token} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_only_the_cluster_and_only_model_files(there, here, node):
    secret = put(there.parent / "secret", "s")
    put(there / "toy" / "gguf" / "notes.key", "k")
    for token in (None, "wrong"):
        assert _post(node, sync.MODELS_PATH, {}, token)[0] == 401
        assert _post(node, sync.FILE_PATH, {"model": "toy-q4", "path": "toy-Q4.gguf"},
                     token)[0] == 401
    st = secret.stat()
    for rel in ("../../../secret", str(secret), "notes.key", "", None, ["x"]):
        code, body = _post(node, sync.FILE_PATH, {"model": "toy-q4", "path": rel,
                                                  "tag": sync._tag(st), "offset": 0})
        assert code == 404 and json.loads(body)["error"]["code"] == "file_not_found"
    tag = sync._tag((there / "toy/gguf/toy-Q4.gguf").stat())
    for offset in (-1, 10**9, "0"):
        assert _post(node, sync.FILE_PATH, {"model": "toy-q4", "path": "toy-Q4.gguf",
                                            "tag": tag, "offset": offset})[0] == 400


@pytest.mark.parametrize("bad", [
    {"folder": "../up"}, {"folder": "/etc"}, {"folder": ".strata-prepared"},
    {"files": [{"path": "../../x", "size": 1, "tag": "t"}]},
    {"files": [{"path": "/x", "size": 1, "tag": "t"}]},
    {"files": [{"path": "x", "size": -1, "tag": "t"}]}, {"files": []}, {"main": "../x"},
])
def test_a_listing_can_not_point_outside_the_models_dir(bad):
    good = {"key": "m", "folder": "m", "main": "", "files": [{"path": "x", "size": 1,
                                                              "tag": "t"}]}
    assert sync._sound(good) and not sync._sound({**good, **bad})


def test_the_token_goes_to_nodes_only(there, here, node):
    r = run("http://evil.example", "toy-q4")
    assert r.exit_code == 2 and "not a URL" in r.output
    assert "this machine" in run("small", "toy-q4").output
    assert "No node" in run("nosuch", "toy-q4").output
    config_mod.update(cluster_token=None)
    assert "no cluster" in run("big", "toy-q4").output


def test_an_older_gateway_is_named(node):
    src = sync.Source("big", node, TOKEN, "1.53.0")
    with pytest.raises(sync.SyncError, match="1.54 or later and runs 1.53.0"):
        src._ask("GET", "/node/v1/nothing")
    src.version = None
    with pytest.raises(sync.SyncError, match="1.54 or later\\."):
        src._ask("GET", "/node/v1/nothing")


def test_runs_remotely():
    assert control.check_argv(["sync", "ws", "toy"]) == ("sync",)


def test_many_small_files_do_not_stall(there, here, node):
    """A bundle's compile cache is over a thousand files: no wait for a
    delayed ACK (40 ms) on each."""
    import time
    for i in range(200):
        put(there / "ckpt" / "checkpoint" / "cache" / f"{i}.bin2", str(i))
    t0 = time.monotonic()
    assert run("big", "ckpt-checkpoint").exit_code == 0
    assert time.monotonic() - t0 < 5
    assert len(tree(here)) == 205


def test_frames_need_a_whole_reply():
    assert sync.framed_length(0) == 0
    assert sync.framed_length(sync.FRAME) == sync.FRAME + sync.DIGEST
    assert sync.framed_length(sync.FRAME + 1) == sync.FRAME + 1 + 2 * sync.DIGEST
