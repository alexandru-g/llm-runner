"""The strata backend: Strata's server (a release's server/strata_server.py
and its own Python) on Qwen4-35B-A3B and Inkling-2-Mini GGUFs; `llmctl setup
strata` from a release pinned in engines.json; `run`, the gateway's view and
the eval fingerprint."""
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from llm_runner import (backends, cli, clone, engines, gateway as gw, pins, process as proc, registry,
                        strata_builds, strata_original_server as original)
from llm_runner.evals import store

from test_split_engram import write_gguf


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def _release(root: Path, build: str = "0385cd90c") -> Path:
    """An unpacked Strata release: its server script, Python and build info."""
    (root / "server").mkdir(parents=True, exist_ok=True)
    (root / "server" / "strata_server.py").write_text("# server\n")
    (root / "python" / "bin").mkdir(parents=True, exist_ok=True)
    (root / "python" / "bin" / "python3").write_text("")
    (root / "build-info.json").write_text(json.dumps(
        {"build_id": build, "engine_version": "0.1.77", "backend": "cuda"}))
    return root / "server" / "strata_server.py"


@pytest.fixture
def qwen4(tmp_path):
    """Unsloth's Qwen4 layout: a quant in two files, a projector, a DFlash2 drafter."""
    d = tmp_path / "models" / "qwen4-35b-a3b" / "gguf"
    first = write_gguf(d / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                       [("blk.0.ffn_up_exps.weight", 4)], arch="qwen4")
    write_gguf(d / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
               [("per_layer_token_embd.weight", 4)], arch=None)
    write_gguf(d / "mmproj-F16.gguf", [("v.patch_embd.weight", 1)])
    (d / ".dflash2").mkdir()
    (d / ".dflash2" / "model.safetensors").write_bytes(b"x")
    (d / ".dflash2" / "config.json").write_text("{}")
    return first


# ------------------------------------------------------------- the model --

def test_strata_serves_qwen4_and_inkling_ggufs(tmp_path, qwen4):
    assert backends.strata_family(qwen4) == "qwen4"
    ink = write_gguf(tmp_path / "Inkling-2-Mini-UD-Q4_K_XL.gguf", [("a", 1)], arch="inkling2")
    assert backends.strata_family(ink) == "inkling"
    gemma = write_gguf(tmp_path / "gemma.gguf", [("a", 1)], arch="gemma4")
    assert backends.strata_family(gemma) is None
    assert backends.strata_family(tmp_path / "missing.gguf") is None
    # a GGUF stays llama-server's unless strata is asked for
    assert backends.infer_backend(qwen4) == backends.LLAMA


def test_the_drafter_and_projector_beside_the_gguf(tmp_path, qwen4):
    assert backends.strata_drafter(qwen4) == qwen4.parent / ".dflash2"
    assert backends.strata_has_vision(qwen4, ["--model", str(qwen4)])
    assert not backends.strata_has_vision(qwen4, ["--no-vision"])
    # the hidden drafter folder isn't a model of its own
    assert set(registry.discover_models(tmp_path / "models")) == {"qwen4-35b-a3b-ud-iq4_xs"}
    lone = write_gguf(tmp_path / "lone" / "Qwen4-x.gguf", [("a", 1)], arch="qwen4")
    assert backends.strata_drafter(lone) is None and not backends.strata_has_vision(lone, [])


def _drafter_at(d):
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"x")
    (d / "config.json").write_text("{}")
    return d


def test_the_drafter_elsewhere_in_the_model_folder(tmp_path):
    """The GGUF right in the model folder and the drafter in gguf/, or the reverse."""
    flat = write_gguf(tmp_path / "a" / "Qwen4-x.gguf", [("a", 1)], arch="qwen4")
    below = _drafter_at(tmp_path / "a" / "gguf" / ".dflash2")
    assert backends.strata_drafter(flat) == below
    beside = _drafter_at(tmp_path / "a" / ".dflash2")
    assert backends.strata_drafter(flat) == beside              # beside the GGUF wins
    sub = write_gguf(tmp_path / "b" / "gguf" / "Qwen4-x.gguf", [("a", 1)], arch="qwen4")
    above = _drafter_at(tmp_path / "b" / ".dflash2")
    assert backends.strata_drafter(sub) == above
    # Only gguf/ has a model folder above it: another model's drafter isn't this one's.
    other = write_gguf(tmp_path / "c" / "Qwen4-x.gguf", [("a", 1)], arch="qwen4")
    _drafter_at(tmp_path / ".dflash2")
    assert backends.strata_drafter(other) is None


def test_the_command(tmp_path, qwen4):
    server = _release(tmp_path / "rel")
    cmd = backends.build_strata_cmd(str(server), qwen4, name="q", port=8090, ctx_size=262144,
                                    prepare_dir=tmp_path / "prep", kv_quant="q8_0",
                                    n_parallel=1, reasoning=False, vision=False,
                                    draft=qwen4.parent / ".dflash2", extra=["--spec", "6"])
    assert cmd[:4] == [str(tmp_path / "rel" / "python" / "bin" / "python3"), "-I", "-B",
                       str(server)]
    assert _arg(cmd, "--model") == str(qwen4) and "--auto-prepare" in cmd
    assert _arg(cmd, "--prepare-dir") == str(tmp_path / "prep")
    assert _arg(cmd, "--preset") == "auto" and "--no-api-key" in cmd
    assert _arg(cmd, "--ctx-size") == "262144" and _arg(cmd, "--kv-cache") == "q8_0"
    assert _arg(cmd, "--parallel") == "1" and _arg(cmd, "--reasoning") == "off"
    assert "--no-vision" in cmd and _arg(cmd, "--draft-model").endswith(".dflash2")
    assert cmd[-2:] == ["--spec", "6"]                      # -X comes last and wins
    off = backends.build_strata_cmd(str(server), qwen4, name="q", port=1, ctx_size=1,
                                    prepare_dir=tmp_path, no_draft=True)
    assert _arg(off, "--drafting") == "off" and "--kv-cache" not in off


def test_the_version_comes_from_the_release(tmp_path):
    server = _release(tmp_path / "rel", build="abc1234")
    assert backends.strata_version(server) == "0.1.77 (abc1234)"
    assert backends.strata_version(tmp_path / "nowhere" / "server" / "strata_server.py") is None


# ------------------------------------------------------------------- run --

@pytest.fixture
def run_env(tmp_path, monkeypatch):
    server = _release(tmp_path / "rel")
    monkeypatch.setattr(backends, "find", lambda b: str(server))
    monkeypatch.setattr(registry, "strata_cache", lambda: tmp_path / "prepared")
    monkeypatch.setattr(cli, "_port_in_use", lambda p: False)
    monkeypatch.setattr(cli, "_ensure_gateway", lambda: None)
    started = {}
    monkeypatch.setattr(proc, "start", lambda **kw: started.update(kw) or proc.RunningProcess(
        name=kw["name"], pid=1, port=kw["port"], started_at=0, model_path=kw["model_path"],
        log_file="/dev/null", cmd=kw["cmd"], backend=kw["backend"]))
    return started


def test_run_says_when_there_is_no_drafter(tmp_path, run_env):
    lone = write_gguf(tmp_path / "lone" / "Qwen4-x.gguf", [("a", 1)], arch="qwen4")
    args = ["run", "--ft", str(lone), "--backend", "strata", "--name", "q", "--port", "8090"]
    out = CliRunner().invoke(cli.cli, args)
    assert out.exit_code == 0, out.output
    assert f"No DFlash2 drafter: none at {lone.parent / '.dflash2'}" in out.output
    assert "--draft-model" not in run_env["cmd"]
    out = CliRunner().invoke(cli.cli, [*args, "--no-draft"])
    assert out.exit_code == 0 and "No DFlash2 drafter" not in out.output


def test_run_qwen4_on_strata(tmp_path, qwen4, run_env):
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata",
                                       "--name", "q", "--port", "8090", "--ctx-size", "393216",
                                       "--no-reasoning"])
    assert out.exit_code == 0, out.output
    assert "warning" not in out.output and "Drafter: DFlash2" in out.output
    cmd = run_env["cmd"]
    assert run_env["backend"] == backends.STRATA
    assert _arg(cmd, "--ctx-size") == "393216" and _arg(cmd, "--reasoning") == "off"
    assert _arg(cmd, "--draft-model") == str(qwen4.parent / ".dflash2")
    assert _arg(cmd, "--prepare-dir") == str(tmp_path / "prepared")
    assert "--kv-cache" not in cmd                 # its GPU preset picks the KV cache
    assert (tmp_path / "prepared").is_dir()


def test_run_passes_what_was_asked(tmp_path, qwen4, run_env):
    draft = tmp_path / "other.pack"
    draft.write_bytes(b"DF2P")
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata",
                                       "--kv-quant", "f16", "--draft", str(draft),
                                       "--no-vision", "--n-parallel", "2", "--cpu-moe", "8"])
    assert out.exit_code == 0, out.output
    cmd = run_env["cmd"]
    assert _arg(cmd, "--kv-cache") == "f16" and _arg(cmd, "--draft-model") == str(draft)
    assert "--no-vision" in cmd and _arg(cmd, "--parallel") == "2"
    assert "--cpu-moe" in out.output and "ignored for strata" in out.output
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata",
                                       "--no-draft"])
    assert _arg(run_env["cmd"], "--drafting") == "off"
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata",
                                       "--draft", str(tmp_path / "nope")])
    assert out.exit_code != 0 and "DFlash2 folder" in out.output


def test_strata_refuses_other_models(tmp_path, run_env):
    gemma = write_gguf(tmp_path / "gemma.gguf", [("a", 1)], arch="gemma4")
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(gemma), "--backend", "strata"])
    assert out.exit_code != 0 and "not a GGUF Strata serves" in out.output


# --------------------------------------------------------------- gateway --

def test_gateway_describes_a_strata_model(tmp_path, qwen4, monkeypatch):
    cmd = backends.build_strata_cmd("/r/server/strata_server.py", qwen4, name="q", port=8090,
                                    ctx_size=393216, prepare_dir=tmp_path)
    m = gw.Model(name="q", pid=os.getpid(), port=8090, backend=backends.STRATA, started_at=0,
                 model_path=str(qwen4), cmd=tuple(cmd))
    local = gw.LocalModels(tmp_path / "running.json")
    monkeypatch.setattr(local, "status", lambda m: "ready")
    monkeypatch.setattr(local, "ask_props", lambda m: {"slots": 1, "slot_ctx": 393216})
    info = local.describe(m)["llmctl"]
    assert info["context"] == 393216 and info["vision"] is True
    assert info["request_context"] == 393216 and not info["embeddings"]
    assert gw._METRICS_PATH[backends.STRATA] == "/metrics/prometheus"


def test_an_eval_is_tied_to_the_strata_build(tmp_path):
    server = _release(tmp_path / "rel", build="0385cd90c")
    cmd = [str(tmp_path / "rel" / "python" / "bin" / "python3"), "-I", "-B", str(server),
           "--model", "/m.gguf", "--kv-cache", "q8_0", "--prepare-dir", "/a", "--port", "1"]
    assert store.engine_of("strata", None, 1, cmd) == "strata 0.1.77 (0385cd90c)"
    a = store.fingerprint_of(cmd, "/m.gguf", "strata", "strata x", "", [])
    b = store.fingerprint_of(cmd[:-6] + ["--kv-cache", "f16", "--prepare-dir", "/b",
                                         "--port", "2"], "/m.gguf", "strata", "strata x", "", [])
    assert a["quality"] != b["quality"]                       # the KV cache counts
    c = store.fingerprint_of(cmd[:-4] + ["--prepare-dir", "/b", "--port", "2"], "/m.gguf",
                             "strata", "strata x", "", [])
    assert a["quality"] == c["quality"]                       # where it's cached doesn't


# ----------------------------------------------------------------- setup --

def _asset(tmp_path: Path, name: str, files: dict[str, bytes]) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n, data in files.items():
            info = tarfile.TarInfo(n)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    (tmp_path / name).write_bytes(buf.getvalue())
    return {"name": name, "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}


@pytest.fixture
def release_pin(tmp_path, monkeypatch):
    links = tmp_path / "links"
    assets = [_asset(links, "strata-bin.tar.gz", {
                  "server/strata_server.py": b"#", "python/bin/python3": b"",
                  "build-info.json": json.dumps({"build_id": "b1", "engine_version": "0.2"}).encode()}),
              _asset(links, "cudart.tar.gz", {"libcudart.so.13": b"x"})]
    pin = {"kind": "release", "repo": "o/Strata", "tag": "t-b1", "build": "b1",
           "version": "0.2", "assets": {"linux-x64": assets}}
    monkeypatch.setattr(engines, "pin_for", lambda b: pin)
    monkeypatch.setattr(engines, "release_platform", lambda: "linux-x64")
    found = {}
    monkeypatch.setattr(backends, "find_engine", lambda b: found.get("server"))
    monkeypatch.setattr(strata_builds.config_mod, "set_engine_bin",
                        lambda b, p: found.update(server=str(p)))
    return links, pin, found


def test_setup_unpacks_the_pinned_release(tmp_path, release_pin):
    links, pin, found = release_pin
    steps = engines.plan_release("strata", find_links=links, into=tmp_path / "home")
    assert len(steps) == 2 and "t-b1" in steps[0].what
    for s in steps:
        s.call()
    root = tmp_path / "home" / "t-b1"
    assert (root / "libcudart.so.13").is_file() and (root / "server" / "strata_server.py").is_file()
    assert found["server"] == str(root / "server" / "strata_server.py")
    st = engines._release_status("strata")
    assert st.state == "ok" and st.version == "0.2 (b1)" and st.where == str(root)
    assert engines.plan_release("strata", find_links=links, into=tmp_path / "home") == []


def test_setup_refuses_a_bad_checksum(tmp_path, release_pin):
    links, pin, found = release_pin
    (links / "cudart.tar.gz").write_bytes(b"tampered")
    steps = engines.plan_release("strata", find_links=links, into=tmp_path / "home")
    with pytest.raises(engines.SetupError, match="SHA-256"):
        steps[0].call()
    assert not (tmp_path / "home" / "t-b1").exists()        # nothing half unpacked


def test_setup_needs_a_build_for_this_host(tmp_path, release_pin, monkeypatch):
    monkeypatch.setattr(engines, "release_platform", lambda: None)
    with pytest.raises(engines.SetupError, match="no strata build for this host"):
        engines.plan_release("strata")


def test_the_shipped_pin_is_jetbrains_fork():
    pin = engines.pins()["strata"]
    assert pin["repo"] == "JetBrains-Hardware/Strata" and pin["kind"] == "release"
    assert all(len(a["sha256"]) == 64 for assets in pin["assets"].values() for a in assets)


# --------------------------------------------------- the prepared bundle --

def _bundle(cache: Path, qwen4: Path, vision: bool = True) -> Path:
    """What Strata's --auto-prepare leaves: a bundle whose ple.gguf links the
    second GGUF, and its stamp of the sources."""
    b = cache / "Qwen4-35B-A3B-UD-IQ4_XS"
    b.mkdir(parents=True)
    ple = qwen4.with_name("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
    (b / "ple.gguf").symlink_to(ple)
    mm = qwen4.parent / "mmproj-F16.gguf"
    (b / ".strata-source.json").write_text(json.dumps({
        "schema": 1, "shard1": backends._strata_stamp(qwen4),
        "ple": backends._strata_stamp(ple),
        "mmproj": backends._strata_stamp(mm) if vision else None}))
    return b


def test_a_current_bundle_is_left_alone(tmp_path, qwen4):
    b = _bundle(tmp_path / "cache", qwen4)
    assert not backends.strata_unblock_prepare(qwen4, tmp_path / "cache", vision=True)
    assert (b / "ple.gguf").is_symlink()


@pytest.mark.parametrize("change", ["vision", "gguf", "no-stamp"])
def test_an_out_of_date_bundle_can_be_prepared_again(tmp_path, qwen4, change):
    b = _bundle(tmp_path / "cache", qwen4)
    vision = True
    if change == "vision":
        vision = False
    elif change == "gguf":
        os.utime(qwen4, ns=(1, 1))
    else:
        (b / ".strata-source.json").unlink()
    assert backends.strata_unblock_prepare(qwen4, tmp_path / "cache", vision=vision)
    assert not (b / "ple.gguf").exists() and not (b / "ple.gguf").is_symlink()
    assert qwen4.with_name("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf").is_file()


def test_run_says_it_will_prepare_again(tmp_path, qwen4, run_env):
    _bundle(tmp_path / "prepared", qwen4)
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata",
                                       "--no-vision"])
    assert out.exit_code == 0, out.output
    assert "prepare Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf again" in out.output


def test_ps_shows_the_strata_build(tmp_path):
    server = _release(tmp_path / "rel", build="0385cd90c")
    launch = proc.RunningProcess(name="q", pid=1, port=1, started_at=0, model_path="/m.gguf",
                                 log_file="/dev/null", cmd=["py", str(server)],
                                 backend=backends.STRATA)
    f = cli._build_fields({"backend": backends.STRATA, "pid": 1}, launch)
    assert f["build"] == "0385cd90c" and f["build_on_restart"] is None
    assert cli._build_text({"backend": backends.STRATA, **f}) == "0385cd90c"


def test_a_strata_pin_clones_to_the_ggufs_strata_serves(tmp_path, qwen4):
    abl = write_gguf(tmp_path / "models" / "abl" / "Qwen4-Abl-IQ4_XS-00001-of-00002.gguf",
                     [("a", 1)], arch="qwen4")
    write_gguf(tmp_path / "models" / "gemma" / "gemma-4-12b.gguf", [("a", 1)], arch="gemma4")
    specs = registry.discover_models(tmp_path / "models")
    ok = cli._clonable({"backend": backends.STRATA}, specs)
    assert {x.model_path for x in ok.values()} == {qwen4, abl}
    assert "gemma-4-12b" in cli._clonable({"backend": backends.LLAMA}, specs)


def test_a_gpuq_launch_of_a_strata_pin_is_that_pin():
    """gpuq adds --owner and --gpu-mem to the pin's options; Strata sizes itself."""
    pin = {"name": "aio", "backend": backends.STRATA,
           "args": ["q", "--backend", "strata", "--ctx-size", "81920", "--draft", "/d"]}
    launch = ["q", "--backend", "strata", "--ctx-size", "81920", "--owner", "gpuq-1 worker",
              "--gpu-mem", "0.87", "--draft", "/d"]
    assert cli._pin_of(cli._pin_args(launch, backends.STRATA), [pin]) == "aio"


# ---------------------------------------------------------------- Jetson --

def test_on_a_jetson_the_kv_cache_stays_resident(tmp_path, qwen4, run_env, monkeypatch):
    monkeypatch.setattr(backends, "is_jetson", lambda: True)
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata"])
    assert out.exit_code == 0, out.output
    assert _arg(run_env["cmd"], "--kv-resident") == "0" and "whole KV cache" in out.output
    out = CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata",
                                       "-X", "--kv-resident 8192"])
    assert run_env["cmd"].count("--kv-resident") == 1 and _arg(run_env["cmd"], "--kv-resident") == "8192"


def test_elsewhere_strata_picks_it(tmp_path, qwen4, run_env, monkeypatch):
    monkeypatch.setattr(backends, "is_jetson", lambda: False)
    CliRunner().invoke(cli.cli, ["run", "--ft", str(qwen4), "--backend", "strata"])
    assert "--kv-resident" not in run_env["cmd"]


def test_a_jetson_builds_strata_instead_of_downloading_it(tmp_path, release_pin, monkeypatch):
    monkeypatch.setattr(backends, "is_jetson", lambda: True)
    with pytest.raises(engines.SetupError, match="build-strata-jetson.sh"):
        engines.plan_release("strata")


def test_a_build_of_the_tested_release_counts_as_it(tmp_path, release_pin, monkeypatch):
    links, pin, found = release_pin
    server = _release(tmp_path / "rt", build="b1-sm87")
    found["server"] = str(server)
    st = engines._release_status("strata")
    assert st.state == "ok" and "built here" in st.note
    _release(tmp_path / "rt", build="b2-sm87")
    monkeypatch.setattr(backends, "is_jetson", lambda: True)
    st = engines._release_status("strata")
    assert st.state == "differs" and "build-strata-jetson.sh" in st.note


# ------------------------------------------------- the original Strata --

def _original(root: Path, build: str = "v0.2.49") -> Path:
    """An install scripts/build-strata.sh makes; its server script comes from llmctl."""
    for f in ("strata", "strata-vision", "terminal/serve/server.py", "python/bin/python3"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("")
    (root / "build-info.json").write_text(json.dumps(
        {"flavor": "original", "build_id": build, "engine_version": "0.1.101"}))
    return root / "server" / "strata_server.py"


def _invoke(*args):
    return CliRunner().invoke(cli.cli, list(args))


def test_a_named_build_gets_llmctls_server(tmp_path):
    server = _original(tmp_path / "o")
    r = _invoke("strata", "add", "original", str(tmp_path / "o"))
    assert r.exit_code == 0, r.output
    shipped = Path(original.__file__).read_bytes()
    assert server.read_bytes() == shipped
    server.write_text("# an older llmctl's")
    assert strata_builds.resolve("original") == str(server) and server.read_bytes() == shipped
    jb = _release(tmp_path / "jb")
    assert _invoke("strata", "add", "jetbrains", str(tmp_path / "jb")).exit_code == 0
    strata_builds.resolve("jetbrains")
    assert jb.read_text() == "# server\n"                       # a release keeps its own


@pytest.mark.parametrize("gone", ["strata", "terminal/serve/server.py", "python/bin/python3"])
def test_half_an_install_is_refused(tmp_path, gone):
    _original(tmp_path / "o")
    (tmp_path / "o" / gone).unlink()
    r = _invoke("strata", "add", "original", str(tmp_path / "o"))
    assert r.exit_code == 2 and gone in r.output
    assert _invoke("strata", "add", "x", str(tmp_path)).exit_code == 2
    assert strata_builds.builds() == {}


def test_the_default_build(tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "strata_home", lambda: tmp_path / "home")
    jb = _release(tmp_path / "home" / "zz-junie")
    assert strata_builds.resolve(None) == str(jb)
    o = _original(tmp_path / "home" / "v0.2.49")
    strata_builds.add("original", o.parent.parent)
    assert strata_builds.resolve(None) == str(o)                # the original first
    strata_builds.add("jetbrains", jb.parent.parent)
    assert _invoke("strata", "default", "jetbrains").exit_code == 0
    assert strata_builds.resolve(None) == str(jb)
    out = _invoke("strata").output
    assert "* jetbrains" in out and "  original" in out
    assert _invoke("strata", "default", "nope").exit_code == 2


def test_a_new_jetbrains_release_leaves_the_original_the_default(tmp_path):
    o = _original(tmp_path / "o")
    strata_builds.add("original", tmp_path / "o")
    strata_builds.set_default("original")
    strata_builds.use_release(_release(tmp_path / "jb"))
    assert strata_builds.resolve(None) == str(o) and "jetbrains" in strata_builds.builds()
    assert engines._release_status("strata").state == "ok"


def test_run_on_a_named_build(tmp_path, qwen4, run_env):
    _original(tmp_path / "o")
    strata_builds.add("original", tmp_path / "o")
    r = _invoke("run", "--ft", str(qwen4), "--backend", "strata", "--strata-build", "original", "--port", "8123")
    assert r.exit_code == 0, r.output
    cmd = run_env["cmd"]
    assert cmd[0].startswith(str(tmp_path / "o")) and backends.strata_build(cmd) == "v0.2.49"
    r = _invoke("run", "--ft", str(qwen4), "--backend", "strata", "--strata-build", "nope")
    assert r.exit_code == 2 and "No Strata build 'nope'" in r.output
    ink = write_gguf(tmp_path / "Inkling-2-Mini-UD-Q4_K_XL.gguf", [("a", 1)], arch="inkling2")
    r = _invoke("run", "--ft", str(ink), "--backend", "strata", "--strata-build", "original")
    assert r.exit_code == 2 and "JetBrains" in r.output


def test_the_build_is_only_for_strata(tmp_path, qwen4, run_env):
    r = _invoke("run", "--ft", str(qwen4), "--strata-build", "original")
    assert r.exit_code == 2 and "--strata-build" in r.output


def test_rm_names_the_pins_that_lose_it(tmp_path):
    _original(tmp_path / "o")
    strata_builds.add("original", tmp_path / "o")
    pins.put({"name": "aio", "model": "m", "backend": "strata", "args": ["m", "--strata-build", "original"]})
    r = _invoke("strata", "rm", "original")
    assert r.exit_code == 0 and "aio is pinned to it" in r.output
    assert _invoke("strata", "rm", "original").exit_code == 2


def test_clone_keeps_the_named_build():
    def of(builds):
        out = clone.Adapted()
        clone._strata_build({"strata_build": {"name": "original", "version": "0.1.101 (v0.2.49)"}}, "ws", builds, out)
        return out
    same = of({"original": "0.1.101 (v0.2.49)"})
    assert same.args == ["--strata-build", "original"] and not same.notes and not same.problems
    assert "0.1.102" in of({"original": "0.1.102 (v0.2.50)"}).notes[0]
    assert "llmctl strata add original" in of({"jetbrains": "x"}).problems[0]


# ------------------------------------------ the original's server script --

def _argv(model, *more):
    return ["--model", str(model), "--auto-prepare", "--prepare-dir", "/p", "--preset", "auto", "--alias", "aio",
            "--host", "0.0.0.0", "--port", "8080", "--no-api-key", "--ctx-size", "327680", *more]


def test_llmctls_command_line_is_understood(tmp_path, qwen4):
    """Everything build_strata_cmd can add is the server's, not the engine's."""
    cmd = backends.build_strata_cmd(
        str(_original(tmp_path / "o")), qwen4, name="aio", port=8080, ctx_size=4096, prepare_dir=tmp_path,
        kv_quant="q8_0", n_parallel=2, reasoning=False, vision=False, draft=tmp_path)
    a, extra = original.parse(cmd[4:])
    assert extra == [] and (a.kv_cache, a.parallel, a.reasoning, a.no_vision) == ("q8_0", "2", "off", True)
    off = backends.build_strata_cmd(str(tmp_path / "o/server/strata_server.py"), qwen4, name="aio", port=1,
                                    ctx_size=1, prepare_dir=tmp_path, no_draft=True)
    assert original.parse(off[4:])[0].drafting == "off"


def test_the_engines_options(qwen4):
    def args(*more):
        a, extra = original.parse(_argv(qwen4, *more))
        return extra, original.engine_args(a, extra, Path("/pack"), qwen4, qwen4, Path("/prof"), None)
    extra, got = args("--kv-resident", "16384", "--extra-engine-arg=--conversation-cache-slots", "--extra-engine-arg=16")
    assert extra == ["--kv-resident", "16384", "--conversation-cache-slots", "16"]
    assert _arg(got, "--prefill") == "auto:16384" and _arg(got, "--max-context") == "327680"
    assert _arg(got, "--kv") == "int8" and "--vision" not in got
    extra, got = args("--prefill", "4096", "--vram-reserve-mib", "4900", "--kv-cache", "f16")
    assert "--prefill" not in got and "--vram-reserve-mib" not in got and _arg(got, "--kv") == "fp16"


def test_the_engines_config(tmp_path, qwen4):
    def cfg(draft, vision, *more):
        a, extra = original.parse(_argv(qwen4, *more))
        return original.config(a, extra, [], tmp_path, tmp_path, tmp_path / "pack", qwen4, draft, vision, tmp_path / "l")
    c = cfg(Path("/d.pack"), Path("/mm.gguf"), "--kv-resident", "1")
    assert (c["drafting"], c["draft_model"], c["user_args"]) == ("dflash2", "/d.pack", ["--kv-resident", "1"])
    assert c["vision"]["max_tokens"] == 2048 and c["thinking"] == "on" and c["aliases"] == ["aio"]
    c = cfg(None, None, "--reasoning", "off", "--parallel", "2")
    assert c["drafting"] == "off" and "draft_model" not in c and "vision" not in c
    assert c["thinking"] == "off" and c["parallel"] == 2


def test_the_index_is_made_once_per_gguf(tmp_path, qwen4, monkeypatch):
    runs = []

    def pack(cmd, **kw):
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir()
        (out / "native_experts.txt").write_text("x")
        runs.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
    monkeypatch.setattr(original.subprocess, "run", pack)
    second = qwen4.with_name(qwen4.name.replace("00001-of", "00002-of"))
    first = original.index_gguf(tmp_path, tmp_path / "data", qwen4, second)
    assert original.index_gguf(tmp_path, tmp_path / "data", qwen4, second) == first and runs == [""]
    os.utime(qwen4, ns=(1, 1))                                  # downloaded again
    assert original.index_gguf(tmp_path, tmp_path / "data", qwen4, second) == first and len(runs) == 2
    other = tmp_path / "other" / qwen4.name                     # the same file name elsewhere
    other.parent.mkdir()
    other.write_bytes(b"x")
    assert original.index_gguf(tmp_path, tmp_path / "data", other, second) != first
    assert not list((tmp_path / "data" / "packs").glob("*.tmp"))


def test_a_packed_drafter_is_used_as_it_is(tmp_path):
    f = tmp_path / "d.pack"
    f.write_bytes(b"x")
    assert original.pack_drafter(tmp_path, f) == f


def test_a_one_file_gguf_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="two files"):
        original.main(["--model", str(tmp_path / "Qwen4-x.gguf"), "--prepare-dir", str(tmp_path),
                       "--alias", "a", "--port", "1"])
