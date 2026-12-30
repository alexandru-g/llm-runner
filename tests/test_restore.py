"""`llmctl restore`: the order models come back in at boot."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from llm_runner import cli
from llm_runner import process as proc
from llm_runner.process import LaunchSpec


def _spec(name, backend, port, **kw):
    return LaunchSpec(name=name, cmd=["x"], port=port, model_path="", backend=backend, **kw)


@pytest.fixture
def boot(monkeypatch):
    """What happens, in order, when ``specs`` are restored."""
    b = SimpleNamespace(log=[], live=[], specs=[], fail=set())

    def start(*, name, port, **kw):
        if name in b.fail:
            raise OSError("no such file")
        b.log.append(name)
        b.live.append(SimpleNamespace(name=name, pid=1, port=port))
        return b.live[-1]
    monkeypatch.setattr(proc, "start", start)
    monkeypatch.setattr(proc, "_load_autostart", lambda: list(b.specs))
    monkeypatch.setattr(proc, "list_running", lambda: list(b.live))
    monkeypatch.setattr(proc, "port_in_use", lambda port: False)
    b.wait = lambda rec: b.log.append(f"wait {rec.name}")
    return b


QWEN, DOC = _spec("qwen", "strata", 8080), _spec("docling", "llama", 8081)
OCR, GW = _spec("docling.ocr", "ocr", 8090), _spec("gateway", "gateway", 9000)


def test_strata_loads_before_the_others_start(boot):
    boot.specs = [DOC, OCR, QWEN, GW]
    out = proc.restore(wait=boot.wait)
    assert boot.log == ["gateway", "qwen", "wait qwen", "docling", "docling.ocr"]
    assert all(s.startswith("started") for _, s in out) and len(out) == 4


def test_it_waits_only_for_a_model_that_would_share_the_memory(boot):
    boot.specs = [GW, QWEN, OCR, _spec("off", "llama", 8082, paused=True)]
    proc.restore(wait=boot.wait)
    assert boot.log == ["gateway", "qwen", "docling.ocr"]


def test_no_strata_keeps_the_order_and_never_waits(boot):
    boot.specs = [_spec("b", "llama", 1), _spec("a", "vllm", 2), GW]
    proc.restore(wait=boot.wait)
    assert boot.log == ["gateway", "b", "a"]


def test_a_strata_that_fails_to_start_holds_nothing_up(boot):
    boot.specs, boot.fail = [QWEN, DOC], {"qwen"}
    out = {s.name: status for s, status in proc.restore(wait=boot.wait)}
    assert boot.log == ["docling"] and out["qwen"].startswith("error")


def test_a_model_started_by_a_set_meanwhile_is_left_alone(boot):
    boot.specs = [QWEN, DOC]

    def wait(rec):
        boot.live.append(SimpleNamespace(name="docling", pid=2, port=8081))
    out = {s.name: status for s, status in proc.restore(wait=wait)}
    assert boot.log == ["qwen"] and out["docling"] == "already running"


def test_the_command_waits_for_health(boot, monkeypatch):
    boot.specs = [DOC, QWEN]
    monkeypatch.setattr(cli.backends, "find", lambda b: "/bin/true")
    monkeypatch.setattr(cli, "_wait_healthy",
                        lambda rec, timeout: boot.log.append((rec.name, timeout)))
    monkeypatch.setattr(cli, "_models_running", lambda: False)
    r = CliRunner().invoke(cli.cli, ["restore"])
    assert r.exit_code == 0, r.output
    assert boot.log == ["qwen", ("qwen", cli._RESTORE_WAIT), "docling"]
