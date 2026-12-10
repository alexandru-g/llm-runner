"""`run --dedicated` (1.20): only the model's own name reaches it; no group,
label, prefix or empty "model" routes to it, and it never takes over for
another copy."""
from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from llm_runner import apply as apply_mod
from llm_runner import chat, cli
from llm_runner import gateway as gw
from llm_runner import process as proc
from llm_runner.cluster import Instance, Unroutable, pick, reachable

from test_apply import _write, host  # noqa: F401  (fixture)


def _inst(id_, node="ws", prio=0, group="gemma", labels=("chat",), dedicated=False):
    return Instance(id=id_, node=node, priority=prio, local=node == "ws",
                    info={"group": group, "labels": list(labels), "status": "ready",
                          "dedicated": dedicated})


BENCH = _inst("gemma-bench", dedicated=True)                    # priority 0, same group
SHARED = _inst("gemma-q4", node="orin", prio=1)


def _ids(*args, **kw):
    return [i.id for i in pick(*args, **kw)]


def test_only_its_own_name_reaches_it():
    pool = [BENCH, SHARED]
    assert _ids(pool, "gemma", "openai") == ["gemma-q4"]           # group
    assert _ids(pool, "chat", "openai") == ["gemma-q4"]            # label
    assert _ids(pool, "gemma-", "openai") == ["gemma-q4"]          # prefix
    assert _ids(pool, None, "openai") == ["gemma-q4"]              # no model: the one shared
    assert _ids(pool, "gemma-bench", "openai") == ["gemma-bench"]  # its id
    with pytest.raises(Unroutable) as e:
        pick([BENCH], "gemma", "openai")
    assert e.value.code == "model_not_found"


def test_a_shared_copy_with_the_same_id_comes_first_unless_pinned():
    ded = _inst("gemma-q4", dedicated=True)
    pool = [ded, SHARED]
    assert [(i.id, i.node) for i in pick(pool, "gemma-q4", "openai")] == [("gemma-q4", "orin")]
    assert [i.node for i in pick(pool, "gemma-q4@ws", "openai")] == ["ws"]
    assert reachable(pool, "gemma-q4", None) == [SHARED]
    assert reachable([ded], "gemma-q4", None) == [ded]


@pytest.fixture
def ran(host):  # noqa: F811
    r = CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--port", "8150",
                                     "--dedicated", "--owner", "A1"])
    assert r.exit_code == 0, r.output
    assert "dedicated" in r.output
    return host


def _run(*args):
    return CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--port", "8150", *args])


def test_run_says_what_to_call_it(host, monkeypatch):  # noqa: F811
    """1.40.3: on 2026-12-10 a client called its dedicated model on ws by the
    plain id, and all its calls went to the copy orin shares."""
    monkeypatch.setattr(cli.config_mod, "gateway_node", lambda: "ws")
    monkeypatch.setattr(cli, "_shared_elsewhere", lambda name: [])
    r = _run("--dedicated")
    assert "Call it: qwen3-v1@ws" in r.output and "warning" not in r.output
    [row] = json.loads(CliRunner().invoke(cli.cli, ["ps", "--json"]).stdout)["models"]
    assert row["call_as"] == "qwen3-v1@ws"


def test_run_warns_when_the_plain_name_goes_elsewhere(host, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cli.config_mod, "gateway_node", lambda: "ws")
    monkeypatch.setattr(cli, "_shared_elsewhere", lambda name: ["orin"])
    r = _run("--dedicated")
    assert 'orin shares a model named qwen3-v1 too: calls to plain "qwen3-v1" go there' in r.output


def test_a_shared_model_is_called_by_its_id(host):  # noqa: F811
    assert "Call it" not in _run().output
    [row] = json.loads(CliRunner().invoke(cli.cli, ["ps", "--json"]).stdout)["models"]
    assert row["call_as"] == "qwen3-v1"


def test_shared_elsewhere_reads_the_gateway(monkeypatch):
    import io
    from types import SimpleNamespace
    nodes = [{"node": "ws", "dedicated": True}, {"node": "orin", "dedicated": False}]
    data = {"data": [{"id": "gemma-q4", "llmctl": {"nodes": nodes}},
                     {"id": "other", "llmctl": {"nodes": [{"node": "lab"}]}}]}
    monkeypatch.setattr(proc, "list_running",
                        lambda: [SimpleNamespace(backend=cli.GATEWAY, port=9000)])
    monkeypatch.setattr(cli.urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps(data).encode()))
    assert cli._shared_elsewhere("gemma-q4") == ["orin"]
    assert cli._shared_elsewhere("nope") == []


def test_kept_in_the_records_and_on_restart(ran):
    [rec] = proc.list_running()
    spec = proc.autostart_find("qwen3-v1")
    assert rec.dedicated and spec.dedicated and "--dedicated" in spec.run_cmd()
    raw = json.loads(proc.STATE_FILE.read_text())
    assert raw[0]["dedicated"] is True


def test_written_only_when_set(host):  # noqa: F811
    assert CliRunner().invoke(cli.cli, ["run", "qwen3-v1", "--no-menu", "--port",
                                        "8151"]).exit_code == 0
    assert "dedicated" not in json.loads(proc.STATE_FILE.read_text())[0]
    assert "dedicated" not in json.loads(proc.AUTOSTART_FILE.read_text())[0]


def test_ps_shows_it(ran):
    r = CliRunner()
    head, _, row = r.invoke(cli.cli, ["ps"]).output.splitlines()[:3]
    assert head.split()[-3:] == ["GROUPS", "LABELS", "BUILD"]
    assert row.split()[-3] == "dedicated"
    [m] = json.loads(r.invoke(cli.cli, ["ps", "--json"]).stdout)["models"]
    assert m["dedicated"] is True


def test_the_gateway_reports_it_and_keeps_it_out_of_groups(ran):
    models = gw.LocalModels(proc.STATE_FILE)
    [m] = models.models()
    assert m.dedicated and models.describe(m)["llmctl"]["dedicated"] is True


def test_group_entries_leave_dedicated_copies_out():
    g = gw.Gateway.__new__(gw.Gateway)
    g.instances = lambda local_only=False: [BENCH, SHARED, _inst("gemma-q8", node="orin",
                                                                 prio=1)]
    entries = {e["id"]: e for e in gw.Gateway.model_list(g)}
    assert entries["gemma"]["llmctl"]["members"] == ["gemma-q4", "gemma-q8"]
    assert entries["gemma-bench"]["llmctl"]["dedicated"] is True


def test_chat_skips_dedicated_for_groups_and_labels():
    def entry(id_, dedicated):
        return {"id": id_, "llmctl": {"group": "gemma", "labels": ["chat"], "status": "ready",
                                      "local": True, "node": "ws", "api": "openai",
                                      "dedicated": dedicated,
                                      "nodes": [{"node": "ws", "status": "ready"}]}}
    entries = [entry("gemma-bench", True), entry("gemma-q4", False)]
    assert chat.resolve(entries, "gemma").ref == "gemma"
    assert chat.resolve(entries, "gemma").id == "gemma-q4"
    assert chat.resolve(entries, "chat").id == "gemma-q4"
    assert chat.resolve(entries, "gemma-bench").id == "gemma-bench"


def test_serving_files_take_it(tmp_path):
    [e] = apply_mod.load([_write(tmp_path, "a.yaml", "models:\n  q:\n    model: m\n"
                                                     "    port: 1\n    dedicated: true\n")])
    assert "--dedicated" in e.run_argv("m")
