"""Tool schemas reshaped for llama.cpp (1.34): a top-level oneOf/anyOf
becomes one object, because llama.cpp's grammar keeps only the alternatives
and the model's call comes back as ``{}``."""
from __future__ import annotations

import copy
import json

import pytest
from click.testing import CliRunner

from llm_runner import backends, cli, labels, launch, registry
from llm_runner import process as proc
from llm_runner import speedtest as st
from llm_runner import tool_schemas as ts
from llm_runner.evals import runner
from llm_runner.registry import ModelSpec

from test_apply import host  # noqa: F401  (fixture)
from test_gateway import _call, env  # noqa: F401  (fixture)
from test_split_engram import write_gguf

# Cut-down chat templates with the markers llama.cpp picks its parser by.
QWEN = ("{% for tool in tools %}{{ tool | tojson }}{% endfor %}<tool_call>\n"
        "<function={{ name }}>\n<parameter={{ k }}>\n{{ v }}\n</parameter>\n</function>")
GEMMA = "{{ '<|tool_call>call:' }}{{ name }}{{ args | tojson }}"
INKLING = "<|message_user|>{{ text }}<|content_image|>"
GLM = "<tool_call>{{ name }}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>"
HERMES = "<tool_call>\n{\"name\": {{ name }}, \"arguments\": {{ args | tojson }}}\n</tool_call>"
GPT_OSS_MUSE = "<|channel|>commentary to=commentary <|eom|>"

ANOMALIES = {
    "name": "detect_anomalies",
    "description": "Unusual values in a series.",
    "parameters": {
        "oneOf": [
            {"type": "object",
             "properties": {"run_id": {"type": "string"}, "measure": {"type": "string"},
                            "sensitivity": {"type": "string", "enum": ["low", "high"]}},
             "required": ["run_id", "measure"]},
            {"type": "object",
             "properties": {"series": {"type": "array", "items": {"type": "number"}},
                            "sensitivity": {"type": "string", "enum": ["low", "high"]}},
             "required": ["series"]},
        ]}}
PLAIN = {"name": "now", "description": "The time.",
         "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}


def _chat_tools():
    return [{"type": "function", "function": copy.deepcopy(f)} for f in (ANOMALIES, PLAIN)]


def test_a_top_level_one_of_becomes_one_object():
    schema, hint = ts.flatten(ANOMALIES["parameters"])
    assert "oneOf" not in schema and schema["type"] == "object"
    assert list(schema["properties"]) == ["run_id", "measure", "sensitivity", "series"]
    assert "required" not in schema                  # nothing all of them require
    assert hint == "Give exactly one of these parameter sets: (run_id, measure); or (series)."


def test_what_every_alternative_needs_stays_required():
    schema, hint = ts.flatten({
        "type": "object", "properties": {"plate": {"type": "string"}}, "required": ["plate"],
        "anyOf": [{"properties": {"zone": {"type": "string"}}, "required": ["when", "zone"]},
                  {"properties": {"zone": {"type": "integer"}, "when": {"type": "string"}},
                   "required": ["when"]}],
        "additionalProperties": False})
    assert schema["required"] == ["plate", "when"]
    assert schema["properties"]["zone"] == {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert schema["additionalProperties"] is False
    assert hint.startswith("Give at least one of")


@pytest.mark.parametrize("schema", [
    {"type": "object", "properties": {"a": {"type": "string"}}},          # nothing to do
    {"oneOf": [{"$ref": "#/$defs/x"}, {"type": "object"}]},              # can't see inside
    {"anyOf": [{"type": "string"}, {"type": "object"}]},                 # not an object
    {"oneOf": [{"type": "object"}], "anyOf": [{"type": "object"}]},      # both: unclear
    {"properties": {"p": {"anyOf": [{"type": "string"}, {"type": "null"}]}}},  # nested: fine
])
def test_schemas_left_as_they_are(schema):
    assert ts.flatten(schema) is None


def test_every_tool_shape():
    chat = ts.flatten_tools(_chat_tools())
    assert "oneOf" not in chat[0]["function"]["parameters"]
    assert chat[0]["function"]["description"].startswith("Unusual values in a series. Give")
    assert chat[1]["function"] == PLAIN
    responses = ts.flatten_tools([{"type": "function", **ANOMALIES}])
    assert "oneOf" not in responses[0]["parameters"]
    anthropic = ts.flatten_tools([{"name": "x", "input_schema": ANOMALIES["parameters"]}])
    assert "oneOf" not in anthropic[0]["input_schema"] and \
        anthropic[0]["description"].startswith("Give exactly one")
    assert ts.flatten_tools([{"type": "function", "function": PLAIN}]) is None
    assert ts.for_llama({"messages": []}) is None


def _templates(running, tmp_path, **by_model):
    """Give the fake models chat templates (``--chat-template-file``), and
    optionally ``tool_schemas`` settings: ``name=(template, setting)``."""
    records = json.loads(running["state"].read_text())
    for r in records:
        if r["name"] in by_model:
            template, setting = by_model[r["name"]]
            f = tmp_path / f"{r['name']}.jinja"
            f.write_text(template)
            r["cmd"] = [*r["cmd"], "--chat-template-file", str(f)]
            if setting:
                r["tool_schemas"] = setting
    running["state"].write_text(json.dumps(records))


def _reshaped(out) -> bool:
    return "oneOf" not in out["body"]["tools"][0]["function"]["parameters"]


def test_the_gateway_reshapes_where_the_parser_needs_it(env, tmp_path):  # noqa: F811
    _templates(env, tmp_path, **{"glm-ocr": (QWEN, None), "gemma-4-26b-q4": (GEMMA, None)})
    status, out = _call(env["port"], "GET", "/v1/models")
    by_id = {m["id"]: m["llmctl"] for m in out["data"]}
    assert by_id["glm-ocr"]["tool_schemas"] == {"parser": "Qwen3-Coder", "reshaped": True}
    assert by_id["gemma-4-26b-q4"]["tool_schemas"] is None

    ask = {"model": "glm-ocr", "messages": [], "tools": _chat_tools()}
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask)
    assert status == 200 and _reshaped(out) and out["body"]["model"] == "glm-ocr"
    # A label: each instance its own name, reshaped too.
    status, out = _call(env["port"], "POST", "/v1/chat/completions", {**ask, "model": "glm"})
    assert _reshaped(out)
    # /m/<model>/... as well.
    status, out = _call(env["port"], "POST", "/m/glm-ocr/v1/chat/completions", ask)
    assert status == 200 and _reshaped(out)
    # The client can have them as they are.
    for path in ("/v1/chat/completions", "/m/glm-ocr/v1/chat/completions"):
        status, out = _call(env["port"], "POST", path, ask, {ts.HEADER: "as-is"})
        assert out["body"]["tools"] == ask["tools"]
    # Gemma's parser keeps them: as sent.
    for path in ("/v1/chat/completions", "/m/gemma-4-26b-q4/v1/chat/completions"):
        status, out = _call(env["port"], "POST", path, {**ask, "model": "gemma-4-26b-q4"})
        assert status == 200 and out["body"]["tools"] == ask["tools"]


def test_a_model_started_as_is_gets_them_as_sent(env, tmp_path):  # noqa: F811
    _templates(env, tmp_path, **{"glm-ocr": (QWEN, "as-is")})
    status, out = _call(env["port"], "GET", "/v1/models/glm-ocr")
    assert out["llmctl"]["tool_schemas"] == {"parser": "Qwen3-Coder", "reshaped": False}
    ask = {"model": "glm-ocr", "messages": [], "tools": _chat_tools()}
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask)
    assert out["body"]["tools"] == ask["tools"]


def test_other_engines_get_them_as_sent(env):  # noqa: F811
    ask = {"model": "quyet.decide", "messages": [], "tools": _chat_tools()}
    status, out = _call(env["port"], "POST", "/m/quyet.decide/v1/chat/completions", ask)
    assert status == 200 and out["body"]["tools"] == ask["tools"]


def test_the_eval_runner_sends_them_as_the_gateway_would(monkeypatch, tmp_path):
    sent = []

    def request(t, path, body, timeout):
        sent.append(body)
        raise st.HTTPFail(500, "stop")
    monkeypatch.setattr(st, "_request", request)
    item = {"messages": [], "tools": _chat_tools()}
    t = st.Target("m", "llama", 1, st.TEXT, False, ())
    for reshape in (True, False):
        with pytest.raises(st.HTTPFail):
            runner.ask(t, "m", item, 64, 10.0, reshape=reshape)
    assert "oneOf" not in sent[0]["tools"][0]["function"]["parameters"]
    assert sent[1]["tools"] == item["tools"]
    # What decides it for a run: the model's parser and its setting.
    f = tmp_path / "t.jinja"
    f.write_text(QWEN)
    cmd = ["llama-server", "--chat-template-file", str(f)]
    assert ts.reshapes("llama", cmd, "/m/x.gguf", None) == "Qwen3-Coder"
    assert ts.reshapes("llama", cmd, "/m/x.gguf", "as-is") is None
    assert ts.reshapes("vllm", cmd, "/m/x", None) is None


# ---------------------------------------------------------------- parsers --

@pytest.mark.parametrize("template, parser", [
    (QWEN, ("Qwen3-Coder", True)),
    (GLM, ("autoparser, tagged arguments", True)),
    (GEMMA, ("Gemma 4", False)),
    (INKLING, ("Inkling", False)),
    (GPT_OSS_MUSE, ("GPT-OSS", False)),       # llama.cpp checks GPT-OSS first
    (HERMES, None),
    ("", None),
])
def test_the_parser_llama_cpp_would_pick(template, parser):
    assert ts.parser_of(template) == parser
    assert ts.dropping_parser(template) == (parser[0] if parser and parser[1] else None)


def test_the_gguf_template_decides(tmp_path, monkeypatch):
    monkeypatch.setattr(proc, "STATE_DIR", tmp_path / "state")
    qwen = write_gguf(tmp_path / "q.gguf", [("token_embd.weight", 1)], template=QWEN)
    gemma = write_gguf(tmp_path / "g.gguf", [("token_embd.weight", 1)], template=GEMMA)
    assert ts.format_of("llama", ["llama-server"], qwen) == "Qwen3-Coder"
    assert ts.format_of("llama", ["llama-server"], gemma) is None
    # --chat-template-file wins over the GGUF's own.
    f = tmp_path / "g.jinja"
    f.write_text(GEMMA)
    assert ts.format_of("llama", ["llama-server", "--chat-template-file", str(f)], qwen) is None
    # A cache from before 1.35 has no tool_format: worked out again.
    labels._template_cache.clear()
    cache = proc.STATE_DIR / labels.CACHE
    disk = json.loads(cache.read_text())
    disk[str(qwen)].pop("tool_format")
    cache.write_text(json.dumps(disk))
    assert labels.template_features(qwen)["tool_format"] == "Qwen3-Coder"


# -------------------------------------------------------- run, menu, state --

@pytest.fixture
def models(host, monkeypatch):  # noqa: F811
    write_gguf(registry.MODELS_DIR / "toy-qwen" / "toy-qwen-Q4.gguf",
               [("token_embd.weight", 10)], template=QWEN)
    write_gguf(registry.MODELS_DIR / "toy-gemma" / "toy-gemma-Q4.gguf",
               [("token_embd.weight", 10)], template=GEMMA)
    monkeypatch.setattr(backends, "find_llama_server", lambda: "/usr/bin/llama-server")
    monkeypatch.setattr(cli, "_require_backend", lambda backend: "/usr/bin/llama-server")
    return host


def _run(model, *args):
    return CliRunner().invoke(cli.cli, ["run", model, "--no-menu", "--port", "8150",
                                        "--ctx-size", "4096", "--n-parallel", "1",
                                        "--force", *args])


def test_run_switch_only_where_it_applies(models):
    r = _run("toy-gemma-q4", "--tool-schemas", "as-is", "--estimate")
    assert r.exit_code == 2 and "template keeps them" in r.output
    r = _run("toy-qwen-q4", "--tool-schemas", "as-is")
    assert r.exit_code == 0, r.output
    assert "Tool schemas: as sent (--tool-schemas as-is)" in r.output
    rec = json.loads(proc.STATE_FILE.read_text())[0]
    assert rec["tool_schemas"] == "as-is"
    spec = proc.autostart_list()[0]
    assert spec.tool_schemas == "as-is" and "--tool-schemas" in spec.run_args


def test_run_says_when_it_reshapes(models):
    r = _run("toy-qwen-q4")
    assert r.exit_code == 0, r.output
    assert "is reshaped into one object for llama.cpp's Qwen3-Coder parser" in r.output
    assert "tool_schemas" not in json.loads(proc.STATE_FILE.read_text())[0]
    r = _run("toy-gemma-q4", "--port", "8151")
    assert "Tool schemas" not in r.output


def test_the_menu_row_only_where_it_applies(models):
    row = next(s for s in launch.SETTINGS if s.param == "tool_schemas")
    qwen = launch.Target(ModelSpec("toy-qwen-q4", registry.MODELS_DIR / "toy-qwen" /
                                   "toy-qwen-Q4.gguf", None, 0), "llama")
    gemma = launch.Target(ModelSpec("toy-gemma-q4", registry.MODELS_DIR / "toy-gemma" /
                                    "toy-gemma-Q4.gguf", None, 0), "llama")
    assert row.applies(qwen) and not row.applies(gemma)
    assert [v for v, _ in row.values(qwen)] == [None, "as-is"]
    assert "Qwen3-Coder" in row.values(qwen)[0][1]
    assert "tool_schemas" in launch.KEEP
