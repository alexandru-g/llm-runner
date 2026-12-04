"""Tool schemas reshaped for llama.cpp (1.34): a top-level oneOf/anyOf
becomes one object, because llama.cpp's grammar keeps only the alternatives
and the model's call comes back as ``{}``."""
from __future__ import annotations

import copy

import pytest

from llm_runner import speedtest as st
from llm_runner import tool_schemas as ts
from llm_runner.evals import runner

from test_gateway import _call, env  # noqa: F401  (fixture)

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


def test_the_gateway_reshapes_for_its_llama_models(env):  # noqa: F811
    ask = {"model": "glm-ocr", "messages": [], "tools": _chat_tools()}
    status, out = _call(env["port"], "POST", "/v1/chat/completions", ask)
    assert status == 200
    sent = out["body"]["tools"]
    assert "oneOf" not in sent[0]["function"]["parameters"] and out["body"]["model"] == "glm-ocr"
    # A label: each instance its own name, reshaped too.
    status, out = _call(env["port"], "POST", "/v1/chat/completions", {**ask, "model": "glm"})
    assert "oneOf" not in out["body"]["tools"][0]["function"]["parameters"]
    # /m/<model>/... as well.
    status, out = _call(env["port"], "POST", "/m/glm-ocr/v1/chat/completions", ask)
    assert status == 200 and "oneOf" not in out["body"]["tools"][0]["function"]["parameters"]
    # The client can have them as they are.
    for path in ("/v1/chat/completions", "/m/glm-ocr/v1/chat/completions"):
        status, out = _call(env["port"], "POST", path, ask, {ts.HEADER: "as-is"})
        assert out["body"]["tools"] == ask["tools"]


def test_other_engines_get_them_as_sent(env):  # noqa: F811
    ask = {"model": "quyet.decide", "messages": [], "tools": _chat_tools()}
    status, out = _call(env["port"], "POST", "/m/quyet.decide/v1/chat/completions", ask)
    assert status == 200 and out["body"]["tools"] == ask["tools"]


def test_the_eval_runner_sends_them_as_the_gateway_would(monkeypatch):
    sent = []

    def request(t, path, body, timeout):
        sent.append(body)
        raise st.HTTPFail(500, "stop")
    monkeypatch.setattr(st, "_request", request)
    item = {"messages": [], "tools": _chat_tools()}
    for backend in ("llama", "vllm"):
        t = st.Target("m", backend, 1, st.TEXT, False, ())
        with pytest.raises(st.HTTPFail):
            runner.ask(t, "m", item, 64, 10.0)
    assert "oneOf" not in sent[0]["tools"][0]["function"]["parameters"]
    assert sent[1]["tools"] == item["tools"]
