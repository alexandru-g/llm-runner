"""Tool schemas llama.cpp can't take as they are (1.34).

llama.cpp (b11804 onwards, still in b12977) builds a tool's parameter grammar
from a top-level ``oneOf``/``anyOf`` alone. It drops the ``properties`` and
``required`` beside it, and when every parameter sits under one of those
alternatives, none is left: the model's call arrives as ``{}``.

Only some of llama.cpp's tool-call parsers lose them: those that write
each argument as its own tag (``<parameter=…>``) and walk the schema's
parameters to build the grammar (``foreach_parameter``). Qwen3-Coder's
format (Qwen3.5/3.8/4, Nemotron Nano 3) is one; Gemma 4, Inkling and the JSON
formats are not. :func:`parser_of` picks the parser from the chat template
the way llama.cpp does (``common_chat_template_detect_params_init``, b12977).

For a model with such a parser, the gateway and the eval runner (which talks
to the engine directly) reshape a schema before the model sees it, unless it
was started with ``run --tool-schemas as-is``. The alternatives become one
object with all their parameters. What every alternative requires stays
required, and the tool's description names the sets the model may give.
Nested combinators are left alone; they work. A schema whose alternatives
aren't plain objects (a ``$ref``, a string) is sent as it is. Every other
model gets every schema as sent.

The client still gets what the model called, so it should check calls
against its full schema. A client can turn the reshaping off for a request
with ``X-Llmctl-Tool-Schemas: as-is``.
"""
from __future__ import annotations

from pathlib import Path

HEADER = "X-Llmctl-Tool-Schemas"
AS_IS = "as-is"
RESHAPE = "reshape"
_COMBINATORS = ("oneOf", "anyOf")


# ---------------------------------------------------------------- parsers --

def _has(src: str, *parts: str) -> bool:
    return all(p in src for p in parts)


# (name, drops parameters, matches): llama.cpp's specialised parsers in its
# own order (b12977); the first match wins.
_PARSERS: list[tuple[str, bool, object]] = [
    ("Apertus 1.5", False, lambda s: _has(s, "You are Apertus 1.5 Omni", "<|inner_prefix|>",
                                          "<|tools_prefix|>")),
    ("Ministral 3", False, lambda s: _has(s, "[SYSTEM_PROMPT]", "[TOOL_CALLS]", "[ARGS]")
     and "[CALL_ID]" not in s),
    ("LLM-jp Harmony", False, lambda s: "chat_format=llm-jp-harmony-v1" in s),
    ("Harmony XML", True, lambda s: _has(s, "<|channel|>", "<|constrain|>xml", "rfl:parameter")),
    ("GPT-OSS", False, lambda s: "<|channel|>" in s),
    ("Muse Spark", True, lambda s: _has(s, "to=commentary", "<|eom|>")),
    ("Muse Glimmer", True, lambda s: _has(s, "<atem:function_calls>", "<|eom|>")),
    ("Olala", False, lambda s: _has(s, "<|channel_start|>", "<toolcalls>")),
    ("Functionary v3.2", False, lambda s: _has(s, ">>>all", ">>>${recipient}")),
    ("Kimi K2", False, lambda s: _has(s, "<|tool_calls_section_begin|>", "<|tool_call_begin|>")),
    ("Kimi K3", False, lambda s: _has(s, "<|open|>", "<|close|>", "<|end_of_msg|>")),
    ("K2 Horizon", True, lambda s: _has(s, "<|ifm|im_start|>", "<ifm|tool_calls>")),
    ("Ling 3", True, lambda s: _has(s, "<role>ASSISTANT</role>", "<arg_key>")),
    ("Cohere2 MoE", False, lambda s: _has(s, "<|START_TEXT|>", "<|START_ACTION|>")),
    ("LFM2", False, lambda s: _has(s, "<|tool_list_start|>", "<|tool_list_end|>")),
    ("LFM2.5", False, lambda s: "List of tools: " in s and "<|tool_list_start|>" not in s),
    ("GigaChat v3", False, lambda s: _has(s, "<|role_sep|>", "<|message_sep|>")
     and "<|function_call|>" not in s),
    ("MiniMax-M3", False, lambda s: _has(s, "]<]minimax[>[", "<tool_call>", "<invoke name=")),
    ("DeepSeek DSML", True, lambda s: (_has(s, "dsml_token", "DSML") and (
        "function_calls" in s or "tool_calls" in s)) or "｜DSML｜ calls>" in s),
    ("Gemma 4", False, lambda s: "'<|tool_call>call:'" in s),
    ("MiniCPM5", True, lambda s: _has(s, "Tool usage guidelines:", '<function name="',
                                      '<param name="')),
    ("TranslateGemma", False, lambda s: _has(s, "[source_lang_code]", "[target_lang_code]")),
    ("Qwen3-Coder", True, lambda s: _has(s, "<tool_call>", "<function=", "<parameter=")
     and "'<tool_call><function=' ~ tool_call.name ~ '>'" not in s),
    ("Inkling", False, lambda s: _has(s, "<|message_user|>", "<|content_image|>")),
]
# No specialised parser: llama.cpp's autoparser reads the template, and gives
# tagged arguments (GLM's <arg_key>, <parameter …>) the same parameter walk.
_TAGGED_ARGS = ("<arg_key>", "<parameter=", "<parameter name=", "<param name=")


def parser_of(template: str) -> tuple[str, bool] | None:
    """``(parser, drops parameters)`` for a chat template, or None for one
    without tool calls llama.cpp would know of."""
    if not template:
        return None
    for name, drops, match in _PARSERS:
        if match(template):
            return name, drops
    if any(t in template for t in _TAGGED_ARGS):
        return "autoparser, tagged arguments", True
    return None


def dropping_parser(template: str) -> str | None:
    """The parser's name when llama.cpp's parser for this template drops
    parameters beside a top-level oneOf/anyOf, else None."""
    found = parser_of(template)
    return found[0] if found and found[1] else None


def _flag(cmd, name: str) -> str | None:
    cmd = list(cmd)
    for i, a in enumerate(cmd[:-1]):
        if a == name:
            return cmd[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def format_of(backend: str, cmd, model_path: str | Path) -> str | None:
    """For a llama.cpp model: the parser that would drop its tool parameters
    (from ``--chat-template-file``/``--chat-template``, else the GGUF's own
    template), or None when it keeps them or isn't llama.cpp."""
    if backend != "llama":
        return None
    path = _flag(cmd or [], "--chat-template-file")
    if path:
        try:
            return dropping_parser(Path(path).read_text(errors="replace"))
        except OSError:
            return None
    inline = _flag(cmd or [], "--chat-template")
    if inline:
        return dropping_parser(inline)
    from llm_runner import labels
    try:
        return labels.template_features(Path(model_path)).get("tool_format")
    except Exception:
        return None


def reshapes(backend: str, cmd, model_path: str | Path, setting: str | None) -> str | None:
    """The parser's name when a running model gets its tool schemas reshaped
    (it drops parameters, and it wasn't started with ``--tool-schemas as-is``)."""
    if setting == AS_IS:
        return None
    return format_of(backend, cmd, model_path)


# ---------------------------------------------------------------- schemas --


def _plain_object(alt) -> bool:
    return isinstance(alt, dict) and "$ref" not in alt and \
        alt.get("type", "object") == "object" and \
        isinstance(alt.get("properties", {}), dict) and \
        not any(k in alt for k in (*_COMBINATORS, "allOf"))


def flatten(schema) -> tuple[dict, str] | None:
    """``(schema, hint)``: one object in place of a top-level oneOf/anyOf, and
    a sentence naming the parameter sets it allowed. None when there is
    nothing to do or it can't be done safely."""
    if not isinstance(schema, dict):
        return None
    found = [k for k in _COMBINATORS if k in schema]
    if len(found) != 1:
        return None
    key = found[0]
    alts = schema[key]
    if not isinstance(alts, list) or not alts or not all(_plain_object(a) for a in alts):
        return None
    props = dict(schema.get("properties") or {})
    for alt in alts:
        for name, sub in (alt.get("properties") or {}).items():
            if name not in props:
                props[name] = sub
            elif props[name] != sub:
                was = props[name]
                have = was["anyOf"] if isinstance(was, dict) and set(was) == {"anyOf"} \
                    else [was]
                if sub not in have:
                    props[name] = {"anyOf": [*have, sub]}
    required = list(schema.get("required") or [])
    common = [n for n in (alts[0].get("required") or [])
              if all(n in (a.get("required") or []) for a in alts[1:])]
    required += [n for n in common if n not in required]
    out = {k: v for k, v in schema.items() if k != key}
    out["type"] = "object"
    out["properties"] = props
    if required:
        out["required"] = required
    else:
        out.pop("required", None)
    sets = []
    for alt in alts:
        names = alt.get("required") or list((alt.get("properties") or {}))
        if names:
            sets.append(", ".join(names))
    word = "exactly one" if key == "oneOf" else "at least one"
    hint = f"Give {word} of these parameter sets: " + "; or ".join(f"({s})" for s in sets) + "." \
        if len(sets) > 1 else ""
    return out, hint


def _with_hint(desc, hint: str):
    if not hint:
        return desc
    return f"{desc.rstrip()} {hint}" if isinstance(desc, str) and desc.strip() else hint


def flatten_tool(tool) -> dict | None:
    """The tool with its parameters reshaped, or None if they need nothing.
    Takes Chat Completions (``function.parameters``), Responses
    (``parameters``) and Anthropic Messages (``input_schema``) tools."""
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function")
    if isinstance(fn, dict):
        done = flatten(fn.get("parameters"))
        if done is None:
            return None
        schema, hint = done
        new_fn = {**fn, "parameters": schema}
        if hint:
            new_fn["description"] = _with_hint(fn.get("description"), hint)
        return {**tool, "function": new_fn}
    for key in ("parameters", "input_schema"):
        if key in tool:
            done = flatten(tool[key])
            if done is None:
                return None
            schema, hint = done
            new = {**tool, key: schema}
            if hint:
                new["description"] = _with_hint(tool.get("description"), hint)
            return new
    return None


def flatten_tools(tools) -> list | None:
    """``tools`` with every schema llama.cpp would empty reshaped, or None
    when none needs it."""
    if not isinstance(tools, list):
        return None
    out, changed = [], False
    for t in tools:
        new = flatten_tool(t)
        changed |= new is not None
        out.append(new if new is not None else t)
    return out if changed else None


def for_llama(payload) -> dict | None:
    """A request body with its tools reshaped, or None if it needs nothing."""
    if not isinstance(payload, dict):
        return None
    tools = flatten_tools(payload.get("tools"))
    return {**payload, "tools": tools} if tools is not None else None
