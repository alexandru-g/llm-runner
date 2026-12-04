"""Tool schemas llama.cpp can't take as they are (1.34).

llama.cpp (b11804 onwards, still in b12977) builds a tool's parameter grammar
from a top-level ``oneOf``/``anyOf`` alone. It drops the ``properties`` and
``required`` beside it, and when every parameter sits under one of those
alternatives, none is left: the model's call arrives as ``{}``.

So the gateway, and the eval runner, which talks to the engine directly,
reshape such a schema before a llama.cpp model sees it. The alternatives
become one object with all their parameters. What every alternative requires
stays required, and the tool's description names the sets the model may give.
Nested combinators are left alone; they work. A schema whose alternatives
aren't plain objects (a ``$ref``, a string) is sent as it is.

The client still gets what the model called, so it should check calls
against its full schema. A client can turn the reshaping off with
``X-Llmctl-Tool-Schemas: as-is``.
"""
from __future__ import annotations

HEADER = "X-Llmctl-Tool-Schemas"
AS_IS = "as-is"
_COMBINATORS = ("oneOf", "anyOf")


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
