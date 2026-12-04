"""Code-only checks of one answer: ``check(item, reply) -> (passed, reason)``.

``reply`` is the assistant message: ``{"content": str, "tool_calls": [...]}``.
Reasoning (``reasoning_content``, or a ``<think>`` block left in the content)
is never graded: only what the model answered.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from llm_runner.evals import ifeval

_THINK = re.compile(r"<think>.*?</think>|<\|channel\|>.*?<\|message\|>", re.S)


def answer_text(reply: dict) -> str:
    text = reply.get("content") or ""
    if isinstance(text, list):          # content parts
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    text = _THINK.sub("", text)
    if "</think>" in text:              # an opening tag the template added itself
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


# ---------------------------------------------------------------- choice --

def choice(reply: dict, answer: str, letters: str, **_) -> tuple[bool, str]:
    text = answer_text(reply)
    m = re.findall(rf"answer\s*(?:is)?\s*[:：]?\s*\(?\**\s*([{letters}])\b", text, re.I)
    if not m:
        m = re.findall(rf"(?:^|[\s(*])([{letters}])(?:[).:*]|$)", text.strip()[-40:])
    if not m:
        return False, "no answer letter"
    got = m[-1].upper()
    return (True, "") if got == answer else (False, f"answered {got}, expected {answer}")


# ---------------------------------------------------------------- number --

_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def _to_number(s: str) -> float | None:
    try:
        return float(s.replace("$", "").replace(",", ""))
    except ValueError:
        return None


def number(reply: dict, answer: str, **_) -> tuple[bool, str]:
    text = answer_text(reply)
    tail = re.split(r"answer\s*[:：]", text, flags=re.I)
    found = _NUM.findall(tail[-1] if len(tail) > 1 else text)
    if not found:
        return False, "no number"
    pick = found[0] if len(tail) > 1 else found[-1]
    got, want = _to_number(pick), _to_number(answer)
    if got is None or want is None:
        return False, f"unreadable number {pick!r}"
    return (True, "") if abs(got - want) < 1e-6 else (False, f"answered {pick}, expected {answer}")


# ---------------------------------------------------------------- python --

SANDBOX_TIMEOUT = 15.0


def sandbox() -> list[str] | None:
    """A prefix that runs a command with no network (a new user and network
    namespace, no root needed), or None when this host can't make one."""
    if not shutil.which("unshare"):
        return None
    try:
        r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return ["unshare", "-rn"] if r.returncode == 0 else None


def _code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    return text


def _limits() -> None:                  # runs in the child, before exec
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 24, 1 << 24))
    os.setsid()


def python(reply: dict, prompt: str, test: str, entry_point: str,
           box: list[str] | None = None, **_) -> tuple[bool, str]:
    if box is None:
        return False, "no sandbox on this host"
    code = _code(answer_text(reply))
    if not re.search(rf"def\s+{re.escape(entry_point)}\s*\(", code):
        code = prompt + code            # only the body came back
    else:
        # Keep the prompt's imports and helpers the answer may rely on.
        head = prompt.split(f"def {entry_point}", 1)[0]
        code = head + "\n" + code
    program = f"{code}\n\n{test}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="llmctl-eval-") as d:
        path = os.path.join(d, "solution.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([*box, sys.executable, "-I", path], cwd=d, capture_output=True,
                               timeout=SANDBOX_TIMEOUT, preexec_fn=_limits,
                               env={"PATH": "/usr/bin:/bin", "HOME": d})
        except subprocess.TimeoutExpired:
            return False, "tests timed out"
    if r.returncode == 0:
        return True, ""
    err = (r.stderr.decode(errors="replace").strip().splitlines() or ["failed"])[-1]
    return False, err[:200]


# ----------------------------------------------------------------- tools --

def _norm(v: Any) -> Any:
    """BFCL's comparison: strings case- and punctuation-insensitive, ints and
    floats alike, lists in order, dicts by key."""
    if isinstance(v, str):
        return re.sub(r"[ ,./\-_*^]", "", v).lower()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _args_match(got: dict, want: dict) -> str | None:
    for param, ok_values in want.items():
        if param not in got:
            if "" not in ok_values:
                return f"missing {param}"
            continue
        if not any(_norm(got[param]) == _norm(v) for v in ok_values if v != ""):
            return f"{param}={json.dumps(got[param])[:60]}"
    extra = set(got) - set(want)
    return f"unexpected {', '.join(sorted(extra))}" if extra else None


def _calls(reply: dict) -> list[tuple[str, dict | None]]:
    out = []
    for tc in reply.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = None
        out.append((fn.get("name") or "", args if isinstance(args, dict) else None))
    return out


def tool_calls(reply: dict, calls: list[dict], **_) -> tuple[bool, str]:
    got = _calls(reply)
    if not got:
        return False, "no tool call"
    if len(got) != len(calls):
        return False, f"{len(got)} calls, expected {len(calls)}"
    for want in calls:
        match = None
        for name, args in got:
            if name != want["name"]:
                continue
            if args is None:
                return False, f"{name}: arguments aren't a JSON object"
            match = _args_match(args, want["args"])
            if match is None:
                break
        else:
            names = ", ".join(n for n, _ in got)
            return False, (f"{want['name']}: {match}" if match
                           else f"called {names}, expected {want['name']}")
    return True, ""


def no_tool_call(reply: dict, **_) -> tuple[bool, str]:
    got = _calls(reply)
    return (True, "") if not got else (False, f"called {got[0][0]}")


# ------------------------------------------------------------------ json --

def _json_of(text: str) -> Any:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


_TYPES = {"object": dict, "array": list, "string": str, "integer": int,
          "number": (int, float), "boolean": bool}


def schema_errors(value: Any, schema: dict, path: str = "$") -> list[str]:
    """The checks a schema's ``type``, ``required``, ``properties``, ``items``
    and ``enum`` make; enough for the shipped and project suites."""
    errs = []
    t = schema.get("type")
    if t:
        ok = isinstance(value, _TYPES.get(t, object))
        if t in ("integer", "number") and isinstance(value, bool):
            ok = False
        if not ok:
            return [f"{path} is not {t}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path} not in enum")
    if isinstance(value, dict):
        errs += [f"{path}.{k} missing" for k in schema.get("required", []) if k not in value]
        for k, sub in (schema.get("properties") or {}).items():
            if k in value:
                errs += schema_errors(value[k], sub, f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for n, x in enumerate(value):
            errs += schema_errors(x, schema["items"], f"{path}[{n}]")
    return errs


def _same(got: Any, want: Any) -> bool:
    if isinstance(want, str):
        return isinstance(got, str) and got.strip().lower() == want.strip().lower()
    if isinstance(want, bool) or want is None:
        return got == want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and not isinstance(got, bool) \
            and abs(got - want) <= 0.011
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return False
        if all(isinstance(x, str) for x in want):           # a set of names
            return sorted(str(x).strip().lower() for x in got) == \
                sorted(x.strip().lower() for x in want)
        return all(_same(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):
        return isinstance(got, dict) and all(_same(got.get(k), v) for k, v in want.items())
    return got == want


def json_answer(reply: dict, schema: dict, expect: dict | None = None, **_) -> tuple[bool, str]:
    try:
        value = _json_of(answer_text(reply))
    except ValueError:
        return False, "not JSON"
    errs = schema_errors(value, schema)
    if errs:
        return False, errs[0]
    for k, want in (expect or {}).items():
        if not _same(value.get(k) if isinstance(value, dict) else None, want):
            return False, f"{k}={json.dumps(value.get(k))[:60]}"
    return True, ""


# ------------------------------------------------------------ text rules --

def text(reply: dict, contains: list[str] = (), not_contains: list[str] = (),
         regex: str | None = None, not_regex: str | None = None, **_) -> tuple[bool, str]:
    """For project suites: substrings (case-insensitive) and regexes."""
    t = answer_text(reply)
    for s in contains:
        if s.lower() not in t.lower():
            return False, f"missing {s!r}"
    for s in not_contains:
        if s.lower() in t.lower():
            return False, f"contains {s!r}"
    if regex and not re.search(regex, t, re.I | re.S):
        return False, "doesn't match"
    if not_regex and re.search(not_regex, t, re.I | re.S):
        return False, "matches what it mustn't"
    return True, ""


def ifeval_check(reply: dict, instructions: list[str], kwargs: list[dict], **_) -> tuple[bool, str]:
    return ifeval.check(answer_text(reply), instructions, kwargs)


# ------------------------------------------------------- project suites --
# One vocabulary for the project suites (YAML, no "kind"): every key given
# must hold.
#   call:     {name: regex, args: {arg: regex}, not_args: {arg: regex}, schema: {...}}
#             the reply's first tool call. A string argument is matched as is, any
#             other value as compact JSON (a list of strings: '["a","b"]').
#   no_call:  true, the reply makes no tool call
#   not_call: {name: regex, args: {arg: regex}}, no call matches it
#   answer:   {regex: [..], not_regex: [..], contains: [..], not_contains: [..]},
#             on the reply's text (regexes ignore case)
#   any_of:   [check, ...], one of them holds

def _value_text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _arg_regexes(args: dict | None, pats: dict) -> str | None:
    for k, pat in pats.items():
        if args is None or k not in args:
            return f"no {k}"
        if not re.search(pat, _value_text(args[k]), re.S):
            return f"{k}={_value_text(args[k])[:60]}"
    return None


def _as_list(x) -> list:
    return [] if x is None else x if isinstance(x, list) else [x]


def agent(reply: dict, spec: dict) -> tuple[bool, str]:
    if "any_of" in spec:
        why = []
        for sub in spec["any_of"]:
            ok, w = agent(reply, sub)
            if ok:
                return True, ""
            why.append(w)
        return False, " / ".join(why)[:200]
    calls = _calls(reply)
    if spec.get("no_call") and calls:
        return False, f"called {calls[0][0]}"
    if "call" in spec:
        want = spec["call"]
        if not calls:
            return False, "no tool call" + (" (printed as text?)" if re.search(
                r'"name"\s*:|<tool_call>|```json', answer_text(reply)) else "")
        name, args = calls[0]
        if want.get("name") and not re.search(want["name"], name):
            return False, f"called {name}"
        if args is None:
            return False, f"{name}: arguments aren't a JSON object"
        if (bad := _arg_regexes(args, want.get("args") or {})) is not None:
            return False, f"{name}: {bad}"
        for k, pat in (want.get("not_args") or {}).items():
            if k in args and re.search(pat, _value_text(args[k]), re.S):
                return False, f"{name}: {k} has what it mustn't"
        if want.get("schema") and (errs := schema_errors(args, want["schema"])):
            return False, f"{name}: {errs[0]}"
    if "not_call" in spec:
        nc = spec["not_call"]
        for name, args in calls:
            if re.search(nc.get("name", ""), name) and \
                    _arg_regexes(args, nc.get("args") or {}) is None:
                return False, f"called {name} as it mustn't"
    if "answer" in spec:
        a = spec["answer"]
        t = answer_text(reply)
        for pat in _as_list(a.get("regex")):
            if not re.search(pat, t, re.I | re.S):
                return False, f"answer lacks /{pat[:40]}/"
        for pat in _as_list(a.get("not_regex")):
            if re.search(pat, t, re.I | re.S):
                return False, f"answer has /{pat[:40]}/"
        for s in _as_list(a.get("contains")):
            if s.lower() not in t.lower():
                return False, f"answer lacks {s!r}"
        for s in _as_list(a.get("not_contains")):
            if s.lower() in t.lower():
                return False, f"answer has {s!r}"
    return True, ""


CHECKS = {"choice": choice, "number": number, "python": python, "tool_calls": tool_calls,
          "no_tool_call": no_tool_call, "json": json_answer, "text": text,
          "ifeval": ifeval_check}


def check(item: dict, reply: dict, box: list[str] | None = None) -> tuple[bool, str]:
    spec = dict(item["check"])
    if "kind" not in spec:
        try:
            return agent(reply, spec)
        except (re.error, KeyError, TypeError, ValueError) as e:
            return False, f"check failed: {e}"
    kind = spec.pop("kind")
    fn = CHECKS.get(kind)
    if fn is None:
        return False, f"unknown check {kind}"
    try:
        return fn(reply, box=box, **spec)
    except (KeyError, TypeError, ValueError) as e:
        return False, f"check failed: {e}"
