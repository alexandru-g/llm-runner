"""The eval suites: which items each has, for the light or the full tier.

Shipped suites read their items from ``data/<suite>.jsonl`` (see
scripts/build-eval-data.py); ``long_context`` and ``vision`` generate theirs
from a fixed seed, sized to the model's context. Project suites are YAML files
in this package (``data/<suite>.yaml``) or in ``<config dir>/evals/``, in the
same item format. A suite's ``version`` changes whenever its items or checks
do, and results of different versions are never compared.
"""
from __future__ import annotations

import base64
import io
import json
import random
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Callable

import yaml

LIGHT, FULL = "light", "full"


@dataclass(frozen=True)
class Suite:
    name: str
    version: str
    about: str
    needs: str                  # the label a model must have: chat, tools, vision
    items: Callable[[str, int | None], list[dict]]   # (tier, context) -> items


def _data(name: str) -> str | None:
    f = resources.files("llm_runner.evals").joinpath("data", name)
    return f.read_text() if f.is_file() else None


@cache
def _jsonl(name: str) -> tuple[dict, ...]:
    text = _data(f"{name}.jsonl") or ""
    return tuple(json.loads(line) for line in text.splitlines() if line.strip())


def _tiered(items, tier: str) -> list[dict]:
    return [dict(i) for i in items if tier == FULL or i.get("light")]


def _shipped(name: str) -> Callable[[str, int | None], list[dict]]:
    return lambda tier, ctx: _tiered(_jsonl(name), tier)


# --------------------------------------------------------- long context --

_LOCKER = "The access code for locker {n} is {code}."


def long_context(tier: str, ctx: int | None) -> list[dict]:
    """Codes hidden in filler text at three depths; one question asks for
    one code, the other for two. Sizes up to the model's context (light: 8k)."""
    from llm_runner.speedtest import filler
    room = (ctx or 8192) - 1536
    sizes = [8192] if tier == LIGHT else [8192, 32768, 65536]
    sizes = sorted({min(s, room) for s in sizes if room >= 2048})
    out = []
    for size in sizes:
        rng = random.Random(f"long-context-{size}")
        words = int(size * 0.62)            # ~1.3 tokens per filler word, with margin
        lockers = rng.sample(range(100, 999), 3)
        codes = ["".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2))
                 + "-" + str(rng.randint(1000, 9999)) for _ in lockers]
        chunks = [filler(words // 4, rng) for _ in range(4)]
        body = " ".join(chunks[0:1] + [_LOCKER.format(n=lockers[0], code=codes[0])]
                        + chunks[1:2] + [_LOCKER.format(n=lockers[1], code=codes[1])]
                        + chunks[2:3] + [_LOCKER.format(n=lockers[2], code=codes[2])]
                        + chunks[3:])
        k = size // 1024
        out.append(_needle(f"needle-{k}k-one", body,
                           f"What is the access code for locker {lockers[1]}?", [codes[1]]))
        out.append(_needle(f"needle-{k}k-two", body,
                           f"What are the access codes for lockers {lockers[0]} and "
                           f"{lockers[2]}?", [codes[0], codes[2]]))
    return out


def _needle(iid: str, body: str, question: str, codes: list[str]) -> dict:
    return {"id": iid, "source": "generated",
            "messages": [{"role": "user", "content":
                          f"{body}\n\nThe text above hides a few access codes. {question} "
                          "Reply with the code(s) only."}],
            "max_tokens": 1024, "check": {"kind": "text", "contains": codes}}


# ---------------------------------------------------------------- vision --

_THINGS = ["apples", "bolts", "candles", "folders", "gloves", "lamps", "mugs", "pens",
           "plates", "ropes", "tiles", "valves"]


def _png(draw_fn) -> str:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (720, 420), "white")
    draw_fn(ImageDraw.Draw(img))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                   # Pillow < 10.1
        return ImageFont.load_default()


def vision(tier: str, ctx: int | None) -> list[dict]:
    """Generated pictures with known content: a stock table to read one value
    from, and a label with a code to transcribe."""
    out = []
    for n in range(3 if tier == LIGHT else 12):
        rng = random.Random(f"vision-{n}")
        if n % 3 == 2:
            code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))

            def label(d, code=code, rng=rng):
                d.rectangle((60, 120, 660, 300), outline="black", width=4)
                d.text((90, 140), "SHIPPING LABEL", fill="black", font=_font(36))
                d.text((90, 210), f"Code: {code}", fill="black", font=_font(48))
            out.append(_picture(f"vision-label-{n}", _png(label),
                                "What is the code on this label? Reply with the code only.",
                                {"kind": "text", "regex": rf"\b{code}\b"}))
            continue
        things = rng.sample(_THINGS, 4)
        counts = [rng.randint(11, 98) for _ in things]

        def table(d, things=things, counts=counts):
            d.text((40, 30), "Warehouse stock", fill="black", font=_font(40))
            for row, (t, c) in enumerate(zip(things, counts)):
                y = 110 + row * 70
                d.line((40, y - 10, 680, y - 10), fill="gray", width=2)
                d.text((60, y), t, fill="black", font=_font(36))
                d.text((480, y), str(c), fill="black", font=_font(36))
        pick = rng.randrange(4)
        out.append(_picture(f"vision-table-{n}", _png(table),
                            f"How many {things[pick]} are in stock, according to the table? "
                            "End your reply with 'Answer: <number>'.",
                            {"kind": "number", "answer": str(counts[pick])}))
    return out


def _picture(iid: str, url: str, question: str, check: dict) -> dict:
    return {"id": iid, "source": "generated",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": question}]}],
            "max_tokens": 512, "check": check}


# ------------------------------------------------------ project suites --

_NOTES = [
    "The recycling goes out on {day}s.", "The {room} radiator valve sticks; turn it twice.",
    "{name} waters the plants on {day}s.", "The wifi in the {room} drops after midnight.",
    "Spare light bulbs are in the {place}.", "The {room} window needs a new seal before winter.",
    "{name} prefers tea over coffee in the morning.", "The dishwasher filter is cleaned on {day}s.",
    "The smoke detector in the {room} was tested last month.", "Parcels go to the {place}.",
    "The car's winter tyres are stored in the {place}.", "{name} has a dentist visit every spring.",
]
_FILL = {"day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
         "room": ["kitchen", "hallway", "office", "bedroom", "living room", "bathroom"],
         "name": ["Ana", "Mihai", "Laura", "Radu"],
         "place": ["hall cupboard", "basement", "garage", "attic", "pantry"]}


def sample_notes(tokens: int, seed: str) -> str:
    """About ``tokens`` tokens of plausible home notes (a client's long prompt)."""
    rng = random.Random(seed)
    out, n = [], 0
    while n < tokens:
        line = "- " + rng.choice(_NOTES).format(**{k: rng.choice(v) for k, v in _FILL.items()})
        out.append(line)
        n += len(line.split()) * 4 // 3 + 2
    return "\n".join(out)


def _expand(text: str, variables: dict, seed: str) -> str:
    for k, v in variables.items():
        text = text.replace("{{" + k + "}}", str(v).rstrip("\n"))
    while "{{notes:" in text:
        start = text.index("{{notes:")
        end = text.index("}}", start)
        notes = sample_notes(int(text[start + 8:end]), f"{seed}-{start}")
        text = text[:start] + notes + text[end + 2:]
    return text


def _tool(t: dict) -> dict:
    return t if t.get("type") == "function" else {"type": "function", "function": t}


def _flat(xs) -> list:
    out = []
    for x in xs or ():
        out += _flat(x) if isinstance(x, list) else [x]
    return out


def _message(m: dict, variables: dict, seed: str) -> dict:
    m = dict(m)
    if isinstance(m.get("content"), str):
        m["content"] = _expand(m["content"], variables, seed)
    if m.get("tool_calls"):
        m["tool_calls"] = [tc if "function" in tc else
                           {"id": tc.get("id"), "type": "function",
                            "function": {"name": tc["name"], "arguments":
                                         tc["arguments"] if isinstance(tc.get("arguments"), str)
                                         else json.dumps(tc.get("arguments") or {})}}
                           for tc in m["tool_calls"]]
        m.setdefault("content", "")
    return m


def _yaml_suite(name: str, text: str, origin: str) -> Suite:
    """A project suite. Beside ``items``: ``version``, ``about``, ``needs`` (a
    label, default chat) and ``vars`` ({{name}} in message text). An item has
    ``messages``, ``check``, and optionally ``id``, ``tools`` (OpenAI form, or
    plain {name, description, parameters}; nested lists are flattened),
    ``tool_choice``, ``max_tokens``, ``light`` (or ``tier: light``),
    ``weight`` (default 1) and ``critical`` (a failure that disqualifies)."""
    data = yaml.safe_load(text) or {}
    if str(data.get("needs", "")) == "decide":
        return _decision_suite(name, data, origin)
    variables = data.get("vars") or {}
    items = []
    for n, it in enumerate(data.get("items") or ()):
        if not isinstance(it, dict) or "messages" not in it or "check" not in it:
            raise ValueError(f"{origin}: item {n + 1} needs messages and check")
        iid = str(it.get("id") or f"{name}-{n + 1:02d}")
        out = {"id": iid, "source": name, "light": bool(it.get("light") or it.get("tier") == LIGHT),
               "weight": it.get("weight", 1), "critical": bool(it.get("critical")),
               "messages": [_message(m, variables, iid) for m in it["messages"]],
               "max_tokens": it.get("max_tokens", 1024), "check": it["check"]}
        if it.get("tools"):
            out["tools"] = [_tool(t) for t in _flat(it["tools"])]
        if it.get("tool_choice"):
            out["tool_choice"] = it["tool_choice"]
        items.append(out)
    items_t = tuple(items)
    return Suite(name, str(data.get("version", "1")), str(data.get("about", "")),
                 str(data.get("needs", "chat")), lambda tier, ctx: _tiered(items_t, tier))


def _decision_suite(name: str, data: dict, origin: str) -> Suite:
    """A decision suite (``needs: decide``): ``questions`` shared by its
    items, and items of ``state``, ``answers`` and optionally their own
    ``questions``, ``id``, ``light``, ``weight`` and ``critical`` (see
    evals.decisions; when none is marked light, the first ``light_items``,
    default 20, are). ``examples: FILE.jsonl`` and ``questions: FILE.json``
    (beside the suite) read the files `llmctl decide calibrate` takes, so one
    labelled set serves both."""
    from llm_runner.evals import decisions
    here = Path(origin).parent if Path(origin).is_file() else Path.cwd()
    shared = data.get("questions") or {}
    try:
        if isinstance(shared, str):
            shared = json.loads((here / shared).read_text())
        if not isinstance(shared, dict):
            raise ValueError("questions must be an object {id: question} or a JSON file of one")
        raw = list(data.get("items") or ())
        if isinstance(data.get("examples"), str):
            path = here / data["examples"]
            raw += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        items = [decisions.item(it, shared, name, n + 1) for n, it in enumerate(raw)]
    except (OSError, ValueError, decisions.ItemError) as e:
        raise ValueError(f"{origin}: {e}") from None
    if not any(i["light"] for i in items):
        # labelled records seldom say which are light: the first ones are
        for i in items[:int(data.get("light_items", 20))]:
            i["light"] = True
    frozen = tuple(items)
    return Suite(name, str(data.get("version", "1")), str(data.get("about", "")), "decide",
                 lambda tier, ctx: _tiered(frozen, tier))


@cache
def _decision_jsonl(name: str) -> tuple[dict, ...]:
    from llm_runner.evals import decisions
    return tuple(decisions.item(it, {}, name, n + 1) for n, it in enumerate(_jsonl(name)))


def user_suites_dir() -> Path:
    from llm_runner import config as config_mod
    return config_mod.CONFIG_DIR / "evals"


def project_suites() -> list[Suite]:
    """Shipped YAML suites (data/*.yaml), then the user's (<config>/evals/*.yaml)."""
    out: dict[str, Suite] = {}
    pkg = resources.files("llm_runner.evals").joinpath("data")
    for f in sorted(pkg.iterdir(), key=lambda p: p.name):
        if f.name.endswith(".yaml"):
            name = f.name[:-5]
            out[name] = _yaml_suite(name, f.read_text(), f"llmctl's {f.name}")
    d = user_suites_dir()
    if d.is_dir():
        for f in sorted(d.glob("*.yaml")):
            out[f.stem] = _yaml_suite(f.stem, f.read_text(), str(f))
    return list(out.values())


# -------------------------------------------------------------- registry --

GENERAL = [
    Suite("knowledge", "1", "MMLU-Pro multiple choice, 14 subjects", "chat", _shipped("knowledge")),
    Suite("math", "1", "GSM8K word problems", "chat", _shipped("math")),
    Suite("coding", "1", "HumanEval, tests run with no network", "chat", _shipped("coding")),
    Suite("instructions", "1", "IFEval checkable instructions", "chat", _shipped("instructions")),
    Suite("tools", "1", "BFCL function calls (simple, multiple, irrelevant)", "tools",
          _shipped("tools")),
    Suite("json", "1", "extraction into a JSON schema", "chat", _shipped("json")),
    Suite("long_context", "1", "access codes hidden in up to 64k tokens", "chat", long_context),
    Suite("vision", "1", "reading generated tables and labels", "vision", vision),
    Suite("decisions", "1", "decision endpoints: plain choice, score and yes/no records",
          "decide", lambda tier, ctx: _tiered(_decision_jsonl("decisions"), tier)),
]


def all_suites() -> list[Suite]:
    general = {s.name for s in GENERAL}
    return GENERAL + [s for s in project_suites() if s.name not in general]


def find(name: str) -> Suite:
    for s in all_suites():
        if s.name == name:
            return s
    raise KeyError(name)
