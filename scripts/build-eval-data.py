#!/usr/bin/env python3
"""Build the item files `llmctl eval` ships (src/llm_runner/evals/data/).

Fetches small fixed subsets of public benchmarks from Hugging Face, plus the
generated JSON-extraction items, and writes one JSONL file per suite. Every
item has `light: true|false`: the light tier is a subset of the full one, so a
full run also gives a light-comparable score. Rerunning gives the same files
as long as the sources don't change; the files in the repo are what counts.

    python3 scripts/build-eval-data.py [OUT_DIR]

Sources (licences in data/NOTICE):
  knowledge     TIGER-Lab/MMLU-Pro (MIT)              test split, by category
  math          openai/gsm8k (MIT)                    main/test
  coding        openai/openai_humaneval (MIT)         test
  instructions  google/IFEval (Apache-2.0)            minus response_language
  tools         gorilla-llm/Berkeley-Function-Calling-Leaderboard (Apache-2.0)
                BFCL v3 simple, multiple, irrelevance
  json          generated here
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SEED = 2026
ROWS = "https://datasets-server.huggingface.co"
HUB = "https://huggingface.co/datasets"
IFEVAL_REV = "966cd89545d6"
BFCL_REV = "61fc0608cfd8"

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parent.parent / "src" / "llm_runner" / "evals" / "data"


def _get(url: str) -> bytes:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llmctl-eval-build"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 + 3 * attempt)
    raise AssertionError


def _rows(dataset: str, config: str, split: str, offset: int, length: int,
          where: str | None = None) -> list[dict]:
    q = {"dataset": dataset, "config": config, "split": split,
         "offset": offset, "length": length}
    path = "/rows"
    if where:
        q["where"], path = where, "/filter"
    data = json.loads(_get(f"{ROWS}{path}?{urllib.parse.urlencode(q)}"))
    return [r["row"] for r in data["rows"]]


def _jsonl(url: str) -> list[dict]:
    return [json.loads(line) for line in _get(url).decode().splitlines() if line.strip()]


def _light(items: list[dict], n: int, rng: random.Random, ok=lambda i: True) -> list[dict]:
    pool = [i for i in items if ok(i)]
    chosen = {i["id"] for i in rng.sample(pool, min(n, len(pool)))}
    for i in items:
        i["light"] = i["id"] in chosen
    return items


# ------------------------------------------------------------- knowledge --

LETTERS = "ABCDEFGHIJ"


def knowledge(rng: random.Random) -> list[dict]:
    cats = ["biology", "business", "chemistry", "computer science", "economics",
            "engineering", "health", "history", "law", "math", "other", "philosophy",
            "physics", "psychology"]
    items = []
    for cat in cats:
        rows = _rows("TIGER-Lab/MMLU-Pro", "default", "test", 0, 100, f"\"category\"='{cat}'")
        for r in rng.sample(rows, 5):
            opts = "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(r["options"]))
            items.append({
                "id": f"mmlu-pro-{r['question_id']}", "source": f"MMLU-Pro/{cat}",
                "messages": [{"role": "user", "content":
                              f"{r['question']}\n\n{opts}\n\nAnswer with the letter of the "
                              "correct option. End your reply with a line of the form "
                              "'Answer: X'."}],
                "max_tokens": 1024,
                "check": {"kind": "choice", "answer": r["answer"],
                          "letters": LETTERS[:len(r["options"])]}})
    # One question per category in the light tier, first ten categories by luck.
    by_cat: dict[str, list] = {}
    for i in items:
        by_cat.setdefault(i["source"], []).append(i)
    light = {rng.choice(v)["id"] for v in rng.sample(sorted(by_cat.values(), key=lambda v: v[0]["source"]), 10)}
    for i in items:
        i["light"] = i["id"] in light
    return items


# ------------------------------------------------------------------ math --

def math(rng: random.Random) -> list[dict]:
    rows = []
    for off in rng.sample(range(0, 1300, 100), 3):
        rows += [(off + k, r) for k, r in enumerate(_rows("openai/gsm8k", "main", "test", off, 100))]
    items = []
    for idx, r in rng.sample(rows, 50):
        answer = r["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        items.append({
            "id": f"gsm8k-{idx}", "source": "GSM8K",
            "messages": [{"role": "user", "content":
                          f"{r['question']}\n\nSolve it, then end your reply with a line of "
                          "the form 'Answer: <number>'."}],
            "max_tokens": 2048,
            "check": {"kind": "number", "answer": answer}})
    return _light(items, 8, rng)


# ---------------------------------------------------------------- coding --

def coding(rng: random.Random) -> list[dict]:
    rows = _rows("openai/openai_humaneval", "openai_humaneval", "test", 0, 100) + \
        _rows("openai/openai_humaneval", "openai_humaneval", "test", 100, 100)
    items = []
    for r in rng.sample(rows, 40):
        items.append({
            "id": r["task_id"].replace("/", "-").lower(), "source": "HumanEval",
            "messages": [{"role": "user", "content":
                          "Complete this Python function. Reply with the whole function "
                          "(and any imports it needs) in one ```python code block.\n\n"
                          f"```python\n{r['prompt']}```"}],
            "max_tokens": 2048,
            "check": {"kind": "python", "prompt": r["prompt"], "test": r["test"],
                      "entry_point": r["entry_point"]}})
    # Light: the shorter problems, so six finish well inside the budget.
    short = sorted(items, key=lambda i: len(i["check"]["prompt"]))[:20]
    return _light(items, 6, rng, lambda i: i in short)


# ---------------------------------------------------------- instructions --

def instructions(rng: random.Random) -> list[dict]:
    rows = _jsonl(f"{HUB}/google/IFEval/resolve/{IFEVAL_REV}/ifeval_input_data.jsonl")
    rows = [r for r in rows if "language:response_language" not in r["instruction_id_list"]]
    items = []
    for r in rng.sample(rows, 50):
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]]
        items.append({
            "id": f"ifeval-{r['key']}", "source": "IFEval",
            "messages": [{"role": "user", "content": r["prompt"]}],
            "max_tokens": 2048,
            "check": {"kind": "ifeval", "instructions": r["instruction_id_list"],
                      "kwargs": kwargs}})

    def short(i: dict) -> bool:
        if re.search(r"\d{3,}\s*\+?\s*words", i["messages"][0]["content"]):
            return False
        for iid, kw in zip(i["check"]["instructions"], i["check"]["kwargs"]):
            if iid == "length_constraints:number_words" and kw.get("relation") == "at least" \
                    and kw.get("num_words", 0) > 150:
                return False
            if iid == "length_constraints:number_paragraphs" and kw.get("num_paragraphs", 0) > 3:
                return False
        return True
    return _light(items, 8, rng, short)


# ----------------------------------------------------------------- tools --

def _schema(p: dict) -> dict:
    """BFCL's Python-flavoured types as JSON Schema."""
    out = {k: v for k, v in p.items() if k not in ("type", "properties", "items")}
    t = p.get("type")
    t = {"dict": "object", "float": "number", "tuple": "array", "any": None}.get(t, t)
    if t:
        out["type"] = t
    if "properties" in p:
        out["properties"] = {k: _schema(v) for k, v in p["properties"].items()}
    if "items" in p:
        out["items"] = _schema(p["items"])
    return out


def _tool(f: dict) -> dict:
    return {"type": "function", "function": {
        "name": f["name"].replace(".", "_"), "description": f.get("description", ""),
        "parameters": _schema(f["parameters"])}}


def tools(rng: random.Random) -> list[dict]:
    base = f"{HUB}/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/{BFCL_REV}"
    items = []
    for cat, n_full, n_light in (("simple", 30, 5), ("multiple", 15, 3), ("irrelevance", 10, 2)):
        rows = _jsonl(f"{base}/BFCL_v3_{cat}.json")
        answers = {} if cat == "irrelevance" else \
            {a["id"]: a["ground_truth"] for a in _jsonl(f"{base}/possible_answer/BFCL_v3_{cat}.json")}
        chosen = []
        for r in rng.sample(rows, n_full):
            if cat == "irrelevance":
                check = {"kind": "no_tool_call"}
            else:
                calls = [{"name": name.replace(".", "_"), "args": args}
                         for gt in answers[r["id"]] for name, args in gt.items()]
                check = {"kind": "tool_calls", "calls": calls}
            chosen.append({
                "id": f"bfcl-{r['id']}", "source": f"BFCL/{cat}",
                "messages": r["question"][0], "tools": [_tool(f) for f in r["function"]],
                "max_tokens": 1024, "check": check})
        items += _light(chosen, n_light, rng)
    return items


# ------------------------------------------------------------------ json --

FIRST = ["Ana", "Mihai", "Laura", "Tom", "Ioana", "Pedro", "Chen", "Sofia", "Radu", "Elena",
         "Marek", "Nadia", "Victor", "Irina", "Jonas", "Aiko"]
LAST = ["Popescu", "Ionescu", "Smith", "Garcia", "Novak", "Dumitru", "Weber", "Rossi",
        "Kowalski", "Tanaka", "Marin", "Olsen"]
COMPANIES = ["Northwind Logistics", "Blue Harbor Labs", "Carpathia Foods", "Helix Robotics",
             "Danube Energy", "Quartz Analytics", "Mosaic Health", "Atlas Freight"]
CITIES = ["Cluj-Napoca", "Bucharest", "Lisbon", "Vienna", "Gdansk", "Lyon", "Porto", "Brno",
          "Timisoara", "Graz"]
ITEMS = [("USB-C cable", 7.5), ("wireless mouse", 19.99), ("laptop stand", 34.0),
         ("HDMI adapter", 12.25), ("mechanical keyboard", 89.0), ("webcam", 45.5),
         ("desk lamp", 22.0), ("monitor arm", 59.95)]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
TITLES = ["Budget review", "Sprint planning", "Vendor call", "Quarterly roadmap",
          "Incident retro", "Hiring sync", "Design critique", "Launch checklist"]

_SYSTEM = ("Extract the data the user gives into JSON that matches the schema. Reply with "
           "the JSON object only.")


def _json_item(i: int, text: str, schema: dict, expect: dict, light: bool) -> dict:
    return {"id": f"json-{i:02d}", "source": "generated", "light": light,
            "messages": [{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content":
                          f"Schema:\n{json.dumps(schema, indent=1)}\n\nText:\n{text}"}],
            "max_tokens": 1024, "check": {"kind": "json", "schema": schema, "expect": expect}}


def json_items(rng: random.Random) -> list[dict]:
    out = []
    for i in range(24):
        light = i % 4 == 0
        kind = i % 3
        if kind == 0:
            f, la, co, ci = rng.choice(FIRST), rng.choice(LAST), rng.choice(COMPANIES), rng.choice(CITIES)
            email = f"{f.lower()}.{la.lower()}@{co.split()[0].lower()}.example"
            phone = f"+40 7{rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(100, 999)}"
            text = (f"Hi, this is {f} {la} from {co}. You can reach me at {email} or on "
                    f"{phone}. I'm based in {ci}, happy to meet whenever suits you.")
            schema = {"type": "object", "required": ["name", "company", "email", "phone", "city"],
                      "properties": {k: {"type": "string"} for k in
                                     ("name", "company", "email", "phone", "city")}}
            expect = {"name": f"{f} {la}", "company": co, "email": email, "phone": phone, "city": ci}
        elif kind == 1:
            n = rng.randint(10000, 99999)
            y, m, d = 2026, rng.randint(1, 12), rng.randint(1, 28)
            lines = rng.sample(ITEMS, rng.randint(2, 3))
            qty = [rng.randint(1, 6) for _ in lines]
            parts = [f"{q} x {name} at {price:.2f} EUR each" for q, (name, price) in zip(qty, lines)]
            text = (f"Order #{n} was placed on {MONTHS[m - 1]} {d}, {y}: " + "; ".join(parts)
                    + f". Ship it to {rng.choice(CITIES)}.")
            schema = {"type": "object", "required": ["order_id", "date", "items", "total"],
                      "properties": {
                          "order_id": {"type": "integer"},
                          "date": {"type": "string", "description": "YYYY-MM-DD"},
                          "items": {"type": "array", "items": {
                              "type": "object", "required": ["name", "quantity", "unit_price"],
                              "properties": {"name": {"type": "string"},
                                             "quantity": {"type": "integer"},
                                             "unit_price": {"type": "number"}}}},
                          "total": {"type": "number", "description": "sum of quantity x unit_price"}}}
            expect = {"order_id": n, "date": f"{y}-{m:02d}-{d:02d}",
                      "items": [{"name": name, "quantity": q, "unit_price": price}
                                for q, (name, price) in zip(qty, lines)],
                      "total": round(sum(q * p for q, (_, p) in zip(qty, lines)), 2)}
        else:
            title = rng.choice(TITLES)
            people = rng.sample(FIRST, 3)
            h = rng.randint(1, 5)
            dur = rng.choice([30, 45, 60, 90])
            text = (f"Reminder: '{title}' with {people[0]}, {people[1]} and {people[2]} starts "
                    f"at {h} pm and runs for {dur // 60} hour{'s' if dur >= 120 else ''}"
                    f"{f' and {dur % 60} minutes' if dur % 60 else ''}, in room "
                    f"{rng.randint(100, 499)}." if dur >= 60 else
                    f"Reminder: '{title}' with {people[0]}, {people[1]} and {people[2]} starts "
                    f"at {h} pm and takes {dur} minutes, in room {rng.randint(100, 499)}.")
            schema = {"type": "object", "required": ["title", "attendees", "start", "duration_minutes"],
                      "properties": {"title": {"type": "string"},
                                     "attendees": {"type": "array", "items": {"type": "string"}},
                                     "start": {"type": "string", "description": "24-hour HH:MM"},
                                     "duration_minutes": {"type": "integer"}}}
            expect = {"title": title, "attendees": sorted(people), "start": f"{12 + h:02d}:00",
                      "duration_minutes": dur}
        out.append(_json_item(i, text, schema, expect, light))
    return out


# ------------------------------------------------------------------ main --

NOTICE = """The item files here contain small subsets of these datasets, reformatted
into prompts and checks for `llmctl eval`:

- MMLU-Pro (TIGER-Lab/MMLU-Pro), MIT License. knowledge.jsonl
- GSM8K (openai/gsm8k), MIT License, Copyright (c) 2021 OpenAI. math.jsonl
- HumanEval (openai/openai_humaneval), MIT License, Copyright (c) 2021 OpenAI. coding.jsonl
- IFEval (google/IFEval), Apache License 2.0, Copyright 2023 Google LLC.
  instructions.jsonl; the checks in llm_runner/evals/ifeval.py follow its
  instruction_following_eval rules.
- Berkeley Function Calling Leaderboard (gorilla-llm/Berkeley-Function-Calling-Leaderboard),
  Apache License 2.0. tools.jsonl
- json.jsonl is generated by scripts/build-eval-data.py.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("knowledge", knowledge), ("math", math), ("coding", coding),
                        ("instructions", instructions), ("tools", tools), ("json", json_items)):
        items = build(random.Random(f"{SEED}-{name}"))
        with open(OUT / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)} items, {sum(i['light'] for i in items)} light")
    (OUT / "NOTICE").write_text(NOTICE)


if __name__ == "__main__":
    main()
