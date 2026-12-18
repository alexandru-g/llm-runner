"""`llmctl eval` (run the suites on a model) and `llmctl evals` (the results)."""
from __future__ import annotations

import json
import time

import click

from llm_runner import process as proc
from llm_runner.evals import runner, store
from llm_runner.evals.suites import FULL, LIGHT, all_suites

_SHORT = {"knowledge": "know", "math": "math", "coding": "code", "instructions": "instr",
          "tools": "tools", "json": "json", "long_context": "long", "vision": "vision",
          "decisions": "decide"}


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{round(100 * x)}%"


def _num(x: float | None, unit: str = "") -> str:
    return "-" if x is None else f"{x:g}{unit}"


def _pick(name: str | None) -> proc.RunningProcess:
    from llm_runner.backends import GATEWAY
    running = [p for p in proc.list_running() if p.backend != GATEWAY]
    if name:
        p = proc.find(name)
        if p is None or p.backend == GATEWAY:
            raise click.UsageError(f"No running model matches '{name}'.")
        return p
    if len(running) == 1:
        return running[0]
    if not running:
        raise click.UsageError("No running models.")
    raise click.UsageError("Several models are running; name one: "
                           + ", ".join(p.name for p in running))


@click.command("eval")
@click.argument("name", required=False)
@click.option("--full", is_flag=True, default=False,
              help="The thorough tier: every item (about an hour at ~20 t/s) instead of "
                   "the light one (at most 10 minutes; 30 for a model that reasons).")
@click.option("--suite", "suite_names", default=None, metavar="NAME[,NAME…]",
              help="Only these suites (see --list).")
@click.option("--deadline", "deadline", type=click.FloatRange(min=1), default=None,
              metavar="MIN", help="Start no item after this many minutes. Default: 10 "
                                  "for the light tier (30 for a model that reasons before "
                                  "answering), none for --full.")
@click.option("--list", "list_suites", is_flag=True, default=False,
              help="List the suites and exit.")
@click.option("--calibration", "calibration_file", type=click.Path(exists=True, dir_okay=False),
              default=None, metavar="FILE",
              help="Decision endpoints: send this calibration (from `llmctl decide "
                   "calibrate`) with every item, to score what its clients get. Items it "
                   "was fitted on are left out.")
@click.option("--hold/--no-hold", "hold", default=None,
              help="Decision endpoints: hold it (the gateway routes around it) while the "
                   "eval runs. Off by default: one is often the only copy, so the eval "
                   "runs alongside its traffic. Chat models are always held.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print the result as JSON.")
def eval_cmd(name: str | None, full: bool, suite_names: str | None, deadline: float | None,
             list_suites: bool, calibration_file: str | None, hold: bool | None,
             as_json: bool) -> None:
    """Score a running chat model or decision endpoint: how well it answers,
    and how fast.

    Runs the eval suites against the model's own port: knowledge (MMLU-Pro),
    math (GSM8K), coding (HumanEval, run with no network), instruction
    following (IFEval), tool calls (BFCL), JSON extraction, long-context
    recall, vision for models that read images, and project suites (shipped,
    or yours in <config dir>/evals/*.yaml). Answers are checked by code.

    A decision endpoint (`<model>.decide`) gets the decision suites: labelled
    records, scored on how often the top answer is right, with log loss,
    Brier score and calibration error beside it. A project decision suite
    (`needs: decide`) can read the same labelled file `llmctl decide
    calibrate` takes; see the client guide.

    While it runs the model is held: the gateway sends its requests to other
    models, and answers 503 to a request for it by name, so the eval has it to
    itself. Requests already running finish first. Results stay on this node
    (`llmctl evals`), tied to the model, engine and settings they were measured
    with.
    """
    if list_suites:
        rows = [(s.name, s.version, s.needs,
                 str(len(s.items(LIGHT, None))), str(len(s.items(FULL, 131072))), s.about)
                for s in all_suites()]
        head = ("SUITE", "VER", "NEEDS", "LIGHT", "FULL", "ABOUT")
        w = [max(len(r[i]) for r in [head, *rows]) for i in range(5)]
        for r in [head, *rows]:
            click.echo("  ".join(f"{c:<{w[i]}}" for i, c in enumerate(r[:5])) + "  " + r[5])
        click.echo("\nLIGHT/FULL: items per tier (long_context depends on the model's context).")
        return
    tier = FULL if full else LIGHT
    rec = _pick(name)
    only = [s.strip() for s in suite_names.split(",") if s.strip()] if suite_names else None
    calibration = None
    if calibration_file:
        try:
            calibration = json.loads(open(calibration_file).read())
        except (OSError, ValueError) as e:
            raise click.ClickException(f"{calibration_file}: {e}") from None
        if not isinstance(calibration, dict) or not isinstance(calibration.get("models"), dict):
            raise click.ClickException(f"{calibration_file} isn't a calibration file.")
    try:
        plan = runner.make_plan(rec, tier, only, hold=hold, calibration=calibration)
    except runner.EvalError as e:
        raise click.ClickException(str(e)) from None
    deadline_s = deadline * 60 if deadline else runner.deadline_for(plan)
    say = (lambda s: click.echo(s, err=True)) if as_json else click.echo
    say(f"Evaluating {rec.name} ({tier}: {plan.items} items in {len(plan.suites)} suites"
        + (f", at most {deadline_s / 60:g} min" if deadline_s else "") + ").")
    if plan.thinking and tier == LIGHT and not deadline:
        say("It reasons before answering, so the light tier gets 30 minutes instead of 10.")
    for s, why in plan.skipped.items():
        say(f"  skipped {s}: {why}")
    if plan.left_out:
        say(f"  left out {plan.left_out} items the calibration was fitted on")
    say("The gateway sends its requests to other models until it's done." if plan.hold else
        "It keeps serving its traffic meanwhile (--hold to route around it).")

    def on_item(n: int, total: int, suite: str, row: dict) -> None:
        mark = {True: "ok  ", False: "FAIL", None: "skip"}[row.get("passed")]
        secs = f"{row['seconds']:.1f}s" if row.get("seconds") is not None else ""
        why = f"  {row['reason']}" if row.get("reason") else ""
        say(f"  [{n:>3}/{total}] {mark} {suite:<13} {row['id'][:28]:<28} {secs:>7}{why}"[:160])

    try:
        result = runner.run(plan, deadline_s=deadline_s, on_item=on_item, say=say)
    except KeyboardInterrupt:
        raise click.ClickException("Stopped; the model is released, nothing was saved.") from None
    if as_json:
        click.echo(json.dumps(result, indent=2))
        return
    _print_result(result)


def _print_result(r: dict) -> None:
    click.echo(f"\n{r['name']} on {r['node']}, {r['tier']}: "
               f"score {_pct(r['score'])} in {r['seconds'] / 60:.1f} min"
               + (f" ({r['not_run']} items not run: deadline)" if r.get("not_run") else ""))
    decide = r.get("kind") == "decide"
    if r.get("calibration"):
        click.echo(f"  with the calibration {r['calibration'].get('name')!r}"
                   + (f" ({r['calibration']['left_out']} items it was fitted on left out)"
                      if r["calibration"].get("left_out") else ""))
    click.echo(f"  {'SUITE':<14} {'SCORE':>5}  {'PASSED':>7}  95% INTERVAL"
               + ("   LOG LOSS  BRIER   ECE" if decide else ""))
    for name, s in r["suites"].items():
        lo, hi = s["ci"]
        extra = (f"  {_num(s.get('log_loss')):>9}  {_num(s.get('brier')):>5}  "
                 f"{_num(s.get('ece')):>5}") if decide else ""
        click.echo(f"  {name:<14} {_pct(s['score']):>5}  {s['passed']:>3}/{s['ran']:<3}  "
                   f"{_pct(lo)}–{_pct(hi):<4}" + extra)
    sp = r["speed"]
    if decide:
        click.echo(f"  speed: {_num(sp['seconds_per_item'], ' s')} per question")
        click.echo(f"  saved as {r['id']} (`llmctl evals --run {r['id']}` lists the items)")
        return
    click.echo(f"  speed: decode {_num(sp['decode_tps'], ' t/s')}, first token "
               f"{_num(sp['ttft_s'], ' s')}, {_num(sp['seconds_per_item'], ' s')} per item, "
               f"{_num(sp['seconds_per_pass'], ' s')} per correct answer")
    click.echo(f"  saved as {r['id']} (`llmctl evals --run {r['id']}` lists the items)")


# ---------------------------------------------------------------- evals --

def freshness(r: dict, running: dict[str, proc.RunningProcess]) -> str:
    """current: the running model is what was measured; stale: it changed
    (scores and speed, or speed only); -: not running."""
    p = running.get(r["name"])
    if p is None:
        return "-"
    fp = r.get("fingerprint") or {}
    now = store.fingerprint(p, fp.get("engine", ""), fp.get("node", ""), fp.get("gpus", []))
    if runner._engine(p) != fp.get("engine"):
        return "stale"
    if now["quality"] != fp.get("quality"):
        return "stale"
    return "current" if store.same_speed(list(p.cmd), p.model_path, p.backend, fp,
                                         r.get("context")) else "speed stale"


def latest(results: list[dict], everything: bool = False) -> list[dict]:
    if everything:
        return results
    out: dict[tuple, dict] = {}
    for r in results:
        out[(r["name"], r["tier"])] = r
    return sorted(out.values(), key=lambda r: (r["name"], r["tier"]))


@click.command("evals")
@click.argument("name", required=False)
@click.option("--all", "everything", is_flag=True, default=False,
              help="Every run, not only the latest per model and tier.")
@click.option("--run", "run_id", default=None, metavar="ID",
              help="One run's items (an id or its start).")
@click.option("--failed", is_flag=True, default=False, help="With --run: only failed items.")
@click.option("--json", "as_json", is_flag=True, default=False, help="Print JSON.")
def evals_cmd(name: str | None, everything: bool, run_id: str | None, failed: bool,
              as_json: bool) -> None:
    """Eval results on this node: the latest per model and tier.

    CURRENT says whether a running model is still what was measured: current,
    speed stale (the same answers, other launch settings or hardware; the
    context size alone doesn't count), stale
    (other weights, engine or answer-changing settings), or - (not running).
    """
    if run_id:
        r = store.find_run(run_id)
        if r is None:
            raise click.UsageError(f"No eval run '{run_id}'.")
        items = store.run_items(r["id"])
        if failed:
            items = [i for i in items if i.get("passed") is False]
        if as_json:
            click.echo(json.dumps({"result": r, "items": items}, indent=2))
            return
        _print_result(r)
        click.echo("")
        for i in items:
            mark = {True: "ok  ", False: "FAIL", None: "skip"}[i.get("passed")]
            secs = f"{i['seconds']:.1f}s" if i.get("seconds") is not None else ""
            click.echo(f"{mark} {i['suite']:<13} {i['id'][:30]:<30} {secs:>7}  "
                       f"{i.get('reason') or ''}"[:200])
        return
    results = store.results()
    if name:
        results = [r for r in results if r["name"] == name or r["name"].startswith(name)]
    rows = latest(results, everything)
    running = {p.name: p for p in proc.list_running()}
    if as_json:
        click.echo(json.dumps({"results": [{**r, "current": freshness(r, running)}
                                           for r in rows]}, indent=2))
        return
    if not rows:
        click.echo("No eval results yet. Run `llmctl eval NAME`.")
        return
    suites = [s.name for s in all_suites() if any(s.name in r["suites"] for r in rows)]
    nw = max(4, max(len(r["name"]) for r in rows))
    cols = [_SHORT.get(s, s[:6]) for s in suites]
    click.echo(f"{'NAME':<{nw}}  {'TIER':<5} {'WHEN':<16} {'SCORE':>5}  "
               + "  ".join(f"{c:>6}" for c in cols)
               + f"  {'DECODE':>7} {'S/PASS':>6}  CURRENT")
    for r in rows:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started"]))
        cells = [_pct((r["suites"].get(s) or {}).get("score")) for s in suites]
        sp = r["speed"]
        click.echo(f"{r['name']:<{nw}}  {r['tier']:<5} {when:<16} {_pct(r['score']):>5}  "
                   + "  ".join(f"{c:>6}" for c in cells)
                   + f"  {_num(sp['decode_tps']):>7} {_num(sp['seconds_per_pass']):>6}  "
                   + freshness(r, running))
    click.echo("\nSCORE: the mean of its suites. DECODE: tokens/s; S/PASS: seconds per correct "
               "answer. Light scores rest on few items each: `llmctl evals --run ID` "
               "shows the intervals.")
