"""Write the llmctl Grafana dashboard: monitoring/grafana/llmctl.json.

    python3 monitoring/dashboard.py

It reads what the gateways serve (README, "Monitoring and operations"): the
gateway's own llmctl_* metrics, and each engine's metrics re-exported under
/metrics/backends/<model> with `model`, `node` and `backend` labels.
llama-server (llamacpp:*, Strata's use the same names, plus strata:* for its
drafts) and vLLM (vllm:*) are all drawn; a panel shows
whichever the selected models have. The GPU section needs llmctl 1.43+
(llmctl_gpu_*). The scrape config is in
monitoring/prometheus/llmctl.yml.
"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "grafana" / "llmctl.json"
F = '{node=~"$node", model=~"$model"}'
W = "[30s]"    # live panels; the jobs scrape every 5 s
SLOW = "[5m]"  # ratios and quantiles
DS = {"type": "prometheus", "uid": "${datasource}"}

_id = 0


def _next_id():
    global _id
    _id += 1
    return _id


def target(expr, legend="", ref="A", instant=False, fmt=None):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}
    if instant:
        t |= {"instant": True, "range": False}
    if fmt:
        t["format"] = fmt
    return t


def stat(title, expr, x, y, unit="short", decimals=1, w=4, h=5, desc="", color="green"):
    return {
        "id": _next_id(), "type": "stat", "title": title, "description": desc,
        "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [target(expr)],
        "fieldConfig": {"defaults": {
            "unit": unit, "decimals": decimals,
            "color": {"mode": "fixed", "fixedColor": color}}, "overrides": []},
        "options": {"graphMode": "area", "colorMode": "value", "textMode": "value",
                    "reduceOptions": {"calcs": ["lastNotNull"], "values": False}},
    }


def series(title, targets, x, y, w=12, h=8, unit="short", desc="", stack=False,
           overrides=(), fill=15, legend_calcs=("lastNotNull", "mean", "max")):
    return {
        "id": _next_id(), "type": "timeseries", "title": title, "description": desc,
        "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {"defaults": {
            "unit": unit,
            "custom": {"fillOpacity": fill, "lineWidth": 2, "showPoints": "never",
                       "spanNulls": False,
                       "stacking": {"mode": "normal" if stack else "none"}}},
            "overrides": list(overrides)},
        "options": {"legend": {"displayMode": "table", "placement": "bottom",
                               "calcs": list(legend_calcs)},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
    }


def table(title, expr, x, y, w, h, columns, desc="", rename=None):
    excl = {"Time": True, "Value": True, "__name__": True, "job": True, "instance": True}
    return {
        "id": _next_id(), "type": "table", "title": title, "description": desc,
        "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [target(expr, instant=True, fmt="table")],
        "transformations": [{"id": "organize", "options": {
            "excludeByName": excl, "indexByName": {c: i for i, c in enumerate(columns)},
            "renameByName": rename or {}}}],
        "fieldConfig": {"defaults": {}, "overrides": []},
        "options": {"showHeader": True, "sortBy": [{"displayName": columns[0]}]},
    }


def row(title, y):
    return {"id": _next_id(), "type": "row", "title": title, "collapsed": False,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}


def by(metric, rng, labels="node, model"):
    return f"sum by ({labels}) (rate({metric}{F}{rng}))"


# Engine expressions: llama-server first, vLLM second.
RUNNING = f"llamacpp:requests_processing{F} or vllm:num_requests_running{F}"
WAITING = f"llamacpp:requests_deferred{F} or vllm:num_requests_waiting{F}"
DECODE = f"rate(llamacpp:tokens_predicted_total{F}{W}) or rate(vllm:generation_tokens_total{F}{W})"
PREFILL = f"rate(llamacpp:prompt_tokens_total{F}{W}) or rate(vllm:prompt_tokens_total{F}{W})"


def cache_hit(rng, labels=None):
    s = (lambda e: f"sum by ({labels}) ({e})") if labels else (lambda e: f"sum({e})")
    hit = f"({s(f'rate(llamacpp:prompt_tokens_cached_total{F}{rng})')} or {s(f'rate(vllm:prefix_cache_hits_total{F}{rng})')})"
    total = (f"({s(f'rate(llamacpp:prompt_tokens_cached_total{F}{rng})')} + {s(f'rate(llamacpp:prompt_tokens_total{F}{rng})')})"
             f" or {s(f'rate(vllm:prefix_cache_queries_total{F}{rng})')}")
    return f"{hit} / ({total})"


def accept(rng, labels=None):
    # One selector for both engines: a model that never drafts exports zeros on
    # llama.cpp, and 0/0 would hide Strata's numbers behind an `or`.
    s = (lambda e: f"sum by ({labels}) ({e})") if labels else (lambda e: f"sum({e})")
    f = '{__name__=~"%s|%s", ' + F[1:]
    took = f % ("llamacpp:spec_decode_num_accepted_tokens_total", "strata:drafts_accepted_total")
    offered = f % ("llamacpp:spec_decode_num_draft_tokens_total", "strata:drafts_offered_total")
    return f"{s(f'rate({took}{rng})')} / ({s(f'rate({offered}{rng})')} > 0)"


def per_request(tokens, seconds):
    return (f"sum by (node, model) (rate({tokens}{F}{W}))"
            f" / sum by (node, model) (rate({seconds}{F}{W}))")


def q(quant, metric, labels="model"):
    return (f"histogram_quantile({quant}, sum by (le, {labels}) "
            f"(rate({metric}_bucket{F}{SLOW})))")


panels = []
y = 0
panels.append(row("Now", y)); y += 1
panels += [
    stat("Running requests", f"sum({RUNNING}) or vector(0)", 0, y, decimals=0,
         desc="Requests the engines are working on."),
    stat("Waiting requests",
         f"(sum({WAITING}) or vector(0)) + (sum(llmctl_requests_queued{F}) or vector(0))", 4, y,
         decimals=0, color="orange",
         desc="Waiting in the engine (no free slot) or in the gateway's queue."),
    stat("Decode tok/s", f"sum({DECODE}) or vector(0)", 8, y,
         desc="Tokens written per second, all selected models together (30 s window)."),
    stat("Prefill tok/s", f"sum({PREFILL}) or vector(0)", 12, y, color="orange",
         desc="Prompt tokens read per second, not counting ones taken from the prompt cache."),
    stat("Prompt cache hit", cache_hit(SLOW), 16, y, unit="percentunit", color="blue",
         desc="Share of prompt tokens reused from the cache instead of read again (5 min)."),
    stat("Draft acceptance", accept(SLOW), 20, y, unit="percentunit", color="purple",
         desc="MTP / speculative drafts accepted (5 min). Empty when no model drafts."),
]
y += 5

panels.append(row("Speed", y)); y += 1
panels.append(series(
    "Prefill vs decode (tok/s, 30 s window)",
    [target(f"sum({PREFILL})", "prefill", "A"),
     target(f"sum({DECODE})", "decode (right axis)", "B"),
     target(f"sum({RUNNING})", "running requests", "C")],
    0, y, w=24, h=9,
    overrides=[
        {"matcher": {"id": "byName", "options": "prefill"},
         "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "orange"}}]},
        {"matcher": {"id": "byName", "options": "decode (right axis)"},
         "properties": [{"id": "custom.axisPlacement", "value": "right"},
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}}]},
        {"matcher": {"id": "byName", "options": "running requests"},
         "properties": [{"id": "custom.axisPlacement", "value": "hidden"},
                        {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}},
                        {"id": "custom.fillOpacity", "value": 0},
                        {"id": "custom.lineInterpolation", "value": "stepAfter"},
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": "text"}}]},
    ]))
y += 9
panels += [
    series("Writing speed per request (t/s)",
           [target(per_request("llamacpp:tokens_predicted_total",
                               "llamacpp:tokens_predicted_seconds_total"), "{{model}} @ {{node}}")],
           0, y, fill=0,
           desc="Tokens written per second of writing time: what one request sees. "
                "Gaps are idle time. llama-server only."),
    series("Reading speed per request (t/s)",
           [target(per_request("llamacpp:prompt_tokens_total",
                               "llamacpp:prompt_seconds_total"), "{{model}} @ {{node}}")],
           12, y, fill=0,
           desc="Prompt tokens read per second of reading time. llama-server only."),
]
y += 8
panels += [
    series("Decode tok/s by model",
           [target(f"sum by (node, model) ({DECODE})", "{{model}} @ {{node}}")], 0, y, stack=True),
    series("Prefill tok/s by model",
           [target(f"sum by (node, model) ({PREFILL})", "{{model}} @ {{node}}")], 12, y, stack=True),
]
y += 8
panels += [
    series("Prompt cache hit by model", [target(cache_hit(SLOW, "node, model"), "{{model}} @ {{node}}")],
           0, y, unit="percentunit", fill=0),
    series("Draft acceptance by model", [target(accept(SLOW, "node, model"), "{{model}} @ {{node}}")],
           12, y, unit="percentunit", fill=0),
]
y += 8

panels.append(row("GPUs", y)); y += 1
G = '{node=~"$node"}'
GL = "{{node}} gpu {{gpu}}"
dashed = {"matcher": {"id": "byRegexp", "options": "^limit.*|^total.*"},
          "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}},
                         {"id": "custom.fillOpacity", "value": 0}]}
panels += [
    series("Power draw",
           [target(f"llmctl_gpu_power_watts{G}", GL, "A"),
            target(f"llmctl_gpu_power_limit_watts{G}", "limit " + GL, "B")],
           0, y, unit="watt", overrides=[dashed],
           desc="A Jetson reports its GPU+SoC rail and no limit."),
    series("GPU busy", [target(f"llmctl_gpu_utilization_ratio{G}", GL)],
           12, y, unit="percentunit"),
]
y += 8
panels += [
    series("GPU memory",
           [target(f"llmctl_gpu_memory_used_bytes{G}", "used " + GL, "A"),
            target(f"llmctl_gpu_memory_total_bytes{G}", "total " + GL, "B")],
           0, y, unit="bytes", overrides=[dashed],
           desc="A Jetson shares the machine's memory: used = MemTotal - MemAvailable."),
    series("GPU memory by model",
           [target(f"llmctl_model_gpu_memory_bytes{F}", "{{model}} @ {{node}}")],
           12, y, unit="bytes", stack=True,
           desc="Each model's processes, as in `llmctl ps --json`. None on a Jetson."),
]
y += 8
panels += [
    series("Temperature", [target(f"llmctl_gpu_temperature_celsius{G}", GL)],
           0, y, unit="celsius", fill=0),
    series("Core clock", [target(f"llmctl_gpu_clock_hertz{G}", GL)], 12, y, unit="hertz", fill=0),
]
y += 8

panels.append(row("Gateway", y)); y += 1
panels += [
    series("Requests/s by model and status",
           [target(by("llmctl_requests_total", SLOW, "model, status"), "{{model}} {{status}}")],
           0, y, unit="reqps", stack=True,
           desc="Counted by the gateway the client called (lab, ws or orin), once."),
    series("Errors/s by code",
           [target(by("llmctl_request_errors_total", SLOW, "model, code"), "{{model}} {{code}}")],
           12, y, unit="reqps", stack=True),
]
y += 8
panels += [
    series("Time to first token (streamed calls)",
           [target(q(0.5, "llmctl_time_to_first_token_seconds"), "p50 {{model}}", "A"),
            target(q(0.95, "llmctl_time_to_first_token_seconds"), "p95 {{model}}", "B")],
           0, y, unit="s", fill=0),
    series("Request duration",
           [target(q(0.5, "llmctl_request_duration_seconds"), "p50 {{model}}", "A"),
            target(q(0.95, "llmctl_request_duration_seconds"), "p95 {{model}}", "B")],
           12, y, unit="s", fill=0),
]
y += 8
panels += [
    series("In flight and queued in the gateway",
           [target(f"sum by (model) (llmctl_requests_in_flight{F})", "in flight {{model}}", "A"),
            target(f"sum by (model) (llmctl_requests_queued{F})", "queued {{model}}", "B")],
           0, y, fill=0),
    series("Tokens per minute (from replies' usage)",
           [target(f"60 * {by('llmctl_tokens_total', SLOW, 'model, direction')}",
                   "{{direction}} {{model}}")],
           12, y, stack=True,
           desc="Streams count only with stream_options.include_usage."),
]
y += 8

panels.append(row("Cluster", y)); y += 1
panels += [
    table("Models", f"max by (node, model, backend, state) (llmctl_instance_state{F} == 1)",
          0, y, 12, 8, ["node", "model", "backend", "state"]),
    table("Nodes", "max by (node) (llmctl_node_up) * on (node) group_left (version) "
                   "max by (node, version) (llmctl_build_info)",
          12, y, 6, 8, ["node", "version"],
          desc="Nodes in the cluster view (lab's registry) and their llmctl version."),
    stat("Restarts (time range)",
         f"sum(increase(llmctl_instance_restarts_total{F}[$__range])) or vector(0)",
         18, y, w=6, h=4, decimals=0, color="red",
         desc="Supervisor restarts of crashed models."),
    stat("Spills + failovers (time range)",
         "(sum(increase(llmctl_spills_total[$__range])) or vector(0)) + "
         "(sum(increase(llmctl_failovers_total[$__range])) or vector(0))",
         18, y + 4, w=6, h=4, decimals=0, color="orange",
         desc="Calls handed to another node because the first was busy or down."),
]
y += 8


def var(name, label, query):
    return {"name": name, "label": label, "type": "query", "datasource": DS,
            "query": {"query": query, "refId": name}, "definition": query,
            "refresh": 2, "multi": True, "includeAll": True, "allValue": ".*",
            "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
            "sort": 1}


dashboard = {
    "uid": "llmctl", "title": "llmctl", "tags": ["llmctl", "llm"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
    "refresh": "5s", "time": {"from": "now-15m", "to": "now"},
    "timepicker": {"refresh_intervals": ["1s", "5s", "10s", "30s", "1m", "5m"]},
    "templating": {"list": [
        {"name": "datasource", "label": "Data source", "type": "datasource",
         "query": "prometheus", "current": {}, "hide": 0},
        var("node", "Node", "label_values(llmctl_instance_state, node)"),
        var("model", "Model", 'label_values(llmctl_instance_state{node=~"$node"}, model)'),
    ]},
    "panels": panels,
}

if __name__ == "__main__":
    OUT.write_text(json.dumps(dashboard, indent=2) + "\n")
    print(f"wrote {OUT} ({len(panels)} panels)")
