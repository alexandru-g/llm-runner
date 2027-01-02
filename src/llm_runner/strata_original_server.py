"""Serve a Qwen4 GGUF with the original Strata (github.com/Niko1221/Strata).

The original starts from a JSON file, not from options, and needs the GGUF
indexed and its drafter packed first. This takes the command line llmctl gives
JetBrains' ``strata_server.py``, prepares what's missing (on the CPU, without
downloading anything), writes that file and runs the original's own server in
this process.

llmctl puts it into an install as ``server/strata_server.py``, where the
release of JetBrains' fork has its own (see ``llm_runner.strata_builds``), and
it runs with the install's Python, so it imports nothing from llmctl:

    strata  strata-vision  build-info.json  python/bin/python3  terminal/  server/

Options it doesn't know go to the engine, and win over the ones set here.
"""
import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

KV = {"f16": "fp16", "q8_0": "int8", "q4_0": "int4"}
MMPROJ = ("mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-F32.gguf")
SHARD1 = re.compile(r"-00001-of-00002\.gguf$", re.IGNORECASE)
# Images are read at up to this many tokens: a full-HD screenshot's small text needs about 2,000.
VISION_TOKENS = 2048


def parse(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    for flag in ("--model", "--prepare-dir", "--alias", "--port"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ctx-size", default="262144")
    for flag in ("--draft-model", "--kv-cache", "--parallel", "--vision-tokens", "--preset"):
        ap.add_argument(flag)
    ap.add_argument("--reasoning", choices=("on", "off"))
    ap.add_argument("--drafting", choices=("dflash2", "mtp", "off"))
    for flag in ("--auto-prepare", "--no-api-key", "--no-vision"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--extra-engine-arg", action="append", default=[])   # as JetBrains' server takes them
    a, extra = ap.parse_known_args(argv)
    return a, extra + a.extra_engine_arg


def stamp(*paths):
    """What a prepared file was made from: a new download is prepared again."""
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths]


def key(path):
    """A name for what's prepared from ``path``, whose own can be another folder's too."""
    return hashlib.sha256(str(path).encode()).hexdigest()[:8]


def made_from(record, source):
    try:
        return json.loads(record.read_text()) == source
    except (OSError, ValueError):
        return False


def index_gguf(terminal, data, shard1, shard2):
    """The engine's index of a GGUF and its tokenizer (0.4 GB; the experts are read from the GGUF)."""
    pack = data / "packs" / f"{SHARD1.sub('', shard1.name).lower()}-{key(shard1)}"
    source = stamp(shard1, shard2)
    if made_from(pack / ".source.json", source) and (pack / "native_experts.txt").is_file():
        return pack
    print(f"[strata] indexing {shard1.name} into {pack}", flush=True)
    tmp = pack.with_name(f"{pack.name}.{os.getpid()}.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, str(terminal / "tools/iq_pack.py"), "--gguf", str(shard1),
                        "--out", str(tmp), "--compat-bf16", "--direct-native"],
                       check=True, cwd=terminal, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        (tmp / ".source.json").write_text(json.dumps(source))
        shutil.rmtree(pack, ignore_errors=True)
        tmp.rename(pack)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return pack


def pack_drafter(data, draft):
    """The engine's file for a DFlash2 drafter: ``draft`` itself when it's packed, else made from its folder."""
    if draft.is_file():
        return draft
    weights, cfg = draft / "model.safetensors", draft / "config.json"
    out = data / "dflash2" / f"{key(draft)}.q4_0.pack"
    record, source = out.with_suffix(".json"), stamp(weights, cfg)
    if out.is_file() and made_from(record, source):
        return out
    print(f"[strata] packing the drafter {draft} into {out}", flush=True)
    from strata_control import drafting_fetch
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        drafting_fetch._packer().pack(str(weights), str(cfg), str(tmp), say=lambda *_: None, q4=True)
        tmp.rename(out)
    finally:
        tmp.unlink(missing_ok=True)
    record.write_text(json.dumps(source))
    return out


def engine_args(a, extra, pack, shard1, shard2, profile, vision):
    args = ["--pack", str(pack), "--native", str(shard1), "--ple-gguf", str(shard2),
            "--expert-profile", str(profile), "--expert-cache", "auto",
            "--kv", KV.get(a.kv_cache, a.kv_cache or "int8"), "--max-context", a.ctx_size]
    # Prompts are read in the largest pieces that fit, up to 16k tokens: 16-20% faster at 120-250k
    # tokens than in the original's 4,096, in the same memory (4090, 2027-01-02).
    for flag, value in (("--prefill", "auto:16384"), ("--vram-reserve-mib", "512")):
        if flag not in extra:
            args += [flag, value]
    return args + (["--vision"] if vision else [])


def config(a, extra, args, root, data, pack, shard1, draft, vision, log):
    drafting = a.drafting or ("dflash2" if draft else "off")
    cfg = {"exe": str(root / "strata"), "args": args, "cwd": str(root / "terminal"),
           "tokenizer": str(pack / "tokenizer"), "model_name": a.alias, "aliases": [a.alias],
           "arch": "qwen4exp_q4_lite", "log": str(log), "lib_dirs": [], "port": int(a.port),
           "drafting": drafting, "effort": "high", "thinking": "off" if a.reasoning == "off" else "on",
           "ui_thinking_written": "on", "open_browser": False}
    if extra:
        cfg["user_args"] = extra
    if a.parallel:
        cfg["parallel"] = int(a.parallel)
    if drafting == "dflash2":
        cfg["draft_model"] = str(draft)
    if vision:
        cfg["vision"] = {"exe": str(root / "strata-vision"), "mmproj": str(vision), "model": str(shard1),
                         "gpu": True, "max_tokens": int(a.vision_tokens or VISION_TOKENS),
                         "threads": min(16, os.cpu_count() or 1)}
    return cfg


def main(argv):
    a, extra = parse(argv)
    root = Path(__file__).resolve().parents[1]
    terminal, data = root / "terminal", Path(a.prepare_dir).resolve() / "original"
    shard1 = Path(a.model).absolute()
    if not SHARD1.search(shard1.name):
        sys.exit(f"[strata] error: {shard1.name}: the original Strata is set up here for Qwen4 GGUFs in two "
                 "files (…-00001-of-00002.gguf)")
    shard2 = shard1.with_name(re.sub(r"-00001-of-", "-00002-of-", shard1.name, flags=re.IGNORECASE))
    for f in (shard1, shard2):
        if not f.is_file():
            sys.exit(f"[strata] error: no such file: {f}")
    if a.drafting == "dflash2" and not a.draft_model:
        sys.exit("[strata] error: --drafting dflash2 needs --draft-model")
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from strata_control import qwen4_family
    header = qwen4_family.validate_gguf_header_before_copy(shard1, "cuda")
    if not header.get("ok"):
        sys.exit(f"[strata] error: {shard1.name}: {header.get('error') or 'not a GGUF this Strata serves'}")
    pack = index_gguf(terminal, data, shard1, shard2)
    profile = data / "expert-profile-40x256.bin"
    qwen4_family.ensure_gguf_profile(profile, backend="cuda")
    draft = pack_drafter(data, Path(a.draft_model)) if a.draft_model and a.drafting in (None, "dflash2") else None
    vision = None if a.no_vision else next(
        (d / n for d in (shard1.parent, shard1.parent.parent) for n in MMPROJ if (d / n).is_file()), None)

    run = data / "run" / f"{re.sub(r'[^A-Za-z0-9._-]', '_', a.alias)}-{a.port}"
    run.mkdir(parents=True, exist_ok=True)
    log = run / "engine.log"
    log.unlink(missing_ok=True)             # this start's only
    args = engine_args(a, extra, pack, shard1, shard2, profile, vision)
    cfg = config(a, extra, args, root, data, pack, shard1, draft, vision, log)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))

    # Keep the end of the shared instructions from their first read on, also when some experts stay in RAM:
    # the second new chat reuses them, not the third.
    os.environ.setdefault("STRATA_ROOT_CKPT_EXACT", "1")
    # Its own settings and state stay out of the user's (an app or `strata` of theirs has some too).
    home = data / "home"
    for name, sub in (("HOME", ""), ("XDG_CONFIG_HOME", ".config"), ("XDG_STATE_HOME", ".local/state"),
                      ("XDG_DATA_HOME", ".local/share"), ("XDG_CACHE_HOME", ".cache")):
        (home / sub).mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(home / sub)
    sys.argv = [str(terminal / "serve/server.py"), "--engine", "strata", "--config", str(run / "config.json"),
                "--host", a.host, "--port", a.port, "--no-api-key"]
    os.chdir(terminal)
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
