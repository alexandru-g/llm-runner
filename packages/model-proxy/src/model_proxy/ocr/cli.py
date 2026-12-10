"""``ocr-proxy`` command line: serve, spec, profiles, detect."""
from __future__ import annotations

import argparse
import json
import sys

from model_proxy import __version__
from model_proxy.ocr import profiles
from model_proxy.ocr.spec import build_spec, render_text


def _log(msg: str) -> None:
    print(f"ocr-proxy: {msg}", file=sys.stderr, flush=True)


def _profile(args, *, required: bool):
    if args.profile:
        try:
            return profiles.get(args.profile)
        except KeyError as e:
            raise SystemExit(e.args[0]) from None
    if args.model:
        found = profiles.detect(args.model)
        if found is None:
            raise SystemExit(f"no OCR profile matches {args.model}; pass --profile "
                             f"({', '.join(profiles.all_profiles())})")
        return found
    if required:
        raise SystemExit("pass --profile ID or --model PATH")
    return None


def cmd_serve(args) -> None:
    from model_proxy.core.server import serve
    from model_proxy.ocr.backend import ChatBackend
    from model_proxy.ocr.service import OcrService

    cls = _profile(args, required=True)
    backend = ChatBackend(args.backend, timeout=args.timeout)
    backend.wait_ready(args.wait_backend, log=_log)
    service = OcrService(cls(), backend, concurrency=args.concurrency,
                         max_tokens=args.max_tokens)
    _log(f"profile {cls.id} for {backend.model or args.backend} (context {backend.n_ctx}, "
         f"up to {service.max_tokens} tokens a page, {args.concurrency} page(s) at a time)")
    serve(service, build_spec(cls), args.host, args.port)


def cmd_spec(args) -> None:
    spec = build_spec(_profile(args, required=False))
    print(json.dumps(spec, indent=2, ensure_ascii=False) if args.json else render_text(spec))


def cmd_profiles(args) -> None:
    for pid, cls in profiles.all_profiles().items():
        print(f"{pid:<24} {cls.name:<24} {', '.join(cls.repos)}")


def cmd_detect(args) -> None:
    found = profiles.detect(args.model)
    if found is None:
        raise SystemExit(1)
    print(found.id)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ocr-proxy", description=__doc__)
    ap.add_argument("--version", action="version", version=f"ocr-proxy {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="serve /v1/ocr in front of a llama-server or vLLM")
    s.add_argument("--backend", required=True, help="its URL, e.g. http://127.0.0.1:8080")
    s.add_argument("--profile", help="profile id (default: from --model)")
    s.add_argument("--model", help="the served GGUF or checkpoint folder, to detect the profile")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8090)
    s.add_argument("--concurrency", type=int, default=1,
                   help="pages read at once (match the model server's slots)")
    s.add_argument("--max-tokens", type=int, default=None,
                   help="output tokens per page (default: the profile's, at most half the context)")
    s.add_argument("--timeout", type=float, default=600.0, help="per page, seconds")
    s.add_argument("--wait-backend", type=float, default=1800.0,
                   help="seconds to wait for the model server to load at startup")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("spec", help="print the client contract (optionally for one model)")
    s.add_argument("--profile")
    s.add_argument("--model")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_spec)

    s = sub.add_parser("profiles", help="list supported models")
    s.set_defaults(func=cmd_profiles)

    s = sub.add_parser("detect", help="print the profile id for a GGUF or checkpoint folder "
                                      "(exit 1 if none)")
    s.add_argument("model")
    s.set_defaults(func=cmd_detect)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
