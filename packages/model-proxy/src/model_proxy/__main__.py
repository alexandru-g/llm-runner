"""``python -m model_proxy systemone|ocr ...``: the two proxies' CLIs."""
import sys

if len(sys.argv) < 2 or sys.argv[1] not in ("systemone", "ocr"):
    sys.exit("usage: python -m model_proxy systemone|ocr ARGS")
kind = sys.argv.pop(1)
if kind == "ocr":
    from model_proxy.ocr.cli import main
else:
    from model_proxy.systemone.cli import main
main()
