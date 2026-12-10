"""Model-kind proxies in front of llama-server and vLLM: one API per kind
(``/v1/systemone`` for decision models, ``/v1/ocr`` for OCR models), the same
for every model of that kind. ``core`` holds what every kind shares."""
from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("model-proxy")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"
