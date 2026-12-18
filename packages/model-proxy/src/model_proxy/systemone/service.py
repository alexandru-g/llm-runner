"""Request → profile rows → llama-server → unified response."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from model_proxy.core import images as imagelib
from model_proxy.systemone.backend import LlamaServer
from model_proxy.core.errors import ApiError, too_long
from model_proxy.systemone import calibration
from model_proxy.systemone.profiles.base import Profile, Row
from model_proxy.systemone.questions import parse_request

# Extra top-n entries requested beyond the number of labels. The labels are
# biased to the top (see LlamaServer.next_token_logprobs); the margin is slack.
N_PROBS_MARGIN = 64


class SystemoneService:
    """What :mod:`model_proxy.core.server` needs from a decision service."""
    kind = "systemone"
    post_paths = ("/v1/systemone", "/v1/decisions")

    @property
    def model_id(self) -> str:
        return self.profile.id

    @property
    def backend_url(self) -> str:
        return self.backend.url

    # which weights answer (calibration.model_key); set when serving
    model_key: str = ""

    def handle(self, body) -> dict:
        return self.decide(body)

    def _calibrate(self, body, questions, raws: dict[str, list[float]], answers: dict,
                   warnings: list[dict]) -> dict | None:
        """Apply the request's ``calibration``, if it has one: the response's
        ``calibration`` summary, or None."""
        cal = body.get("calibration") if isinstance(body, dict) else None
        if cal is None:
            return None
        summary, more = calibration.apply(calibration.check(cal), self.model_key, questions,
                                          raws, answers)
        warnings.extend(more)
        return summary


class DecisionService(SystemoneService):
    def __init__(self, profile: Profile, backend: LlamaServer, *, n_ctx: int,
                 n_probs: int = 128, cache: str = "off", concurrency: int = 1,
                 vision: bool = False):
        self.profile = profile
        self.vision = vision          # llama-server has a vision projector loaded
        self.backend = backend
        self.n_ctx = n_ctx
        profile.n_ctx = n_ctx
        self.n_probs = n_probs
        self.cache = cache            # "off" | "request"
        self.concurrency = max(1, concurrency)

    def _run_row(self, row: Row, first: bool) -> tuple[list[float], list[str]]:
        n = max(self.n_probs, len(row.label_ids) + N_PROBS_MARGIN)
        # Never reuse a prompt cache across requests: on Gemma 4 (sliding
        # window) that changed answers depending on what the slot held before.
        cache_prompt = self.cache == "request" and not first
        top = self.backend.next_token_logprobs(row.ids, n_probs=n, cache_prompt=cache_prompt,
                                               label_ids=row.label_ids,
                                               text=row.text, images=row.images,
                                               extra_tokens=row.extra_tokens)
        floor = min(top.values())
        missing = [i for i in row.label_ids if i not in top]
        # Only a label whose probability underflowed (about 100 nats below the
        # best one) can be missing. It is at most as likely as the least likely
        # one returned; use that bound (it can only overstate a tiny probability).
        return [top.get(i, floor) for i in row.label_ids], [str(i) for i in missing]

    def decide(self, body) -> dict:
        t0 = time.monotonic()
        req = parse_request(body, self.profile.limits, self.profile.image_support)
        calibration.require(body, self.model_key, req.questions)     # a 422 before any work
        if req.images and not self.vision:
            raise ApiError(503, "vision_unavailable",
                           "this request has images, but llama-server runs without a vision "
                           "projector: restart the model with its mmproj")
        built = self.profile.build(req)
        for row in built.rows:
            n = len(row.ids) + row.extra_tokens
            if n + 1 > self.n_ctx:
                raise too_long(f"question {row.qid!r}: the prompt is {n} tokens; "
                               f"the model's context is {self.n_ctx}")

        rows = built.rows
        if self.concurrency == 1 or len(rows) == 1:
            results = [self._run_row(r, i == 0) for i, r in enumerate(rows)]
        else:
            first = self._run_row(rows[0], True)
            with ThreadPoolExecutor(self.concurrency) as pool:
                rest = list(pool.map(lambda r: self._run_row(r, False), rows[1:]))
            results = [first, *rest]

        warnings = list(built.warnings)
        if self.profile.image_support is None and imagelib.has_inline_images(req.state):
            warnings.append({"code": "image_read_as_text",
                             "message": "the state holds image data; this model reads it as text"})
        by_q: dict[str, dict[str, list[float]]] = {}
        for row, (lps, missing) in zip(rows, results):
            by_q.setdefault(row.qid, {})[row.tag] = lps
            if missing:
                warnings.append({"code": "label_outside_top_n", "question": row.qid,
                                 "row": row.tag, "token_ids": missing})

        answers, raws = {}, {}
        for q in req.questions:
            a = self.profile.answer(q, by_q[q.qid], **built.answer_kwargs)
            raws[q.qid] = self.profile.raw(q, by_q[q.qid])
            if q.qid in built.truncated:
                a["truncated"] = True
            if req.debug:
                a["debug"] = {"label_logprobs": by_q[q.qid], "raw": raws[q.qid],
                              "prompt_tokens": {r.tag: len(r.ids) for r in rows if r.qid == q.qid}}
            answers[q.qid] = a
        cal = self._calibrate(body, req.questions, raws, answers, warnings)

        input_tokens = (built.input_tokens if built.input_tokens is not None
                        else sum(len(r.ids) + r.extra_tokens for r in rows))
        return {
            "model": self.profile.id,
            **({"model_key": self.model_key} if req.debug or cal else {}),
            **({"calibration": cal} if cal else {}),
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0,
                      "backend_calls": len(rows),
                      **({"images": len(req.images)} if req.images else {})},
            "warnings": warnings,
            "latency_ms": round((time.monotonic() - t0) * 1000),
        }
