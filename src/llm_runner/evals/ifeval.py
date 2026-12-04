"""IFEval's verifiable instructions (google-research instruction_following_eval,
Apache-2.0), the strict variant: the response as given, every instruction of
a prompt must hold. `language:response_language` needs a language detector and
is left out of the shipped items; English checks don't run one either."""
from __future__ import annotations

import json
import re
from typing import Callable

_WORD = re.compile(r"\w+")


def _count_words(text: str) -> int:
    return len(_WORD.findall(text))


# IFEval's sentence splitter, simplified: no breaks after common abbreviations,
# initials or decimals.
_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Inc|Ltd|Co)\.$", re.I)


def _count_sentences(text: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", text.strip())
    n = 0
    for k, p in enumerate(parts):
        if not p.strip():
            continue
        if k + 1 < len(parts) and (_ABBREV.search(p) or re.search(r"\b[A-Z]\.$", p)):
            continue
        n += 1
    return n


def _relation(actual: int, relation: str, n: int) -> bool:
    return actual < n if relation == "less than" else actual >= n


def no_comma(v: str, **_) -> bool:
    return "," not in v


def number_words(v: str, relation: str, num_words: int, **_) -> bool:
    return _relation(_count_words(v), relation, num_words)


def number_sentences(v: str, relation: str, num_sentences: int, **_) -> bool:
    return _relation(_count_sentences(v), relation, num_sentences)


def forbidden_words(v: str, forbidden_words: list[str], **_) -> bool:
    return not any(re.search(r"\b" + re.escape(w) + r"\b", v, re.I) for w in forbidden_words)


def number_highlighted_sections(v: str, num_highlights: int, **_) -> bool:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double) >= num_highlights


def frequency(v: str, keyword: str, frequency: int, relation: str, **_) -> bool:
    return _relation(len(re.findall(re.escape(keyword), v, re.I)), relation, frequency)


def repeat_prompt(v: str, prompt_to_repeat: str, **_) -> bool:
    return v.strip().lower().startswith(prompt_to_repeat.strip().lower())


def quotation(v: str, **_) -> bool:
    v = v.strip()
    return len(v) > 1 and v[0] == '"' and v[-1] == '"'


def english_lowercase(v: str, **_) -> bool:
    return v.islower()


def existence(v: str, keywords: list[str], **_) -> bool:
    return all(re.search(re.escape(k), v, re.I) for k in keywords)


def title(v: str, **_) -> bool:
    return any(t.strip("<>").strip() for t in re.findall(r"<<[^\n]+>>", v))


def letter_frequency(v: str, letter: str, let_frequency: int, let_relation: str, **_) -> bool:
    return _relation(v.lower().count(letter.lower()), let_relation, let_frequency)


def number_bullet_lists(v: str, num_bullets: int, **_) -> bool:
    bullets = re.findall(r"^\s*\*[^\*].*$", v, re.M) + re.findall(r"^\s*-.*$", v, re.M)
    return len(bullets) == num_bullets


def number_placeholders(v: str, num_placeholders: int, **_) -> bool:
    return len(re.findall(r"\[.*?\]", v)) >= num_placeholders


def number_paragraphs(v: str, num_paragraphs: int, **_) -> bool:
    paras = re.split(r"\s?\*\*\*\s?", v)
    n = len(paras)
    for k, p in enumerate(paras):
        if not p.strip():
            if k in (0, len(paras) - 1):
                n -= 1
            else:
                return False
    return n == num_paragraphs


def end_checker(v: str, end_phrase: str, **_) -> bool:
    return v.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def postscript(v: str, postscript_marker: str, **_) -> bool:
    m = postscript_marker.strip().lower()
    if m == "p.p.s":
        pat = r"\s*p\.\s?p\.\s?s.*$"
    elif m == "p.s.":
        pat = r"\s*p\.\s?s\..*$"
    else:
        pat = r"\s*" + re.escape(m) + r".*$"
    return bool(re.findall(pat, v.lower(), re.M))


def english_capital(v: str, **_) -> bool:
    return v.isupper()


def capital_word_frequency(v: str, capital_frequency: int, capital_relation: str, **_) -> bool:
    caps = [w for w in _WORD.findall(v) if w.isupper()]
    return _relation(len(caps), capital_relation, capital_frequency)


def two_responses(v: str, **_) -> bool:
    parts = v.split("******")
    valid = []
    for k, p in enumerate(parts):
        if not p.strip():
            if k not in (0, len(parts) - 1):
                return False
        else:
            valid.append(p)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def json_format(v: str, **_) -> bool:
    v = v.strip()
    for pre in ("```json", "```Json", "```JSON", "```"):
        v = v.removeprefix(pre)
    v = v.removesuffix("```").strip()
    try:
        json.loads(v)
    except ValueError:
        return False
    return True


def multiple_sections(v: str, section_spliter: str, num_sections: int, **_) -> bool:
    sections = re.split(r"\s?" + re.escape(section_spliter) + r"\s?\d+\s?", v)
    return len(sections) - 1 >= num_sections


def nth_paragraph_first_word(v: str, num_paragraphs: int, nth_paragraph: int,
                             first_word: str, **_) -> bool:
    paras = re.split(r"\n\n", v)
    if sum(1 for p in paras if p.strip()) != num_paragraphs:
        return False
    if nth_paragraph > len(paras):
        return False
    para = paras[nth_paragraph - 1].strip()
    if not para:
        return False
    word = para.split()[0].strip().lstrip("'").lstrip('"')
    got = ""
    for ch in word:
        if ch in ".,?!'\"":
            break
        got += ch.lower()
    return got == first_word.lower()


def constrained_response(v: str, **_) -> bool:
    v = v.strip()
    return any(o in v for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


CHECKS: dict[str, Callable[..., bool]] = {
    "punctuation:no_comma": no_comma,
    "length_constraints:number_words": number_words,
    "length_constraints:number_sentences": number_sentences,
    "length_constraints:number_paragraphs": number_paragraphs,
    "length_constraints:nth_paragraph_first_word": nth_paragraph_first_word,
    "keywords:forbidden_words": forbidden_words,
    "keywords:frequency": frequency,
    "keywords:existence": existence,
    "keywords:letter_frequency": letter_frequency,
    "detectable_format:number_highlighted_sections": number_highlighted_sections,
    "detectable_format:title": title,
    "detectable_format:number_bullet_lists": number_bullet_lists,
    "detectable_format:json_format": json_format,
    "detectable_format:multiple_sections": multiple_sections,
    "detectable_format:constrained_response": constrained_response,
    "combination:repeat_prompt": repeat_prompt,
    "combination:two_responses": two_responses,
    "startend:quotation": quotation,
    "startend:end_checker": end_checker,
    "change_case:english_lowercase": english_lowercase,
    "change_case:english_capital": english_capital,
    "change_case:capital_word_frequency": capital_word_frequency,
    "detectable_content:postscript": postscript,
    "detectable_content:number_placeholders": number_placeholders,
}


def check(response: str, instructions: list[str], kwargs: list[dict]) -> tuple[bool, str]:
    """All instructions hold; else the first that doesn't."""
    for iid, kw in zip(instructions, kwargs):
        fn = CHECKS.get(iid)
        if fn is None:
            return False, f"unsupported instruction {iid}"
        try:
            ok = fn(response, **kw)
        except (TypeError, ValueError, re.error) as e:
            return False, f"{iid}: {e}"
        if not ok:
            return False, iid.split(":", 1)[1]
    return True, ""
