"""The model line-of-business detector: reads a policy's pages in groups until it
is sure, reasons from what the pages show, and quotes its evidence - every quote
checked against the page's OCR text (spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md
section 1, workstream A2).

Why a second detector beside the text one: many policies never print their line
in plain words, and the model can reason from indirect evidence (payroll by class
code is workers' compensation, VINs and drivers are a vehicle line). Why the
quotes: a model's line with no evidence is a silent mistake waiting to happen, so
the model must point at the words that show the line, and a quote the page does
not print is dropped (``lob:model_quote_not_found``) and the line it supported
cannot be sure.

How a line's confidence is computed, per page group:

1. ``stated`` - the ``confidence`` the model wrote for the line (clamped to 0..1).
2. ``token`` - when the backend returned logprobs, the probability of the line
   value's own tokens (:func:`serving.doc_type_classifier.value_confidence`).
   The line's confidence is ``min(stated, token)``: a line written hesitantly
   cannot claim to be sure, and a line the model itself calls unsure stays
   unsure. Without logprobs it is ``stated`` alone.
3. :func:`verify_quotes` caps it: no verified quote -> at most 0.5; no page text
   to check against (image only, or the cited pages carry none) -> at most 0.6.
   Both caps sit below any sensible ``sure`` bar, so only a line with a quote the
   page prints can be sure.

Across groups a line keeps its highest verified confidence and accumulates its
evidence. The detector stops at the first group after which exactly one line is
sure and no package was seen; a package (the model said so, or two lines are sure)
keeps it reading every page so every part is found.

Each group is asked on its own pages only - it is not told what earlier groups
found - so a training row (workstream A6: :func:`detection_messages` +
:func:`detection_answer`) is exactly what serving sends; the merge across groups
is code, not the model.
"""

from __future__ import annotations

import html
import json
import logging
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from contracts.page_text import EMPTY_PAGE_TEXT, PAGE_MARKER
from serving.lob_detection.types import (
    FLAG_QUOTE_NOT_FOUND,
    FLAG_QUOTE_NOT_LINE_EVIDENCE,
    DetectorResult,
    Evidence,
    LineFinding,
)

log = logging.getLogger(__name__)

#: The system prompt (part of the prompt hash, as every .jinja under prompts/ is).
DETECTION_TEMPLATE = "lob_detection/system.jinja"

#: The catch-all line: named only when no candidate line fits.
OTHER_LINE = "other"

#: Most lines one answer may name, and most quotes per line (``maxItems`` in the
#: decoding schema - a runaway list is cut at decode time, not after it).
MAX_LINES = 6
MAX_EVIDENCE = 4

#: The answer's token limit: a few lines, a few short quotes, three sentences.
DETECTION_MAX_TOKENS = 1024

#: A line with no verified quote can be at most this sure.
UNVERIFIED_CAP = 0.5
#: A line whose quotes cannot be checked (no page text) can be at most this sure.
IMAGE_ONLY_CAP = 0.6

#: A quote shorter than this (letters and digits only) is no evidence: two
#: characters match somewhere on almost any page.
MIN_QUOTE_CHARS = 3
#: A quote at least this long (letters and digits only) may match with its spaces
#: and punctuation ignored - "1,000,000" against "1000000", "CG 00 01" against
#: "CG0001". Shorter quotes must match on word boundaries.
COMPACT_MATCH_CHARS = 8

#: Notes a person reads (DetectorResult.notes). The quote-not-found note carries
#: the shared review flag.
NOTE_QUOTE_NOT_FOUND = FLAG_QUOTE_NOT_FOUND
NOTE_QUOTE_NEIGHBOUR = "lob:model_quote_neighbour_page"
NOTE_UNVERIFIABLE = "lob:model_quotes_unverifiable"
NOTE_NO_EVIDENCE = "lob:model_no_evidence"
NOTE_UNKNOWN_LINE = "lob:model_unknown_line"
NOTE_GROUP_FAILED = "lob:model_group_failed"
NOTE_NO_ANSWER = "lob:model_no_answer"
NOTE_PACKAGE_UNSUPPORTED = "lob:model_package_unsupported"
NOTE_NOT_LINE_EVIDENCE = FLAG_QUOTE_NOT_LINE_EVIDENCE

#: How a kept quote was checked (the ``check`` key of a cleaned answer's evidence).
CHECK_PAGE = "page"                # printed on the page it cites
CHECK_NEIGHBOUR = "neighbour"      # printed on the page before or after; ``page`` moved there
CHECK_UNVERIFIABLE = "unverifiable"  # no text to check it against


class DetectionAnswerError(ValueError):
    """The model's answer (or a training target) is not the detection JSON."""


# --------------------------------------------------------------------------
# The question
# --------------------------------------------------------------------------


def detection_meanings() -> dict[str, str]:
    """Every line's meaning from configs/lob_meanings.yaml, the lines read against
    ``_fallback.json`` included (``common.prompts.lob_meanings`` keeps only the lines
    with a schema of their own, for the classifier)."""
    from common.config import CONFIG_DIR, load_yaml

    meanings = load_yaml(CONFIG_DIR / "lob_meanings.yaml").get("lines") or {}
    return {str(line): str(text) for line, text in meanings.items()}


def detection_lines(lines: Sequence[str] | None) -> list[str]:
    """The candidate lines, ``other`` last: every adapter line by default
    (``common.lob.adapter_lines``), else the lines given. A line with no meaning
    is refused - the model cannot choose a line it is not told the meaning of."""
    from common.lob import adapter_lines

    chosen = sorted(adapter_lines()) if lines is None else list(dict.fromkeys(lines))
    meanings = detection_meanings()
    missing = sorted(line for line in chosen if line != OTHER_LINE and line not in meanings)
    if missing:
        raise ValueError(
            f"no meaning for line(s) {missing} in configs/lob_meanings.yaml: the detector shows each line "
            "with what it is, and a line with no meaning cannot be chosen fairly"
        )
    return [line for line in chosen if line != OTHER_LINE] + [OTHER_LINE]


def render_detection_prompt(lines: Sequence[str], *, text: bool) -> str:
    """The system prompt for ``lines`` (:func:`detection_lines` order); ``text`` says
    whether the pages carry their OCR text."""
    from common.prompts import _env

    candidates = detection_lines(lines)
    meanings = detection_meanings()
    return _env().get_template(DETECTION_TEMPLATE).render(
        lines=[(line, meanings[line]) for line in candidates if line != OTHER_LINE],
        names=candidates,
        text=text,
    ).strip()


def detection_messages(
    image_paths: Sequence[str],
    page_texts: Sequence[str] | None,
    pages: Sequence[int],
    total_pages: int,
    lines: Sequence[str],
) -> list[dict[str, Any]]:
    """The messages for one page group - the same for serving and for a training row.

    The system prompt, then one user turn interleaving each page's image and its
    ``<page N of M>`` marker with that page's text, as
    :func:`inference_core.input_builder.build_messages` lays pages out. Without
    text (``page_texts`` None: image only) the marker stays alone. ``pages`` are
    the true page numbers of the images; ``total_pages`` the whole document's.
    """
    from inference_core.input_builder import _image_block

    if not image_paths:
        raise ValueError("a detection question needs at least one page image")
    if len(pages) != len(image_paths):
        raise ValueError(f"{len(pages)} page number(s) against {len(image_paths)} page image(s)")
    if page_texts is not None and len(page_texts) != len(image_paths):
        raise ValueError(
            f"{len(page_texts)} page text(s) against {len(image_paths)} page image(s): one text per image, "
            "or the pairing shifts every page's text onto the wrong image"
        )
    if total_pages < max(pages):
        raise ValueError(f"total_pages={total_pages} is below page {max(pages)}")

    content: list[dict[str, Any]] = []
    for index, image in enumerate(image_paths):
        content.append(_image_block(image))
        marker = PAGE_MARKER.format(page=int(pages[index]), total=int(total_pages))
        if page_texts is None:
            content.append({"type": "text", "text": marker})
        else:
            text = page_texts[index] if (page_texts[index] or "").strip() else EMPTY_PAGE_TEXT
            content.append({"type": "text", "text": marker + "\n\n" + text})
    return [
        {"role": "system", "content": render_detection_prompt(lines, text=page_texts is not None)},
        {"role": "user", "content": content},
    ]


def detection_schema(lines: Sequence[str] | None) -> dict[str, Any]:
    """The JSON schema the answer is decoded against: the line an enum of the
    candidate lines and ``other``.

    Only keywords the repository already decodes with (``enum``, ``maxItems``,
    integer ``minimum``): a confidence outside 0..1 is clamped in code, and a long
    quote is harmless (it is checked against the page like any other).
    """
    candidates = detection_lines(lines)
    evidence = {
        "type": "object",
        "properties": {"page": {"type": "integer", "minimum": 1}, "quote": {"type": "string"}},
        "required": ["page", "quote"],
        "additionalProperties": False,
    }
    line = {
        "type": "object",
        "properties": {
            "line": {"type": "string", "enum": candidates},
            "confidence": {"type": "number"},
            "evidence": {"type": "array", "items": evidence, "maxItems": MAX_EVIDENCE},
        },
        "required": ["line", "confidence", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "lines": {"type": "array", "items": line, "maxItems": MAX_LINES},
            "package": {"type": "boolean"},
            "reasoning": {"type": "string"},
        },
        "required": ["lines", "package", "reasoning"],
        "additionalProperties": False,
    }


def detection_answer(lines_found: Sequence[dict[str, Any]], package: bool, reasoning: str) -> str:
    """The exact answer a training target holds: keys in the schema's order
    (``line``, ``confidence``, ``evidence`` [``page``, ``quote``]; then ``package``,
    ``reasoning``), written as the extraction targets are (``json.dumps`` defaults:
    ``", "`` and ``": "``, no newlines - data_pipeline/dataset_builder/build_jsonl.py).
    Refused (:class:`DetectionAnswerError`) when it does not match
    :func:`detection_schema` over every adapter line - a target the served decoder
    could never write would train the model on an impossible answer."""
    import jsonschema

    payload = {
        "lines": [
            {
                "line": str(item["line"]),
                "confidence": float(item["confidence"]),
                "evidence": [{"page": int(ev["page"]), "quote": str(ev["quote"])}
                             for ev in item.get("evidence") or ()],
            }
            for item in lines_found
        ],
        "package": bool(package),
        "reasoning": str(reasoning),
    }
    for item in payload["lines"]:
        if not 0.0 <= item["confidence"] <= 1.0:
            raise DetectionAnswerError(f"confidence {item['confidence']} for {item['line']!r} is outside 0..1")
    try:
        jsonschema.validate(payload, detection_schema(None))
    except jsonschema.ValidationError as exc:
        raise DetectionAnswerError(f"the detection target does not match the schema: {exc.message}") from exc
    return json.dumps(payload, ensure_ascii=False)


# --------------------------------------------------------------------------
# Reading the answer
# --------------------------------------------------------------------------


def parse_detection(
    text: str,
    lines: Sequence[str],
    *,
    tokens: Sequence[str] | None = None,
    logprobs: Sequence[float] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """The model's answer as ``{"lines": [...], "package", "reasoning"}`` and notes.

    Tolerates a fence or text around the object (as the classifier does). A line
    outside the candidates is dropped with a note (another spelling of a line -
    ``cpl``, ``classic_auto`` - is read as the line, ``common.lob.merge_line``); a
    line named twice is one line (the higher confidence, both quotes). Each line's
    confidence is ``min(stated, token probability)`` when logprobs are given (see
    the module docstring). Raises :class:`DetectionAnswerError` when the text holds
    no answer object at all.
    """
    from common.lob import merge_line
    from serving.doc_type_classifier import _json_object_span, value_confidence

    where = _json_object_span(text.strip())
    if where is None:
        raise DetectionAnswerError(f"the detection answer holds no JSON object ({len(text)} characters)")
    stripped = text.strip()
    try:
        payload = json.loads(stripped[where[0]:where[1]])
    except ValueError as exc:
        # Not quoted: the answer may hold the document's text.
        raise DetectionAnswerError(
            f"the detection answer is not JSON ({len(text)} characters; {type(exc).__name__})"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("lines"), list):
        raise DetectionAnswerError("the detection answer has no `lines` list")

    candidates = set(detection_lines(lines))
    token_list = list(tokens or ())
    logprob_list = list(logprobs or ())
    notes: list[str] = []
    merged: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(payload["lines"]):
        if not isinstance(item, dict):
            continue
        raw = item.get("line")
        name = merge_line(raw.strip().lower()) if isinstance(raw, str) else None
        if name not in candidates:
            notes.append(f"{NOTE_UNKNOWN_LINE}: the model named {str(raw)[:40]!r}, not a candidate line; dropped")
            continue
        try:
            confidence = min(1.0, max(0.0, float(item.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        if token_list:
            measured = value_confidence(text, token_list, logprob_list, f"lines[{index}].line")
            if measured is not None:
                confidence = min(confidence, measured)
        evidence = []
        for ev in item.get("evidence") or ():
            if not isinstance(ev, dict) or not isinstance(ev.get("quote"), str) or not ev["quote"].strip():
                continue
            try:
                page = int(ev.get("page"))
            except (TypeError, ValueError):
                continue
            evidence.append({"page": page, "quote": ev["quote"].strip()})
        if name in merged:
            merged[name]["confidence"] = max(merged[name]["confidence"], confidence)
            merged[name]["evidence"].extend(evidence)
        else:
            merged[name] = {"line": name, "confidence": confidence, "evidence": evidence}
    reasoning = payload.get("reasoning")
    return {
        "lines": list(merged.values()),
        "package": payload.get("package") is True,
        "reasoning": reasoning.strip() if isinstance(reasoning, str) else "",
    }, notes


# --------------------------------------------------------------------------
# Checking the quotes
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Normalised:
    """A text as quotes are matched against it: words, and letters-and-digits only."""

    spaced: str     # case folded, every run of non-letters-or-digits one space, padded with spaces
    compact: str    # case folded, letters and digits only


def _normalise(text: str) -> _Normalised:
    """Case, whitespace and punctuation ignored; HTML tags and entities (MinerU's
    tables) removed; Unicode compatibility forms folded (a ligature is its letters)."""
    plain = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    folded = unicodedata.normalize("NFKC", plain).casefold()
    words = "".join(ch if ch.isalnum() else " " for ch in folded).split()
    return _Normalised(spaced=" " + " ".join(words) + " ", compact="".join(words))


def _printed_in(quote: _Normalised, page: _Normalised) -> bool:
    if quote.spaced.strip() and quote.spaced in page.spaced:
        return True
    return len(quote.compact) >= COMPACT_MATCH_CHARS and quote.compact in page.compact


class _PageCache:
    """The pages quotes are checked against, read and normalised only when cited (the cited page and its two
    neighbours), once per page for the whole detection (R1 M2): with a ``ProgressivePages`` nothing beyond
    those pages is read from MinerU."""

    def __init__(self, page_texts: Mapping[int, str] | None) -> None:
        self.page_texts = page_texts
        self.normal: dict[int, _Normalised | None] = {}
        self.credits: dict[int, list[tuple[str, str]]] = {}

    def text(self, page: int) -> _Normalised | None:
        if page not in self.normal:
            raw = self.page_texts.get(page) if self.page_texts is not None and page in self.page_texts else None
            self.normal[page] = _normalise(raw) if isinstance(raw, str) and raw.strip() else None
        return self.normal[page]

    def credited(self, page: int) -> list[tuple[str, str]]:
        """``(line, compact quote)`` of each clue the text detector credits on ``page`` (its own rules)."""
        if page not in self.credits:
            found: list[tuple[str, str]] = []
            raw = self.page_texts.get(page) if self.page_texts is not None and page in self.page_texts else None
            if isinstance(raw, str) and raw.strip():
                try:
                    from serving.lob_detection.text_detector import page_evidence

                    found = [(e.line, _normalise(e.quote).compact) for e in page_evidence(page, raw)]
                except Exception:  # noqa: BLE001 - without the rules the word rule alone decides strength
                    found = []
            self.credits[page] = found
        return self.credits[page]


def _strong(line: str, normal: _Normalised, page: int, pages: _PageCache) -> bool:
    """Whether a quote printed on its cited page can make its line sure: the text detector credits those words,
    on that page, to that same line (its own rules: a title, a form, an indirect clue ...). Nothing else - not
    "Policy", "100", "Policy Number" or "All other terms and conditions remain unchanged", which any page prints,
    nor another line's evidence (R1 M1, decided round 3)."""
    def overlaps(compact: str) -> bool:
        return bool(compact) and (compact in normal.compact or normal.compact in compact)

    return any(credited == line and overlaps(compact) for credited, compact in pages.credited(page))


def verify_quotes(answer: dict[str, Any], page_texts: Mapping[int, str] | None, *,
                  pages: _PageCache | None = None) -> tuple[dict[str, Any], list[str]]:
    """``answer`` with every quote checked against the page text, and the notes.

    A quote counts when its normalised text (:func:`_normalise`) is printed on the
    page it cites; printed on the page before or after instead, it is kept with its
    page moved there and a note (``lob:model_quote_neighbour_page``) - an
    off-by-one page is a numbering slip, not an invention - but it never makes its
    line sure. Anything else is dropped with a ``lob:model_quote_not_found`` note. A
    line left with no verified quote keeps at most :data:`UNVERIFIED_CAP`. Where there
    is no text to check against (no page text at all - image only - or none on the
    cited page and its neighbours), the quote is kept as ``unverifiable`` and its line
    capped at :data:`IMAGE_ONLY_CAP`, with a note. Each kept quote carries ``check``
    (``page`` | ``neighbour`` | ``unverifiable``) and ``strong`` (:func:`_strong`:
    whether it can make its line sure). Only the cited pages and their neighbours are
    read (``pages``: the cache one detection shares).
    """
    pages = pages or _PageCache(page_texts)
    notes: list[str] = []
    cleaned_lines: list[dict[str, Any]] = []
    no_text = not page_texts
    if no_text:
        notes.append(f"{NOTE_UNVERIFIABLE}: no page text to check the model's quotes against; "
                     f"every line's confidence capped at {IMAGE_ONLY_CAP}")
    for item in answer.get("lines") or ():
        line, confidence = item["line"], float(item["confidence"])
        kept: list[dict[str, Any]] = []
        for ev in item.get("evidence") or ():
            page, quote = int(ev["page"]), str(ev["quote"])
            normal = _normalise(quote)
            if len(normal.compact) < MIN_QUOTE_CHARS:
                notes.append(f"{NOTE_QUOTE_NOT_FOUND}: {line} quote on page {page} is too short to be evidence; dropped")
                continue
            near = [] if no_text else [p for p in (page, page - 1, page + 1) if pages.text(p) is not None]
            if not near:
                kept.append({"page": page, "quote": quote, "check": CHECK_UNVERIFIABLE, "strong": False})
                if not no_text:
                    notes.append(f"{NOTE_UNVERIFIABLE}: {line} quote on page {page}: no text on that page or its "
                                 f"neighbours to check it against")
                continue
            found = next((p for p in near if _printed_in(normal, pages.text(p))), None)
            if found == page:
                kept.append({"page": page, "quote": quote, "check": CHECK_PAGE,
                             "strong": _strong(line, normal, page, pages)})
            elif found is not None:
                kept.append({"page": found, "quote": quote, "check": CHECK_NEIGHBOUR, "cited_page": page,
                             "strong": False})
                notes.append(f"{NOTE_QUOTE_NEIGHBOUR}: {line} quote cited on page {page} is printed on page {found}")
            else:
                notes.append(f"{NOTE_QUOTE_NOT_FOUND}: {line} quote cited on page {page} is not printed there "
                             f"or on a neighbouring page; dropped")
        checks = {ev["check"] for ev in kept}
        if checks == {CHECK_UNVERIFIABLE}:
            confidence = min(confidence, IMAGE_ONLY_CAP)
        elif checks and not any(ev.get("strong") for ev in kept):
            # Printed, but no quote is this line's own evidence (boilerplate, another line's words, a neighbour
            # page): the line rests on nothing - capped as an unverified one, said, and held (round 3).
            if confidence > UNVERIFIED_CAP:
                notes.append(f"{NOTE_NOT_LINE_EVIDENCE}: no {line} quote is that line's own evidence on the page it "
                             f"cites (the text detector credits none of them to {line}); confidence capped at "
                             f"{UNVERIFIED_CAP}")
            confidence = min(confidence, UNVERIFIED_CAP)
        elif not checks:
            confidence = min(confidence, UNVERIFIED_CAP)
            if not item.get("evidence"):
                notes.append(f"{NOTE_NO_EVIDENCE}: the model named {line} with no quote; "
                             f"confidence capped at {UNVERIFIED_CAP}")
        cleaned_lines.append({"line": line, "confidence": confidence, "evidence": kept})
    return {"lines": cleaned_lines, "package": bool(answer.get("package")),
            "reasoning": str(answer.get("reasoning") or "")}, notes


# --------------------------------------------------------------------------
# Reading until sure
# --------------------------------------------------------------------------


_SIGNALS = {CHECK_PAGE: "model", CHECK_NEIGHBOUR: "model:neighbour_page", CHECK_UNVERIFIABLE: "model:unverified"}
#: A quote printed on its page that is not its line's evidence (_strong): shown as unverified, never as "model".
WEAK_SIGNAL = "model:not_line_evidence"


@dataclass
class _LineState:
    """What the groups read so far say about one line."""

    confidence: float = 0.0             # the highest any group gave it (capped where unverified)
    verified: bool = False              # some group quoted words the page prints
    verified_confidence: float = 0.0    # the highest a group with such a quote gave it: what "sure" reads
    evidence: list[Evidence] = field(default_factory=list)
    seen: set[tuple[int, str]] = field(default_factory=set)

    def add(self, line: str, item: dict[str, Any]) -> None:
        confidence = float(item["confidence"])
        self.confidence = max(self.confidence, confidence)
        # Only a strong quote on its own cited page makes a line sure (R1 M1): never a neighbour page's, never
        # a word printed on any page.
        if any(ev["check"] == CHECK_PAGE and ev.get("strong") for ev in item["evidence"]):
            self.verified = True
            self.verified_confidence = max(self.verified_confidence, confidence)
        for ev in item["evidence"]:
            key = (int(ev["page"]), _normalise(ev["quote"]).compact)
            if key in self.seen:
                continue
            self.seen.add(key)
            signal = WEAK_SIGNAL if ev["check"] == CHECK_PAGE and not ev.get("strong") else _SIGNALS[ev["check"]]
            self.evidence.append(Evidence(line=line, page=int(ev["page"]), quote=ev["quote"],
                                          signal=signal, weight=float(item["confidence"])))

    def finding(self, line: str) -> LineFinding:
        pages = sorted({e.page for e in self.evidence if e.signal not in (_SIGNALS[CHECK_UNVERIFIABLE], WEAK_SIGNAL)})
        return LineFinding(line=line, score=round(self.confidence, 4), evidence=tuple(self.evidence),
                           pages=tuple(pages))


def _units(lines: Sequence[str]) -> set[str]:
    """``lines`` counted as possible package parts: a confusable group that cannot be a package
    (configs/shared/lob_signals.yaml ``confusable_groups``, ``can_package: false``) counts once."""
    try:
        from serving.lob_detection.text_detector import load_signals

        comp = load_signals()["_compiled"]
    except Exception:  # noqa: BLE001 - without the rules every line counts on its own
        return set(lines)
    out: set[str] = set()
    for line in lines:
        group = comp.group_of.get(line)
        out.add(f"group{group}" if group is not None and not comp.group_packages[group] else line)
    return out


def detect_with_model(
    model: Any,
    generate: Callable[..., Any],
    *,
    image_paths: Sequence[str],
    page_texts: Mapping[int, str] | None,
    lines: Sequence[str] | None = None,
    batch_pages: int = 4,
    max_pages: int | None = None,
    adapter: str | None = None,
    sure: float = 0.9,
) -> DetectorResult:
    """Read the document's pages in groups of ``batch_pages`` (1-4, 5-8, ...) until sure.

    ``image_paths`` are every page's image in page order (page ``i`` is
    ``image_paths[i - 1]``); ``page_texts`` the OCR text by page number, None for
    image only. ``generate`` is ``inference_core.model_runner.generate`` (or a fake
    with its signature); ``adapter`` None reads with the base model alone
    (``NO_ADAPTER``): the line decides which adapter reads the policy, so none can
    be chosen yet. ``max_pages`` stops the reading early (tests, emergencies).

    Stops after the first group with exactly one line at verified confidence >=
    ``sure`` and no package seen. A package (the model said so, or two lines are
    sure) reads on to the end, so every part is found; it is reported only when at
    least two lines carry a verified quote (``lob:model_package_unsupported``
    otherwise). A group whose call fails or whose answer cannot be read is noted
    and skipped; when every group fails the result is empty, with a note - never
    an exception, so detection failing leaves the decision chain its other paths.
    """
    from inference_core.model_runner import NO_ADAPTER

    if batch_pages < 1:
        raise ValueError(f"batch_pages must be at least 1, not {batch_pages}")
    if not image_paths:
        raise ValueError("the model detector needs at least one page image")
    candidates = detection_lines(lines)
    schema = detection_schema(candidates)
    total = len(image_paths)
    last = total if max_pages is None else max(0, min(total, int(max_pages)))
    named_adapter = NO_ADAPTER if adapter is None else adapter

    states: dict[str, _LineState] = {}
    notes: list[str] = []
    cache = _PageCache(page_texts)
    read: list[int] = []
    reasoning = ""
    package_said = False

    def sure_lines() -> list[str]:
        return [line for line, state in states.items() if state.verified and state.verified_confidence >= sure]

    for start in range(1, last + 1, batch_pages):
        group = list(range(start, min(start + batch_pages - 1, last) + 1))
        span = f"pages {group[0]}-{group[-1]}"
        texts = None if page_texts is None else [page_texts.get(page) or "" for page in group]
        try:
            messages = detection_messages([image_paths[page - 1] for page in group], texts, group, total, candidates)
            result = generate(model, messages, adapter=named_adapter, json_schema=schema,
                              want_logprobs=False, max_new_tokens=DETECTION_MAX_TOKENS)
            answer, parse_notes = parse_detection(
                result.text, candidates,
                tokens=getattr(result, "tokens", None), logprobs=getattr(result, "token_logprobs", None),
            )
            # Inside the group's try (R1 M2): a page MinerU cannot read loses this group, not every group.
            cleaned, verify_notes = verify_quotes(answer, page_texts, pages=cache)
        except Exception as exc:  # noqa: BLE001 - one group failing must not lose the others (spec)
            notes.append(f"{NOTE_GROUP_FAILED}: {span}: {type(exc).__name__}: {str(exc)[:200]}")
            log.warning("line detection: the model's answer for %s failed (%s); group skipped", span,
                        type(exc).__name__)
            continue
        notes += [f"{span}: {note}" for note in parse_notes + verify_notes]
        for item in cleaned["lines"]:
            states.setdefault(item["line"], _LineState()).add(item["line"], item)
        read += group
        reasoning = cleaned["reasoning"] or reasoning
        package_said = package_said or cleaned["package"]
        found_sure = sure_lines()
        if not package_said and len(_units(found_sure)) == 1:
            break

    if not read:
        notes.append(f"{NOTE_NO_ANSWER}: no page group was read; the model detector has no answer")
        return DetectorResult(source="model", notes=tuple(notes))

    findings = tuple(sorted((state.finding(line) for line, state in states.items()),
                            key=lambda f: (-f.score, f.line)))
    verified = [f for f in findings if states[f.line].verified]
    found_sure = sure_lines()
    # Two lines of one confusable group (homeowners / dwelling_fire ...) are never two parts of one policy: the
    # text detector's rule (L4) - not sure between them, a person decides.
    package = len(_units(found_sure)) >= 2 or (package_said and len(_units([f.line for f in verified])) >= 2)
    if len(found_sure) >= 2 and len(_units(found_sure)) < 2:
        notes.append(f"{', '.join(sorted(found_sure))} are a confusable group and cannot both be parts of one "
                     "policy: not sure - a person decides")
    if package_said and not package:
        notes.append(f"{NOTE_PACKAGE_UNSUPPORTED}: the model called the policy a package, but fewer than two "
                     "lines carry a quote the pages print")
    if package:
        # The package is as sure as its second part.
        line, confidence = None, sorted((states[f.line].verified_confidence for f in verified), reverse=True)[1]
    elif len(found_sure) == 1:
        line, confidence = found_sure[0], states[found_sure[0]].verified_confidence
    elif len(found_sure) >= 2:
        line, confidence = None, max(states[name].verified_confidence for name in found_sure)
    else:
        line, confidence = None, findings[0].score if findings else 0.0
    return DetectorResult(
        source="model", findings=findings, pages_read=tuple(read), package=package, line=line,
        confidence=round(confidence, 4), reasoning=reasoning, notes=tuple(notes),
    )
