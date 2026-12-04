"""The line a policy is read with: the caller's, else the detectors' (decision 2026-12-03).

    caller lob -> text detector (MinerU text) -> model detector (base model) -> fallback

:func:`decide_lob` is the one place the chain is decided, by the table in
Documentation/LOB_DETECTION_AND_PACKAGE_READ.md section 1, for every entry point (the Azure
API and worker, the RunPod endpoint, the testing extraction server). Every decision carries the
evidence that decided it, and anything not sure is held for a person (``needs_review``): no
single silent mistake.

* **A caller's line is used, always** (``source="caller"``). The text detector still reads it as
  a cheap cross-check (``caller_check``): sure of another line and finding nothing for the
  caller's, it flags ``lob:caller_disagrees`` and holds the job - it never overrides. A caller's
  list of lines is a package; ``commercial_package`` with no parts known has its parts detected.
* **No caller line**: the text detector, then the model detector (always, when a base model is
  there to ask), then the table. A package (two lines or more, from either) is ``lob = [lines]``,
  ``package=True`` and always held. Nothing found is ``lob=None``: read against
  ``_fallback.json``, flagged ``lob:undetected``, held.
* **Mode** (``routing.lob_detection.mode`` in configs/inference/vllm_serving.yaml): ``off`` - a
  policy with no line is refused, as before detection; ``shadow`` (the default until measured,
  D4) - detect and use, but every detected decision is held for review; ``on`` - agreeing, sure
  detections go straight through.

The page text the detectors read is MinerU's, read progressively from page 1
(:class:`ProgressivePages`) and kept for the extraction afterwards
(:class:`CachingReader`): no page is read twice. The detectors themselves are
``text_detector.detect_from_text`` and ``model_detector.detect_with_model``, imported when first
used; a detector that fails is a detector that found nothing (logged, noted on the decision),
never a failed extraction - the decision then holds the job for review.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

from serving.lob_detection.types import (
    FLAG_CALLER_DISAGREES,
    FLAG_DETECTED_MODEL,
    FLAG_DETECTED_TEXT,
    FLAG_DISAGREE,
    FLAG_FULL_READ_DIFFERS,
    FLAG_PACKAGE,
    FLAG_PACKAGE_READ_UNAVAILABLE,
    FLAG_TEXT_DETECTOR_FAILED,
    FLAG_UNCERTAIN,
    FLAG_UNDETECTED,
    DetectorResult,
    Evidence,
    LobDecision,
)

log = logging.getLogger(__name__)

#: ``routing.lob_detection.mode`` values, in order of trust.
MODES = ("off", "shadow", "on")

#: A caller's line that names a package without its parts: its parts are detected.
COMMERCIAL_PACKAGE = "commercial_package"

#: Lines that are never a document's detected single line nor a package part: the package itself, the
#: businessowners policy as a whole (read as its boppr / bopgl parts) and the catch-all. The model detector is
#: not offered them; a package of them is a package of its parts.
NOT_DETECTED_LINES = frozenset({COMMERCIAL_PACKAGE, "business_owners", "other"})

#: Flags that are information, not doubt. Any other flag on a decision holds the job for a person (no single
#: silent mistake): model notes (quote not found, group failed, package unsupported ...), disagreements,
#: uncertain / undetected, a package, a full read that differs, a failed text detector.
INFORMATIONAL_FLAGS = frozenset({FLAG_DETECTED_TEXT, FLAG_DETECTED_MODEL, "lob:model_quote_neighbour_page"})

#: The largest run of pages one progressive read asks MinerU for.
MAX_RUN_PAGES = 32

#: A flag name inside a detector note (``pages 1-4: lob:model_quote_not_found: ...``): the flag joins the
#: decision (G6) - wherever the note carries it (the model detector prefixes each note with its page group),
#: but only a flag the detectors define (:func:`_note_flag_names`), never a word the model wrote.
NOTE_FLAG = re.compile(r"(?<![A-Za-z0-9_:])((?:lob|package):[a-z0-9_]+)(?![a-z0-9_])")


class DetectionError(ValueError):
    """A line decision that cannot be made as configured: no caller line while detection is off."""


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionSettings:
    """``routing.lob_detection`` in configs/inference/vllm_serving.yaml. Refused when malformed."""

    mode: str = "shadow"
    #: The text detector is sure of its line at or above this score. There is no "text alone" bar: in mode
    #: ``on`` only the text and the model agreeing go straight through (spec section 7, G5); the text alone,
    #: however sure, is held.
    text_sure: float = 0.90
    #: The model detector is sure of its line (with verified quotes) at or above this confidence.
    model_sure: float = 0.90
    #: Below this the model's line is no candidate at all (noise, not a weak reading).
    model_uncertain: float = 0.60
    #: Pages per model call, and the first run of pages read for the text detector.
    batch_pages: int = 4
    #: The most pages either detector reads; None: until sure (D5). For tests and emergencies.
    max_pages: int | None = None
    #: A caller's line is cross-checked by the text detector (``lob:caller_disagrees``).
    caller_check: bool = True

    def __post_init__(self) -> None:
        from common.config import ConfigError

        where = "routing.lob_detection in configs/inference/vllm_serving.yaml"
        if self.mode not in MODES:
            raise ConfigError(f"{where}: mode is {self.mode!r}; expected one of {list(MODES)}")
        for name in ("text_sure", "model_sure", "model_uncertain"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ConfigError(f"{where}: {name} is {value!r}; expected a number from 0 to 1")
        if self.model_uncertain > self.model_sure:
            raise ConfigError(f"{where}: model_uncertain ({self.model_uncertain}) is above model_sure "
                              f"({self.model_sure})")
        if isinstance(self.batch_pages, bool) or not isinstance(self.batch_pages, int) or self.batch_pages < 1:
            raise ConfigError(f"{where}: batch_pages is {self.batch_pages!r}; expected a whole number of at least 1")
        if self.max_pages is not None and (isinstance(self.max_pages, bool) or not isinstance(self.max_pages, int)
                                           or self.max_pages < 1):
            raise ConfigError(f"{where}: max_pages is {self.max_pages!r}; expected null (no limit) or a whole "
                              "number of at least 1")
        if not isinstance(self.caller_check, bool):
            raise ConfigError(f"{where}: caller_check is {self.caller_check!r}; expected true or false")


def detection_settings(config: Mapping[str, Any] | None = None) -> DetectionSettings:
    """``routing.lob_detection`` from the serving config (``config``: an already loaded one).

    Absent, the defaults of :class:`DetectionSettings` (mode ``shadow``). An unknown key is refused,
    not ignored - a misspelt threshold would otherwise sit at its default without a word. The older
    classifier detection (``routing.detect_lob``, the zero-shot classifier's line) still works, but
    only with this mode ``off``: two detections deciding one line would each be half-measured.
    """
    from common.config import ConfigError, serving_config

    routing = (serving_config() if config is None else config).get("routing") or {}
    block = routing.get("lob_detection")
    if block is None:
        settings = DetectionSettings()
    elif not isinstance(block, Mapping):
        raise ConfigError(f"routing.lob_detection is {type(block).__name__}; expected a mapping of its settings")
    else:
        known = {f.name for f in fields(DetectionSettings)}
        unknown = sorted(set(block) - known)
        if unknown:
            raise ConfigError(f"routing.lob_detection holds unknown setting(s) {unknown}; known: {sorted(known)}")
        settings = DetectionSettings(**dict(block))
    _check_against_detectors(settings)
    if routing.get("detect_lob") is True and settings.mode != "off":
        raise ConfigError(
            "routing.detect_lob (the zero-shot classifier's line) and routing.lob_detection.mode "
            f"{settings.mode!r} are both on: one line decision, not two. Keep detect_lob with "
            "lob_detection.mode: off, or turn detect_lob off to use the detection chain "
            "(Documentation/LOB_DETECTION_AND_PACKAGE_READ.md)")
    return settings


def _check_against_detectors(settings: DetectionSettings) -> None:
    """The bars set against the detectors' own (L5): ``model_sure`` above the cap of a line whose quotes cannot
    be checked (``model_detector.IMAGE_ONLY_CAP``) - else an image-only answer would be "sure" - and
    ``text_sure`` at or above the text detector's own ``thresholds.sure`` (configs/shared/lob_signals.yaml):
    below it the text detector names no line anyway, so a lower bar would only look looser than it is."""
    from common.config import ConfigError
    from serving.lob_detection.model_detector import IMAGE_ONLY_CAP, UNVERIFIED_CAP
    from serving.lob_detection.text_detector import load_signals

    where = "routing.lob_detection in configs/inference/vllm_serving.yaml"
    if settings.model_sure <= max(IMAGE_ONLY_CAP, UNVERIFIED_CAP):
        raise ConfigError(f"{where}: model_sure ({settings.model_sure}) must be above the model detector's cap for "
                          f"unverified quotes ({max(IMAGE_ONLY_CAP, UNVERIFIED_CAP)}), or an unchecked answer is sure")
    own = float(load_signals()["thresholds"]["sure"])
    if settings.text_sure < own:
        raise ConfigError(f"{where}: text_sure ({settings.text_sure}) is below the text detector's own sure "
                          f"({own}, configs/shared/lob_signals.yaml): it names no line below that")


def needs_detection(caller_lob: Any, settings: DetectionSettings, *, allow_lob_fallback: bool = False) -> bool:
    """Whether a document's line is detected before it is read: no caller line - unless the caller
    chose the fallback for it (``allow_lob_fallback``: read against ``_fallback.json``, as before) - or
    a caller's ``commercial_package`` whose parts are not known. Never with mode ``off``."""
    if settings.mode == "off":
        return False
    from common.lob import lob_lines

    lines = lob_lines(caller_lob)
    if not lines:
        return not allow_lob_fallback
    return lines == {COMMERCIAL_PACKAGE}


# --------------------------------------------------------------------------
# The decision
# --------------------------------------------------------------------------


def decide_lob(caller_lob: str | list[str] | None, *, page_texts: Mapping[int, str] | None,
               image_paths: Sequence[str], model: Any = None, generate: Any = None,
               settings: DetectionSettings | None = None, text_detect: Callable[..., DetectorResult] | None = None,
               model_detect: Callable[..., DetectorResult] | None = None) -> LobDecision:
    """The line a policy is read with, who decided it and why (the table in the module docstring).

    ``page_texts``: MinerU's text by page number - a :class:`ProgressivePages` reads it as the
    detectors ask. ``model``: the base model the model detector asks (with no adapter); None skips
    the model detector (noted on the decision). ``text_detect``/``model_detect``: the detectors,
    ``text_detector.detect_from_text`` and ``model_detector.detect_with_model`` when None.
    Raises :class:`DetectionError` for a policy with no caller line while detection is off.
    """
    from common.lob import lob_lines

    settings = settings or detection_settings()
    caller = lob_lines(caller_lob)
    if caller:
        return _caller_decision(caller_lob, caller, page_texts=page_texts, image_paths=image_paths, model=model,
                                generate=generate, settings=settings, text_detect=text_detect,
                                model_detect=model_detect)
    if settings.mode == "off":
        raise DetectionError("no line of business was sent and line detection is off "
                             "(routing.lob_detection.mode: off): send the policy's lob")
    details: dict[str, Any] = {}
    text = _run_text(page_texts, settings, text_detect, details)
    found = _run_model(model, generate, image_paths, page_texts, settings, model_detect, details)
    decision = _with_doubt_held(_with_failed_text(_with_note_flags(_table(text, found, settings, details))))
    if not decision.needs_review:
        # Straight through only after the text detector has read EVERY page and still agrees (H1): both
        # detectors stop when sure, and a package whose second part starts on page 5 would otherwise go
        # through as its first line, the rest lost.
        decision = _confirmed_on_every_page(decision, page_texts, settings, text_detect)
    if settings.mode == "shadow":
        # Shadow (G1): detection chooses the line, and every such job is held for a person until the
        # detection is measured (D4).
        decision = replace(decision, needs_review=True, shadow=True)
    return decision


def _with_doubt_held(decision: LobDecision) -> LobDecision:
    """``decision`` held for a person when it carries any flag that is not mere information (H2)."""
    if decision.needs_review or not set(decision.flags) - INFORMATIONAL_FLAGS:
        return decision
    return replace(decision, needs_review=True)


def _confirmed_on_every_page(decision: LobDecision, page_texts: Mapping[int, str] | None,
                             settings: DetectionSettings, text_detect: Any) -> LobDecision:
    """A straight-through decision kept only when the text detector, reading every page, still names the same
    single line; otherwise held and flagged ``lob:full_read_differs`` (a package found adds ``lob:package``)."""
    if not page_texts:
        return replace(decision, needs_review=True, flags=_add(decision.flags, FLAG_FULL_READ_DIFFERS),
                       details={**decision.details, "full_read": "no page text to read every page of"})
    read = set(decision.text.pages_read) if decision.text is not None else set()
    if decision.text is not None and read >= set(page_texts):
        return decision                                     # it read every page already
    full = _run_text(page_texts, settings, text_detect, {}, stop_when_sure=False)
    agrees = (full is not None and not full.package and _sure_line(full, settings.text_sure) == decision.lob)
    if agrees:
        return replace(decision, text=full, details={**decision.details, "full_read": "every page read; agrees"})
    flags = _add(decision.flags, FLAG_FULL_READ_DIFFERS)
    if full is not None and full.package:
        flags = _add(flags, FLAG_PACKAGE)
    what = ("the text detector failed" if full is None else
            f"a package of {list(_known(full.lines))}" if full.package else
            f"{_sure_line(full, settings.text_sure) or 'no sure line'}")
    return replace(decision, needs_review=True, flags=flags, text=full if full is not None else decision.text,
                   details={**decision.details, "full_read": f"every page read: {what}, not {decision.lob}"})


def recheck_on_full_text(lob: Any, page_texts: Mapping[int, str], settings: DetectionSettings | None = None,
                         text_detect: Any = None) -> tuple[tuple[str, ...], str | None]:
    """A detected single line (or the fallback, ``lob`` None) checked again over the whole document's text, read
    by phase 2 anyway: ``(flags, why)`` - ``lob:full_read_differs`` (and ``lob:package`` for a package) when the
    text detector, reading every page, names something else; ``((), None)`` when it agrees or is not sure."""
    settings = settings or detection_settings()
    if settings.mode == "off" or not page_texts or isinstance(lob, list):
        return (), None
    details: dict[str, Any] = {}
    full = _run_text(page_texts, settings, text_detect, details, stop_when_sure=False)
    if full is None:
        return (FLAG_TEXT_DETECTOR_FAILED,), details.get("text")
    if full.package and len(_part_lines(full.lines)) >= 2:
        return (FLAG_FULL_READ_DIFFERS, FLAG_PACKAGE), f"every page read: a package of {_part_lines(full.lines)}"
    sure = _sure_line(full, settings.text_sure)
    if sure is not None and sure != lob:
        return (FLAG_FULL_READ_DIFFERS,), f"every page read: {sure}, not {lob}"
    return (), None


def _add(flags: Sequence[str], flag: str) -> tuple[str, ...]:
    return tuple(flags) if flag in flags else (*flags, flag)


def _with_note_flags(decision: LobDecision) -> LobDecision:
    """``decision`` with every flag its detectors' notes carry (G6): a defined flag name anywhere in a note
    (``pages 1-4: lob:model_quote_not_found: ...``) adds that flag, after the decision's own, once."""
    known = _note_flag_names()
    flags = list(decision.flags)
    for result in (decision.text, decision.model):
        for note in (result.notes if result is not None else ()):
            for match in NOTE_FLAG.finditer(str(note)):
                if match.group(1) in known and match.group(1) not in flags:
                    flags.append(match.group(1))
    return replace(decision, flags=tuple(flags)) if len(flags) != len(decision.flags) else decision


def _note_flag_names() -> frozenset[str]:
    """Every flag name a detector's note may carry: the shared flags (``types``) and the model detector's note
    names (``model_detector.NOTE_*``) - read from the modules, so a note name added there needs nothing here."""
    import sys

    from serving.lob_detection import types

    names = {v for k, v in vars(types).items() if k.startswith("FLAG_") and isinstance(v, str)}
    detector = sys.modules.get("serving.lob_detection.model_detector")
    if detector is None:
        try:
            from serving.lob_detection import model_detector as detector
        except Exception:  # noqa: BLE001 - without the detector's names, the shared flags still count
            detector = None
    names |= {v for k, v in vars(detector).items() if k.startswith("NOTE_") and isinstance(v, str)} if detector else set()
    return frozenset(n for n in names if n.startswith(("lob:", "package:")))


def _caller_decision(caller_lob: Any, caller: frozenset[str], *, page_texts: Mapping[int, str] | None,
                     image_paths: Sequence[str], model: Any, generate: Any, settings: DetectionSettings,
                     text_detect: Any, model_detect: Any) -> LobDecision:
    """The caller's line, always - cross-checked, never overridden."""
    if len(caller) > 1:
        # A package the caller named part by part: the hinted read, held as every package is.
        ordered = _ordered_lines(caller_lob, caller)
        return LobDecision(lob=list(ordered), source="caller", package=True, package_lines=ordered,
                           flags=(FLAG_PACKAGE,), needs_review=True)
    line = next(iter(caller))
    plain = LobDecision(lob=caller_lob, source="caller")
    if settings.mode == "off":
        return plain
    details: dict[str, Any] = {}
    if line == COMMERCIAL_PACKAGE:
        # A package with its parts unknown: find them (spec section 2).
        text = _run_text(page_texts, settings, text_detect, details, stop_when_sure=False)
        found = _run_model(model, generate, image_paths, page_texts, settings, model_detect, details)
        package = _package(text, found, details)
        if package is not None:
            return _with_doubt_held(_with_note_flags(
                replace(package, details={**package.details, "caller_lob": caller_lob})))
        details["note"] = "commercial_package: no parts found; read as one policy against _fallback.json"
        sure = _sure_line(text, settings.text_sure)
        if sure is not None:
            # No parts, and the text is sure of one line (M4a): the caller's package is doubted, never overridden.
            return replace(plain, flags=(FLAG_CALLER_DISAGREES,), needs_review=True, text=text, model=found,
                           evidence=_evidence_for(text, sure), details={**details, "detected": [sure]})
        return _with_failed_text(replace(plain, text=text, model=found, details=details))
    if not settings.caller_check or not page_texts:
        return plain
    # Every page (M3): a package holding the caller's line is found only by reading on past its first part.
    text = _run_text(page_texts, settings, text_detect, details, stop_when_sure=False)
    if text is None:
        return _with_failed_text(replace(plain, details=details))
    others: list[str] = []
    sure = _sure_line(text, settings.text_sure)
    parts = _part_lines(text.lines) if text.package else []
    if len(parts) >= 2 and line in parts:
        # A package and the caller sent one of its parts: its line is read (never overridden), held, flagged.
        evidence = tuple(e for part in parts if part != line for e in _evidence_for(text, part))
        return replace(plain, flags=(FLAG_PACKAGE,), needs_review=True, evidence=evidence, text=text,
                       details={**details, "detected_package": parts})
    if sure is not None and sure != line:
        # Sure of another line and leading the caller's by the text margin (G9) - a caller's line that
        # scores something is flagged too: dwelling_fire sent as homeowners must not pass.
        lead = _score_of(text, sure) - _score_of(text, line)
        margin = _text_margin(sure, line, details)
        if margin is None or lead >= margin:
            others.append(sure)
        else:
            details["caller_check"] = f"{sure} leads {line} by {lead:.2f}, under the margin {margin}"
    elif len(parts) >= 2:
        others.extend(part for part in parts if part != line)
    if others:
        evidence = tuple(e for other in others for e in _evidence_for(text, other))
        return replace(plain, flags=(FLAG_CALLER_DISAGREES,), needs_review=True, evidence=evidence, text=text,
                       details={**details, "detected": others})
    return replace(plain, text=text, details=details)


def _with_failed_text(decision: LobDecision) -> LobDecision:
    """``decision`` flagged ``lob:text_detector_failed`` and held when the text detector raised (L1): a check
    that could not run is said, not passed."""
    if not str(decision.details.get("text", "")).startswith("failed"):
        return decision
    return replace(decision, flags=_add(decision.flags, FLAG_TEXT_DETECTOR_FAILED), needs_review=True)


def _part_lines(lines: Sequence[str]) -> list[str]:
    """``lines`` as package parts: served canonical lines, never the package itself, the businessowners policy
    as a whole or the catch-all (M5)."""
    return [line for line in _known(lines) if line not in NOT_DETECTED_LINES]


def unavailable_package(decision: LobDecision, why: str) -> LobDecision:
    """A package decision that cannot be read part by part here (no base model; a merged engine): read once
    against ``_fallback.json`` instead, as before the hinted read - the caller's ``commercial_package`` or its
    list of lines kept, a detected package read with no line - flagged
    ``lob:package_read_unavailable``, and held (M4b). Never a refusal of a policy that was read before."""
    if not decision.package:
        return decision
    lob = decision.lob if decision.source == "caller" else None
    caller_lob = decision.details.get("caller_lob")
    if caller_lob is not None:
        lob = caller_lob
    return replace(decision, lob=lob, package=False, needs_review=True,
                   flags=_add(decision.flags, FLAG_PACKAGE_READ_UNAVAILABLE),
                   details={**decision.details, "package_read": f"unavailable ({why}): read once against "
                                                                "_fallback.json"})


def _score_of(result: DetectorResult, line: str) -> float:
    """A detector's score for ``line``: its finding's score, 0 when it found nothing for it."""
    for finding in result.findings:
        if _known([finding.line]) == [line]:
            return float(finding.score)
    return float(result.confidence) if result.line is not None and _known([result.line]) == [line] else 0.0


def _text_margin(winner: str, other: str, details: dict[str, Any]) -> float | None:
    """How far the text detector's winner must lead ``other`` (configs/shared/lob_signals.yaml thresholds:
    ``confusable_margin`` within a confusable group, else ``margin``). None when the rules file cannot be
    read: the detector's own "sure" then stands - it is sure only when it leads every other line by that
    margin (noted)."""
    try:
        from serving.lob_detection.text_detector import load_signals

        signals = load_signals()
        thresholds = signals["thresholds"]
        for group in signals.get("confusable_groups") or []:
            members = set(group.get("lines") or [])
            if winner in members and other in members:
                return float(thresholds["confusable_margin"])
        return float(thresholds["margin"])
    except Exception as exc:  # noqa: BLE001 - the detector's own sure already holds its margin
        details["caller_margin"] = f"not read ({type(exc).__name__}): the text detector's sure stands"
        return None


def _table(text: DetectorResult | None, found: DetectorResult | None, settings: DetectionSettings,
           details: dict[str, Any]) -> LobDecision:
    """The decision table (spec section 1), for a document with no caller line."""
    package = _package(text, found, details)
    if package is not None:
        sure_single = [s for s in (_sure_line(text, settings.text_sure), _sure_line(found, settings.model_sure))
                       if s is not None and s not in package.package_lines]
        if sure_single:
            # One detector reads parts, the other one line outside them: a person settles it.
            return replace(package, flags=(FLAG_PACKAGE, FLAG_DISAGREE))
        return package

    by_text = _sure_line(text, settings.text_sure)
    by_model = _sure_line(found, settings.model_sure)
    if by_text is not None:
        if by_model == by_text:
            evidence = _evidence_for(text, by_text) + _evidence_for(found, by_text)
            return LobDecision(lob=by_text, source="text", confidence=text.confidence, flags=(FLAG_DETECTED_TEXT,),
                               needs_review=settings.mode != "on", evidence=evidence, text=text, model=found,
                               details=details)
        if by_model is not None:
            # The literal evidence wins, and a person looks.
            return LobDecision(lob=by_text, source="text", confidence=text.confidence,
                               flags=(FLAG_DETECTED_TEXT, FLAG_DISAGREE), needs_review=True,
                               evidence=_evidence_for(text, by_text), text=text, model=found,
                               details={**details, "model_line": by_model})
        # The text alone (the model not sure, failed or not run), however sure, is held (G5): only the text
        # and the model agreeing go straight through.
        return LobDecision(lob=by_text, source="text", confidence=text.confidence, flags=(FLAG_DETECTED_TEXT,),
                           needs_review=True, evidence=_evidence_for(text, by_text), text=text, model=found,
                           details=details)
    if by_model is not None:
        # The model alone, however sure, is held (G5): only the text and the model agreeing go straight through.
        return LobDecision(lob=by_model, source="model", confidence=found.confidence, flags=(FLAG_DETECTED_MODEL,),
                           needs_review=True, evidence=_evidence_for(found, by_model), text=text,
                           model=found, details=details)

    # Neither sure: the best candidate of either, held; none at all is the fallback.
    candidates: list[tuple[float, int, str, DetectorResult]] = []
    for rank, (result, floor) in enumerate(((text, 0.0), (found, settings.model_uncertain))):
        best = _best_finding(result, floor)
        tied = _tied(result, floor)
        if tied:
            details[f"{'text' if rank == 0 else 'model'}_tie"] = f"{', '.join(tied)} tie: no line chosen by name"
        if best is not None:
            # On a tie the text's literal evidence wins (rank 0 before rank 1).
            candidates.append((best[1], -rank, best[0], result))
    if candidates:
        score, rank, line, result = max(candidates)
        return LobDecision(lob=line, source="text" if rank == 0 else "model", confidence=score,
                           flags=(FLAG_UNCERTAIN,), needs_review=True, evidence=_evidence_for(result, line),
                           text=text, model=found, details=details)
    return LobDecision(lob=None, source="fallback", confidence=0.0, flags=(FLAG_UNDETECTED,), needs_review=True,
                       text=text, model=found, details=details)


def _package(text: DetectorResult | None, found: DetectorResult | None,
             details: dict[str, Any]) -> LobDecision | None:
    """A package decision when either detector found several lines as parts of one policy."""
    lines: list[str] = []
    deciders: list[DetectorResult] = []
    for result in (text, found):
        if result is not None and result.package:
            deciders.append(result)
            lines.extend(line for line in _part_lines(result.lines) if line not in lines)
    if not deciders:
        return None
    if len(lines) < 2:
        details["package_note"] = f"a detector read a package but named {len(lines)} known line(s): {lines}"
        return None
    first = deciders[0]
    evidence = tuple(e for line in lines for result in deciders for e in _evidence_for(result, line))
    return LobDecision(lob=list(lines), source=first.source, confidence=first.confidence, package=True,
                       package_lines=tuple(lines), flags=(FLAG_PACKAGE,), needs_review=True, evidence=evidence,
                       text=text, model=found, details=details)


def _run_text(page_texts: Mapping[int, str] | None, settings: DetectionSettings, text_detect: Any,
              details: dict[str, Any], *, stop_when_sure: bool = True) -> DetectorResult | None:
    """The text detector's result; None when there is no text or it failed (noted, logged). ``stop_when_sure``
    False reads every page (a caller's cross-check, a straight-through confirmation)."""
    if not page_texts:
        details["text"] = "not run: no page text"
        return None
    started = time.perf_counter()
    try:
        if text_detect is None:
            from serving.lob_detection.text_detector import detect_from_text as text_detect
        result = text_detect(page_texts, stop_when_sure=stop_when_sure,
                             max_pages=settings.max_pages if stop_when_sure else None)
    except Exception as exc:  # noqa: BLE001 - a failed detector found nothing; the decision holds the job
        # The type only: a message could quote the document.
        log.warning("the text line detector failed (%s); deciding without it", type(exc).__name__)
        details["text"] = f"failed: {type(exc).__name__}"
        return None
    details["text_seconds"] = round(time.perf_counter() - started, 3)
    return result


def _run_model(model: Any, generate: Any, image_paths: Sequence[str], page_texts: Mapping[int, str] | None,
               settings: DetectionSettings, model_detect: Any, details: dict[str, Any]) -> DetectorResult | None:
    """The model detector's result, read by the base model; None when there is none or it failed."""
    if model is None:
        details["model"] = "not run: no base model to ask"
        return None
    if not image_paths:
        details["model"] = "not run: no page images"
        return None
    from common.lob import adapter_lines

    started = time.perf_counter()
    try:
        if model_detect is None:
            from serving.lob_detection.model_detector import detect_with_model as model_detect
        if generate is None:
            from inference_core.model_runner import generate
        # Never the package itself, the businessowners policy as a whole or the catch-all (M5): the model
        # names a package's parts, and "other" is what is left when nothing is found.
        result = model_detect(model, generate, image_paths=image_paths, page_texts=page_texts,
                              lines=sorted(adapter_lines() - NOT_DETECTED_LINES), batch_pages=settings.batch_pages,
                              max_pages=settings.max_pages, adapter=None, sure=settings.model_sure)
    except Exception as exc:  # noqa: BLE001 - a failed detector found nothing; the decision holds the job
        log.warning("the model line detector failed (%s); deciding without it", type(exc).__name__)
        details["model"] = f"failed: {type(exc).__name__}"
        return None
    details["model_seconds"] = round(time.perf_counter() - started, 3)
    return result


def _known(lines: Sequence[str]) -> list[str]:
    """``lines`` as canonical names, only those the adapter serves (``common.lob.adapter_lines``)."""
    from common.lob import adapter_lines, lob_lines

    served = adapter_lines()
    out: list[str] = []
    for line in lines:
        for name in sorted(lob_lines(line)):
            if name in served and name not in out:
                out.append(name)
    return out


def _sure_line(result: DetectorResult | None, bar: float) -> str | None:
    """The line a detector is sure of: its single answer, a served line, at or above ``bar``."""
    if result is None or result.package or result.line is None or result.confidence < bar:
        return None
    known = _part_lines([result.line])
    return known[0] if known else None


def _best_finding(result: DetectorResult | None, floor: float) -> tuple[str, float] | None:
    """A detector's strongest served line and its score, at or above ``floor`` (and above 0). None when two
    lines tie for strongest: a tie is never broken by name (the decision notes it, :func:`_tied`)."""
    if result is None or _tied(result, floor):
        return None
    scored = [(_part_lines([f.line]), float(f.score)) for f in result.findings]
    scored = [(known[0], score) for known, score in scored if known and score > 0.0 and score >= floor]
    return max(scored, key=lambda item: item[1]) if scored else None


def _tied(result: DetectorResult | None, floor: float) -> list[str]:
    """The served lines tying for a detector's strongest finding (empty when one leads)."""
    if result is None:
        return []
    scores = {}
    for finding in result.findings:
        known = _part_lines([finding.line])
        if known and finding.score > 0.0 and finding.score >= floor:
            scores.setdefault(known[0], float(finding.score))
    if not scores:
        return []
    best = max(scores.values())
    tied = sorted(name for name, score in scores.items() if score == best)
    return tied if len(tied) > 1 else []


def _evidence_for(result: DetectorResult | None, line: str) -> tuple[Evidence, ...]:
    if result is None:
        return ()
    out: list[Evidence] = []
    for finding in result.findings:
        if _known([finding.line]) == [line]:
            out.extend(finding.evidence)
    return tuple(out)


def _ordered_lines(caller_lob: Any, lines: frozenset[str]) -> tuple[str, ...]:
    """A caller's lines in the order sent, canonical."""
    from common.lob import lob_lines

    sent = [caller_lob] if isinstance(caller_lob, str) else list(caller_lob or [])
    ordered: list[str] = []
    for value in sent:
        for name in sorted(lob_lines(value)):
            if name not in ordered:
                ordered.append(name)
    return tuple(ordered) or tuple(sorted(lines))


# --------------------------------------------------------------------------
# What the reading does with a decision
# --------------------------------------------------------------------------


def reading_hint(decision: LobDecision) -> str | None:
    """The hint a decided single line is read with: ``line_named`` for a line with no schema of its own
    (``serving.package.package_reads.line_named_hint``), whoever named it - a caller's line too, since every
    training row of such a line carries it (A6) - else None. A package's reads carry their own hints."""
    if decision.package or not isinstance(decision.lob, str):
        return None
    from serving.package.package_reads import line_named_hint

    return line_named_hint(decision.lob)


def decision_record(decision: LobDecision) -> dict[str, Any]:
    """What a job's record and result say about its line (JSON-safe): the decision's summary and notes."""
    return {**decision.summary(), "details": {str(k): v for k, v in decision.details.items()
                                              if isinstance(v, (str, int, float, bool, list)) or v is None}}


def _worth_recording(decision: LobDecision) -> bool:
    """Anything beyond the caller's plain line: the result of a caller's plain read stays as it was."""
    return decision.source != "caller" or bool(decision.flags) or decision.package


def record_decision(result: Any, decision: LobDecision | None) -> Any:
    """``result`` (a ``serving.pipeline.ExtractionResult``) with its line decision written in: the line
    and who decided it (``line_of_business``, ``route.lob_source``, ``route.lob_detection``) and, for a
    decision held for review, its flags in ``review_flags`` - so the result is never straight through.
    A caller's plain line leaves the result as it was. Changed in place, and returned."""
    if decision is None or not _worth_recording(decision):
        return result
    result.route_info = {**(result.route_info or {}), "lob_source": decision.source,
                         "lob_detection": decision.summary()}
    if decision.source != "caller":
        lines = [decision.lob] if isinstance(decision.lob, str) else list(decision.lob or [])
        candidates = [[f.line, round(f.score, 4)] for r in (decision.text, decision.model) if r is not None
                      for f in r.findings[:3]]
        result.line_of_business = {"lines": lines, "source": decision.source,
                                   "confidence": round(decision.confidence, 4), "candidates": candidates,
                                   "hypothesis_agreed": None}
    if decision.needs_review:
        result.review_flags = sorted(set(result.review_flags) | set(decision.flags or (FLAG_UNCERTAIN,)))
    return result


def check_on_full_text(caller_lob: Any, detection: Mapping[str, Any] | None, result: Any,
                       page_texts: Mapping[int, str], settings: DetectionSettings | None = None) -> dict[str, Any] | None:
    """Phase 2's check of a job's line over the whole document's text (read for the full text anyway): a
    caller's line cross-checked (``lob:caller_disagrees``, ``lob:package``), a detected single line (or the
    fallback) read again on every page (``lob:full_read_differs``, R1 H1). On a finding ``result`` gets the
    flags in its review flags (held) and the new job record of the decision is returned; else None."""
    settings = settings or detection_settings()
    if settings.mode == "off":
        return None
    if detection is None:
        if not caller_lob or not settings.caller_check:
            return None
        decision = decide_lob(caller_lob, page_texts=page_texts, image_paths=[], settings=settings)
        if not decision.flags:
            return None
        record_decision(result, decision)
        return decision_record(decision)
    if detection.get("source") == "caller" or detection.get("package"):
        return None
    flags, why = recheck_on_full_text(detection.get("lob"), page_texts, settings)
    if not flags:
        return None
    held = sorted(set(detection.get("flags") or []) | set(flags))
    result.review_flags = sorted(set(result.review_flags) | set(held))
    route = dict((result.route_info or {}).get("lob_detection") or detection)
    result.route_info = {**(result.route_info or {}), "lob_detection": {**route, "flags": held, "needs_review": True}}
    return {**detection, "flags": held, "needs_review": True,
            "details": {**dict(detection.get("details") or {}), "full_read": why}}


def read_decided_package(decision: LobDecision, *, source_id: str, name: str | None, image_paths: list[str],
                         page_texts: Mapping[int, str], modality_mode: str, model: Any, classifier: Any,
                         calibration: Any, adapter: str | None, generate: Any = None, read_settings: Any = None,
                         build_map: Any = None, confirm: Any = None, read: Any = None, adapter_model: Any = None,
                         package_settings: Any = None) -> Any:
    """A package decision read the hinted way (spec section 2): the package map over every page, its
    lines confirmed by one model call (when there is a model), then ``read_package``. ``build_map``,
    ``confirm`` and ``read`` are ``build_package_map``, ``confirm_lines`` and ``read_package`` when None.
    ``adapter`` / ``adapter_model``: the release adapter for the adapter part reads, by name, and as a model
    of its own when it is a LoRA served by name (``read_package``). ``package_settings``: the
    ``PackageSettings`` (default: the environment's). Returns the ``PackageRead``."""
    if not decision.package:
        raise ValueError("read_decided_package reads a package decision; this one is a single line")
    if build_map is None:
        from serving.package.package_map import build_package_map as build_map
    if read is None:
        from serving.package.package_reads import read_package as read
    texts = {int(page): text for page, text in page_texts.items()}
    package_map = build_map(texts, page_count=len(image_paths), lines_hint=decision.package_lines)
    if model is not None:
        if confirm is None:
            from serving.package.package_map import confirm_lines as confirm
        if generate is None:
            from inference_core.model_runner import generate
        package_map = confirm(package_map, model=model, generate=generate, image_paths=image_paths,
                              page_texts=texts)
    extra = {key: value for key, value in (("adapter_model", adapter_model), ("settings", package_settings))
             if value is not None}
    return read(source_id=source_id, name=name, image_paths=list(image_paths), page_texts=texts,
                modality_mode=modality_mode, package_map=package_map, model=model, classifier=classifier,
                calibration=calibration, adapter=adapter, read_settings=read_settings, **extra)


def package_output(read: Any, decision: LobDecision, *, source_id: str | None = None,
                   model_version: str | None = None, mode: str | None = None) -> dict[str, Any]:
    """A package's served result: its merged canonical JSON, the decision, and the read's summary
    (``serving.package.package_merge.package_summary``: the map, each read's line, pages, model, flags and
    error) - always held for review (``needs_review``), with every flag of the read and of the decision.

    It carries every key a single line's output carries (``ExtractionResult.as_dict``), so a caller reads both
    the same way, then its own ``needs_review`` and ``package``. What the caller knows is passed in: the
    document's id, the model label the merged answer is filed under, the mode its pages were read in. A key
    nothing measured for the merged package is null, never invented: ``schema_valid`` (the merge joins several
    lines' schemas, and no one schema covers it; each part is checked against its own, ``package:part_invalid``),
    ``overall_confidence``, ``fields`` and ``list_fields`` (calibrated per read, never for the merge) and
    ``text_coverage`` (no full-text tier is built for a package). ``source_id`` is left out when not given: the
    RunPod handler writes its own in front (``serving.vllm_entrypoint``), and a None here would replace it."""
    from serving.package.package_merge import FLAG_PART_NOT_MERGED, package_summary

    package_map = read.package_map
    part_ids = {line: f"part_{i}" for i, line in enumerate(package_map.lines, 1)}
    # A part's field flags name rows by its own answer's indexes, which the merge renumbers - and two parts'
    # identical strings would collapse into one: each is named by its read (R2 M2), "part_2/coverages[0]...",
    # "common/...". Document-level flags (route:, package:, window_failed: ...) stay as they are.
    flags = sorted(set(read.flags) | set(package_map.flags) | set(decision.flags)
                   | {_read_flag(flag, part_ids.get(part.line) if part.line else "common")
                      for part in read.parts for flag in part.flags})
    return {
        **({"source_id": source_id} if source_id is not None else {}),
        "doc_type": "policy",
        "model_version": model_version,
        "mode": mode,
        "schema_valid": None,
        "overall_confidence": None,
        "line_of_business": {"lines": list(decision.package_lines), "source": decision.source,
                             "confidence": round(decision.confidence, 4), "candidates": [],
                             "hypothesis_agreed": None},
        "extraction": read.extraction,
        "fields": None,
        "list_fields": None,
        # The pages the reads were shown, each once: the common read's and every part's.
        "pages_used": sorted({int(page) for part in read.parts for page in part.pages}),
        "review_flags": flags,
        "route": {"lob_source": decision.source, "lob_detection": decision.summary(), "package_read": True},
        "text_coverage": None,
        "needs_review": True,
        "package": {
            **package_summary(read),
            # Part model "both" (D2): the adapter's answer per part, delivered for the comparison (R2 H1).
            "comparison": [{"line": part.line, "model": (part.compare or {}).get("model"),
                            "adapter": (part.compare or {}).get("adapter"),
                            "extraction": (part.compare or {}).get("extraction"),
                            "error": (part.compare or {}).get("error"), "flags": (part.compare or {}).get("flags")}
                           for part in read.parts if part.compare is not None],
            # A part of a line whose schema is not the common model cannot be merged into the one JSON: its own
            # answer, delivered here (R2 H2) - never read and dropped.
            # A value a part read differently from the part that supplied it first (R2 M4): delivered, not lost.
            "part_values": [dict(conflict) for conflict in getattr(read, "conflicts", ())],
            "unmerged_parts": [{"line": part.line, "part_id": part_ids.get(part.line), "pages": list(part.pages),
                                "schema_key": part.schema_key, "extraction": part.extraction}
                               for part in read.parts if FLAG_PART_NOT_MERGED in part.flags],
        },
    }


def _read_flag(flag: str, read_id: str | None) -> str:
    """A part's review flag as the merged result names it: a field path (``coverages[0].premium:low_confidence``)
    prefixed by its read (``part_2/``); any other flag as it is."""
    head = flag.split(":", 1)[0]
    if read_id and ("[" in head or "." in head) and "/" not in head:
        return f"{read_id}/{flag}"
    return flag


# --------------------------------------------------------------------------
# Page text read as the detectors ask, and never twice
# --------------------------------------------------------------------------


class ProgressivePages(Mapping[int, str]):
    """A document's page text, read from MinerU only when a page is first asked for.

    Every page ``1..page_count`` is a key; a page's text is read on first access, in a run that
    starts there - ``run_pages`` pages the first time, twice as many each run after (to
    :data:`MAX_RUN_PAGES`), so a detector sure after page 2 costs one short run and one that must
    read a whole package does not pay a round trip per four pages. ``read_pages(pages)`` reads
    those pages and returns their text by page number (:meth:`CachingReader.pages_reader`).
    """

    def __init__(self, read_pages: Callable[[list[int]], Mapping[int, str]], page_count: int, *,
                 run_pages: int = 4, known: Mapping[int, str] | None = None) -> None:
        if page_count < 0 or run_pages < 1:
            raise ValueError(f"page_count {page_count} and run_pages {run_pages}: expected >= 0 and >= 1")
        self._read_pages = read_pages
        self.page_count = page_count
        self._next_run = run_pages
        self._texts: dict[int, str] = {int(p): t for p, t in (known or {}).items() if 1 <= int(p) <= page_count}
        #: The runs read, each a list of pages: what detection cost.
        self.runs: list[list[int]] = []

    def __getitem__(self, page: int) -> str:
        if not isinstance(page, int) or isinstance(page, bool) or not 1 <= page <= self.page_count:
            raise KeyError(page)
        if page not in self._texts:
            run = [p for p in range(page, min(self.page_count, page + self._next_run - 1) + 1)
                   if p not in self._texts]
            self._read(run)
            self._next_run = min(MAX_RUN_PAGES, self._next_run * 2)
        return self._texts[page]

    def __iter__(self) -> Iterator[int]:
        return iter(range(1, self.page_count + 1))

    def __len__(self) -> int:
        return self.page_count

    def __contains__(self, page: object) -> bool:
        return isinstance(page, int) and not isinstance(page, bool) and 1 <= page <= self.page_count

    def _read(self, pages: list[int]) -> None:
        texts = self._read_pages(pages)
        missing = [p for p in pages if p not in texts]
        if missing:
            raise RuntimeError(f"MinerU returned no text for page(s) {missing} of the {len(pages)} asked for")
        self._texts.update({p: texts[p] for p in pages})
        self.runs.append(list(pages))

    def read(self) -> dict[int, str]:
        """The pages read so far, by page number."""
        return dict(sorted(self._texts.items()))

    def read_all(self) -> dict[int, str]:
        """Every page's text: the pages not yet read, in one run."""
        rest = [p for p in range(1, self.page_count + 1) if p not in self._texts]
        if rest:
            self._read(rest)
        return self.read()


class CachingReader:
    """A job's served-MinerU reader (``adapters.served_ocr.ServedOcr``) that never reads a page twice.

    Every page MinerU reads for the job - for line detection, for the fields' check
    (``serving.fields_first.verify_fields``), for the full text (``add_full_text``) - is kept in
    :attr:`texts`, and a later ask for it is answered from there; only the pages never read go to
    MinerU. A call that asks for nothing already read goes through exactly as it came. The page
    images are rendered once too (:meth:`read`, same pages folder).
    """

    def __init__(self, reader: Any, known: Mapping[int, str] | None = None) -> None:
        self.reader = reader
        self.texts: dict[int, str] = {int(p): t for p, t in (known or {}).items()}
        self._renders: dict[str, dict[str, Any]] = {}
        self._info: dict[str, Any] = {}

    def read(self, pdf: bytes, pages_dir: Any, **kwargs: Any) -> dict[str, Any]:
        """The rendered pages (``with_text=False`` only), rendered once per pages folder."""
        if kwargs.get("with_text", True):
            raise ValueError("CachingReader renders pages only (with_text=False); text is read with ocr_text")
        key = str(pages_dir)
        if key not in self._renders:
            self._renders[key] = self.reader.read(pdf, pages_dir, **kwargs)
        return self._renders[key]

    def ocr_text(self, pdf: bytes, **kwargs: Any) -> dict[str, Any]:
        """``reader.ocr_text`` for the pages not read yet; the rest from :attr:`texts`."""
        pages = kwargs.get("pages")
        page_count = kwargs.get("page_count")
        wanted = (sorted(set(pages)) if pages is not None
                  else list(range(1, page_count + 1)) if page_count is not None else None)
        started = time.perf_counter()
        if wanted is None or all(page not in self.texts for page in wanted):
            text = self.reader.ocr_text(pdf, **kwargs)
            self.texts.update({int(p): t for p, t in text["texts"].items()})
            self._info = dict(text.get("info") or {})
            if wanted is None:
                return text
        else:
            missing = [page for page in wanted if page not in self.texts]
            if missing:
                asked = {**kwargs, "pages": missing}
                if "page_count" in kwargs:
                    asked["page_count"] = None              # the pages asked for are the count now
                text = self.reader.ocr_text(pdf, **asked)
                self.texts.update({int(p): t for p, t in text["texts"].items()})
                self._info = dict(text.get("info") or {})
        texts = {page: self.texts[page] for page in wanted}
        return {"pages": list(texts.values()), "texts": texts, "info": dict(self._info),
                "seconds": time.perf_counter() - started}

    def pages_reader(self, pdf: bytes, *, name: str) -> Callable[[list[int]], dict[int, str]]:
        """``read_pages(pages)`` for :class:`ProgressivePages`: those pages' text, through this cache."""

        def read_pages(pages: list[int]) -> dict[int, str]:
            return dict(self.ocr_text(pdf, name=name, pages=list(pages))["texts"])

        return read_pages
