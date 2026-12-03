"""Score line-of-business detection against the switch-on bar (D4), for every measurement of it.

Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md (D4: at most 1% wrong lines among the documents
decided "sure", a per-line floor, scans and held-out carriers reported apart; the mode stays ``shadow``
until measured). Two measurements feed this one scorer, so their numbers mean the same thing:

* ``scripts/measure_lob_detection_text.py`` - the laptop, no model: the text detector alone (and
  ``decide_lob`` with no model detector) over golds + per-page OCR markdown. An indication only: alone,
  the text is always held (G5), so its "sure" is the text detector's own sure, confirmed on every page.
* ``scripts/measure_lob_detection.py`` - the GPU: the whole chain (text + model detector) over the frozen
  golden eval set, each policy's line withheld (``evaluation.lob_detection_eval.measure_detection_chain``).

**Sure** is what would go straight through: a :class:`~serving.lob_detection.types.LobDecision` made in
mode ``on`` that needs no review (a decision made in ``shadow`` is refused: every one is held there, so
"sure" cannot be seen), or a :class:`~serving.lob_detection.types.DetectorResult` whose single line
reaches its bar (and, given a full read of every page, still names it there - the chain's own H1 rule).
A package is never sure: every package is held for a person.

**The bar uses REAL documents only.** A synthetic copy is reported, never counted toward it. A wrong
"sure" line is the error nobody reviews, so the bar is held on the real documents overall AND on each
slice reported apart (scans, digital, held-out carriers, seen carriers); a page lost by the package map,
or a document the measurement could not read, fails it too.

The report holds ids, lines, scores, flags and page numbers only - never page text, quotes or detector
notes (a note can quote the page): real policy text stays where it is.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: D4: at most this share of wrong lines among the real documents decided sure.
MAX_WRONG_RATE = 0.01
#: The per-line floor: a line with at least LINE_MIN_DOCS real documents is right on this share of its
#: sure decisions, with no more than LINE_MAX_WRONG wrong sure ones.
LINE_FLOOR = 0.95
LINE_MIN_DOCS = 10
LINE_MAX_WRONG = 0

#: The label a package is grouped under (per-line tables, confusion).
PACKAGE_LABEL = "commercial_package"
#: The label of "no line decided".
NONE_LABEL = "(none)"

STATUSES = ("sure", "uncertain", "undetected", "package", "error")


class MeasureError(ValueError):
    """A record that cannot be scored as given (a shadow-mode decision, a caller's line)."""


@dataclass(frozen=True)
class Bar:
    """The switch-on bar (D4), configurable for a look at a stricter or looser one."""

    max_wrong_rate: float = MAX_WRONG_RATE
    line_floor: float = LINE_FLOOR
    line_min_docs: int = LINE_MIN_DOCS
    line_max_wrong: int = LINE_MAX_WRONG
    #: Each slice reported apart (scanned, digital, held-out, seen carriers) is held to max_wrong_rate too.
    slices_held_to_bar: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {"max_wrong_rate": self.max_wrong_rate, "line_floor": self.line_floor,
                "line_min_docs": self.line_min_docs, "line_max_wrong": self.line_max_wrong,
                "slices_held_to_bar": self.slices_held_to_bar, "documents": "real only"}


@dataclass
class DetectionRecord:
    """One document measured: what it is, and what detection decided.

    ``expected_lob``: its line, or the list of its part lines for a package (``commercial_package`` with
    no parts known is a package of unknown parts). ``parts_expected``: its ``parts.json`` when known
    (``{"declarations_page", "common_pages", "parts": [{"line", "pages"}]}``). ``decision``: a
    ``LobDecision`` (mode ``on``), a ``DetectorResult`` (with ``sure_bar``; ``confirm`` = the same
    detector over every page), or None (nothing ran: undetected). ``error``: the measurement failed on
    this document (counted, never sure, and it fails the bar)."""

    source_id: str
    expected_lob: str | Sequence[str] | None
    decision: Any = None
    package_expected: bool = False
    parts_expected: Mapping[str, Any] | None = None
    scanned: bool | None = None
    carrier: str | None = None
    held_out_carrier: bool | None = None
    synthetic: bool = False
    package_map: Any = None
    package_map_error: str | None = None
    page_count: int | None = None
    no_text_pages: tuple[int, ...] = ()
    sure_bar: float | None = None
    confirm: Any = None
    error: str | None = None
    #: JSON-safe additions for this document's row (ids, flags, numbers - never text).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Outcome:
    """A decision reduced to what the bar asks of it."""

    status: str                     # one of STATUSES
    line: str | None = None         # the single line chosen (sure or not)
    lines: tuple[str, ...] = ()     # a package's lines
    confidence: float = 0.0
    flags: tuple[str, ...] = ()
    text_pages_read: int | None = None
    model_pages_read: int | None = None

    @property
    def sure(self) -> bool:
        return self.status == "sure"

    @property
    def package(self) -> bool:
        return self.status == "package"

    @property
    def pages_read(self) -> int | None:
        read = [n for n in (self.text_pages_read, self.model_pages_read) if n is not None]
        return max(read) if read else None


@dataclass(frozen=True)
class Expected:
    """What a document is: a single line, or a package (its lines, empty when unknown)."""

    line: str | None
    lines: tuple[str, ...] = ()
    package: bool = False
    unscored: str | None = None     # why it cannot be scored, or None

    @property
    def label(self) -> str:
        return PACKAGE_LABEL if self.package else (self.line or NONE_LABEL)


# --------------------------------------------------------------------------
# Lines
# --------------------------------------------------------------------------


def canonical_lines(value: Any) -> tuple[str, ...]:
    """``value`` (a line, a list of lines, comma-separated lines) as canonical line names, in order."""
    from common.lob import lob_lines

    if isinstance(value, str):
        value = [part for part in value.replace(";", ",").replace("+", ",").split(",") if part.strip()]
    out: list[str] = []
    for item in value or ():
        for name in sorted(lob_lines(item)):
            if name not in out:
                out.append(name)
    return tuple(out)


def _not_detected() -> frozenset[str]:
    from serving.lob_detection.decide import COMMERCIAL_PACKAGE, NOT_DETECTED_LINES

    return NOT_DETECTED_LINES - {COMMERCIAL_PACKAGE}


def _part_lines(lines: Iterable[str]) -> tuple[str, ...]:
    from serving.lob_detection.decide import NOT_DETECTED_LINES

    return tuple(line for line in canonical_lines(list(lines)) if line not in NOT_DETECTED_LINES)


def expected_of(record: DetectionRecord) -> Expected:
    """What ``record`` is. A ``parts.json`` names a package's lines best; ``commercial_package`` alone is a
    package of unknown parts; a line the detectors never name (business_owners as a whole, other) cannot
    be scored."""
    from serving.lob_detection.decide import COMMERCIAL_PACKAGE

    lines = canonical_lines(record.expected_lob)
    if record.parts_expected:
        part_lines = _part_lines(part.get("line") for part in record.parts_expected.get("parts") or []
                                 if isinstance(part, Mapping))
        if len(part_lines) >= 2:
            return Expected(line=None, lines=part_lines, package=True)
    if record.package_expected or len(lines) >= 2 or lines == (COMMERCIAL_PACKAGE,):
        return Expected(line=None, lines=tuple(sorted(_part_lines(lines))), package=True)
    if not lines:
        return Expected(line=None, unscored="no expected line")
    line = lines[0]
    if line in _not_detected():
        return Expected(line=line, unscored=f"the detectors never name {line} as a document's line")
    return Expected(line=line)


# --------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------


def _pages_read(result: Any) -> int | None:
    return None if result is None else len(getattr(result, "pages_read", ()) or ())


def _top_line(result: Any) -> str | None:
    """A detector's strongest single line, None when two lines tie for it (never broken by name)."""
    scored = [(canonical_lines([f.line]), float(f.score)) for f in result.findings]
    scored = [(lines[0], score) for lines, score in scored if lines and score > 0.0]
    if not scored:
        return None
    best = max(score for _line, score in scored)
    top = {line for line, score in scored if score == best}
    return next(iter(top)) if len(top) == 1 else None


def outcome_of(record: DetectionRecord) -> Outcome:
    """``record``'s decision reduced to sure / uncertain / undetected / package / error."""
    from serving.lob_detection.types import DetectorResult, LobDecision

    decision = record.decision
    if record.error is not None:
        return Outcome(status="error")
    if decision is None:
        return Outcome(status="undetected")
    if isinstance(decision, LobDecision):
        if decision.source == "caller":
            raise MeasureError(f"{record.source_id}: a caller's line was decided - detection is measured with "
                               "the line withheld")
        if decision.shadow:
            raise MeasureError(f"{record.source_id}: decided in mode shadow, where every decision is held: "
                               "measure with mode on to see which would go straight through")
        text, model = _pages_read(decision.text), _pages_read(decision.model)
        common = {"confidence": float(decision.confidence), "flags": tuple(decision.flags),
                  "text_pages_read": text, "model_pages_read": model}
        if decision.package:
            return Outcome(status="package", lines=_part_lines(decision.package_lines or decision.lob or ()),
                           **common)
        lines = canonical_lines(decision.lob)
        if not lines:
            return Outcome(status="undetected", **common)
        return Outcome(status="uncertain" if decision.needs_review else "sure", line=lines[0], **common)
    if isinstance(decision, DetectorResult):
        common = {"confidence": float(decision.confidence), "text_pages_read": _pages_read(decision)
                  if decision.source == "text" else None,
                  "model_pages_read": _pages_read(decision) if decision.source == "model" else None}
        if decision.package:
            return Outcome(status="package", lines=_part_lines(decision.lines), **common)
        bar = record.sure_bar if record.sure_bar is not None else 0.9
        line = canonical_lines([decision.line])[0] if decision.line else None
        if line is not None and decision.confidence >= bar and _confirmed(line, record.confirm, bar):
            return Outcome(status="sure", line=line, **common)
        top = line or _top_line(decision)
        if top is None and not any(f.score > 0 for f in decision.findings):
            return Outcome(status="undetected", **common)
        return Outcome(status="uncertain", line=top, **common)
    raise MeasureError(f"{record.source_id}: a decision is a LobDecision or a DetectorResult, "
                       f"got {type(decision).__name__}")


def _confirmed(line: str, full: Any, bar: float) -> bool:
    """A detector's sure line still named, sure, by its read of every page (no full read given: kept)."""
    if full is None:
        return True
    return (not full.package and full.line is not None and canonical_lines([full.line])[:1] == (line,)
            and full.confidence >= bar)


def is_correct(expected: Expected, outcome: Outcome) -> bool:
    """The decided line is the document's: its line, or for a package its parts (any parts when unknown)."""
    if expected.package:
        return outcome.package and (not expected.lines or set(outcome.lines) == set(expected.lines))
    return not outcome.package and outcome.line is not None and outcome.line == expected.line


def decided_label(outcome: Outcome) -> str:
    if outcome.package:
        return PACKAGE_LABEL
    return outcome.line or NONE_LABEL


# --------------------------------------------------------------------------
# The package map
# --------------------------------------------------------------------------


def page_map_score(parts_expected: Mapping[str, Any], package_map: Any, page_count: int | None) -> dict[str, Any]:
    """The map against ``parts.json``: pages placed in the right part (common counts as a part), pages
    lost (in the document, placed nowhere) and pages placed twice."""
    expected: dict[int, str | None] = {int(p): None for p in parts_expected.get("common_pages") or []}
    for part in parts_expected.get("parts") or []:
        lines = canonical_lines([part.get("line")])
        for page in part.get("pages") or []:
            expected[int(page)] = lines[0] if lines else str(part.get("line"))
    total = page_count or (max(expected) if expected else 0)
    placed: Counter[int] = Counter(int(p) for p in package_map.common_pages)
    decided: dict[int, str | None] = {int(p): None for p in package_map.common_pages}
    for line, pages in package_map.pages_by_line.items():
        name = (canonical_lines([line]) or (str(line),))[0]
        for page in pages:
            placed[int(page)] += 1
            decided[int(page)] = name
    pages = range(1, total + 1)
    lost = [p for p in pages if p not in placed]
    twice = sorted(p for p, n in placed.items() if n > 1)
    wrong = [p for p in pages if p in decided and p in expected and decided[p] != expected[p]]
    unlabelled = [p for p in pages if p not in expected]
    right = sum(1 for p in pages if p in decided and p in expected and decided[p] == expected[p])
    scored = total - len(unlabelled)
    return {"pages": total, "pages_right": right, "page_accuracy": _ratio(right, scored),
            "lost_pages": lost, "pages_placed_twice": twice, "wrong_pages": wrong,
            "pages_not_in_parts_json": unlabelled}


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def wilson_upper(wrong: int, total: int, z: float = 1.96) -> float | None:
    """The upper end of the 95% Wilson interval of ``wrong / total``: how high the wrong rate could
    really be, given how few documents were decided sure (information, not part of the bar)."""
    if not total:
        return None
    p = wrong / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return round(min(1.0, (centre + spread) / (1 + z * z / total)), 4)


def _spread(values: Sequence[int]) -> dict[str, Any]:
    return {"documents": len(values), "median": statistics.median(values) if values else None,
            "max": max(values) if values else None}


@dataclass
class _Scored:
    record: DetectionRecord
    expected: Expected
    outcome: Outcome
    correct: bool
    held_out: bool | None


def summarize(scored: Sequence[_Scored]) -> dict[str, Any]:
    """The numbers over ``scored`` documents (the unscored are counted by the caller)."""
    n = len(scored)
    counts = Counter(s.outcome.status for s in scored)
    sure = [s for s in scored if s.outcome.sure]
    sure_wrong = [s for s in sure if not s.correct]

    by_line: dict[str, dict[str, Any]] = {}
    for label in sorted({s.expected.label for s in scored}):
        group = [s for s in scored if s.expected.label == label]
        group_sure = [s for s in group if s.outcome.sure]
        wrong = sum(1 for s in group_sure if not s.correct)
        status = Counter(s.outcome.status for s in group)
        by_line[label] = {
            "documents": len(group),
            "accuracy": _ratio(sum(1 for s in group if s.correct), len(group)),
            "sure": len(group_sure), "coverage": _ratio(len(group_sure), len(group)),
            "sure_wrong": wrong, "sure_accuracy": _ratio(len(group_sure) - wrong, len(group_sure)),
            **{name: status.get(name, 0) for name in ("uncertain", "undetected", "package", "error")},
        }

    confusion: Counter[tuple[str, str]] = Counter((s.expected.label, decided_label(s.outcome)) for s in scored)
    confusion_sure: Counter[tuple[str, str]] = Counter((s.expected.label, decided_label(s.outcome)) for s in sure)

    expected_pkg = [s for s in scored if s.expected.package]
    decided_pkg = [s for s in scored if s.outcome.package]
    true_pkg = [s for s in decided_pkg if s.expected.package]
    known_lines = [s for s in true_pkg if s.expected.lines]
    package = {
        "expected": len(expected_pkg), "decided": len(decided_pkg), "true_positive": len(true_pkg),
        "false_positive": len(decided_pkg) - len(true_pkg), "false_negative": len(expected_pkg) - len(true_pkg),
        "precision": _ratio(len(true_pkg), len(decided_pkg)), "recall": _ratio(len(true_pkg), len(expected_pkg)),
        "lines_exact": _ratio(sum(1 for s in known_lines if set(s.outcome.lines) == set(s.expected.lines)),
                              len(known_lines)),
        "false_positive_ids": [s.record.source_id for s in decided_pkg if not s.expected.package],
        "false_negative_ids": [s.record.source_id for s in expected_pkg if not s.outcome.package],
    }

    maps = [(s, page_map_score(s.record.parts_expected, s.record.package_map, s.record.page_count))
            for s in scored if s.expected.package and s.record.parts_expected and s.record.package_map is not None]
    map_errors = [s.record.source_id for s in scored if s.record.package_map_error]
    pages = sum(m["pages"] - len(m["pages_not_in_parts_json"]) for _s, m in maps)
    page_map = {
        "documents": len(maps), "pages": pages, "pages_right": sum(m["pages_right"] for _s, m in maps),
        "page_accuracy": _ratio(sum(m["pages_right"] for _s, m in maps), pages),
        "lost_pages": sum(len(m["lost_pages"]) for _s, m in maps),
        "lost_page_ids": {s.record.source_id: m["lost_pages"] for s, m in maps if m["lost_pages"]},
        "pages_placed_twice": {s.record.source_id: m["pages_placed_twice"] for s, m in maps
                               if m["pages_placed_twice"]},
        "map_failed_ids": map_errors,
        "expected_packages_without_parts_json": [s.record.source_id for s in expected_pkg
                                                 if not s.record.parts_expected],
    }

    flags: Counter[str] = Counter(flag for s in scored for flag in s.outcome.flags)
    return {
        "documents": n,
        **{name: counts.get(name, 0) for name in STATUSES},
        "coverage": _ratio(len(sure), n),
        "accuracy": _ratio(sum(1 for s in scored if s.correct), n),
        "sure_wrong": len(sure_wrong),
        "wrong_rate": _ratio(len(sure_wrong), len(sure)),
        "wrong_rate_upper_95": wilson_upper(len(sure_wrong), len(sure)),
        "sure_wrong_ids": [s.record.source_id for s in sure_wrong],
        "error_ids": [s.record.source_id for s in scored if s.outcome.status == "error"],
        "by_line": by_line,
        "confusion": _nested(confusion),
        "confusion_sure": _nested(confusion_sure),
        "packages": package,
        "page_map": page_map,
        "pages_read": {
            "decision": _spread([s.outcome.pages_read for s in scored if s.outcome.pages_read is not None]),
            "text": _spread([s.outcome.text_pages_read for s in scored if s.outcome.text_pages_read is not None]),
            "model": _spread([s.outcome.model_pages_read for s in scored
                              if s.outcome.model_pages_read is not None]),
        },
        "flags": dict(sorted(flags.items())),
    }


def _nested(counts: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for (expected, decided), n in sorted(counts.items()):
        out.setdefault(expected, {})[decided] = n
    return out


#: The slices reported apart: (name, test on a scored document).
SLICES: tuple[tuple[str, Any], ...] = (
    ("scanned", lambda s: s.record.scanned is True),
    ("digital", lambda s: s.record.scanned is False),
    ("scan_unknown", lambda s: s.record.scanned is None),
    ("held_out_carriers", lambda s: s.held_out is True),
    ("seen_carriers", lambda s: s.held_out is False),
    ("carrier_unknown", lambda s: s.held_out is None),
)
#: The slices the bar is held on (each apart), when Bar.slices_held_to_bar.
BAR_SLICES = ("scanned", "digital", "held_out_carriers", "seen_carriers")


def _held_out(record: DetectionRecord, held_out_carriers: frozenset[str] | None) -> bool | None:
    """Whether ``record``'s carrier is held out: in the list given (compared normalised), else as its
    metadata says; None when neither can tell."""
    if held_out_carriers is not None and record.carrier:
        from common.normalize import normalize_carrier

        key = normalize_carrier(record.carrier) or record.carrier.strip().lower()
        if key in held_out_carriers:
            return True
        if record.held_out_carrier is None:
            return False
    return record.held_out_carrier


def carrier_list(value: str | None) -> list[str] | None:
    """``--held-out-carriers``: comma-separated names, or ``@path`` to a file of one name per line; None
    when not given."""
    if not value:
        return None
    if value.startswith("@"):
        from pathlib import Path

        names = Path(value[1:]).read_text(encoding="utf-8").splitlines()
    else:
        names = value.split(",")
    return [name.strip() for name in names if name.strip()]


def _carrier_keys(carriers: Iterable[str] | None) -> frozenset[str] | None:
    if carriers is None:
        return None
    from common.normalize import normalize_carrier

    keys = set()
    for carrier in carriers:
        if carrier and carrier.strip():
            keys.add(normalize_carrier(carrier) or carrier.strip().lower())
    return frozenset(keys)


def _document_row(s: _Scored) -> dict[str, Any]:
    """One document's row: ids, lines, scores, flags and page numbers - never text."""
    record, outcome = s.record, s.outcome
    row: dict[str, Any] = {
        "source_id": record.source_id,
        "expected": s.expected.label, "expected_lines": list(s.expected.lines),
        "decided": decided_label(outcome), "decided_lines": list(outcome.lines),
        "status": outcome.status, "correct": s.correct, "confidence": round(outcome.confidence, 4),
        "flags": list(outcome.flags), "text_pages_read": outcome.text_pages_read,
        "model_pages_read": outcome.model_pages_read, "page_count": record.page_count,
        "no_text_pages": list(record.no_text_pages), "scanned": record.scanned, "held_out_carrier": s.held_out,
        "synthetic": record.synthetic,
    }
    if record.error is not None:
        row["error"] = record.error
    if record.package_map_error is not None:
        row["package_map_error"] = record.package_map_error
    if record.package_map is not None:
        package_map = record.package_map
        row["package_map"] = {"lines": list(package_map.lines),
                              "pages_by_line": {k: list(v) for k, v in package_map.pages_by_line.items()},
                              "common_pages": list(package_map.common_pages),
                              "declarations_page": package_map.declarations_page, "flags": list(package_map.flags)}
        if record.parts_expected:
            row["package_map"]["score"] = page_map_score(record.parts_expected, package_map, record.page_count)
    row.update(record.extra)
    return row


def build_report(records: Iterable[DetectionRecord], *, scope: str, bar: Bar | None = None,
                 held_out_carriers: Iterable[str] | None = None, settings: Mapping[str, Any] | None = None,
                 notes: Sequence[str] = ()) -> dict[str, Any]:
    """The JSON report: overall, real, synthetic, each slice apart, the per-document rows and the D4
    verdict (:func:`check_bar`, on the real documents). ``scope`` says what was measured."""
    bar = bar or Bar()
    keys = _carrier_keys(held_out_carriers)
    scored: list[_Scored] = []
    unscored: list[dict[str, str]] = []
    for record in records:
        expected = expected_of(record)
        if expected.unscored:
            unscored.append({"source_id": record.source_id, "reason": expected.unscored})
            continue
        outcome = outcome_of(record)
        scored.append(_Scored(record, expected, outcome, is_correct(expected, outcome),
                              _held_out(record, keys)))
    real = [s for s in scored if not s.record.synthetic]
    synthetic = [s for s in scored if s.record.synthetic]
    slices = {scope_name: {name: summarize(group) for name, test in SLICES
                           if (group := [s for s in pool if test(s)])}
              for scope_name, pool in (("real", real), ("all", scored))}
    report: dict[str, Any] = {
        "scope": scope,
        "settings": dict(settings or {}),
        "held_out_carriers_given": None if keys is None else len(keys),
        "documents": len(scored) + len(unscored),
        "unscored": unscored,
        "overall": summarize(scored),
        "real": summarize(real),
        "synthetic": summarize(synthetic),
        "slices": slices,
        "notes": list(notes),
        "documents_detail": [_document_row(s) for s in scored],
    }
    report["bar"] = check_bar(report, bar)
    return report


def check_bar(report: Mapping[str, Any], bar: Bar) -> dict[str, Any]:
    """PASS or FAIL against D4 on the REAL documents, with every reason."""
    real = report["real"]
    reasons: list[str] = []
    notes: list[str] = []
    if real["documents"] == 0:
        reasons.append("no real document was measured: the bar counts real documents only")
    elif real["sure"] == 0:
        reasons.append("no real document was decided sure: there is no wrong rate to measure")
    elif real["wrong_rate"] > bar.max_wrong_rate:
        reasons.append(f"wrong lines among sure decisions {real['sure_wrong']}/{real['sure']} = "
                       f"{real['wrong_rate']:.2%}, above {bar.max_wrong_rate:.2%} "
                       f"(documents: {', '.join(real['sure_wrong_ids'][:20])})")
    for line, row in real["by_line"].items():
        if row["documents"] < bar.line_min_docs:
            notes.append(f"{line}: {row['documents']} real document(s), under {bar.line_min_docs}: not held to "
                         "the per-line floor (still counted in the overall rate)")
            continue
        if row["sure_wrong"] > bar.line_max_wrong:
            reasons.append(f"{line}: {row['sure_wrong']} wrong sure decision(s), more than {bar.line_max_wrong}")
        if row["sure"] and row["sure_accuracy"] < bar.line_floor:
            reasons.append(f"{line}: sure accuracy {row['sure_accuracy']:.2%}, under the floor {bar.line_floor:.0%}")
        if not row["sure"] and line != PACKAGE_LABEL:     # a package is never sure: always held
            notes.append(f"{line}: no sure decision among {row['documents']} real documents (coverage 0)")
    if bar.slices_held_to_bar:
        for name in BAR_SLICES:
            group = report["slices"]["real"].get(name)
            if group and group["sure"] and group["wrong_rate"] > bar.max_wrong_rate:
                reasons.append(f"{name}: wrong lines among sure decisions {group['sure_wrong']}/{group['sure']} = "
                               f"{group['wrong_rate']:.2%}, above {bar.max_wrong_rate:.2%}")
    if real["page_map"]["lost_pages"]:
        reasons.append(f"the package map lost {real['page_map']['lost_pages']} page(s): "
                       f"{real['page_map']['lost_page_ids']}")
    if real["page_map"]["map_failed_ids"]:
        reasons.append(f"the package map could not be built for {real['page_map']['map_failed_ids']}")
    if real["error"]:
        reasons.append(f"{real['error']} real document(s) could not be measured: {real['error_ids'][:20]}")
    if real["sure"]:
        notes.append(f"{real['sure']} sure real decision(s): the wrong rate could really be as high as "
                     f"{real['wrong_rate_upper_95']:.2%} (95% Wilson upper bound)")
    if report["synthetic"]["documents"]:
        notes.append(f"{report['synthetic']['documents']} synthetic document(s) reported, not counted toward the bar")
    if report["unscored"]:
        notes.append(f"{len(report['unscored'])} document(s) not scored (see unscored)")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "notes": notes, "bar": bar.as_dict()}


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------


def _pct(value: Any) -> str:
    return "-" if value is None else f"{value:.2%}"


def _summary_row(name: str, s: Mapping[str, Any]) -> str:
    return (f"| {name} | {s['documents']} | {s['sure']} | {_pct(s['coverage'])} | {s['sure_wrong']} | "
            f"{_pct(s['wrong_rate'])} | {_pct(s['accuracy'])} | {s['uncertain']} | {s['undetected']} | "
            f"{s['package']} | {s['error']} |")


def markdown_report(report: Mapping[str, Any]) -> str:
    """A person's summary of ``report``: the verdict and its reasons first, then the numbers."""
    bar = report["bar"]
    out = [f"# Line-of-business detection: {bar['verdict']}", "",
           f"**Measured:** {report['scope']}", "",
           f"**D4 bar (real documents only):** at most {bar['bar']['max_wrong_rate']:.0%} wrong lines among sure "
           f"decisions; per line with at least {bar['bar']['line_min_docs']} documents: sure accuracy at least "
           f"{bar['bar']['line_floor']:.0%} and at most {bar['bar']['line_max_wrong']} wrong sure; "
           f"scans and held-out carriers held apart: {bar['bar']['slices_held_to_bar']}.", ""]
    if bar["reasons"]:
        out += ["## Why it fails", ""] + [f"- {reason}" for reason in bar["reasons"]] + [""]
    notes = [*bar["notes"], *(report.get("notes") or [])]
    if notes:
        out += ["## Notes", ""] + [f"- {note}" for note in notes] + [""]
    out += ["## Summary", "",
            "Sure = would go straight through. Coverage = share decided sure. Wrong rate = wrong lines among sure.", "",
            "| Documents | n | sure | coverage | wrong sure | wrong rate | accuracy | uncertain | undetected | "
            "package | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
            _summary_row("all", report["overall"]), _summary_row("real", report["real"]),
            _summary_row("synthetic", report["synthetic"])]
    for name, group in report["slices"]["real"].items():
        out.append(_summary_row(f"real, {name.replace('_', ' ')}", group))
    out.append("")

    real = report["real"]
    if real["by_line"]:
        out += ["## Per line (real documents)", "",
                "| Line | n | accuracy | sure | coverage | wrong sure | sure accuracy | uncertain | undetected | "
                "package |", "|---|---|---|---|---|---|---|---|---|---|"]
        for line, row in real["by_line"].items():
            out.append(f"| {line} | {row['documents']} | {_pct(row['accuracy'])} | {row['sure']} | "
                       f"{_pct(row['coverage'])} | {row['sure_wrong']} | {_pct(row['sure_accuracy'])} | "
                       f"{row['uncertain']} | {row['undetected']} | {row['package']} |")
        out.append("")
        out += ["## Confusion (real documents, expected -> decided)", ""]
        for expected, decided in real["confusion"].items():
            cells = ", ".join(f"{name} {n}" for name, n in decided.items())
            out.append(f"- **{expected}** -> {cells}")
        out.append("")
    if real["sure_wrong_ids"]:
        out += ["## Wrong sure decisions (real)", ""] + [f"- {i}" for i in real["sure_wrong_ids"]] + [""]

    package, page_map = real["packages"], real["page_map"]
    out += ["## Packages (real documents)", "",
            f"- expected {package['expected']}, decided {package['decided']}, right {package['true_positive']}; "
            f"precision {_pct(package['precision'])}, recall {_pct(package['recall'])}, "
            f"parts exactly right {_pct(package['lines_exact'])}",
            f"- page map: {page_map['documents']} package(s) with parts.json, {page_map['pages']} pages, "
            f"{_pct(page_map['page_accuracy'])} placed in the right part, lost pages {page_map['lost_pages']}"]
    if package["false_positive_ids"]:
        out.append(f"- read as a package but not one: {', '.join(package['false_positive_ids'])}")
    if package["false_negative_ids"]:
        out.append(f"- a package not read as one: {', '.join(package['false_negative_ids'])}")
    if page_map["map_failed_ids"]:
        out.append(f"- map failed: {', '.join(page_map['map_failed_ids'])}")
    out.append("")
    reads = real["pages_read"]
    out += ["## Pages read until the decision (real)", "",
            f"- decision: median {reads['decision']['median']}, max {reads['decision']['max']}",
            f"- text detector: median {reads['text']['median']}, max {reads['text']['max']}",
            f"- model detector: median {reads['model']['median']}, max {reads['model']['max']}", ""]
    if real["flags"]:
        out += ["## Flags (real)", ""] + [f"- {flag}: {n}" for flag, n in real["flags"].items()] + [""]
    if report["unscored"]:
        out += ["## Not scored", ""] + [f"- {u['source_id']}: {u['reason']}" for u in report["unscored"]] + [""]
    for name, section in (report.get("sections") or {}).items():
        out += [f"## {name}", ""] + [f"- {line}" for line in section] + [""]
    return "\n".join(out).rstrip() + "\n"


def write_report(report: Mapping[str, Any], out_json: Any) -> tuple[Any, Any]:
    """``report`` as JSON at ``out_json`` and its Markdown summary beside it (same name, ``.md``)."""
    import json
    from pathlib import Path

    path = Path(out_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md = path.with_suffix(".md")
    md.write_text(markdown_report(report), encoding="utf-8")
    return path, md
