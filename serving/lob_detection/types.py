"""The shapes line detection is built from - the contract every part of it shares.

Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md. Change a shape here only
with every reader of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

#: Who decided a document's line.
Source = Literal["caller", "text", "model", "fallback"]

#: Review flags a decision can carry (the output's review flags, and the job's).
FLAG_DETECTED_TEXT = "lob:detected_text"          # no caller line; the text detector decided
FLAG_DETECTED_MODEL = "lob:detected_model"        # no caller line; the model detector decided
FLAG_UNCERTAIN = "lob:uncertain"                  # decided, but below the "sure" bar: a person checks
FLAG_UNDETECTED = "lob:undetected"                # nothing decided: _fallback.json
FLAG_DISAGREE = "lob:detectors_disagree"          # text and model named different lines
FLAG_CALLER_DISAGREES = "lob:caller_disagrees"    # caller's line, a detector strongly says another
FLAG_PACKAGE = "lob:package"                      # several lines found: the hinted package read
FLAG_QUOTE_NOT_FOUND = "lob:model_quote_not_found"  # the model cited text the page does not print
FLAG_QUOTE_NOT_LINE_EVIDENCE = "lob:model_quote_not_line_evidence"  # printed, but not that line's own evidence
FLAG_FULL_READ_DIFFERS = "lob:full_read_differs"  # read on to every page, the text detector named something else
FLAG_TEXT_DETECTOR_FAILED = "lob:text_detector_failed"  # the text detector raised: its check did not run
FLAG_PACKAGE_READ_UNAVAILABLE = "lob:package_read_unavailable"  # a package read once against _fallback.json


@dataclass(frozen=True)
class Evidence:
    """One clue for a line, where the document prints it."""

    line: str                 # the canonical line it points to (common.lob names: gl, property, ...)
    page: int                 # the document's own page number, 1-based
    quote: str                # the text as printed (the model's quote is checked against the page)
    signal: str               # what kind of clue: "form_prefix:CG", "title", "indirect:payroll", "model", ...
    weight: float = 1.0       # how much it counts (the rules file / the detector sets it)


@dataclass(frozen=True)
class LineFinding:
    """One line a detector found, with its strength and its pages."""

    line: str
    score: float                              # 0..1, the detector's confidence in this line
    evidence: tuple[Evidence, ...] = ()
    pages: tuple[int, ...] = ()               # the pages that print this line's part


@dataclass(frozen=True)
class DetectorResult:
    """What one detector concluded about a document."""

    source: Literal["text", "model"]
    findings: tuple[LineFinding, ...] = ()    # strongest first
    pages_read: tuple[int, ...] = ()          # the pages it looked at before it stopped
    package: bool = False                     # several lines are present as parts of one policy
    line: str | None = None                   # its single answer: a line, or None (package / not sure)
    confidence: float = 0.0                   # 0..1, in ``line`` (or in the package call)
    reasoning: str = ""                       # the model's short reasoning (model detector), else ""
    notes: tuple[str, ...] = ()               # anything a person should read (e.g. a rejected quote)

    @property
    def lines(self) -> tuple[str, ...]:
        """Every line found, strongest first."""
        return tuple(f.line for f in self.findings)


@dataclass(frozen=True)
class LobDecision:
    """The line a document is read with, who decided it, and why."""

    lob: str | list[str] | None               # what the reading uses: a line, a package's lines, or None
    source: Source
    confidence: float = 1.0
    package: bool = False
    package_lines: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    needs_review: bool = False                # held for a person, never delivered straight through
    evidence: tuple[Evidence, ...] = ()
    text: DetectorResult | None = None
    model: DetectorResult | None = None
    shadow: bool = False                      # mode "shadow": detection chose the line, the job is held for review
    details: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """What the extraction result records about the line (JSON-safe)."""
        return {
            "lob": self.lob, "source": self.source, "confidence": round(self.confidence, 4),
            "package": self.package, "package_lines": list(self.package_lines), "flags": list(self.flags),
            "needs_review": self.needs_review, "shadow": self.shadow,
            "evidence": [{"line": e.line, "page": e.page, "quote": e.quote, "signal": e.signal}
                         for e in self.evidence[:20]],
            # Why, in short (L1): each detector's notes and the model's reasoning, cut to a readable length.
            "why": {"text_notes": [str(n)[:300] for n in (self.text.notes if self.text else ())][:10],
                    "model_notes": [str(n)[:300] for n in (self.model.notes if self.model else ())][:10],
                    "model_reasoning": (self.model.reasoning if self.model else "")[:600]},
        }
