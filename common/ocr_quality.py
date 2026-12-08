"""A gold-free, structural check of whether a page's OCR text is usable or garbled.

Why this exists: MinerU can return text for a page and still have read it badly -
a faint fax, a heavy scan, a rotated page - producing "character soup" that is the
right length but not real words. Our only existing OCR signal is binary
(``ocr_failed`` = no text came back at all); a page that comes back as noise passes
it. This adds a cheap, read-only quality score so a badly-read page can be noticed
instead of quietly dragging a document's accuracy down.

It judges three things about the text of ONE page:

* **noise ratio** - the share of non-space characters that are control, format,
  private-use, surrogate or unassigned code points, or the Unicode replacement
  character ``\\ufffd``. Real text has almost none; OCR noise has many.
* **mean token length** - average length of a whitespace token. Real prose/tables
  run ~4-6; shredded output collapses toward 1-2.
* **short-token ratio** - share of tokens that are a single character. A page that
  is mostly lone characters is garbled, even if a few long tokens keep the mean up.

The thresholds below are **ported from Fideon SLM's measured values**
(fideon/stage1/ocr_quality.py, calibrated there against 240 gold documents) and
have **NOT yet been re-measured on our own corpus**. So this ships OBSERVATIONAL:
``assess`` returns a signal, and callers attach it to the page, but nothing in
serving or the gate removes a value or changes a score because of it. Re-measure
on real scans before wiring ``garbled`` to any behaviour.

A page with fewer than ``MIN_TOKENS_TO_JUDGE`` tokens is **not judged** - too little
text to tell noise from a legitimately sparse page (a divider, a stamp). It returns
``judged=False`` and ``garbled=False``, never a false alarm.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

#: Ported from Fideon SLM (240-doc calibration); not yet re-measured on our corpus.
MAX_NOISE_RATIO = 0.05
MIN_MEAN_TOKEN_LENGTH = 3.0
MAX_SHORT_TOKEN_RATIO = 0.60
#: Below this many tokens a page is too short to judge; never flagged garbled.
MIN_TOKENS_TO_JUDGE = 30

#: The Unicode replacement character MinerU emits where it could not decode a glyph.
_REPLACEMENT = "�"


@dataclass(frozen=True)
class OcrQuality:
    """One page's OCR-text quality. ``judged`` is False for a page too short to tell."""

    tokens: int
    noise_ratio: float
    mean_token_length: float
    short_token_ratio: float
    judged: bool
    garbled: bool

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "tokens": self.tokens,
            "noise_ratio": round(self.noise_ratio, 4),
            "mean_token_length": round(self.mean_token_length, 3),
            "short_token_ratio": round(self.short_token_ratio, 4),
            "judged": self.judged,
            "garbled": self.garbled,
        }


def _is_noise_char(ch: str) -> bool:
    """A control/format/private-use/surrogate/unassigned char, or the replacement
    char - the code points real insurance text does not contain but OCR noise does."""
    if ch == _REPLACEMENT:
        return True
    # Unicode general categories starting "C": Cc control, Cf format, Co private
    # use, Cs surrogate, Cn unassigned. Tabs/newlines are stripped as whitespace
    # before this is called, so a legitimate newline is never counted as noise.
    return unicodedata.category(ch).startswith("C")


def assess(
    text: str,
    *,
    max_noise_ratio: float = MAX_NOISE_RATIO,
    min_mean_token_length: float = MIN_MEAN_TOKEN_LENGTH,
    max_short_token_ratio: float = MAX_SHORT_TOKEN_RATIO,
    min_tokens_to_judge: int = MIN_TOKENS_TO_JUDGE,
) -> OcrQuality:
    """Score one page's OCR ``text``. See the module docstring for the method.

    Thresholds are overridable so a caller (or a test) can try a different bar
    without editing the constants; the defaults are the ported, un-re-measured
    values. Returns ``judged=False, garbled=False`` for empty or too-short text.
    """
    tokens = text.split()
    n_tokens = len(tokens)
    if n_tokens < min_tokens_to_judge:
        return OcrQuality(
            tokens=n_tokens,
            noise_ratio=0.0,
            mean_token_length=0.0,
            short_token_ratio=0.0,
            judged=False,
            garbled=False,
        )

    non_space = [ch for ch in text if not ch.isspace()]
    noise = sum(1 for ch in non_space if _is_noise_char(ch))
    noise_ratio = noise / len(non_space) if non_space else 0.0

    lengths = [len(t) for t in tokens]
    mean_token_length = sum(lengths) / n_tokens
    short_token_ratio = sum(1 for length in lengths if length == 1) / n_tokens

    garbled = (
        noise_ratio > max_noise_ratio
        or mean_token_length < min_mean_token_length
        or short_token_ratio > max_short_token_ratio
    )
    return OcrQuality(
        tokens=n_tokens,
        noise_ratio=noise_ratio,
        mean_token_length=mean_token_length,
        short_token_ratio=short_token_ratio,
        judged=True,
        garbled=garbled,
    )


__all__ = [
    "OcrQuality",
    "assess",
    "MAX_NOISE_RATIO",
    "MIN_MEAN_TOKEN_LENGTH",
    "MAX_SHORT_TOKEN_RATIO",
    "MIN_TOKENS_TO_JUDGE",
]
