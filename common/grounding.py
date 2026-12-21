"""Whether a value is printed, and on which pages: one answer for every caller.

The matching the data audit has always used (``data_pipeline.audit``): case,
punctuation and line breaks are ignored, and a value is on a page when it
appears there as a phrase on word boundaries or, across line breaks and table
columns, as every one of its printed tokens - each found whole, so a code
("PAP-2026-0042") is never three words found apart. A figure is compared as a
figure: whole ("500" is not the end of "1,500"), and an amount written as one
("$2,019.00") only with an amount the page prints as one, never with a year or
a code - one written with only a "$" or thousands commas ("$500", "1,000") also
with the same whole number printed bare (decision 2026-12-04). A value shorter than :data:`MIN_CHECKABLE_CHARS` ("1", "NY") is on
almost every page and is not checked at all - it is neither grounded nor
ungrounded; serving's search looks for a two-character one as a whole token.

One definition, because four places ask the same question and each had its own
answer: the audit and label verification matched words, the hallucination
metric and the calibration feature matched a bare substring of the whole text -
so "1" was always "found", and a wrong amount was never compared in the form
the page prints. :func:`ground` adds the page: printed on a page the value
cites, printed only on others, printed on no page sent, or not checkable.

Pure: no I/O, no heavy imports, safe for serving.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

#: Values this short ("Y", "1") match almost any page; they are not checked.
MIN_CHECKABLE_CHARS = 3

#: Serving's search (:func:`ground_tolerant`) looks for a value this short
#: ("NJ", "50") as a whole token: a word, or a figure. One character is on
#: every page, and a reading (:data:`_READINGS`) is not printed: both unchecked.
MIN_TOKEN_CHARS = 2

#: A box marked or not, a yes or a no: what the model read, not a value a page
#: prints - like a ``bool``. Unchecked by :func:`ground_tolerant`.
_READINGS = frozenset({"y", "n", "yes", "no", "x", "true", "false"})

_NON_WORD = re.compile(r"[^0-9a-z]+")

#: :class:`Grounding` statuses.
ON_CITED_PAGE = "on_cited_page"
ON_OTHER_PAGE = "on_other_page"
NOT_PRINTED = "not_printed"
UNCHECKED = "unchecked"


def normalise(text: Any) -> str:
    """Case, punctuation and line breaks removed; words separated by one space."""
    return " ".join(_NON_WORD.sub(" ", str(text).casefold()).split())


#: A figure as a page prints it, whole: its digits with their separators, and a
#: "$" before them. Never a piece of a longer figure ("500" of "1,500.00") or of
#: a word or code glued to it ("000001" of "KA000001").
#: A rate printed with no 0 before its point (".9400", "$.50") is a figure too: read without it, Merchants' WC rating
#: schedule's ".9400", ".0710" and ".0400" were "printed nowhere" and removed though read right (v4 gate, 2026-11-19).
_FIGURE = re.compile(r"(?:\$\s?|(?<![0-9A-Za-z.,$]))(?:\d(?:[\d,.]*\d)?|\.\d+)(?![0-9A-Za-z]|[.,]\d)")
#: Only figure characters: an amount or a count, not a code that holds digits.
_AMOUNT = re.compile(r"[\s$()+\-.,%]*\d[\d,]*(?:\.\d+)?[\s$()%]*")
#: What makes a figure an amount: a "$", a thousands separator, or cents.
_MARKED = re.compile(r"\$|\d[.,]\d|(?<!\d)\.\d")
#: A run of digits led by a 0 ("07001", "0042"): a code, read as words - "0042"
#: is not the 42 of "Page 42".
_LEADING_ZERO = re.compile(r"\s*0\d+\s*")


#: An amount written only with a "$" and thousands separators - "$500", "1,000", "$1,250,000" - and no cents. The
#: "$" and the commas are only how the number is written: a table that heads its column "Deductible ($)" prints the
#: amount as a bare "500", a schedule prints "1000" (decision 2026-12-04). Cents keep an amount an amount:
#: "$2,019.00" is still never the year 2019.
_WHOLE_AMOUNT = re.compile(r"\s*\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)\s*")
#: A bare whole number as a page prints it, one figure on its own, not led by a 0: "0500" is a code, not 500.
_WHOLE_NUMBER = re.compile(r"[1-9]\d*")
#: A word that names a code, not an amount: a bare figure right after it is that code ("Class Code 7781",
#: "Form No. 5250", "ZIP 10001"), never the amount "$7,781" (review 2026-12-04, built 2026-12-07). Only the word
#: right before the figure counts: "Total 7781" and a premium column's "5403 7781" stay amounts.
_CODE_LABEL = re.compile(r"(?i)(?:\b(?:code|class|form|naics|sic|zip|no|number)\b\.?|#)\s*[:.]?\s*$")


def _bare_wholes(text: str) -> set[float]:
    """The bare whole numbers ``text`` prints, each a whole figure of its own, not led by a 0 and not right after a
    word naming a code (:data:`_CODE_LABEL`): what an amount written with only a "$" or thousands separators may be
    printed as (:func:`_figure_on`)."""
    found: set[float] = set()
    for match in _FIGURE.finditer(text):
        figure = match.group()
        if _WHOLE_NUMBER.fullmatch(figure) and not _CODE_LABEL.search(text[max(0, match.start() - 24):match.start()]):
            found.add(float(figure))
    return found


def _figures(text: str) -> tuple[set[float], set[float]]:
    """The amounts a text prints - each figure written with a "$", a thousands
    separator or cents - and its bare whole numbers ("2019", "7781", "500")."""
    amounts: set[float] = set()
    integers: set[float] = set()
    for figure in _FIGURE.findall(text):
        number = _as_number(figure)
        if number is not None:
            (amounts if _MARKED.search(figure) else integers).add(number)
    return amounts, integers


class PageText:
    """A page's text normalised once, for every value looked up on it."""

    def __init__(self, text: str | None) -> None:
        # MinerU's table tags and image references are not printed words (:data:`_MARKUP`). Removed here, not only
        # in :class:`TolerantPage`, so training's "printed on these pages" (``policy_windows``), the gate's checks
        # and serving read one page alike (code review of cb874b8, 2026-12-04).
        text = _MARKUP.sub(" ", text or "")
        self.padded = f" {normalise(text)} "
        self.words = set(self.padded.split())
        #: Every figure the page prints, as a number: "$7,579.67" and "7579.67"
        #: are one amount; "Year 2019" and "Code 7781" are whole numbers, not
        #: amounts (:func:`on_page`).
        self.amounts, self.integers = _figures(text or "")
        #: The bare whole numbers the page prints that may be an amount written with only a "$" or thousands
        #: separators (:func:`_bare_wholes`, :func:`_figure_on`).
        self.whole = _bare_wholes(text or "")

    @property
    def has_text(self) -> bool:
        return bool(self.words)


def _as_number(text: Any) -> float | None:
    """An amount or a count as a number, at the precision it is written, when ``text`` is only that.

    Not rounded: rounded to 2 decimals, a rate of 4 (".0749") was the ".0710" a page prints - both 0.07 - and an
    invented rate was served (review 2026-12-04). The same value written with more or fewer zeros is still the same
    number: ".9400" is 0.94."""
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text)
    if not isinstance(text, str) or not _AMOUNT.fullmatch(text):
        return None
    figures = re.sub(r"[^\d.]", "", text)
    try:
        return float(figures)
    except ValueError:
        return None


def _number(raw: Any) -> float | None:
    """``raw`` as the figure it is compared as, or None for a value of words -
    a code of digits led by a 0 among them."""
    if isinstance(raw, str) and _LEADING_ZERO.fullmatch(raw):
        return None
    return _as_number(raw)


def _written_as_amount(raw: Any) -> bool:
    """Whether a figure is written as an amount: with a "$", a thousands
    separator or cents. A number given as a number carries no format."""
    return isinstance(raw, str) and bool(_MARKED.search(raw))


def _figure_on(raw: Any, number: float, amounts: set[float], integers: set[float], whole: set[float]) -> bool:
    """Whether a figure is on a page that prints ``amounts`` and ``integers``.
    Written with cents it is only an amount the page prints as one: "$2,019.00"
    is not the year 2019. Written with only a "$" or thousands separators
    ("$500", "1,000") it is that amount, or the same whole number printed bare
    (``whole``: "500" under a "Deductible ($)" header) - a whole figure, so "$500"
    is never the end of "1500" nor the start of "5000" (decision 2026-12-04). A
    bare figure is the same number printed any way."""
    if _written_as_amount(raw):
        if number in amounts:
            return True
        return bool(_WHOLE_AMOUNT.fullmatch(raw)) and number in whole
    return number in amounts or number in integers


def _tokens(raw: Any) -> list[str]:
    """What ``raw`` prints between spaces, each normalised: "PAP-2026-0042" is
    one token, "pap 2026 0042"."""
    return [token for token in map(normalise, str(raw).split()) if token]


def appears_on(value: Any, page: PageText) -> bool:
    """Whether ``value`` is on ``page`` as words: as a phrase, or - a phrase
    broken across lines or table columns - as every one of its printed tokens.

    A token is found whole: "PAP-2026-0042" is "pap 2026 0042", in that order,
    never a "PAP" here, a "2026" of the policy period there and a "0042" of the
    agency code elsewhere. Nor is a code of short pieces matched token by token:
    "PP 00 01" is the tokens "pp", "00" and "01", which any page holding them
    apart also holds. Only a value with a word of three letters or more is.

    ``value`` is normalised here. Given one normalised already, its tokens are
    its words: its codes are then matched word by word.
    """
    phrase = normalise(value)
    if not phrase:
        return False
    if f" {phrase} " in page.padded:
        return True
    words = phrase.split()
    if len(words) < 2 or not any(sum(ch.isalpha() for ch in word) >= 3 for word in words):
        return False
    tokens = _tokens(value)
    return len(tokens) > 1 and all(
        f" {token} " in page.padded if " " in token else token in page.words for token in tokens)


def on_page(raw: Any, page: PageText) -> bool:
    """Whether ``raw`` is printed on ``page``: a value of words as words
    (:func:`appears_on`), a figure as a figure - whole, the same number, and
    written as an amount only as an amount (:func:`_figure_on`)."""
    if isinstance(raw, MonthDate):
        return raw.on(page.padded)
    number = _number(raw)
    if number is None:
        return appears_on(raw, page)
    return _figure_on(raw, number, page.amounts, page.integers, page.whole)


def appears(raw: Any, page_text: str | None) -> bool:
    """Whether ``raw`` is on the page, as a phrase or - across line breaks and
    columns - as every one of its tokens, or as the same figure."""
    return on_page(raw, PageText(page_text))


def checkable(raw: Any) -> bool:
    """Whether ``raw`` is long enough to be looked for at all."""
    return raw is not None and len(normalise(raw)) >= MIN_CHECKABLE_CHARS


@dataclass(frozen=True)
class Grounding:
    """Where a value is printed, against the pages it cites."""

    status: str
    #: The pages that print it, among those searched.
    pages: tuple[int, ...] = ()
    #: Pages it cites that have no text, when no page with text prints it: a
    #: scan OCR could not read may print it there. Its status is then
    #: :data:`UNCHECKED` - the text cannot settle it - but it is not silent:
    #: serving flags it (``serving.printed_values``).
    unread: tuple[int, ...] = ()

    @property
    def printed(self) -> bool:
        return self.status in (ON_CITED_PAGE, ON_OTHER_PAGE)


def _placed(found: tuple[int, ...], cited: Iterable[Any] | None, blank: set[int]) -> Grounding:
    """The verdict on a value found on ``found`` among pages with text, ``blank``
    the pages searched that have none."""
    wanted = {int(page) for page in cited or () if str(page).lstrip("-").isdigit()}
    if found:
        return Grounding(ON_CITED_PAGE if not wanted or wanted & set(found) else ON_OTHER_PAGE, found)
    unread = tuple(sorted(wanted & blank))
    return Grounding(UNCHECKED, unread=unread) if unread else Grounding(NOT_PRINTED)


def ground(raw: Any, cited: Iterable[Any] | None, pages: Mapping[int, str | PageText | None]) -> Grounding:
    """Where ``raw`` is printed among ``pages`` (page number -> its text).

    Every page with text is searched - a blank page among those it cites does
    not stop the search, nor make a value printed elsewhere unchecked:

    * :data:`ON_CITED_PAGE` - on a page it cites (or, citing none, on any page);
    * :data:`ON_OTHER_PAGE` - only on pages it does not cite;
    * :data:`NOT_PRINTED` - on no page searched, and every page it cites has text;
    * :data:`UNCHECKED` - too short to look for, no page has text, or on no page
      with text while a page it cites has none (:attr:`Grounding.unread`: a scan
      the OCR could not read may still print it there).
    """
    value = normalise(raw) if raw is not None else ""
    if len(value) < MIN_CHECKABLE_CHARS:
        return Grounding(UNCHECKED)
    texts = {int(number): text if isinstance(text, PageText) else PageText(text)
             for number, text in pages.items()}
    blank = {number for number, text in texts.items() if not text.has_text}
    if len(blank) == len(texts):
        return Grounding(UNCHECKED)
    found = tuple(sorted(number for number, text in texts.items()
                         if number not in blank and on_page(raw, text)))
    return _placed(found, cited, blank)


# --------------------------------------------------------------------------
# What a value envelope prints
# --------------------------------------------------------------------------

_ISO_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
#: A US date, its year written in four digits or two ("04/01/26").
_US_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})")

#: Each month as a page writes it in words: in full, or cut short ("Sept" too).
_MONTH_WORDS = {1: ("january", "jan"), 2: ("february", "feb"), 3: ("march", "mar"), 4: ("april", "apr"),
                5: ("may",), 6: ("june", "jun"), 7: ("july", "jul"), 8: ("august", "aug"),
                9: ("september", "sept", "sep"), 10: ("october", "oct"), 11: ("november", "nov"),
                12: ("december", "dec")}


@dataclass(frozen=True)
class MonthDate:
    """A date looked for with its month written as a word - "April 1, 2026", "Apr. 1, 2026", "01-APR-2026" - and
    only as one phrase: the month, the day and the year one after another (:meth:`on`).

    Never as a value of words: a value with a word of three letters is also found as its words apart
    (:func:`appears_on`), so "Aug", "18" and "2022" anywhere on a page would count as the date printed. Case, a
    period, a comma, a dash and spacing are what normalising takes away; nothing else is forgiven."""

    month: int
    day: int
    #: As written: four digits, or two when the date was written with two.
    year: str

    def __str__(self) -> str:
        return f"{_MONTH_WORDS[self.month][0].title()} {self.day}, {self.year}"

    def on(self, padded: str) -> bool:
        """Whether a page's normalised text (``PageText.padded``) prints this date as one phrase."""
        return bool(_month_date_pattern(self.month, self.day, self.year).search(padded))


@lru_cache(maxsize=4096)
def _month_date_pattern(month: int, day: int, year: str) -> re.Pattern[str]:
    months = "|".join(_MONTH_WORDS[month])
    # The day may carry a leading 0 or an ending ("1st"); the year is the year written, or its last two digits
    # ("01-APR-26"). Two figures side by side are always parted by a space: "April 1 2026" is not "April 12026".
    years = "|".join(dict.fromkeys((year, year[-2:])))
    days = rf"0?{day}(?:st|nd|rd|th)?"
    return re.compile(rf" (?:(?:{months}) ?{days} (?:{years})|{days} ?(?:{months}) ?(?:{years})) ")


def _date_forms(text: str) -> tuple[Any, ...]:
    """The forms a page prints a date in, for a date written ISO or US style:
    "2026-04-01" is "04/01/2026", "4/1/2026", "2026-04-01", "04/01/26" or "4/1/26",
    or the month as a word, as one phrase (:class:`MonthDate`: "April 1, 2026",
    "01-APR-2026"). A date written with a two-digit year ("04/01/26") is looked
    for with that year: its century is not on the value."""
    if match := _ISO_DATE.fullmatch(text.strip()):
        year, month, day = match.groups()
    elif match := _US_DATE.fullmatch(text.strip()):
        month, day, year = match.groups()
    else:
        return ()
    month_n, day_n = int(month), int(day)
    short = year[-2:]
    numeric = [f"{month_n:02d}/{day_n:02d}/{year}", f"{month_n}/{day_n}/{year}"]
    if len(year) == 4:
        numeric += [f"{year}-{month_n:02d}-{day_n:02d}"]
    numeric += [f"{month_n:02d}/{day_n:02d}/{short}", f"{month_n}/{day_n}/{short}"]
    # A month with no name ("13/04/2026": day and month the other way round) is looked for only as written.
    words = (MonthDate(month_n, day_n, year),) if month_n in _MONTH_WORDS and 1 <= day_n <= 31 else ()
    return (*dict.fromkeys(numeric), *words)


def printed_forms(envelope: Mapping[str, Any]) -> tuple[Any, ...]:
    """What to look for on the pages for one value envelope: its ``raw``, as
    printed. Or - ``raw`` empty or a placeholder with no letter or digit ("",
    "-") while ``parsed`` holds a value - the forms ``parsed`` is printed in: a
    value served must be looked for whichever key holds it, and an invented
    ``parsed`` behind a blank ``raw`` is still invented. A date is looked for in
    each form a page prints one (:func:`_date_forms`); a number as the figure; a
    ``bool`` as the reading it is. Empty when the envelope holds nothing to look
    for - nothing, or a structure.

    With a ``raw``, the same value's other printed forms are looked for too (decision 2026-11-10, A1): a date
    ``raw`` in each form a page prints a date, and a text ``parsed`` that differs from ``raw`` in its own forms. An
    answer leaves ``r`` out when its printed form is the value (``canonical.to_compact_answer``), so a model that
    left it out wrongly had ``raw`` = "08/18/2022" while the page printed "08/18/22", and the right date was taken
    out. Never a number ``parsed``: a bare 1000 would be found in any year or code a page prints. ``raw`` stays
    first: it is what is reported for a value printed nowhere."""
    raw = envelope.get("raw")
    parsed = envelope.get("parsed")
    if isinstance(raw, (bool, int, float)):
        return (raw,)
    if isinstance(raw, str) and normalise(raw):
        forms: list[Any] = [raw, *_date_forms(raw)]
        if isinstance(parsed, str) and normalise(parsed) and parsed != raw:
            forms += [parsed, *_date_forms(parsed)]
        return tuple(dict.fromkeys(forms))
    if isinstance(parsed, str):
        return (_date_forms(parsed) or (parsed,)) if normalise(parsed) else ()
    return (parsed,) if isinstance(parsed, (bool, int, float)) else ()


# --------------------------------------------------------------------------
# OCR-tolerant: what a scan's text can settle (decision 2026-10-24)
# --------------------------------------------------------------------------

#: Letters OCR reads for digits, and digits it reads for letters ("NIP0115" as
#: "NIPO115", "$5" as "$S"). Folded to the digit in every word that holds a
#: digit, on both sides, before the words are compared. A word with no digit is
#: never folded: "SOLD" is not "5010".
_DIGIT_LOOKALIKES = str.maketrans({"o": "0", "q": "0", "i": "1", "l": "1", "s": "5", "b": "8",
                                   "z": "2", "g": "6"})

#: A "$" OCR read as an "S" before a figure ("S1,250.00").
_S_FOR_DOLLAR = re.compile(r"(?<![0-9A-Za-z])[Ss](?=\d)")

#: A word of this many letters or more matches a page's word one character
#: away (one dropped, added or changed: "lnsurance", "Insuranee"). Shorter
#: words, and every word holding a digit, must match once folded: one digit
#: changed is another number.
FUZZY_MIN_CHARS = 5


def _fold(word: str) -> str:
    return word.translate(_DIGIT_LOOKALIKES) if any(ch.isdigit() for ch in word) else word


def _ocr_figures(text: str) -> str:
    """``text`` with the misreads OCR makes in a figure undone where they can be
    told: a "$" read as an "S" before it, a letter read for a digit in a token
    that holds a digit ("1,25O.OO")."""
    text = _S_FOR_DOLLAR.sub("$", text)
    return " ".join(token.casefold().translate(_DIGIT_LOOKALIKES) if any(ch.isdigit() for ch in token) else token
                    for token in text.split())


def _deletions(word: str) -> set[str]:
    return {word[:i] + word[i + 1:] for i in range(len(word))}


def _readings(figure: str) -> set[float]:
    """The amounts a figure may be once OCR has misread its separators: as
    written, every separator a thousands mark when the last one has three
    digits after it ("1.000.000" is 1000000), or the last one the decimal point
    when it has one or two ("1.000,50" is 1000.5). Never a figure with its
    decimal point moved: "$2,500" is not "$25.00", nor "$2.50"."""
    out: set[float] = set()
    if (number := _as_number(figure)) is not None:
        out.add(number)
    digits = re.sub(r"\D", "", figure)
    if not digits:
        return out
    marks = [at for at, ch in enumerate(figure) if ch in ".,"]
    last = len(figure) - marks[-1] - 1 if marks else 0
    if not marks or last == 3:
        out.add(float(digits))
    if marks and last in (1, 2):
        whole, cents = re.sub(r"\D", "", figure[:marks[-1]]), re.sub(r"\D", "", figure[marks[-1] + 1:])
        if whole and cents:
            out.add(round(float(f"{whole}.{cents}"), 2))
    return out


#: A region MinerU left as a picture: a markdown image reference ("![](images/3f2a.jpg)"), or an HTML image.
_IMAGE_BLOCK = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>", re.IGNORECASE)
#: What MinerU's markdown holds that a page does not print: the HTML tags of a table (and the line breaks and
#: emphasis inside its cells), and image references.
_MARKUP = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|td|th|caption|colgroup|col|br|p|span|div|b|i|u|strong|em"
                     r"|sup|sub)\b[^>]*>|" + _IMAGE_BLOCK.pattern, re.IGNORECASE)


class TolerantPage:
    """A page's text, prepared once for :func:`ground_tolerant`: normalised,
    its digit-holding words folded, and every figure as the numbers it may be."""

    def __init__(self, text: str | None) -> None:
        #: Whether MinerU left a region of the page as a picture (an image reference in its markdown): the page's
        #: text may not hold what that region prints (``serving.printed_values``).
        self.has_image = bool(_IMAGE_BLOCK.search(text or ""))
        # MinerU writes a table as HTML: its tags are not printed words. Left in, "<td>" stood between the two halves
        # of a word the cell broke with a hyphen ("Organiza-</td>...<td>tion") and between a phrase's words in
        # two cells, so a title the page prints was "printed nowhere" (review 2026-12-04). An image reference names
        # a file, not a printed value.
        text = _MARKUP.sub(" ", text or "")
        self.exact = PageText(text)
        #: The page's words in order, folded: a code is looked for as a run of them.
        self.sequence = [_fold(word) for word in self.exact.padded.split()]
        self.words = set(self.sequence)
        self.padded = f" {' '.join(self.sequence)} "
        #: Every amount the page may print, each figure read every way its
        #: separators allow (:func:`_readings`), and - one with a separator or
        #: cents, which shows no "$" - without a leading 5: a "$" read as a "5"
        #: ("$37.47" printed, "537.47" read). A bare whole number keeps its 5:
        #: "Form 5250" is not "$250".
        self.amounts: set[float] = set(self.exact.amounts)
        self.integers: set[float] = set(self.exact.integers)
        ocr = _ocr_figures(text)
        self.whole: set[float] = self.exact.whole | _bare_wholes(ocr)
        for figure in _FIGURE.findall(ocr):
            body = figure.lstrip("$").strip()
            if not _MARKED.search(figure):
                self.integers.add(float(re.sub(r"\D", "", body)))
                continue
            self.amounts |= _readings(body)
            if not figure.startswith("$") and body.startswith("5") and body[1:2].isdigit():
                self.amounts |= _readings(body[1:])
        #: The page's letters and digits with every space and mark gone, for a phrase its text runs together.
        self.run_together = "".join(self.exact.padded.split())
        #: The page's text as printed - case folded, marks kept, every run of spaces and line breaks one space - for
        #: a value run into the word beside it (:func:`_glued_on`).
        self.flat = f" {' '.join(text.casefold().split())} "
        self._near: dict[str, set[str]] | None = None
        self._at: dict[str, list[int]] | None = None
        self._joined: set[str] | None = None

    def _near_index(self) -> dict[str, set[str]]:
        if self._near is None:
            self._near = {}
            for page_word in self.words:
                if len(page_word) >= FUZZY_MIN_CHARS - 1 and not any(ch.isdigit() for ch in page_word):
                    self._near.setdefault(page_word, set()).add(page_word)
                    for deleted in _deletions(page_word):
                        self._near.setdefault(deleted, set()).add(page_word)
        return self._near

    def near(self, word: str) -> bool:
        """Whether a page word is at most one character from ``word``."""
        index = self._near_index()
        return word in index or any(deleted in index for deleted in _deletions(word))

    def like(self, word: str) -> set[str]:
        """The page's words ``word`` may be as OCR read it: itself, and - a word
        of :data:`FUZZY_MIN_CHARS` letters or more, no digit - each one
        character away."""
        found = {word} & self.words
        if len(word) >= FUZZY_MIN_CHARS and not any(ch.isdigit() for ch in word):
            index = self._near_index()
            for key in (word, *_deletions(word)):
                found |= index.get(key, set())
        return found

    def in_order(self, words: list[str]) -> bool:
        """Whether ``words`` (folded) are on the page one after another, each as
        :meth:`like` finds it: a code is one run of words, never pieces."""
        options = [self.like(word) for word in words]
        if not all(options):
            return False
        if len(words) == 1:
            return True
        if self._at is None:
            self._at = {}
            for position, word in enumerate(self.sequence):
                self._at.setdefault(word, []).append(position)
        last = len(self.sequence) - len(words)
        return any(all(self.sequence[start + i] in options[i] for i in range(1, len(words)))
                   for first in options[0] for start in self._at.get(first, ()) if start <= last)

    def joins(self, code: str) -> bool:
        """Whether ``code`` is printed as 2 to :data:`MAX_CODE_PIECES` words one after another ("SP 30 23")."""
        if self._joined is None:
            # From the words as printed, joined, then folded as one word is (``code`` is folded so).
            plain = self.exact.padded.split()
            self._joined = {_fold("".join(plain[start:start + size]))
                            for size in range(2, MAX_CODE_PIECES + 1)
                            for start in range(len(plain) - size + 1)}
        return code in self._joined

    @property
    def has_text(self) -> bool:
        return bool(self.exact.words)


#: The picture rule (decision 2026-12-04, code review of cb874b8): a page where MinerU left a region as a picture
#: may print a value its text lacks only when the page is mostly picture - its text holds at most this many words,
#: as a scanned schedule's header does. A printed page with a logo holds a full page of words, and a value its text
#: lacks there is invented, not in the logo. ``None``: no page counts, so a value printed nowhere is taken out as
#: before cb874b8, until the number is measured on real pages (``scripts/picture_page_words.py``). One number for
#: serving (``serving.printed_values``), the gate (``extraction_faults``) and training
#: (``label_verification.where_printed``), so the three never disagree on a value.
PICTURE_PAGE_MAX_WORDS: int | None = None


def picture_may_print(page: Any, max_words: int | None = None) -> bool:
    """Whether ``page`` (a :class:`TolerantPage`) is mostly a picture MinerU did not read: it has text, holds a picture,
    and its text is at most :data:`PICTURE_PAGE_MAX_WORDS` words (``max_words`` overrides it, for measuring)."""
    limit = PICTURE_PAGE_MAX_WORDS if max_words is None else max_words
    return (limit is not None and bool(getattr(page, "has_image", False)) and page.has_text
            and len(page.sequence) <= limit)


def unsettled_by_picture(where: Grounding, cited: Iterable[Any] | None, pages: Mapping[int, Any],
                         max_words: int | None = None) -> bool:
    """Whether a value printed on no page's text cites a page that is mostly picture (:func:`picture_may_print`):
    the picture may print it, so the text cannot settle it. A value citing no such page is printed nowhere."""
    if where.status != NOT_PRINTED:
        return False
    wanted = {int(page) for page in cited or () if str(page).lstrip("-").isdigit()}
    return any(page in pages and picture_may_print(pages[page], max_words) for page in wanted)


#: A phrase is looked for with the page's spaces gone (:func:`_tolerantly_on`) only with this many letters or more.
MIN_RUN_TOGETHER_LETTERS = 10

#: A code split by spaces is looked for over at most this many words ("CG 20 10 04 13" is five).
MAX_CODE_PIECES = 5
#: A code read with or without its spaces: this long once its spaces are gone, holding a letter and a digit.
#: Only digits ("10 18") is never joined: two figures side by side in a table are not one number.
MIN_CODE_CHARS = 5


def _is_code(joined: str) -> bool:
    return (len(joined) >= MIN_CODE_CHARS and any(ch.isdigit() for ch in joined)
            and any(ch.isalpha() for ch in joined))


def tolerant_pages(pages: Mapping[int, str | TolerantPage | None]) -> dict[int, TolerantPage]:
    """Each page prepared for :func:`ground_tolerant`, once per document: a
    policy has hundreds of values to look up on the same pages."""
    return {int(number): text if isinstance(text, TolerantPage) else TolerantPage(text)
            for number, text in pages.items()}


#: Figure separators: a digit beside one of these, then a digit, is inside a longer figure ("234.00" of "1,234.00").
_FIGURE_SEPARATORS = ".,"


def _joins(neighbour: str, beyond: str, edge: str, letters_digits: int) -> bool:
    """Whether a value whose end character is ``edge`` may end where the page's text has ``neighbour`` (then
    ``beyond``) next to it: a space or the page's edge; a mark, unless it is a figure's separator between the value's
    digit and another digit; a letter run into a digit or a digit into a letter ("01/15/2025To", "PhoneNo5551234567");
    a letter run into a letter only for a value of :data:`MIN_RUN_TOGETHER_LETTERS` letters and digits or more. A digit
    run into a digit never: that is another number."""
    if neighbour.isspace():
        return True
    if not neighbour.isalnum():
        return not (edge.isdigit() and neighbour in _FIGURE_SEPARATORS and beyond.isdigit())
    if neighbour.isdigit() != edge.isdigit():
        return edge.isalnum()
    if neighbour.isdigit():
        return False
    return letters_digits >= MIN_RUN_TOGETHER_LETTERS


def _glued_on(raw: Any, page: TolerantPage, min_chars: int) -> bool:
    """Whether ``raw``, a written value of at least ``min_chars`` letters and digits, is on ``page`` as printed but
    run into the word beside it, the space between them lost in the page's text ("SpringfieldMA",
    "12/31/2026Policy") - so no whole-word search finds it (measured 2026-12-21, ``min_chars`` 4: 97 of the 233 key
    values the strict check took out of v5's validation answers kept). Its own characters as written, marks and
    spaces as they are - a value the page writes with other spaces or marks inside is not found; each end
    checked by :func:`_joins`. A figure keeps its guard: never a piece of a longer figure. Off unless ``min_chars``
    is given (``printed_values.glued_min_chars``)."""
    if not isinstance(raw, str):
        return False
    value = " ".join(raw.casefold().split())
    letters_digits = sum(ch.isalnum() for ch in value)
    if not value or letters_digits < min_chars:
        return False
    text = page.flat
    start = text.find(value)
    while start >= 0:
        end = start + len(value)
        if (_joins(text[start - 1], text[start - 2] if start >= 2 else " ", value[0], letters_digits)
                and _joins(text[end], text[end + 1] if end + 1 < len(text) else " ", value[-1], letters_digits)):
            return True
        start = text.find(value, start + 1)
    return False


def _tolerantly_on(raw: Any, page: TolerantPage, glued_min_chars: int | None = None) -> bool:
    if _on_words_or_figure(raw, page):
        return True
    return glued_min_chars is not None and _glued_on(raw, page, glued_min_chars)


def _on_words_or_figure(raw: Any, page: TolerantPage) -> bool:
    if isinstance(raw, MonthDate):
        # As printed, one phrase, no OCR misread forgiven: a month's letters folded to digits ("aug" read "au6")
        # are never a date.
        return raw.on(page.exact.padded)
    number = _number(raw)
    if number is not None:
        return _figure_on(raw, number, page.amounts, page.integers, page.whole)
    if on_page(raw, page.exact):
        return True
    tokens = [[_fold(word) for word in token.split()] for token in _tokens(raw)]
    words = [word for token in tokens for word in token]
    if not words:
        return False
    if f" {' '.join(words)} " in page.padded:
        return True
    # A code written with its spaces left out, or put in, where the page prints it the other way: "SP3023" for
    # "SP 30 23", "GL 123 4567" for "GL1234567" (decision 2026-11-10, A1).
    # Joined before it is folded, as the page's words are: "SP" alone keeps its S, "SP3023" reads "5P3023".
    plain = [word for token in _tokens(raw) for word in token.split()]
    if _is_code("".join(plain)):
        code = _fold("".join(plain))
        if code in page.words or len(plain) == 1 and page.joins(code):
            return True
    # A phrase whose words the page's text runs together ("PremiumSurplus Lines TaxStamping Fee", a table's cells
    # read as one line): its letters one after another. Only a phrase of two words or more and
    # :data:`MIN_RUN_TOGETHER_LETTERS` letters, all letters, so a short or coded value is never found inside a word.
    letters = "".join(words)
    if len(words) > 1 and letters.isalpha() and len(letters) >= MIN_RUN_TOGETHER_LETTERS and letters in page.run_together:
        return True
    if len(tokens) == 1:
        return page.in_order(tokens[0])
    # A phrase broken across lines or columns: each token found apart - but
    # only for a value with a word of three letters or more (appears_on).
    if not any(sum(ch.isalpha() for ch in word) >= 3 for word in words):
        return False
    return all(page.in_order(token) for token in tokens)


def ground_tolerant(raw: Any, cited: Iterable[Any] | None,
                    pages: Mapping[int, str | TolerantPage | None], *,
                    glued_min_chars: int | None = None) -> Grounding:
    """:func:`ground`, tolerant of what OCR does to a scan.

    A scan's text misreads, so on its own word a value is never "printed
    nowhere" (``data_pipeline.ingestion.label_rules``). Where a value must be
    printed to be served (``serving.printed_values``, decision 2026-10-24) the
    search forgives the misreads OCR makes, and only them: digit lookalikes in a
    word holding a digit (:data:`_DIGIT_LOOKALIKES`), one character in a word of
    :data:`FUZZY_MIN_CHARS` letters or more, a figure's separators, and a "$"
    read as a "5" or an "S". A code is still one run of words, a figure still
    whole. Every page is searched; the statuses are :func:`ground`'s.

    Short values are looked for too: one of :data:`MIN_TOKEN_CHARS` characters
    ("NJ", "50") as a whole token, an amount ("$5") as an amount. Unchecked: a
    ``bool`` or a yes/no (:data:`_READINGS`) - a reading, not a printed value -
    and a single character, on every page.

    ``glued_min_chars``: also a value of that many letters and digits run into the word beside it
    (:func:`_glued_on`). None - every caller but serving's printed-values check when its switch is on - keeps the
    search as it was.
    """
    if isinstance(raw, bool):
        return Grounding(UNCHECKED)
    value = normalise(raw) if raw is not None else ""
    if not value or value in _READINGS:
        return Grounding(UNCHECKED)
    if len(value) < MIN_TOKEN_CHARS and not (_number(raw) is not None and _written_as_amount(raw)):
        return Grounding(UNCHECKED)
    texts = tolerant_pages(pages)
    blank = {number for number, text in texts.items() if not text.has_text}
    if len(blank) == len(texts):
        return Grounding(UNCHECKED)
    found = tuple(sorted(number for number, text in texts.items()
                         if number not in blank and _tolerantly_on(raw, text, glued_min_chars)))
    return _placed(found, cited, blank)
