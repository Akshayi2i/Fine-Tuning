"""Field-value normalizers — one definition of "matches", shared by three specs.

Comparison must reflect *correctness*, not formatting. Insurance fields need this
or you systematically under-count correct extractions: the golden label says
``2026-04-01`` and the page says ``04/01/2026``; the label says ``12400.0`` and
the page says ``$12,400.00``.

Built in IMPL-01 rather than IMPL-08 because three consumers need it and the
earliest is IMPL-04:

* **IMPL-04** ``derive_aliases`` — anchoring a golden value to its position in the
  OCR text, which is how the surface label is discovered at all.
* **IMPL-08** the promotion gate — what counts as a correct field.
* **IMPL-12** the testing harness — must agree with the gate, or "correct" means
  two different things in test and in promotion.

Pure and dependency-free by design.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Any

__all__ = [
    "normalize_text",
    "normalize_date",
    "format_output_date",
    "normalize_currency",
    "normalize_identifier",
    "normalize_entity_name",
    "normalize_street",
    "normalize_state",
    "normalize_value",
    "values_match",
    "month_year",
]

# Legal-form suffixes, stripped when comparing organisation names so
# "Acme Mfg LLC" and "ACME MANUFACTURING LLC" can match.
_ORG_SUFFIXES = {
    "inc", "incorporated", "llc", "llp", "lp", "ltd", "limited", "corp",
    "corporation", "co", "company", "plc", "pllc", "pc", "pa", "gmbh", "sa", "nv", "bv",
}

# Common abbreviations in organisation names.
_ORG_ABBREV = {
    "mfg": "manufacturing", "mfrs": "manufacturers", "intl": "international",
    "natl": "national", "assoc": "associates", "assn": "association",
    "bros": "brothers", "svcs": "services", "svc": "service", "sys": "systems",
    "tech": "technologies", "grp": "group", "ent": "enterprises",
    "constr": "construction", "dev": "development", "mgmt": "management",
    "prop": "properties", "ins": "insurance",
    # NOTE: "&" is handled in normalize_entity_name before punctuation is
    # stripped. It cannot live here — by the time these tokens are consulted,
    # _PUNCT has already removed it.
}

#: How far ahead a two-digit year may land. `27` is 2027 - an expiration, a
#: renewal - but `85` is 1985: a date of birth, a date licensed, a year built.
#: Reading every two-digit year as this century wrote `07/04/85` as 2085, into
#: training targets and served output alike. Ten years covers policy terms and
#: the dates printed about them; further out, the last century is meant.
_TWO_DIGIT_YEAR_HORIZON = 10

_DATE_FORMATS = (
    "%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y",
    "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%Y%m%d",
)

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]")


def _base(text: str) -> str:
    """Unicode-normalise, collapse whitespace, casefold."""
    text = unicodedata.normalize("NFKC", str(text))
    return _WS.sub(" ", text).strip().casefold()


def normalize_text(value: Any) -> str | None:
    """Generic text normalisation: NFKC, collapsed whitespace, casefolded."""
    if value is None:
        return None
    return _base(value) or None


#: Quote and dash styles read as the plain one: "OWNER’S" is "OWNER'S", "–" is "-".
_STYLES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


#: A clock time's AM/PM however it is dotted: "12:01 A.M.", "12:01 a.m", "12:01AM". Only after a digit, so a
#: name's initials ("P.M. Smith") keep their letters apart as before.
_MERIDIEM = re.compile(r"(\d)\s*([ap])\.?\s?m\b\.?")


def compare_text(value: Any) -> str | None:
    """Text as the scorer compares it (:func:`values_match`): :func:`normalize_text`, with punctuation and quote and
    dash styles left out too - "Accounts Receivable." is "ACCOUNTS RECEIVABLE" (decision 2026-11-10, A2: the same
    words read right were counted wrong). Punctuation becomes a space, never nothing: "1.5" stays apart from "15",
    "A-1" from "A1". Only the comparison: serving's merge and the row ids keep :func:`normalize_text`.

    An underscore is punctuation too ("01_24" is "01/24"): the regex word class counts it as a letter, so it was
    the one separator that still told two equal values apart. AM and PM compare however they are dotted
    (decision 2026-12-04)."""
    base = normalize_text(value)
    if base is None:
        return None
    base = _MERIDIEM.sub(r"\1 \2m", base.translate(_STYLES))
    return _WS.sub(" ", _PUNCT.sub(" ", base).replace("_", " ")).strip() or None


def normalize_date(value: Any, *, past: bool = False) -> str | None:
    """Parse a date in any common layout to ``YYYY-MM-DD``.

    Returns ``None`` when the value is not a recognisable date — callers must
    treat that as "not comparable as a date", not as a match.

    ``past``: a two-digit year is never later than this year - a date of birth
    (:func:`is_birth_date`). "07/04/36" is then 1936, where the shared reading
    (ten years ahead allowed, for policy terms) makes it 2036.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raw = _WS.sub(" ", str(value)).strip()
    if not raw:
        return None
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
        if "%y" in fmt:
            # Not Python's own pivot (69 -> 1969, 68 -> 2068): this century
            # unless that is beyond the horizon, then the last one.
            year = 2000 + parsed.year % 100
            if year > date.today().year + (0 if past else _TWO_DIGIT_YEAR_HORIZON):
                year -= 100
            try:
                parsed = parsed.replace(year=year)
            except ValueError:  # 29 February in a year that has none
                continue
        return parsed.isoformat()
    return None


#: How every date leaves the model and the pipeline: `MM/DD/YYYY`. One
#: definition, read by the prompt, the training targets and the serving
#: post-process, because a target written one way and a request told another is
#: a model trained against its own instructions.
OUTPUT_DATE_LABEL = "MM/DD/YYYY"
OUTPUT_DATE_FORMAT = "%m/%d/%Y"


def format_output_date(value: Any, *, past: bool = False) -> str | None:
    """Render a date in the output format, ``MM/DD/YYYY``.

    Accepts anything :func:`normalize_date` can parse. Returns ``None`` when the
    value is not a recognisable date, so a caller keeps the original rather than
    replacing a value it could not read with nothing.

    Comparison is unaffected: :func:`normalize_date` still reduces both sides to
    ISO before they are compared or ordered, and it reads ``MM/DD/YYYY`` back.
    Output format and comparison format are deliberately separate things.
    ``past`` as :func:`normalize_date`.
    """
    iso = normalize_date(value, past=past)
    if iso is None:
        return None
    return datetime.strptime(iso, "%Y-%m-%d").strftime(OUTPUT_DATE_FORMAT)


def normalize_currency(value: Any) -> float | None:
    """Parse a monetary or numeric value to a float.

    Handles currency symbols, thousands separators, and accounting-style
    parenthesised negatives — ``(1,200.00)`` is ``-1200.0``, which matters on
    loss runs where recoveries appear that way.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip()
    if not raw:
        return None
    negative = raw.startswith("(") and raw.endswith(")")
    if negative:
        raw = raw[1:-1]
    raw = re.sub(r"[^\d.\-]", "", raw)
    if raw in ("", "-", ".", "-."):
        return None
    try:
        amount = float(raw)
    except ValueError:
        return None
    return -amount if negative else amount


def normalize_identifier(value: Any) -> str | None:
    """Normalise a policy/claim/certificate number.

    Separators and case are presentation, not identity: ``WC-8842317-01``,
    ``wc 8842317 01`` and ``WC884231701`` are the same policy. Note this is
    deliberately lossy — use it for comparison, never for storage.
    """
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        # A number read as 1.0 is the identifier 1: as text it became "10",
        # so location 1 missed 1.0 and matched 10.
        value = int(value)
    cleaned = _NON_ALNUM.sub("", str(value)).upper()
    return cleaned or None


#: US state and territory names to their postal code. One definition (serving's
#: raw/parsed check imports it), so a state read as its full name and held as its
#: code - "California" vs "CA" - is not scored as a miss.
STATES: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL", "indiana": "IN",
    "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS", "missouri": "MO",
    "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
    "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI",
    "south carolina": "SC", "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI",
    "wyoming": "WY", "puerto rico": "PR", "guam": "GU", "american samoa": "AS",
    "u s virgin islands": "VI", "us virgin islands": "VI", "virgin islands": "VI",
    "northern mariana islands": "MP",
}
_STATE_CODES = frozenset(STATES.values())


def normalize_state(value: Any) -> str | None:
    """A US state or territory as its two-letter postal code, or ``None`` when the
    value is not a state the map knows (the caller then falls back to text, so a
    non-state value is never forced to match). ``"California"``, ``"california"``
    and ``"CA"`` all read as ``"CA"``; ``"Colorado"`` stays ``"CO"``."""
    if not isinstance(value, str):
        return None
    letters = " ".join(re.sub(r"[^a-z ]+", " ", value.casefold()).split())
    compact = letters.replace(" ", "")
    if len(compact) == 2 and compact.upper() in _STATE_CODES:
        return compact.upper()
    return STATES.get(letters)


def normalize_entity_name(value: Any) -> str | None:
    """Normalise an organisation or person name for comparison.

    Casefolds, drops punctuation, expands common abbreviations, and strips legal
    suffixes, so ``Acme Mfg LLC`` matches ``ACME MANUFACTURING LLC``.

    Kept conservative on purpose: over-aggressive normalisation would collapse
    genuinely different entities, and on these documents the confusable parties
    often share words (``Rivera Fabrication`` vs ``Rivera Fabrication Holdings``).
    """
    if value is None:
        return None
    # "&" is expanded first, because _PUNCT strips it: the mapping in
    # _ORG_ABBREV could never fire, so `Smith & Jones Inc` did not match
    # `Smith and Jones Inc` — a very common pair on these documents, and one
    # that under-counted a gating metric every time it appeared.
    text = _PUNCT.sub(" ", _base(value).replace("&", " and "))
    tokens = [_ORG_ABBREV.get(t, t) for t in text.split()]
    while tokens and tokens[-1] in _ORG_SUFFIXES:
        tokens.pop()
    return " ".join(tokens) or None


#: Words that name what kind of insurer a company is, not which one. Trailing
#: runs of them are dropped by :func:`normalize_carrier`.
_CARRIER_TRAILING = frozenset({
    "insurance", "ins", "company", "co", "companies", "indemnity", "casualty",
    "surety", "assurance", "underwriters", "group", "mutual", "fire", "and", "of",
    "america", "corp", "corporation", "exchange",
})

#: What a label or a delivery writes for a carrier it does not know, as words
#: (case and punctuation aside: "N/A" is "n a"). Not a carrier: on a policy it
#: never counts toward a line's carriers and is never the one held out
#: (data_pipeline.dataset_builder.split_groups).
PLACEHOLDER_CARRIERS = frozenset({
    "n a", "na", "none", "null", "nil", "unknown", "unknown carrier", "tbd", "tba", "tbc", "pending",
    "various", "various carriers", "various insurers", "multiple", "multiple carriers", "multiple insurers",
    "other", "not applicable", "not available", "not provided", "not known", "not stated", "not specified",
    "unspecified", "not disclosed", "undisclosed", "to be determined", "to be advised", "to be confirmed",
    "no carrier", "see schedule",
})

#: Insurer words that say only "an insurer", never which one: after a
#: placeholder they leave it one ("Unknown Insurance Company" names no more than
#: "Unknown"). The other insurer words make a name: "Other Mutual" and "Pending
#: Mutual" are carriers.
_INSURER_ONLY = frozenset({
    "insurance", "ins", "insurer", "insurers", "company", "companies", "co", "carrier", "carriers",
    "corp", "corporation", "inc", "incorporated", "llc", "ltd", "limited", "plc", "and", "of",
})


def is_placeholder_carrier(value: Any) -> bool:
    """Whether ``value`` names no carrier: blank, or a placeholder
    (:data:`PLACEHOLDER_CARRIERS`).

    Read on the name's own words - case, punctuation, a leading "the" and
    trailing words that say only "an insurer" aside - in any script. Never on
    a key that dropped the words that make a name: read that way, "Other
    Mutual" was "other", a placeholder (:func:`normalize_carrier` keeps them).
    """
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(value or "")).casefold())
    if words and words[0] == "the":
        words = words[1:]
    while len(words) > 1 and words[-1] in _INSURER_ONLY:
        words.pop()
    return not words or " ".join(words) in PLACEHOLDER_CARRIERS


def normalize_carrier(value: Any) -> str | None:
    """One key per insurer, for the held-out-carrier split and family grouping.

    ``The Travelers Indemnity Company``, ``Travelers Casualty and Surety Company
    of America`` and ``TRAVELERS`` are one carrier. Compared as written they were
    three, so holding one out of train left the other two in it — the carrier's
    templates leaked across the split the hold-out exists to keep clean — and
    each variant looked like a small carrier, skewing which ones were chosen.

    Conservative past that: only a TRAILING run of insurer words goes, so
    ``Great American`` and ``Great Northern`` stay apart - and not an insurer
    word that makes the name where dropping it would leave a placeholder
    (:func:`is_placeholder_carrier`): ``Other Mutual`` is a carrier, ``other``
    is not.

    An underscore separates words, as a space does: a slugged ``dryden_mutual``
    is ``Dryden Mutual``. Every caller keys carriers (the split, its hold-out
    and family grouping); field values are compared by
    :func:`normalize_entity_name`, which this leaves as it is.
    """
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).replace("_", " ")
    tokens = (normalize_entity_name(text) or "").split()
    if tokens and tokens[0] == "the":
        tokens = tokens[1:]
    while len(tokens) > 1 and tokens[-1] in _CARRIER_TRAILING and (
            tokens[-1] in _INSURER_ONLY or not is_placeholder_carrier(" ".join(tokens[:-1]))):
        tokens.pop()
    return " ".join(tokens) or None


#: USPS street-type suffixes, each abbreviation mapped to one canonical word so
#: "123 Main St" matches "123 Main Street".
_STREET_SUFFIXES = {
    "st": "street", "str": "street",
    "ave": "avenue", "av": "avenue",
    "rd": "road",
    "blvd": "boulevard",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "pl": "place",
    "ter": "terrace", "terr": "terrace",
    "cir": "circle",
    "hwy": "highway",
    "pkwy": "parkway", "pky": "parkway",
    "sq": "square",
    "trl": "trail",
    "plz": "plaza",
}

#: Unit designators ("Ste"->"Suite") and compass directions ("N"->"North"),
#: rewritten in any position (they are not confusable with a street name).
_STREET_WORDS = {
    **_STREET_SUFFIXES,
    "ste": "suite", "bldg": "building", "apt": "apartment",
    "fl": "floor", "rm": "room", "dept": "department",
    "n": "north", "s": "south", "e": "east", "w": "west",
    "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest",
}


def normalize_street(value: Any) -> str | None:
    """Normalise a street-address line for comparison.

    Casefolds, drops punctuation, and rewrites common USPS abbreviations to one
    canonical word ("St"->"Street", "Ste"->"Suite", "Ave"->"Avenue",
    "N"->"North"), so a correct reading written in the other style is not scored
    wrong. Only unambiguous rewrites, so two different addresses are never
    collapsed. A street-type suffix that LEADS the line is left alone: there it
    names the street ("St Louis Ave", "Ave Maria Dr") rather than ending it.
    """
    if value is None:
        return None
    tokens = _PUNCT.sub(" ", _base(value)).split()
    out = [
        t if i == 0 and t in _STREET_SUFFIXES else _STREET_WORDS.get(t, t)
        for i, t in enumerate(tokens)
    ]
    return " ".join(out) or None


#: Field-name suffixes mapped to the normalizer they should use.
_FIELD_KIND_SUFFIXES: tuple[tuple[tuple[str, ...], str], ...] = (
    # Dates are matched by word in infer_field_kind: a suffix "date" also
    # matched `candidate` and `update`.
    (("_number", "_no", "_num", "number"), "identifier"),
    (("premium", "limit", "deductible", "paid", "reserved", "incurred",
      "amount", "revenue", "footage"), "currency"),
    # A percentage is a number however it is written: "80%", "80" and 80.0 are
    # one value, while "80%" stays apart from "0.8" (a proportion is not assumed).
    (("percent", "percentage", "pct"), "number"),
    (("_name", "name", "carrier", "producer", "insured", "holder"), "entity"),
    # A street line (Address.street / street_2): read with the USPS normalizer so
    # "St"/"Street", "Ste"/"Suite", "Ave"/"Avenue" are not scored as misses. City,
    # county are plain text; state (StateValue) and postal (PostalCodeValue) are
    # typed, so only street* reaches this rule.
    (("street", "street_2"), "address"),
)


_DATE_WORDS = frozenset({"date", "dates", "dated", "dob"})
#: A list index anywhere in a path segment: `report_due_dates[0]`. The old
#: `rstrip("[]")` stripped brackets but not the digit between them, so an
#: element of a list of dates was never recognised as one.
_INDEX = re.compile(r"\[\d*\]")


def infer_field_kind(field_path: str) -> str:
    """Guess which normalizer a field wants from its canonical name.

    Deliberately name-based: the alternative is a hand-maintained per-field map
    that silently goes stale when the schema gains a field.
    """
    leaf = _INDEX.sub("", field_path.rsplit(".", 1)[-1]).casefold()
    # A date by any word of its name, not by suffix: the canonical schemas name
    # dates `date_of_birth`, `date_licensed`, `replaces_prior_declaration_dated`
    # and `report_due_dates`, and a suffix rule left all of them unformatted —
    # MM/DD/YYYY was a guarantee for most dates and not for these. Whole words,
    # so `update_reason` or `candidate` is not a date.
    if _DATE_WORDS & set(leaf.split("_")):
        return "date"
    # A state field by name: the address `state`, or a `*_state` (home_state,
    # issuing_state). Conservative so an identifier like `state_fund_policy_number`
    # is left to the suffix rules below; a non-state value normalize_state cannot
    # read falls back to text, so this only ever adds name-vs-code matches.
    if leaf == "state" or leaf.endswith("_state"):
        return "state"
    for suffixes, kind in _FIELD_KIND_SUFFIXES:
        if any(leaf.endswith(s) or leaf == s for s in suffixes):
            return kind
    return "text"


def normalize_value(value: Any, field_path: str | None = None, kind: str | None = None) -> Any:
    """Normalise a value using the normalizer appropriate to its field."""
    resolved = kind or (infer_field_kind(field_path) if field_path else "text")
    if resolved == "date":
        return normalize_date(value)
    if resolved in ("currency", "number"):
        return normalize_currency(value)
    if resolved == "identifier":
        return normalize_identifier(value)
    if resolved == "entity":
        return normalize_entity_name(value)
    if resolved == "address":
        return normalize_street(value)
    if resolved == "state":
        return normalize_state(value)
    return normalize_text(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _plain_number(value: Any) -> float | None:
    """A value's number when it is plainly one, else ``None``.

    A leading-zero string (``007``) is a code, not a quantity, so it stays text
    and never numerically equals ``7``. Thousands separators are allowed
    (``1,250`` -> 1250.0).
    """
    if _is_number(value):
        return float(value)
    if value is None:
        return None
    text = str(value).strip()
    digits = text.lstrip("+-")
    if len(digits) > 1 and digits[0] == "0" and not digits.startswith("0."):
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Scoring-only readings (values_match). Serving, training targets and the audit
# keep normalize_date / normalize_currency exactly as they are: these change
# what the scorer counts as one value, never what is written.
# --------------------------------------------------------------------------

#: An amount as printed: digits with comma thousands and a decimal part. A space is not a thousands separator
#: here: "1000000 2000000" is two limits, and US policies do not group digits with spaces.
_AMOUNT = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")


def _amounts(value: Any) -> list[float]:
    """Every amount a value prints, in order. A number is one amount."""
    if _is_number(value):
        return [float(value)]
    out = []
    for token in _AMOUNT.findall(str(value)):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            continue
    return out


def _two_amounts_differ(expected: Any, actual: Any) -> bool | None:
    """``None`` unless one side prints more than one amount; then whether they differ.

    :func:`normalize_currency` drops every character that is not a digit, so "$500 / $1,000" read as 5001000 and
    matched "$5,001,000", and "1000000 2000000" matched "10000002000000": two limits scored as the one amount
    their digits run into (decision 2026-12-04). Two values that print several amounts match only when they print
    the same amounts in the same order.
    """
    left, right = _amounts(expected), _amounts(actual)
    if len(left) < 2 and len(right) < 2:
        return None
    return len(left) != len(right) or any(abs(a - b) >= 0.005 for a, b in zip(left, right, strict=True))


#: Month names written with a period or as "Sept": "Jan. 1, 2026", "Sept. 3, 2025".
_MONTH_DOT = re.compile(r"\b(jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.", re.IGNORECASE)
_ORDINAL = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
#: The month-name layouts again without the comma: "January 1 2026".
_EXTRA_DATE_FORMATS = ("%B %d %Y", "%b %d %Y")
#: A month and a year, as a form's edition prints them: "04/13", "4/2013", "01_24", "0413", "042013".
_MONTH_YEAR = re.compile(r"^(\d{1,2})\s*[/\-._ ]?\s*(\d{4}|\d{2})$")
_BIRTH_WORDS = frozenset({"birth", "dob"})


def is_birth_date(field_path: str | None) -> bool:
    """Whether the field at ``field_path`` is a date of birth ("date_of_birth",
    "dob", "drivers[0].birth_date"): a date never later than today, so its
    two-digit year is read into the past (:func:`normalize_date` ``past``)."""
    leaf = _INDEX.sub("", (field_path or "").rsplit(".", 1)[-1]).casefold()
    return bool(_BIRTH_WORDS & set(leaf.split("_")))


def _full_year(two_digits: int) -> int:
    """A two-digit year as :func:`normalize_date` reads one: this century unless past the horizon."""
    year = 2000 + two_digits
    return year - 100 if year > date.today().year + _TWO_DIGIT_YEAR_HORIZON else year


def month_year(value: Any) -> tuple[int, int] | None:
    """``(year, month)`` of a month-and-year value ("04/13", "4/2013", "0413"), or ``None``.

    Editions print a month and a year and nothing else, so "04/13" and "04/2013" are one edition; read as dates
    neither parsed, and the scorer compared them as text and counted them different. Shared with
    ``evaluation.metrics.form_editions``, which pairs a form whose edition is written either way.
    """
    if value is None or isinstance(value, bool):
        return None
    match = _MONTH_YEAR.match(_WS.sub(" ", str(value)).strip())
    if not match:
        return None
    month, year_text = int(match.group(1)), match.group(2)
    if not 1 <= month <= 12:
        return None
    year = int(year_text) if len(year_text) == 4 else _full_year(int(year_text))
    return year, month


def _scored_date(value: Any, field_path: str | None) -> str | None:
    """A date as the scorer compares it: :func:`normalize_date`, and what it does not read.

    "Jan. 1, 2026" and "January 1st, 2026" are 01/01/2026. An edition's month and year compare as such
    (:func:`month_year`). A date of birth written with a two-digit year is never in the future: "07/04/36" is
    1936, where the shared reading (ten years ahead allowed, for policy terms) made it 2036.

    An edition is read as a month and a year FIRST: :func:`normalize_date` reads "042013" as the full date
    0420-01-03, so the month-and-year reading never ran and "042013" scored apart from "04/2013" (code review of
    cb874b8, 2026-12-04).
    """
    leaf = _INDEX.sub("", (field_path or "").rsplit(".", 1)[-1]).casefold()
    if "edition" in leaf:
        found = month_year(value)
        if found is not None:
            return f"{found[0]:04d}-{found[1]:02d}"
    iso = normalize_date(value)
    if iso is None and isinstance(value, str):
        cleaned = _ORDINAL.sub(r"\1", _MONTH_DOT.sub(lambda m: m.group(1)[:3], _WS.sub(" ", value).strip()))
        iso = normalize_date(cleaned)
        for fmt in _EXTRA_DATE_FORMATS if iso is None else ():
            try:
                iso = datetime.strptime(cleaned, fmt).date().isoformat()
                break
            except ValueError:
                continue
    if iso is not None:
        if (_BIRTH_WORDS & set(leaf.split("_")) and isinstance(value, str)
                and re.search(r"(?<!\d)\d{2}\s*$", value) and int(iso[:4]) > date.today().year):
            iso = f"{int(iso[:4]) - 100:04d}{iso[4:]}"
        return iso
    return None


def values_match(
    expected: Any,
    actual: Any,
    field_path: str | None = None,
    kind: str | None = None,
) -> bool:
    """Whether two values match after normalisation.

    Both ``None`` counts as a match: a correctly-absent field is a correct
    extraction, and scoring it otherwise would penalise the null-handling the
    corpus explicitly teaches.
    """
    if expected is None and actual is None:
        return True

    # A list-valued field is a SET, not a sequence (arch v2.1 §0b —
    # line_of_business, line_of_business_other). Comparing them positionally
    # would score a correct extraction as a miss whenever the model emitted the
    # same lines in another order, and no ordering is printed on the document for
    # it to have got wrong. An empty list and an absent field both mean "this
    # document determines none", so they match.
    if isinstance(expected, (list, tuple)) or isinstance(actual, (list, tuple)):
        left = expected if isinstance(expected, (list, tuple)) else ([] if expected is None else [expected])
        right = actual if isinstance(actual, (list, tuple)) else ([] if actual is None else [actual])
        if any(isinstance(v, dict) for v in (*left, *right)):
            # A list of objects (claims, coverages) is row-aligned by the
            # evaluation matcher, not compared as a set here.
            return False
        return {compare_text(v) for v in left} == {compare_text(v) for v in right}

    if expected is None or actual is None:
        return False
    if _is_number(expected) and _is_number(actual):
        # Two numbers are equal or not whatever the field is called: 957 and
        # 957.0 compared as text under a name the kinds above do not know (a
        # total, a year, a count) failed - a correct value scored as wrong.
        return abs(float(expected) - float(actual)) < 0.005
    resolved = kind or (infer_field_kind(field_path) if field_path else "text")
    if resolved == "text":
        if compare_text(expected) == compare_text(actual):
            return True
        # A quantity under a plainly-named field (a count, "stories_count",
        # "units") can arrive as the number 957.0 on one side and the string
        # "957" - or "1,250" vs 1250 - on the other; compare_text splits the
        # decimal point and thousands commas and misses it. Compare as numbers
        # when BOTH sides are plainly numeric (a leading-zero code stays text).
        en, an = _plain_number(expected), _plain_number(actual)
        return en is not None and an is not None and abs(en - an) < 0.005
    if resolved == "entity":
        a = normalize_entity_name(expected)
        b = normalize_entity_name(actual)
        if a is None or b is None:
            return compare_text(expected) == compare_text(actual)
        # Order-insensitive for a name: a person written "Last, First" and the
        # same name "First Last" normalise to the same tokens in a different
        # order (the comma is already dropped), and scoring the order as wrong
        # penalised a correct reading on every personal line. The token MULTISET
        # is compared, so a reordering is forgiven but a dropped or added word is
        # not — "Rivera Fabrication" still differs from "Rivera Fabrication
        # Holdings". normalize_entity_name itself is left unchanged, so carrier
        # grouping (normalize_carrier) and alias derivation keep their order.
        return sorted(a.split()) == sorted(b.split())
    if resolved in ("currency", "number"):
        differ = _two_amounts_differ(expected, actual)
        if differ is not None:
            return not differ
    if resolved == "date":
        a, b = _scored_date(expected, field_path), _scored_date(actual, field_path)
    else:
        a = normalize_value(expected, field_path, kind)
        b = normalize_value(actual, field_path, kind)
    if a is None or b is None:
        # Unparseable under the chosen normalizer — fall back to text equality
        # rather than silently declaring a match.
        return compare_text(expected) == compare_text(actual)
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 0.005
    return a == b
