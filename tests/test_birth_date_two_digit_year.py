"""A date of birth printed with a two-digit year is read into the past (2026-12-07).

The shared date reading lets a two-digit year run ten years ahead, for policy terms: "07/04/36" is 2036. For a
date of birth that is impossible, and it made serving flag a correct reading - printed "07/04/36", read
07/04/1936 - as a parsed-vs-printed mismatch, which strict mode removes. The answer-key audit raised the same
false warning, and a training target written "07/04/36" became 07/04/2036. Policy dates keep the shared reading.
"""

from __future__ import annotations

from datetime import date

import pytest

from common.canonical import _output_value
from common.normalize import format_output_date, is_birth_date, normalize_date
from data_pipeline.audit import _contradiction, _Kind
from serving.conventions import _same_value
from serving.raw_parsed import contradicts, parsed_mismatch

# A two-digit year inside the ten-year horizon: this century for a policy date, the last for a birth date.
_YY = (date.today().year + 5) % 100
_SHORT = f"07/04/{_YY:02d}"
_THIS_CENTURY = f"07/04/{2000 + _YY}"
_LAST_CENTURY = f"07/04/{1900 + _YY}"

_DOB = "drivers[0].date_of_birth"
_TERM = "policy_info.effective_date"


@pytest.mark.parametrize("path, expected", [
    ("drivers[0].date_of_birth", True),
    ("household_members[2].date_of_birth", True),
    ("operators[].dob", True),
    ("named_insured.birth_date", True),
    ("policy_info.effective_date", False),
    ("rebirth_count", False),
    ("", False),
    (None, False),
])
def test_is_birth_date(path, expected):
    assert is_birth_date(path) is expected


def test_normalize_date_past_reads_two_digit_year_into_last_century():
    assert normalize_date(_SHORT) == f"{2000 + _YY}-07-04"
    assert normalize_date(_SHORT, past=True) == f"{1900 + _YY}-07-04"
    # A four-digit year is never moved.
    assert normalize_date(_THIS_CENTURY, past=True) == f"{2000 + _YY}-07-04"
    # A two-digit year already in the past stays in this century.
    assert normalize_date("07/04/01", past=True) == "2001-07-04"


def test_format_output_date_past():
    assert format_output_date(_SHORT) == _THIS_CENTURY
    assert format_output_date(_SHORT, past=True) == _LAST_CENTURY


def test_canonical_output_value_by_field():
    """Training targets and served output: a birth date into the past, a policy date as before."""
    assert _output_value(_DOB, _SHORT) == _LAST_CENTURY
    assert _output_value(_TERM, _SHORT) == _THIS_CENTURY


def test_serving_check_keeps_a_correct_birth_date():
    envelope = {"raw": _SHORT, "parsed": _LAST_CENTURY, "page_ref": [3]}
    assert contradicts("DateValue", _SHORT, _LAST_CENTURY, _DOB) is False
    assert parsed_mismatch(_DOB, envelope) is False
    # The wrong century for a birth date is still caught.
    assert contradicts("DateValue", _SHORT, _THIS_CENTURY, _DOB) is True


def test_serving_check_unchanged_for_policy_dates():
    assert contradicts("DateValue", _SHORT, _LAST_CENTURY, _TERM) is True
    assert contradicts("DateValue", _SHORT, _THIS_CENTURY, _TERM) is False
    assert contradicts("DateValue", _SHORT, _LAST_CENTURY) is True  # no path: the shared reading


def test_label_followed_by_value_check():
    served = {"raw": _SHORT, "parsed": _LAST_CENTURY}
    assert _same_value("DateValue", _SHORT, served, _DOB) is True
    assert _same_value("DateValue", _SHORT, served, _TERM) is False


def test_answer_key_audit_no_false_warning():
    kind = _Kind(kind="date", declared="DateValue", valid=None, by_name="date")
    assert _contradiction(_DOB, kind, _SHORT, _LAST_CENTURY) is None
    assert _contradiction(_TERM, kind, _SHORT, _LAST_CENTURY) is not None
