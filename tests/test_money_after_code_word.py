"""An amount is not printed as a code (2026-12-07).

An amount written with only a "$" or thousands separators ("$7,781", "$500") may be printed bare ("500" under a
"Deductible ($)" header, decision 2026-12-04). That let an invented "$7,781" count as printed on a page whose only
7781 is a class code. A bare figure right after a word naming a code (code, class, form, NAICS, SIC, ZIP, no,
number, #) is that code, never the amount. Both page readings - the exact one and the OCR-tolerant one - agree.
"""

from __future__ import annotations

import pytest

from common.grounding import appears, ground_tolerant


def _both(raw: str, page: str) -> tuple[bool, bool]:
    return appears(raw, page), ground_tolerant(raw, [1], {1: page}).printed


@pytest.mark.parametrize("page", [
    "Class Code 7781 Carpentry",
    "Code: 7781",
    "Form No. 7781",
    "<td>Code</td><td>7781</td>",
    "ZIP 7781",
    "NAICS 7781",
    "Policy Number 7781",
    "# 7781",
])
def test_amount_not_found_in_a_code(page):
    assert _both("$7,781", page) == (False, False)


@pytest.mark.parametrize("raw, page", [
    ("$7,781", "Premium 7,781"),
    ("$500", "Deductible ($) 500"),
    ("$7,781", "Total 7781"),
    ("$7,781", "Carpentry 5403 7781"),
    ("$7,781", "Class Code 7781 Total 7781"),   # the code is passed over, the amount found
    ("$7,781", "Codes 7781"),
])
def test_amount_still_found(raw, page):
    assert _both(raw, page) == (True, True)


def test_bare_value_still_matches_a_code():
    """A value written bare is the same number printed any way: a class code is found as before."""
    assert _both("7781", "Class Code 7781") == (True, True)


def test_amount_with_cents_unchanged():
    assert _both("$7,781.00", "Class Code 7781") == (False, False)
    assert _both("$7,781.00", "Premium $7,781.00") == (True, True)
