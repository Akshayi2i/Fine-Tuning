"""Gold-omission sweep (scripts/check_gold_omissions): an amount printed on a page but
missing from the gold is the incomplete-gold failure the pre-training audit cannot see."""

from __future__ import annotations

from scripts.check_gold_omissions import document_omissions, gold_amounts, printed_amounts


def test_a_printed_limit_absent_from_the_gold_is_flagged():
    gold = {"premium": {"total": 957.0}}
    pages = {1: "Premium $957.00   Limit $1,000,000   Deductible $2,500"}
    amounts = {a for _page, a in document_omissions(gold, pages)}
    assert 1000000.0 in amounts   # printed, not in the gold -> candidate omission
    assert 2500.0 in amounts
    assert 957.0 not in amounts   # accounted for by the gold


def test_min_amount_filters_and_dedupes_across_pages():
    pages = {1: "Fee $5.00  Limit $1,000,000", 2: "Limit $1,000,000"}
    amounts = [a for _page, a in document_omissions({}, pages, min_amount=100)]
    assert 1000000.0 in amounts
    assert 5.0 not in amounts             # below --min-amount
    assert amounts.count(1000000.0) == 1  # one row though printed on two pages


def test_gold_amounts_reads_numbers_and_currency_strings_to_the_cent():
    assert gold_amounts({"a": {"total": "1,250.00"}, "b": 3, "c": None, "d": True}) == {1250.0, 3.0}


def test_printed_amounts_are_money_not_bare_counts_or_years():
    found = printed_amounts("Policy year 2024, 3 vehicles, limit $50,000")
    assert 50000.0 in found
    assert 2024.0 not in found   # a bare year is not money-marked
    assert 3.0 not in found      # a bare count is not money-marked
