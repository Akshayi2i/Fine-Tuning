"""Scorer fixes approved 2026-12-04 (review B5): optimal row pairing, value readings the scorer got wrong, a
form's edition with a four-digit year, and the two side reports scoring as the gate does."""

from __future__ import annotations

import logging
import random
import time

import pytest

from common.normalize import month_year, normalize_currency, normalize_date
from evaluation.metrics.common_model import core_for_scoring
from evaluation.metrics.field_accuracy import _max_weight_assignment, _pair_rows, score_fields, values_agree
from evaluation.metrics.form_editions import (
    EDITION_IN_ANSWER_NUMBER,
    EDITION_IN_LABEL_NUMBER,
    align_form_editions,
)
from evaluation.run_eval import build_report


def _gate(gold, answer, lob="gl"):
    logging.disable(logging.WARNING)
    try:
        report = build_report("t", [(gold, answer, {"source_id": "d1", "doc_type": "policy", "lob": lob,
                                                     "modality_mode": "image_only", "synthetic": False})])
    finally:
        logging.disable(logging.NOTSET)
    return report.as_dict()["per_document"]["served_field_match"]["d1"]


def _field_match(gold, answer, lob="gl"):
    accuracy = score_fields(*core_for_scoring(gold, answer, lob), skip_lists=False)
    return sum(r.correct for r in accuracy.results), accuracy.total


# --------------------------------------------------------------------------
# 1. Row pairing: the best set of pairs, whatever order the gold lists rows in
# --------------------------------------------------------------------------

L0 = {"class_code": "8810", "exposure_basis": "Payroll", "exposure_amount": 50000, "premium": 400.0}
L1 = {"class_code": "8810", "exposure_basis": "Payroll", "exposure_amount": 90000, "premium": 720.0}
A0 = {"class_code": "8810", "exposure_basis": "Payroll", "exposure_amount": 50000, "premium": 720.0}
A1 = {"class_code": "8742", "exposure_basis": "Each", "exposure_amount": 50000, "premium": 400.0}


def test_two_rating_rows_score_the_same_in_either_gold_order():
    # Greedy pairing gave A0 the first 8810 row, leaving A1 nothing: 3/12 one way, 5/8 the other.
    answer = {"rating_exposures": [A0, A1]}
    assert _field_match({"rating_exposures": [L0, L1]}, answer) == (5, 8)
    assert _field_match({"rating_exposures": [L1, L0]}, answer) == (5, 8)
    assert _gate({"rating_exposures": [L0, L1]}, answer) == pytest.approx(0.625)
    assert _gate({"rating_exposures": [L1, L0]}, answer) == pytest.approx(0.625)


def test_the_pairing_thresholds_are_unchanged():
    # Sharing one of four values is under half: still no pair, a missed row and an invented one.
    gold = [{"class_code": "1", "exposure_basis": "Payroll", "exposure_amount": 1, "premium": 2}]
    answer = [{"class_code": "9", "exposure_basis": "Payroll", "exposure_amount": 7, "premium": 8}]
    assert _pair_rows(gold, answer) == ([None], gold)
    # Two of four is half: paired, as before.
    answer = [{"class_code": "9", "exposure_basis": "Payroll", "exposure_amount": 1, "premium": 8}]
    assert _pair_rows(gold, answer) == (gold, [])


def test_a_stronger_identity_still_comes_first():
    # Pass 1 (every field alike) pairs A with L1 though A shares as many values with L0 on the code alone.
    rows = [{"class_code": "5", "premium": 1, "rate": 2}, {"class_code": "5", "premium": 1, "rate": 3}]
    answer = [{"class_code": "5", "premium": 1, "rate": 3}]
    mates, unpaired = _pair_rows(rows, answer)
    assert mates == [rows[1]] and unpaired == [rows[0]]


def test_one_pass_makes_as_many_pairs_as_it_can():
    # Every row has the form number, so every pair is allowed in the first pass. Greedy took the single best pair
    # (a0 with L0, 4 values shared) and left a1 with L1 (1): 5 in all. a0 with L1 and a1 with L0 share 3 + 3.
    rows = [{"form_number": "X", "a": 1, "b": 2, "c": 3}, {"form_number": "X", "d": 4, "e": 5}]
    answer = [{"form_number": "X", "a": 1, "b": 2, "c": 3, "d": 4, "e": 5}, {"form_number": "X", "a": 1, "b": 2}]
    mates, _ = _pair_rows(rows, answer)
    assert mates == [rows[1], rows[0]]


def test_the_assignment_is_the_best_one():
    rng = random.Random(7)

    def best(weights):
        top, pairs = 0, list(weights)

        def walk(k, rows, cols, total):
            nonlocal top
            top = max(top, total)
            for i in range(k, len(pairs)):
                r, c = pairs[i]
                if r not in rows and c not in cols:
                    walk(i + 1, rows | {r}, cols | {c}, total + weights[pairs[i]])

        walk(0, frozenset(), frozenset(), 0)
        return top

    for _ in range(300):
        rows, cols = rng.randint(1, 5), rng.randint(1, 5)
        weights = {(r, c): rng.choice([1, 2, 5, 10 ** 20 + rng.randint(0, 9)])
                   for r in range(rows) for c in range(cols) if rng.random() < 0.6}
        chosen = _max_weight_assignment(weights, rows, cols)
        assert len(set(chosen.values())) == len(chosen)
        assert sum(weights[(r, c)] for r, c in chosen.items()) == best(weights)


def test_a_300_row_table_pairs_in_seconds():
    rng = random.Random(1)
    rows = [{"state": "CA", "class_code": str(8000 + i), "exposure_amount": 1000 * i, "premium": 10 * i}
            for i in range(300)]
    answer = [dict(row, premium=row["premium"] + 1) for row in rows]
    rng.shuffle(answer)
    started = time.perf_counter()
    mates, unpaired = _pair_rows(rows, answer)
    assert time.perf_counter() - started < 30
    assert not unpaired and all(m["class_code"] == a["class_code"] for m, a in zip(mates, answer, strict=True))


# --------------------------------------------------------------------------
# 2. Values: right answers counted wrong, and two amounts read as one
# --------------------------------------------------------------------------

@pytest.mark.parametrize(("path", "gold", "answer"), [
    ("forms_and_endorsements.edition_date", "01_24", "01/24"),
    ("forms_and_endorsements.edition_date", "04/13", "04/2013"),
    ("forms_and_endorsements.edition_date", "4/13", "04/13"),
    ("policy.effective_time", "12:01 AM", "12:01 A.M."),
    ("policy.effective_date", "01/01/2026 12:01 AM", "01/01/2026 12:01 a.m."),
    ("policy.effective_date", "Jan. 1, 2026", "01/01/2026"),
    ("policy.effective_date", "January 1st, 2026", "01/01/2026"),
    ("policy.effective_date", "Sept. 3, 2025", "09/03/2025"),
    ("drivers.date_of_birth", "07/04/36", "07/04/1936"),
    ("drivers.date_of_birth", "07/04/85", "07/04/1985"),
    ("coverages.premium", "$500 / $1,000", "500/1000"),
    ("coverages.limits.amount", "1,000,000 / 2,000,000", "1000000/2000000"),
    ("coverages.premium", "$1,200.00", 1200),
])
def test_the_same_value_written_another_way_is_right(path, gold, answer):
    assert values_agree(gold, answer, path)


@pytest.mark.parametrize(("path", "gold", "answer"), [
    ("coverages.premium", "$500 / $1,000", "$5,001,000"),
    ("coverages.limits.amount", "1000000 2000000", "10000002000000"),
    ("coverages.limits.amount", "1,000,000 / 2,000,000", "2,000,000 / 1,000,000"),
    ("coverages.limits.amount", "1000000 2000000", 1000000),
    ("forms_and_endorsements.edition_date", "04/13", "04/2014"),
    ("forms_and_endorsements.edition_date", "04/13", "13/04"),
    ("drivers.date_of_birth", "07/04/2036", "07/04/1936"),
    ("named_insured.name", "P.M. Smith", "P.M. Smyth"),
])
def test_a_different_value_stays_wrong(path, gold, answer):
    assert not values_agree(gold, answer, path)


def test_left_as_they_were():
    # Reported, not changed (decision 2026-12-04): each needs a rule of its own.
    assert not values_agree("$1M", "1,000,000", "coverages.limits.amount")
    assert not values_agree("1.200,00", "1200", "coverages.premium")
    assert not values_agree("Y", "Yes", "coverages.included")


def test_serving_readings_are_untouched():
    # What serving, training targets and the audit write is not the scorer's to change: these stay as they were.
    assert normalize_date("07/04/36") == "2036-07-04"
    assert normalize_date("Jan. 1, 2026") is None
    assert normalize_currency("$500 / $1,000") == 5001000.0


def test_month_year():
    assert month_year("04/13") == month_year("0413") == month_year("04/2013") == month_year("042013") == (2013, 4)
    assert month_year("4/13") == (2013, 4)
    assert month_year("13/04") is None and month_year("2013") is None and month_year("") is None


# --------------------------------------------------------------------------
# 3. A form's edition with a four-digit year
# --------------------------------------------------------------------------

def _forms(*rows):
    return {"forms_and_endorsements": list(rows)}


@pytest.mark.parametrize("edition", ["04/13", "04/2013", "4/13"])
def test_an_edition_in_the_label_number_aligns_with_either_year(edition):
    label = _forms({"form_number": "CG 00 01 04 13", "title": "T"})
    aligned, moved = align_form_editions(label, _forms({"form_number": "CG 00 01", "edition_date": edition}))
    assert moved == {EDITION_IN_LABEL_NUMBER: 1}
    assert aligned["forms_and_endorsements"][0]["edition_date"] == edition


def test_an_edition_in_the_answer_number_aligns_with_a_four_digit_year():
    label = _forms({"form_number": "CG 00 01", "edition_date": "04/2013"})
    _aligned, moved = align_form_editions(label, _forms({"form_number": "CG 00 01 04 13"}))
    assert moved == {EDITION_IN_ANSWER_NUMBER: 1}


def test_another_edition_is_not_aligned():
    label = _forms({"form_number": "CG 00 01 04 13"})
    for edition in ("05/2013", "04/2014"):
        aligned, moved = align_form_editions(label, _forms({"form_number": "CG 00 01", "edition_date": edition}))
        assert not moved and aligned is label


def test_the_gate_scores_a_four_digit_edition_right():
    gold = _forms({"form_number": "CG 00 01 04 13", "title": "COMMERCIAL GENERAL LIABILITY COVERAGE FORM"})
    answer = _forms({"form_number": "CG 00 01", "edition_date": "04/2013",
                     "title": "COMMERCIAL GENERAL LIABILITY COVERAGE FORM"})
    assert _gate(gold, answer) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 4. The side reports score as the gate does
# --------------------------------------------------------------------------

GOLD = {"policy": {"policy_number": "GL123"},
        "forms_and_endorsements": [{"form_number": "CG 00 01 04 13", "title": "COMMERCIAL GENERAL LIABILITY"},
                                   {"form_number": "IL 00 21 09 08", "title": "NUCLEAR ENERGY LIABILITY"}],
        "rating_exposures": [L0, L1],
        "additional_fields": [{"label": "Agent", "value": "Smith", "page_ref": [1], "section_hint": "dec"}]}
ANSWER = {"policy": {"policy_number": "GL123", "effective_date": "01/01/2026"},
          "forms_and_endorsements": [{"form_number": "CG 00 01", "edition_date": "04/2013",
                                      "title": "COMMERCIAL GENERAL LIABILITY"},
                                     {"form_number": "IL 00 21", "edition_date": "09/08",
                                      "title": "NUCLEAR ENERGY LIABILITY"}],
          "rating_exposures": [A0, A1],
          "additional_fields": [{"label": "Agent", "value": "Smith", "page_ref": [2], "section_hint": "other"}]}


def test_the_package_part_comparison_scores_as_the_gate():
    from evaluation.package_part_compare import _scored, _view

    results = _scored(_view(GOLD, "gl"), _view(ANSWER, "gl"), "gl", mark=True)
    right = sum(verdict == "right" for *_rest, verdict in results)
    assert right / len(results) == pytest.approx(_gate(GOLD, ANSWER), abs=5e-5)


def test_the_comparison_workbook_scores_as_the_gate(tmp_path):
    from openpyxl import load_workbook

    from testing.comparison import compare, write_comparison

    other = {"policy": {"policy_number": "GL999"}}
    result = compare(GOLD, other, ANSWER, doc_type="policy", lob="gl")
    for score, answer in ((result.base, other), (result.adapter, ANSWER)):
        values = score.correct + score.wrong + score.missed + score.invented
        assert score.correct / values == pytest.approx(_gate(GOLD, answer), abs=5e-5)
    # One line per gold value, both models' results on it; the workbook's columns as they were.
    rows = {row.path: row for row in result.rows}
    assert rows["policy.policy_number"].base_result == "wrong"
    assert rows["policy.policy_number"].adapter_result == "correct"
    assert rows["policy.effective_date"].adapter_result == "invented"
    assert not any("additional_fields" in path for path in rows)
    book = load_workbook(write_comparison(tmp_path / "c.xlsx", result, document="d", line="gl"))
    assert [cell.value for cell in book["Fields"][1]] == [
        "Field", "Gold", "Base", "Base result", "Base + adapter", "Base + adapter result", "Change", "Gold page"]
    assert book["Fields"].max_row == len(result.rows) + 1


def test_the_workbook_keeps_the_gold_page():
    from testing.comparison import compare

    def env(value, page):
        return {"raw": str(value), "parsed": value, "page_ref": [page]}

    gold = {"policy": {"policy_number": env("GL123", 3)},
            "forms_and_endorsements": [{"form_number": env("CG 00 01", 5), "title": env("CGL", 5)}]}
    answer = {"policy": {"policy_number": env("GL123", 1)},
              "forms_and_endorsements": [{"form_number": env("CG 00 01", 1), "title": env("CGL", 1)}]}
    pages = {row.path: row.gold_pages for row in compare(gold, answer, answer, lob="gl").rows}
    assert pages["policy.policy_number"] == [3]
    assert [p for path, p in pages.items() if path.endswith(".title")] == [[5]]
