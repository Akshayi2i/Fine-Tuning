"""The code review of cb874b8 (2026-12-04): its 9 findings, each fixed with a test.

1. a six-digit edition ("042013") scored apart from "04/2013";
2. a rating row read twice, its exposure cut another way, kept twice;
3-4. the picture rule: any picture (a logo) excused an invented value, and the gate and training did not apply it;
5. identical form pieces counted twice in ``duplicates_collapsed``;
6. the test API's short result dropped whether the fields were checked and the answer valid;
7. the limit-joining step crashed on a limits list holding a non-row;
8. the copies' run-to-run agreement read the old line spelling;
9. table markup removed only in serving's page check, not training's.
"""

from __future__ import annotations

import inspect

import pytest

import common.grounding as grounding
from common.normalize import values_match
from serving.policy_merge import (
    MergedPolicy,
    join_form_fragments,
    join_limit_fragments,
    join_repeated_rating_rows,
)
from serving.printed_values import IMAGE_REGION_FLAG, REMOVED_FLAG, hold_to_printed


def _v(raw, page=1, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


# 1 ------------------------------------------------------------------------

EDITION = "forms_and_endorsements[0].edition_date"


@pytest.mark.parametrize(("left", "right"), [("042013", "04/2013"), ("0413", "04/2013"), ("04 2013", "04/13"),
                                             ("042013", "04/13")])
def test_an_edition_written_without_a_separator_is_its_month_and_year(left, right):
    assert values_match(left, right, EDITION)
    assert values_match(right, left, EDITION)


def test_another_edition_still_differs():
    assert not values_match("052013", "04/2013", EDITION)
    assert not values_match("042014", "04/2013", EDITION)


def test_a_policy_date_is_still_read_as_a_full_date():
    assert values_match("01/02/2026", "2026-01-02", "policy.effective_date")
    assert not values_match("01/02/2026", "2026-02-01", "policy.effective_date")


# 2 ------------------------------------------------------------------------

def _rating(amount, basis, page):
    return {"class_code": _v("49950", page), "class_description": _v("Additional Insured", page),
            "premium": _v("$300", page, 300.0), "exposure_amount": _v(amount, page) if amount else None,
            "exposure_basis": _v(basis, page) if basis else None}


def test_an_exposure_cut_another_way_is_one_row():
    """The review's case: 6 + "Per Additional Insured" beside "Insured" + "6 Per Additional" (the old code joined
    them, fbe6d9b's join_repeated_rating_rows; cb874b8 kept both)."""
    extraction = {"rating_exposures": [_rating("6", "Per Additional Insured", 2),
                                       _rating("Insured", "6 Per Additional", 15)]}
    assert join_repeated_rating_rows(extraction) == 1
    assert extraction["rating_exposures"][0]["exposure_amount"]["raw"] == "6"


def test_two_exposures_of_different_amounts_stay_two_rows():
    extraction = {"rating_exposures": [_rating("1", "Per Additional Insured", 2),
                                       _rating("3", "Per Additional Insured", 15)]}
    assert join_repeated_rating_rows(extraction) == 0
    assert len(extraction["rating_exposures"]) == 2


def test_an_exposure_with_a_thousands_comma_is_the_same_amount():
    extraction = {"rating_exposures": [_rating("1,000", "Per Sq Ft", 2), _rating("1000", "Per Sq Ft", 15)]}
    assert join_repeated_rating_rows(extraction) == 1


# 3-4 ----------------------------------------------------------------------

def _vehicles(vin):
    return {"vehicles": [{"vehicle_id": "veh_1", "vin": _v(vin)}]}


#: A scanned schedule: its header read, the table left as a picture.
SCHEDULE = "SCHEDULE OF COVERED AUTOS\n![](images/sched.jpg)"
#: A printed declarations page with a logo: a full page of words.
LOGO_PAGE = "![](images/logo.jpg)\n" + " ".join(f"word{i}" for i in range(300))
VIN = "1HGCM82633A004352"


def _taken_out(held):
    """The invented VIN is served nowhere (its row, holding nothing else, goes with it) and flagged removed."""
    assert VIN not in repr(held.extraction)
    assert any(flag.endswith(f"vin:{REMOVED_FLAG}") for flag in held.flags)
    assert not any(IMAGE_REGION_FLAG in flag for flag in held.flags)


@pytest.fixture
def picture_rule(monkeypatch):
    monkeypatch.setattr(grounding, "PICTURE_PAGE_MAX_WORDS", 50)


def test_the_picture_rule_ships_off():
    """Until the limit is measured on real pages (scripts/picture_page_words.py), a value printed nowhere is taken
    out on every page, as v4 was scored."""
    assert grounding.PICTURE_PAGE_MAX_WORDS is None
    held = hold_to_printed(_vehicles(VIN), {}, {1: SCHEDULE}, lob="gl")
    _taken_out(held)


def test_a_value_on_a_mostly_picture_page_is_kept_and_flagged(picture_rule):
    held = hold_to_printed(_vehicles(VIN), {}, {1: SCHEDULE}, lob="gl")
    assert held.extraction["vehicles"][0]["vin"]["raw"] == VIN
    assert held.flags == [f"vehicles[0].vin:{IMAGE_REGION_FLAG}"]


def test_a_logo_on_a_printed_page_excuses_nothing(picture_rule):
    held = hold_to_printed(_vehicles(VIN), {}, {1: LOGO_PAGE}, lob="gl")
    _taken_out(held)
    assert held.record["image_region"] == 0


def _gate_rate(page):
    from evaluation.metrics.extraction_faults import score_hallucinations

    return score_hallucinations([({}, _vehicles(VIN), {1: page})])


def test_the_gate_counts_as_invented_what_serving_takes_out(picture_rule):
    on_logo = _gate_rate(LOGO_PAGE)
    assert (on_logo.hits, on_logo.opportunities) == (1, 1)
    on_schedule = _gate_rate(SCHEDULE)
    assert (on_schedule.hits, on_schedule.opportunities) == (0, 0)


def test_with_the_rule_off_the_gate_counts_the_picture_page_value(monkeypatch):
    monkeypatch.setattr(grounding, "PICTURE_PAGE_MAX_WORDS", None)
    rate = _gate_rate(SCHEDULE)
    assert (rate.hits, rate.opportunities) == (1, 1)


def test_training_reads_a_mostly_picture_page_as_unread(picture_rule):
    from data_pipeline.dataset_builder.label_verification import where_printed

    on_schedule = where_printed(_v(VIN), [1], grounding.tolerant_pages({1: SCHEDULE}))
    assert on_schedule.status == grounding.UNCHECKED and on_schedule.unread == (1,)
    on_logo = where_printed(_v(VIN), [1], grounding.tolerant_pages({1: LOGO_PAGE}))
    assert on_logo.status == grounding.NOT_PRINTED


# 5 ------------------------------------------------------------------------

def test_identical_form_pieces_are_counted_once():
    piece = {"title": _v("Common Policy Conditions", 3), "form_type": "endorsement"}
    extraction = {"forms_and_endorsements": [dict(piece), dict(piece)]}
    report = MergedPolicy()
    gone = join_form_fragments(extraction, report)
    assert gone == 1
    assert report.duplicates_collapsed == 0          # the caller adds the 1 it returns
    assert len(extraction["forms_and_endorsements"]) == 1


# 6 ------------------------------------------------------------------------

def test_the_short_result_says_whether_the_fields_were_checked_and_valid():
    from testing.extract_server import slim_result

    full = {"job": "j1", "fields_served": True, "fields_verified": False, "schema_valid": False,
            "validation_errors": ["policy.policy_number: required"], "windows": [], "extraction": {},
            "review_flags_all": []}
    out = slim_result(full)
    assert out["fields_verified"] is False and out["schema_valid"] is False
    assert out["validation_errors"] == ["policy.policy_number: required"]
    assert "windows" not in out
    assert list(out)[-2:] == ["extraction", "review_flags"]


# 7 ------------------------------------------------------------------------

def test_a_limits_list_holding_a_non_row_does_not_stop_the_join():
    extraction = {"coverages": [{"coverage_code": "X_PIP", "limits": [
        None, {"limit_type": "other", "amount": _v("$2,000", 23, 2000), "description": _v("Work Loss", 23)},
        {"limit_type": "other", "description": _v("Work Loss", 17)}]}]}
    assert join_limit_fragments(extraction, MergedPolicy()) == 1
    assert len(extraction["coverages"][0]["limits"]) == 2


# 8 ------------------------------------------------------------------------

def test_copies_agreement_reads_the_line_as_training_and_scoring_do():
    from evaluation.metrics import near_copy

    source = inspect.getsource(near_copy._agreement)
    assert "schema_line(" in source and "merge_line(" not in source


# 9 ------------------------------------------------------------------------

def test_the_exact_page_reader_drops_table_tags():
    page = grounding.PageText("<table><tr><td>CG 20 10</td><td>Additional Insured</td></tr></table>")
    assert not {"td", "tr", "table"} & page.words
    assert grounding.ground("Additional Insured", [1], {1: "<table><tr><td>Additional</td><td>Insured</td></tr>"
                                                         "</table>"}).printed


def test_training_finds_a_value_inside_table_tags():
    from data_pipeline.dataset_builder.policy_windows import printed_pages_in

    lookup = printed_pages_in({1: "<table><tr><td>Additional</td><td>Insured</td></tr></table>", 2: "Other"})
    assert lookup("Additional Insured") == {1}
