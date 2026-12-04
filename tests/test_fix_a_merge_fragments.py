"""Fix A2 (review 2026-12-04): row pieces with no identifier are joined back, or flagged.

Training teaches a window the piece of a row it alone prints (policy_windows.window_target); the serving merge
kept such a piece as a row of its own - a second form, a second location, a limit with no amount. Training now
gives a form piece its number where the window's text prints it, and the merge joins a piece to the one row that
can own it, or keeps it and flags it ``unjoined_fragment``.
"""

from __future__ import annotations

from contracts.window_plan import PolicyWindowPlan
from data_pipeline.dataset_builder.policy_windows import TargetReport, printed_pages_in, window_target
from serving.policy_merge import PolicyWindow, join_repeated_rating_rows, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


def _merge(lob, *windows):
    return merge_policy_windows([PolicyWindow(**w) for w in windows], lob=lob)


def _forms(merged):
    return merged.extraction["forms_and_endorsements"]


# --------------------------------------------------------------------------
# The hand-made cases of the review
# --------------------------------------------------------------------------


def test_a_title_piece_joins_the_numbered_form_of_that_title():
    merged = _merge("gl",
                    dict(group="forms", pages=[1, 2], extraction={"forms_and_endorsements": [
                        {"form_number": _v("CG 00 01", 2), "edition_date": _v("04 13", 2, "04/13"),
                         "title": _v("Commercial General Liability Coverage Form", 2), "form_type": "coverage_form"}]}),
                    dict(group="forms", pages=[3, 4], extraction={"forms_and_endorsements": [
                        {"title": _v("Commercial General Liability Coverage Form", 3), "form_type": "coverage_form"}]}))
    (row,) = _forms(merged)
    assert row["form_number"]["raw"] == "CG 00 01"
    assert row["title"]["page_ref"] == [2, 3]
    assert "forms_and_endorsements:joined_without_identifier" in merged.review_flags


def test_an_edition_piece_far_from_any_form_is_kept_and_flagged():
    """IL 00 17 read on page 2, an edition alone on page 5: nothing shows they are one form."""
    merged = _merge("gl",
                    dict(group="forms", pages=[1, 2], extraction={"forms_and_endorsements": [
                        {"form_number": _v("IL 00 17", 2), "title": _v("Common Policy Conditions", 2),
                         "form_type": "endorsement"}]}),
                    dict(group="forms", pages=[5, 6], extraction={"forms_and_endorsements": [
                        {"edition_date": _v("11 98", 5, "11/98"), "form_type": "endorsement"}]}))
    assert len(_forms(merged)) == 2
    assert "forms_and_endorsements[1]:unjoined_fragment" in merged.review_flags


def test_an_edition_piece_on_the_next_page_joins_the_one_form_missing_it():
    merged = _merge("gl",
                    dict(group="forms", pages=[1, 2], extraction={"forms_and_endorsements": [
                        {"form_number": _v("IL 00 17", 2), "title": _v("Common Policy Conditions", 2),
                         "form_type": "endorsement"},
                        {"form_number": _v("IL 00 21", 1), "edition_date": _v("09 08", 1, "09/08"),
                         "form_type": "endorsement"}]}),
                    dict(group="forms", pages=[3, 4], extraction={"forms_and_endorsements": [
                        {"edition_date": _v("11 98", 3, "11/98"), "form_type": "endorsement"}]}))
    rows = _forms(merged)
    assert len(rows) == 2
    assert rows[0]["form_number"]["raw"] == "IL 00 17" and rows[0]["edition_date"]["parsed"] == "11/98"


def test_an_edition_piece_two_forms_could_own_is_flagged():
    merged = _merge("gl",
                    dict(group="forms", pages=[2], extraction={"forms_and_endorsements": [
                        {"form_number": _v("IL 00 17", 2), "form_type": "endorsement"},
                        {"form_number": _v("IL 00 21", 2), "form_type": "endorsement"}]}),
                    dict(group="forms", pages=[3], extraction={"forms_and_endorsements": [
                        {"edition_date": _v("11 98", 3, "11/98"), "form_type": "endorsement"}]}))
    assert len(_forms(merged)) == 3
    assert "forms_and_endorsements[2]:unjoined_fragment" in merged.review_flags


def test_identical_numberless_forms_from_two_windows_are_one_row():
    merged = _merge("gl",
                    dict(group="forms", pages=[1], extraction={"forms_and_endorsements": [
                        {"title": _v("Additional Insured - Owners", 1), "form_type": "endorsement"},
                        {"title": _v("Waiver of Subrogation", 1), "form_type": "endorsement"}]}),
                    dict(group="forms", pages=[2], extraction={"forms_and_endorsements": [
                        {"title": _v("Waiver of Subrogation", 2), "form_type": "endorsement"}]}))
    rows = _forms(merged)
    assert [r["title"]["raw"] for r in rows] == ["Additional Insured - Owners", "Waiver of Subrogation"]
    assert rows[1]["title"]["page_ref"] == [1, 2]
    # No numbered form owns either: kept, flagged for a person.
    assert {"forms_and_endorsements[0]:unjoined_fragment",
            "forms_and_endorsements[1]:unjoined_fragment"} <= set(merged.review_flags)


def test_a_title_piece_does_not_join_a_form_of_another_type():
    merged = _merge("gl",
                    dict(group="forms", pages=[1], extraction={"forms_and_endorsements": [
                        {"form_number": _v("CG 20 10", 1), "title": _v("Additional Insured", 1),
                         "form_type": "endorsement"}]}),
                    dict(group="forms", pages=[2], extraction={"forms_and_endorsements": [
                        {"title": _v("Additional Insured", 2), "form_type": "notice"}]}))
    assert len(_forms(merged)) == 2


def test_a_state_only_location_joins_the_one_location_it_agrees_with():
    merged = _merge("gl",
                    dict(group="arrays", pages=[1], extraction={"locations": [
                        {"unit_id": "loc_1", "address": {"street": _v("1610 ROUTE 9W", 1),
                                                         "city": _v("HIGHLAND FALLS", 1), "state": _v("NY", 1)}}]}),
                    dict(group="arrays", pages=[5], extraction={"locations": [
                        {"unit_id": "loc_1", "address": {"state": _v("NY", 5)}}]}))
    (location,) = merged.extraction["locations"]
    assert location["address"]["state"]["page_ref"] == [1, 5]


def test_a_state_only_location_two_locations_agree_with_is_flagged():
    merged = _merge("gl",
                    dict(group="arrays", pages=[1], extraction={"locations": [
                        {"unit_id": "loc_1", "address": {"street": _v("1 MAIN ST", 1), "state": _v("NY", 1)}},
                        {"unit_id": "loc_2", "address": {"street": _v("9 OAK AVE", 1), "state": _v("NY", 1)}}]}),
                    dict(group="arrays", pages=[5], extraction={"locations": [
                        {"unit_id": "loc_1", "address": {"state": _v("NY", 5)}}]}))
    assert len(merged.extraction["locations"]) == 3
    assert "locations[2]:unjoined_fragment" in merged.review_flags


def test_a_location_in_another_state_stays_a_location():
    merged = _merge("gl",
                    dict(group="arrays", pages=[1], extraction={"locations": [
                        {"unit_id": "loc_1", "address": {"street": _v("1 MAIN ST", 1), "state": _v("NY", 1)}}]}),
                    dict(group="arrays", pages=[5], extraction={"locations": [
                        {"unit_id": "loc_1", "address": {"state": _v("NJ", 5)}}]}))
    assert len(merged.extraction["locations"]) == 2
    assert not [f for f in merged.review_flags if "unjoined" in f]


def _pip(*limits, page):
    return {"coverages": [{"coverage_code": "X_PIP", "coverage_name": _v("PERSONAL INJURY PROTECTION", page),
                           "limits": list(limits)}]}


def test_wording_pieces_no_one_limit_owns_stay_apart():
    """PIP $50,000 on one page, "Death" and "Work Loss" on the next: which wording is the $50,000's is not shown,
    and a wording-only limit beside an amount-only one is two limits in the golds (21 rows)."""
    merged = _merge("auto",
                    dict(group="arrays", pages=[1], extraction=_pip({"limit_type": "other",
                                                                     "amount": _v("$50,000", 1, 50000)}, page=1)),
                    dict(group="arrays", pages=[2], extraction=_pip(
                        {"limit_type": "other", "description": _v("Death", 2)},
                        {"limit_type": "other", "description": _v("Work Loss", 2)}, page=2)))
    (coverage,) = merged.extraction["coverages"]
    assert len(coverage["limits"]) == 3


def test_a_wording_piece_read_again_joins_the_limit_of_that_wording():
    """Merchants auto, PIP: "Work Loss" $2,000 on page 23, "Work Loss" alone on page 17."""
    merged = _merge("auto",
                    dict(group="arrays", pages=[23], extraction=_pip(
                        {"limit_type": "per_person", "amount": _v("$50,000", 23, 50000)},
                        {"limit_type": "other", "amount": _v("$2,000", 23, 2000), "description": _v("Work Loss", 23)},
                        {"limit_type": "other", "amount": _v("$2,000", 23, 2000), "description": _v("Death", 23)},
                        page=23)),
                    dict(group="arrays", pages=[17], extraction=_pip(
                        {"limit_type": "other", "description": _v("Work Loss", 17)},
                        {"limit_type": "other", "description": _v("Death", 17)}, page=17)))
    (coverage,) = merged.extraction["coverages"]
    assert [(lim.get("amount") or {}).get("parsed") for lim in coverage["limits"]] == [50000, 2000, 2000]
    assert coverage["limits"][1]["description"]["page_ref"] == [17, 23]


def test_a_wording_piece_two_limits_could_own_is_flagged():
    merged = _merge("auto",
                    dict(group="arrays", pages=[3], extraction=_pip(
                        {"limit_type": "other", "amount": _v("$1,000", 3, 1000), "description": _v("Death", 3)},
                        {"limit_type": "other", "amount": _v("$3,000", 3, 3000), "description": _v("Death", 3)},
                        page=3)),
                    dict(group="arrays", pages=[4], extraction=_pip(
                        {"limit_type": "other", "description": _v("Death", 4)}, page=4)))
    (coverage,) = merged.extraction["coverages"]
    assert len(coverage["limits"]) == 3
    assert "coverages[0].limits[2]:unjoined_fragment" in merged.review_flags


# --------------------------------------------------------------------------
# Rating rows
# --------------------------------------------------------------------------


def _rating(exposure, page):
    return {"class_code": _v("49950", page), "class_description": _v("Additional Insured", page),
            "premium": _v("$300", page, 300.0), "exposure_amount": _v(exposure, page)}


def test_two_classes_rated_on_different_exposures_stay_two_rows():
    extraction = {"rating_exposures": [_rating("1", 2), _rating("3", 15)]}
    assert join_repeated_rating_rows(extraction) == 0
    assert len(extraction["rating_exposures"]) == 2


def test_a_class_read_twice_alike_is_one_row():
    extraction = {"rating_exposures": [_rating("3", 2), _rating("3", 15)]}
    assert join_repeated_rating_rows(extraction) == 1


# --------------------------------------------------------------------------
# Training: a form piece is taught with its number where the window prints it
# --------------------------------------------------------------------------


_FORM_GOLD = {
    "carrier": {"name": _v("ACME INSURANCE CO", 1)},
    "named_insured": {"primary_name": _v("JOE'S DINER LLC", 1)},
    "policy": {"policy_number": _v("GL-100200", 1)},
    "lob_parts": [{"part_id": "part_1", "lob": "gl"}],
    "coverages": [],
    "forms_and_endorsements": [
        {"form_number": _v("IL 00 17", 1), "edition_date": _v("11 98", 1, "11/98"),
         "title": {"raw": "Common Policy Conditions", "parsed": "Common Policy Conditions", "page_ref": [1, 3]},
         "form_type": "endorsement"}],
}


def _forms_target(page_texts):
    plan = PolicyWindowPlan("forms", 1, (3, 4), single=False)
    printed = printed_pages_in(page_texts) if page_texts is not None else None
    return window_target(_FORM_GOLD, "gl", plan, TargetReport(), printed_pages=printed)


def test_a_form_piece_is_taught_its_number_where_its_page_prints_it():
    texts = ["SCHEDULE OF FORMS IL 00 17 11 98 Common Policy Conditions", "Declarations",
             "COMMON POLICY CONDITIONS ... IL 00 17 11 98", "Page 4"]
    (row,) = _forms_target(texts)["forms_and_endorsements"]
    assert row["form_number"] == {"raw": "IL 00 17", "parsed": "IL 00 17", "page_ref": [3]}
    assert row["title"]["page_ref"] == [3]


def test_a_form_piece_is_not_given_a_number_its_pages_do_not_print():
    """No number added; the title-only piece, also printed on page 1 where the row is taught whole, is then an
    orphan and left out of this window, as before (policy_windows._within)."""
    texts = ["SCHEDULE OF FORMS IL 00 17 11 98 Common Policy Conditions", "Declarations",
             "COMMON POLICY CONDITIONS", "Page 4"]
    assert "forms_and_endorsements" not in _forms_target(texts)
    assert "forms_and_endorsements" not in _forms_target(None)      # no text: nothing is added
