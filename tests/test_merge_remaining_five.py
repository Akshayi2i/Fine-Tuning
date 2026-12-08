"""The last five policies the perfect-answer test traced on the first cycle 3 delivery batch (2026-12-08).

* 1. A line read against ``_fallback.json`` (life) is still one line: its one part is written, as a line with its
  own schema's is.
* 2. Rows one window wrote apart stay apart: two rating rows of one key - a class rated in two territories, which
  the schema cannot hold - and three locations at one address with no numbers, each with its own coverages.
  The same row read again by another window, or written twice alike, is still one row.
* 3. An extended reporting option read whole on the declarations and in part on the policy wording is one option.
  The answer-key check names a location whose number is cited on no page its address is.
"""

from __future__ import annotations

from common.canonical import with_system_fields
from scripts.check_golds import cycle3_findings
from serving.policy_merge import PolicyWindow, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


def _window(pages, extraction, *, group="arrays", leads=False):
    return PolicyWindow(group=group, pages=pages, leads=leads, extraction=extraction)


# --------------------------------------------------------------------------
# 1. A fallback line's part
# --------------------------------------------------------------------------


def test_a_line_read_against_the_fallback_schema_has_its_one_part():
    assert with_system_fields({}, page_count=3, lob="life")["lob_parts"] == [{"part_id": "part_1", "lob": "life"}]
    assert with_system_fields({}, page_count=3, lob="cpl")["lob_parts"][0]["lob"] == "comprehensive_personal_liability"
    assert with_system_fields({}, page_count=3, lob="gl")["lob_parts"] == [{"part_id": "part_1", "lob": "gl"}]


def test_a_package_or_no_line_still_has_no_part_written_for_it():
    assert not with_system_fields({}, page_count=3, lob=["gl", "auto"]).get("lob_parts")
    assert not with_system_fields({}, page_count=3, lob=None).get("lob_parts")


def test_a_part_the_model_read_is_kept():
    read = [{"part_id": "part_1", "lob": "life", "premium": _v("$10", 1, 10)}]
    assert with_system_fields({"lob_parts": read}, page_count=3, lob="life")["lob_parts"] == read


# --------------------------------------------------------------------------
# 2a. Rating rows of one key that one window wrote apart
# --------------------------------------------------------------------------


def _rating(rate, premium, page=12):
    return {"class_code": _v("92478", page), "class_description": _v("Electrical Work-within buildings", page),
            "location_ref": "loc_1", "rating_component": "premises_operations",
            "rate": _v(str(rate), page, rate), "premium": _v(f"${premium}", page, premium)}


def _location(page=12):
    return {"unit_id": "loc_1", "location_number": _v("1", page, 1)}


def _rated(*windows):
    return merge_policy_windows([_window(pages, {"locations": [_location(pages[0])], "rating_exposures": rows})
                                 for pages, rows in windows], lob="gl")


def test_one_class_rated_in_two_territories_on_one_page_is_two_rows():
    merged = _rated(([12], [_rating(25.003, 625), _rating(22.913, 573)]))
    assert [row["premium"]["parsed"] for row in merged.extraction["rating_exposures"]] == [625, 573]
    assert not merged.conflicts


def test_the_same_row_misread_by_another_window_is_still_one_row_and_a_conflict():
    merged = _rated(([12], [_rating(25.003, 625)]), ([12, 13], [_rating(25.008, 625)]))
    assert len(merged.extraction["rating_exposures"]) == 1
    assert any("rate" in conflict for conflict in merged.conflicts)


def test_a_row_one_window_wrote_twice_alike_is_one_row():
    assert len(_rated(([12], [_rating(25.003, 625), _rating(25.003, 625)])).extraction["rating_exposures"]) == 1


def test_another_window_reading_the_second_territory_joins_the_second_row():
    merged = _rated(([12], [_rating(25.003, 625), _rating(22.913, 573)]), ([12, 13], [_rating(22.913, 573)]))
    assert [row["premium"]["parsed"] for row in merged.extraction["rating_exposures"]] == [625, 573]
    assert not merged.conflicts


# --------------------------------------------------------------------------
# 2b. Locations at one address, no numbers, each with its own coverage
# --------------------------------------------------------------------------


def _facility(unit_id, page):
    return {"unit_id": unit_id, "address": {"street": _v("1753 US Hwy 285", page), "city": _v("Fort Stockton", page),
                                            "state": _v("TX", page), "postal_code": _v("79735", page)}}


def _cover(unit_id, amount, page):
    return {"coverage_code": "IM_INFRASTRUCTURE_PROPERTY", "applies_to": [unit_id],
            "limits": [{"limit_type": "per_location", "amount": _v(f"${amount}", page, amount)}]}


def _facilities(page, amounts=(400000, 200000, 5000)):
    ids = [f"loc_{n}" for n in range(1, len(amounts) + 1)]
    return {"locations": [_facility(unit_id, page) for unit_id in ids],
            "coverages": [_cover(unit_id, amount, page) for unit_id, amount in zip(ids, amounts, strict=True)]}


def _limits_by_location(merged):
    return sorted((row["applies_to"][0], row["limits"][0]["amount"]["parsed"])
                  for row in merged.extraction["coverages"])


def test_three_facilities_at_one_address_each_with_its_limits_are_three_locations():
    merged = merge_policy_windows([_window([6], _facilities(6))], lob="inland_marine")
    assert len(merged.extraction["locations"]) == 3
    assert _limits_by_location(merged) == [("loc_1", 400000), ("loc_2", 200000), ("loc_3", 5000)]
    assert all("_twin" not in row for row in merged.extraction["locations"])


def test_a_second_window_reading_the_same_facilities_pairs_them_in_order():
    merged = merge_policy_windows([_window([1, 6], _facilities(1)), _window([6, 7], _facilities(6))],
                                  lob="inland_marine")
    assert len(merged.extraction["locations"]) == 3
    assert _limits_by_location(merged) == [("loc_1", 400000), ("loc_2", 200000), ("loc_3", 5000)]


def test_a_location_one_window_wrote_twice_that_nothing_names_is_one_location():
    extraction = _facilities(6, amounts=(400000,))
    extraction["locations"].append(_facility("loc_2", 6))
    assert len(merge_policy_windows([_window([6], extraction)], lob="inland_marine").extraction["locations"]) == 1


# --------------------------------------------------------------------------
# 3. Extended reporting options; the location-citation check
# --------------------------------------------------------------------------


def _option(page, percent, period=None, basis=None):
    row = {"premium_percent": _v(f"{percent}%", page, percent)}
    if period:
        row["period"] = _v(period, page)
    if basis:
        row["basis"] = _v(basis, page)
    return row


def test_an_option_read_whole_and_in_part_on_another_page_is_one_option():
    whole = [_option(2, 75, "One (1) year", "annual premium"), _option(2, 150, "Three (3) year", "annual premium")]
    part = [_option(19, 75, "One (1) year"), _option(19, 150)]
    merged = merge_policy_windows([_window([1, 2], {"claims_made_terms": {"extended_reporting_options": whole}},
                                           group="lineblk", leads=True),
                                   _window([19, 20], {"claims_made_terms": {"extended_reporting_options": part}},
                                           group="lineblk")], lob="professional_eo")
    options = merged.extraction["claims_made_terms"]["extended_reporting_options"]
    assert [(o["premium_percent"]["parsed"], o["period"]["raw"], o["basis"]["raw"]) for o in options] == [
        (75, "One (1) year", "annual premium"), (150, "Three (3) year", "annual premium")]


def test_two_options_of_one_percentage_on_one_page_stay_two():
    rows = [_option(2, 100, "One (1) year"), _option(2, 100, "Two (2) year")]
    merged = merge_policy_windows([_window([2], {"claims_made_terms": {"extended_reporting_options": rows}},
                                           group="lineblk", leads=True)], lob="professional_eo")
    assert len(merged.extraction["claims_made_terms"]["extended_reporting_options"]) == 2


def test_the_check_names_a_location_number_cited_away_from_its_address():
    gold = {"locations": [{"unit_id": "loc_1", "location_number": _v("1", 6, 1),
                           "address": {"street": _v("100 Cedar Street", 4)}}]}
    found = [finding for finding in cycle3_findings(gold, {}, lob="property") if finding[0].startswith("R12")]
    assert found and found[0][1] == "locations[0]" and "number pages [6], address pages [4]" in found[0][2]
    gold["locations"][0]["location_number"]["page_ref"] = [4, 6]
    assert not [finding for finding in cycle3_findings(gold, {}, lob="property") if finding[0].startswith("R12")]
