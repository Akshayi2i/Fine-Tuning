"""NYCM: a location's coverages printed on one page, its building on another (perfect-answer test, 2026-12-08).

* The window reading the coverages does not hold the building, so its link to the building was left out: a link
  to the building's location, which the window holds and the page prints, keeps the row apart.
* The policy's own coverage, with no link, joins a location's coverage of the same code only when their limits
  can be one coverage's.
"""

from __future__ import annotations

from data_pipeline.dataset_builder.policy_windows import _buildings_as_locations
from serving.policy_merge import PolicyWindow, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


LABEL = {
    "locations": [{"unit_id": "loc_1"}, {"unit_id": "loc_2"}],
    "buildings": [{"unit_id": "bldg_1", "location_ref": "loc_1"}, {"unit_id": "bldg_3", "location_ref": "loc_2"}],
}


def test_a_coverage_of_a_building_the_window_does_not_hold_links_the_buildings_location():
    sliced = {"locations": [{"unit_id": "loc_2"}], "coverages": [{"coverage_code": "X", "applies_to": ["bldg_3"]}]}
    assert _buildings_as_locations(sliced, LABEL)["coverages"][0]["applies_to"] == ["loc_2"]


def test_a_held_building_or_an_unheld_location_leaves_the_link_as_it_is():
    held = {"buildings": [{"unit_id": "bldg_3"}], "locations": [{"unit_id": "loc_2"}],
            "coverages": [{"coverage_code": "X", "applies_to": ["bldg_3"]}]}
    assert _buildings_as_locations(held, LABEL) is held
    no_location = {"coverages": [{"coverage_code": "X", "applies_to": ["bldg_3"]}]}
    assert _buildings_as_locations(no_location, LABEL) is no_location


def test_two_buildings_at_one_location_become_one_link():
    label = {"buildings": [{"unit_id": "bldg_1", "location_ref": "loc_1"}, {"unit_id": "bldg_2", "location_ref": "loc_1"}]}
    sliced = {"locations": [{"unit_id": "loc_1"}],
              "coverages": [{"coverage_code": "X", "applies_to": ["bldg_1", "bldg_2"]}]}
    assert _buildings_as_locations(sliced, label)["coverages"][0]["applies_to"] == ["loc_1"]


def _coverage(amount, description, page, links=None):
    row = {"coverage_code": "BOPPR_FIRE_LEGAL_LIABILITY", "coverage_name": _v("DAMAGE TO PREMISES RENTED TO YOU", page),
           "limits": [{"limit_type": "per_occurrence", "amount": _v(f"${amount:,}", page, amount),
                       "description": _v(description, page)}]}
    if links:
        row["applies_to"] = links
    return row


def _merged(policy_row, location_row):
    return merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2, 3], leads=True, extraction={"coverages": [policy_row]}),
        PolicyWindow(group="arrays", pages=[4, 5], leads=False, extraction={
            "locations": [{"unit_id": "loc_1", "location_number": _v("1", 4, 1)}], "coverages": [location_row]}),
    ], lob="boppr").extraction["coverages"]


def test_the_policys_coverage_and_a_locations_of_other_limits_stay_two():
    rows = _merged(_coverage(50000, "ANY ONE PREMISES", 2), _coverage(300000, "LIMIT OF INSURANCE", 4, ["loc_1"]))
    assert sorted(row["limits"][0]["amount"]["parsed"] for row in rows) == [50000, 300000]


def test_a_coverage_read_without_its_link_still_joins_the_linked_reading():
    rows = _merged(_coverage(300000, "LIMIT OF INSURANCE", 2), _coverage(300000, "LIMIT OF INSURANCE", 4, ["loc_1"]))
    assert len(rows) == 1 and rows[0]["applies_to"]
    without_limits = _coverage(300000, "LIMIT OF INSURANCE", 2)
    del without_limits["limits"]
    assert len(_merged(without_limits, _coverage(300000, "LIMIT OF INSURANCE", 4, ["loc_1"]))) == 1


def _site(page):
    return {"locations": [{"unit_id": "loc_1", "location_number": _v("1", page, 1)}],
            "buildings": [{"unit_id": "bldg_1", "location_ref": "loc_1", "building_number": _v("1", page, 1)}]}


def test_a_coverage_read_with_its_building_and_with_its_location_is_one_row_linked_to_the_building():
    """Coterie: the window holding the building links it, the next window, without the building, its location."""
    with_building = {**_site(4), "coverages": [_coverage(7000, "LIMIT", 5, ["bldg_1"])]}
    with_location = {"locations": [{"unit_id": "loc_1", "location_number": _v("1", 5, 1)}],
                     "coverages": [_coverage(7000, "LIMIT", 5, ["loc_1"])]}
    wording = {"coverages": [_coverage(7000, "LIMIT", 30)]}
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[4, 5], leads=True, extraction=with_building),
        PolicyWindow(group="arrays", pages=[5, 6, 7, 8], leads=False, extraction=with_location),
        PolicyWindow(group="arrays", pages=[29, 30, 31], leads=False, extraction=wording),
    ], lob="boppr").extraction
    assert len(merged["coverages"]) == 1
    building = merged["buildings"][0]["unit_id"]
    assert merged["coverages"][0]["applies_to"] == [building]


def test_a_limit_line_read_in_halves_still_joins_the_linked_reading():
    """Merchants: the amount read in one window, the wording "CSL" in another."""
    amount_only = _coverage(300000, "CSL", 4, ["loc_1"])
    del amount_only["limits"][0]["description"]
    wording_only = _coverage(300000, "CSL", 2)
    del wording_only["limits"][0]["amount"]
    assert len(_merged(wording_only, amount_only)) == 1


def test_the_same_amount_under_other_wording_is_another_coverage():
    """NYCM endorsement: the policy's $50,000 any one premises, and location 1's $50,000 limit of insurance."""
    rows = _merged(_coverage(50000, "ANY ONE PREMISES", 2), _coverage(50000, "LIMIT OF INSURANCE", 3, ["loc_1"]))
    assert sorted(row["limits"][0]["description"]["raw"] for row in rows) == ["ANY ONE PREMISES", "LIMIT OF INSURANCE"]


def _place(unit_id, page, **parts):
    address = {"street": _v("114 SOUTH SHORE ROAD", page), "city": _v("OLD FORGE", page), "state": _v("NY", page),
               "postal_code": _v("13420", page)}
    address.update({key: _v(value, page) for key, value in parts.items()})
    return {"unit_id": unit_id, "address": address}


def _places(*windows):
    return merge_policy_windows([
        PolicyWindow(group="arrays", pages=[page], leads=index == 0, extraction={"locations": rows})
        for index, (page, rows) in enumerate(windows)], lob="boppr").extraction["locations"]


def test_one_address_read_with_its_county_and_without_is_one_location():
    """Utica First: the county printed on the declarations only."""
    assert len(_places((4, [_place("loc_1", 4, county="Herkimer")]), (88, [_place("loc_1", 88)]))) == 1


def test_two_streets_or_two_counties_are_still_two_locations():
    assert len(_places((4, [_place("loc_1", 4)]), (9, [_place("loc_1", 9, street="9 MAIN ST")]))) == 2
    assert len(_places((4, [_place("loc_1", 4, county="Herkimer")]), (9, [_place("loc_1", 9, county="Oneida")]))) == 2


def test_two_location_numbers_still_decide():
    first, second = _place("loc_1", 4), _place("loc_1", 9, county="Herkimer")
    first["location_number"], second["location_number"] = _v("1", 4, 1), _v("2", 9, 2)
    assert len(_places((4, [first]), (9, [second]))) == 2
