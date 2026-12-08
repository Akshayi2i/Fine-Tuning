"""What the merge lost on the first cycle 3 delivery batch (perfect-answer test, 2026-12-08).

* 1. A form number whose last digits look like an edition ("PI PR 01 20") is not cut when the row states its own,
  other edition ("05 24"): cut, every "PI PR" form of that edition was one row. A row stating no edition is filed
  under the number cut and whole, so the same form read with and without its edition is still one row.
* 2. Two coverages that share only a location, each on a building of its own, are two coverages.
* 3. A form names its building's location as well as the building: "Loc 1/Bldg 1" and "Loc 2/Bldg 1" are two
  buildings numbered 1.
* 5. A premium line read by two windows on different pages - its name and amount, then its name and rate - is one
  line; two different lines of one name on one page stay two.
* 6. A coverage read once with all its limit lines and once with some is one coverage, with all of them.
"""

from __future__ import annotations

from common.schemas import resolved_schema
from data_pipeline.dataset_builder.policy_windows import with_unit_numbers
from serving.policy_merge import PolicyWindow, _form_identities, _form_identity, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


def _form(number, page, edition=None, title="Coverage"):
    row = {"form_number": _v(number, page), "title": _v(title, page)}
    if edition is not None:
        row["edition_date"] = _v(edition, page)
    return row


def _merged_forms(*windows, lob="commercial_package"):
    return merge_policy_windows([
        PolicyWindow(group="forms", pages=pages, leads=index == 0, extraction={"forms_and_endorsements": list(rows)})
        for index, (pages, rows) in enumerate(windows)
    ], lob=lob).extraction["forms_and_endorsements"]


# --------------------------------------------------------------------------
# 1. A number is not cut against the edition the row states
# --------------------------------------------------------------------------


def test_numbers_ending_in_digit_pairs_are_different_forms_of_one_edition():
    forms = _merged_forms(([1, 2], [_form("PI PR 01 00", 2, "05 24"), _form("PI PR 01 20", 2, "05 24"),
                                    _form("PI PR 01 30", 2, "05 24")]))
    assert [form["form_number"]["raw"] for form in forms] == ["PI PR 01 00", "PI PR 01 20", "PI PR 01 30"]


def test_an_edition_carried_in_the_number_still_joins_the_same_form():
    """The number with its edition ("SP 30 23 10 18") and the number with a year ("SP 30 23", "2018")."""
    assert _form_identity(_form("SP 30 23 10 18", 1, "10/18"))[0] == _form_identity(_form("SP 30 23", 1, "2018"))[0]
    assert len(_merged_forms(([1, 2], [_form("SP 30 23 10 18", 1, "10/18")]),
                             ([2, 3], [_form("SP 30 23", 3, "2018")]))) == 1


def test_a_form_read_with_and_without_its_edition_is_one_row_in_either_order():
    with_edition, without = _form("DEC MA 0502", 2, "01/11"), _form("DEC MA 0502", 6)
    assert len(_merged_forms(([1, 2], [with_edition]), ([5, 6], [without]))) == 1
    assert len(_merged_forms(([5, 6], [_form("DEC MA 0502", 6)]), ([1, 2], [_form("DEC MA 0502", 2, "01/11")]))) == 1


def test_a_row_without_an_edition_is_filed_under_the_number_cut_and_whole():
    readings = [reading[0] for reading in _form_identities(_form("DEC MA 0502", 1))]
    assert readings == ["decma", "decma0502"]
    assert [reading[0] for reading in _form_identities(_form("CG 00 01", 1))] == ["cg0001"]


# --------------------------------------------------------------------------
# 2. A shared location is no overlap between two buildings' coverages
# --------------------------------------------------------------------------


def _building_coverage(building, page):
    return {"coverage_code": "BOPPR_DEBRIS_REMOVAL", "applies_to": ["loc_1", building],
            "limits": [{"limit_type": "per_occurrence", "amount": _v("$24,925", page, 24925)}]}


def test_two_buildings_coverages_at_one_location_stay_two():
    merged = merge_policy_windows([PolicyWindow(group="arrays", pages=[1, 2], leads=True, extraction={
        "locations": [{"unit_id": "loc_1", "location_number": _v("1", 1)}],
        "buildings": [{"unit_id": "bldg_1", "location_ref": "loc_1", "building_number": _v("1", 1, 1)},
                      {"unit_id": "bldg_2", "location_ref": "loc_1", "building_number": _v("2", 2, 2)}],
        "coverages": [_building_coverage("bldg_1", 1), _building_coverage("bldg_2", 2)],
    })], lob="boppr").extraction
    assert len(merged["coverages"]) == 2


# --------------------------------------------------------------------------
# 3. A form names its building's location too
# --------------------------------------------------------------------------


def _form_fields(lob):
    return resolved_schema("policy", None, lob, "forms")["$defs"]["Form"]["properties"]


def test_a_line_with_buildings_lets_the_model_name_the_location_of_a_forms_building():
    assert "location_number" in _form_fields("boppr")
    assert "location_number" not in _form_fields("gl")


def _sites():
    """Three buildings numbered 1, at locations 1, 2 and 3."""
    return {
        "locations": [{"unit_id": f"loc_{n}", "location_number": _v(str(n), 1, n)} for n in (1, 2, 3)],
        "buildings": [{"unit_id": f"bldg_{n}", "location_ref": f"loc_{n}", "building_number": _v("1", 1, 1)}
                      for n in (1, 2, 3)],
    }


def test_training_teaches_a_forms_location_and_building_numbers():
    gold = {**_sites(), "forms_and_endorsements": [
        {**_form("SF-3", 2, "0916", "Causes of Loss"), "applies_to": [f"bldg_{n}"]} for n in (1, 2, 3)]}
    forms = with_unit_numbers(gold, "boppr")["forms_and_endorsements"]
    assert [(form["location_number"]["raw"], form["building_number"]["raw"]) for form in forms] == [
        ("1", "1"), ("2", "1"), ("3", "1")]


def test_one_form_for_three_buildings_numbered_1_at_three_locations_stays_three_and_is_linked():
    def served(location):
        return {**_form("SF-3", 2, "0916", "Causes of Loss"), "location_number": _v(location, 2),
                "building_number": _v("1", 2)}

    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2], leads=True, extraction=_sites()),
        PolicyWindow(group="forms", pages=[1, 2], extraction={"forms_and_endorsements": [
            served("1"), served("2"), served("3")]}),
    ], lob="boppr").extraction
    forms = merged["forms_and_endorsements"]
    assert [form.get("applies_to") for form in forms] == [["bldg_1"], ["bldg_2"], ["bldg_3"]]
    assert not any("location_number" in form or "building_number" in form for form in forms)


# --------------------------------------------------------------------------
# 5. Premium lines join on their name across pages
# --------------------------------------------------------------------------


def _line(page, description, **values):
    row = {"description": _v(description, page)}
    row.update({name: _v(str(value), page, value) for name, value in values.items()})
    return row


def _items(*windows):
    return merge_policy_windows([
        PolicyWindow(group="decl", pages=pages, leads=index == 0, extraction={"premium": {"items": list(rows)}})
        for index, (pages, rows) in enumerate(windows)
    ], lob="wc").extraction["premium"]["items"]


def test_a_premium_line_read_on_two_pages_is_one_line():
    items = _items(([9, 10, 11], [_line(10, "Expense Constant", amount=200), _line(10, "Catastrophe", amount=2)]),
                   ([11, 12, 13], [_line(12, "Expense Constant"), _line(12, "Catastrophe", rate=0.003)]))
    assert len(items) == 2
    catastrophe = next(item for item in items if item["description"]["raw"] == "Catastrophe")
    assert catastrophe["amount"]["parsed"] == 2 and catastrophe["rate"]["parsed"] == 0.003


def test_two_different_lines_of_one_name_on_one_page_stay_two():
    items = _items(([30, 31, 32], [_line(32, "Products/Completed Operations", rate=12.357),
                                    _line(32, "Products/Completed Operations", rate=12.357, amount=10998)]))
    assert len(items) == 2


def test_lines_of_one_name_and_different_amounts_stay_two():
    items = _items(([9, 10], [_line(10, "Terrorism", amount=15)]), ([11, 12], [_line(12, "Terrorism", amount=30)]))
    assert len(items) == 2


# --------------------------------------------------------------------------
# 6. A coverage read with fewer of its limit lines
# --------------------------------------------------------------------------


def test_a_coverage_read_with_some_of_its_limit_lines_is_one_row_with_all():
    def pip(page, links, *limits):
        return {"coverage_code": "X_PIP", "applies_to": links, "limits": list(limits)}

    stated = {"limit_type": "other", "description": _v("SEPARATELY STATED IN EACH P.I.P.", 4)}
    per_person = {"limit_type": "per_person", "amount": _v("$50,000", 4, 50000)}
    vehicles = [{"unit_id": f"veh_{n}", "vehicle_number": _v(str(n), 4, n)} for n in (1, 2, 3)]
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2, 3, 4, 5], leads=True, extraction={
            "vehicles": vehicles[:2], "coverages": [pip(4, ["veh_1", "veh_2"], stated, per_person)]}),
        PolicyWindow(group="arrays", pages=[5, 6, 7], extraction={
            "vehicles": vehicles, "coverages": [pip(5, ["veh_1", "veh_2", "veh_3"], dict(per_person))]}),
    ], lob="auto").extraction
    assert len(merged["coverages"]) == 1
    assert len(merged["coverages"][0]["limits"]) == 2
    assert len(merged["coverages"][0]["applies_to"]) == 3
