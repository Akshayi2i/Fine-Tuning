"""Forms keep their building; rating rows keep their class (decision 2026-12-07, the perfect-answer ceiling, boppr).

* The forms group reads the forms and not the buildings, so a form listed for buildings 1, 2 and 3 lost its links and
  came back as one row (one boppr policy's 34 form rows served as 27). The model now writes the building's printed
  number on the form (a field only the model view holds); the merge keeps the rows apart by it, links them, and
  removes it - the premium lines' vehicle number, the same way (tests/test_premium_vehicle_numbers.py).
* Rating rows are keyed on class code, location and rating column: two classes under one code at one location were
  one row. Two stated descriptions, neither the start of the other, now keep them apart.
"""

from __future__ import annotations

from common.schemas import resolved_schema
from data_pipeline.dataset_builder.policy_windows import with_unit_numbers
from serving.policy_merge import PolicyWindow, link_unit_numbers, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


# --------------------------------------------------------------------------
# The model view
# --------------------------------------------------------------------------


def _form_fields(lob):
    return resolved_schema("policy", None, lob, "forms")["$defs"]["Form"]["properties"]


def test_a_line_with_buildings_lets_the_model_name_a_forms_building():
    for lob in ("boppr", "bopgl", "dwelling_fire"):
        assert "building_number" in _form_fields(lob)


def test_a_line_without_buildings_is_not_asked_for_one():
    for lob in ("gl", "wc", "auto"):
        assert "building_number" not in _form_fields(lob)


def test_the_clients_schema_is_not_changed():
    from common.schemas import _schema_for_key, schema_key

    client = _schema_for_key(schema_key("policy", None, "boppr"))
    assert "building_number" not in client["$defs"]["Form"]["properties"]


# --------------------------------------------------------------------------
# Training: the gold's link becomes the building's printed number
# --------------------------------------------------------------------------


def _form(number, page, *links):
    row = {"form_number": _v(number, page), "edition_date": _v("07/96", page),
           "title": _v("Replacement Cost Provision", page), "form_type": "endorsement"}
    if links:
        row["applies_to"] = list(links)
    return row


def _gold():
    return {
        "buildings": [{"unit_id": "bldg_1", "building_number": _v("1", 3, 1)},
                      {"unit_id": "bldg_2", "building_number": _v("2", 3, 2)},
                      {"unit_id": "bldg_3"}],
        "forms_and_endorsements": [
            _form("SF-27A", 2, "bldg_1"), _form("SF-27A", 2, "bldg_2"), _form("SF-27A", 2, "bldg_3"),
            _form("SF-99", 2), _form("SF-3", 2, "bldg_1", "bldg_2"),
        ],
    }


def test_a_form_of_one_building_is_taught_its_number_on_its_own_page():
    forms = with_unit_numbers(_gold(), "boppr")["forms_and_endorsements"]
    assert forms[0]["building_number"] == {"raw": "1", "parsed": 1, "page_ref": [2]}
    assert forms[1]["building_number"]["raw"] == "2"
    assert "building_number" not in forms[2]                                 # its building prints no number
    assert "building_number" not in forms[3]                                 # the whole policy's
    assert "building_number" not in forms[4]                                 # two buildings: no one number


def test_a_number_its_page_does_not_print_is_not_taught():
    forms = with_unit_numbers(_gold(), "boppr", printed_pages=lambda value: set())["forms_and_endorsements"]
    assert not any("building_number" in form for form in forms)


def test_the_gold_is_not_changed_and_other_lines_are_left_alone():
    gold = _gold()
    with_unit_numbers(gold, "boppr")
    assert "building_number" not in gold["forms_and_endorsements"][0]
    assert with_unit_numbers(gold, "gl") is gold


# --------------------------------------------------------------------------
# Serving: the number keeps two buildings' forms apart, then becomes the link
# --------------------------------------------------------------------------


def _buildings(*numbers, page):
    return [{"unit_id": f"bldg_{i}", "building_number": _v(n, page)} for i, n in enumerate(numbers, start=1)]


def _served_form(number, page, building=None):
    row = {"form_number": _v(number, page), "edition_date": _v("07/96", page),
           "title": _v("Replacement Cost Provision", page)}
    if building:
        row["building_number"] = _v(building, page)
    return row


def test_one_form_for_three_buildings_stays_three_rows_and_is_linked():
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2, 3], leads=True,
                     extraction={"buildings": _buildings("1", "2", "3", page=3)}),
        PolicyWindow(group="forms", pages=[1, 2, 3], extraction={"forms_and_endorsements": [
            _served_form("SF-27A", 2, "1"), _served_form("SF-27A", 2, "2"), _served_form("SF-27A", 2, "003")]}),
    ], lob="boppr")
    forms = merged.extraction["forms_and_endorsements"]
    assert [form.get("applies_to") for form in forms] == [["bldg_1"], ["bldg_2"], ["bldg_3"]]
    assert not any("building_number" in form for form in forms)              # the client's schema, as served


def test_a_form_read_on_its_own_page_joins_the_scheduled_row():
    """The form's own page names no building: one row, not an extra one."""
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2], leads=True, extraction={"buildings": _buildings("1", page=2)}),
        PolicyWindow(group="forms", pages=[1, 2], extraction={"forms_and_endorsements": [
            _served_form("SF-27A", 2, "1")]}),
        PolicyWindow(group="forms", pages=[2, 3, 4], extraction={"forms_and_endorsements": [
            _served_form("SF-27A", 4)]}),
    ], lob="boppr")
    forms = merged.extraction["forms_and_endorsements"]
    assert len(forms) == 1
    assert forms[0]["applies_to"] == ["bldg_1"]


def test_the_same_buildings_form_read_twice_is_one_row():
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2, 3], leads=True, extraction={"buildings": _buildings("1", page=2)}),
        PolicyWindow(group="forms", pages=[1, 2], extraction={"forms_and_endorsements": [
            _served_form("SF-27A", 2, "1")]}),
        PolicyWindow(group="forms", pages=[2, 3], extraction={"forms_and_endorsements": [
            _served_form("SF-27A", 2, "1")]}),
    ], lob="boppr")
    assert len(merged.extraction["forms_and_endorsements"]) == 1


def test_a_building_number_no_building_has_links_nothing_and_is_reported():
    extraction = {"buildings": _buildings("1", page=2),
                  "forms_and_endorsements": [_served_form("SF-27A", 2, "9")]}
    assert link_unit_numbers(extraction) == ["forms_and_endorsements[0].building_number=9"]
    assert "applies_to" not in extraction["forms_and_endorsements"][0]
    assert "building_number" not in extraction["forms_and_endorsements"][0]


# --------------------------------------------------------------------------
# Rating rows: one class code, two classes
# --------------------------------------------------------------------------


def _rating(description, page, premium=200):
    row = {"location_ref": "loc_1", "class_code": _v("49950", page), "exposure_amount": _v("6", page, 6),
           "premium": _v(f"${premium}", page, premium), "rating_component": "premises_operations"}
    if description is not None:
        row["class_description"] = _v(description, page)
    return row


def _rated(*windows):
    """Each window reads the location its rows are rated at, as a rating schedule prints it."""
    def location():
        return [{"unit_id": "loc_1", "location_number": _v("1", 2)}]

    return merge_policy_windows([
        PolicyWindow(group="arrays", pages=[1, 2], leads=True,
                     extraction={"locations": location(), "rating_exposures": list(windows[0])}),
        *(PolicyWindow(group="arrays", pages=[2, 3], extraction={"locations": location(), "rating_exposures": list(rows)})
          for rows in windows[1:]),
    ], lob="boppr").extraction["rating_exposures"]


def test_two_classes_under_one_code_stay_two_rows():
    rows = _rated([_rating("Additional Insured - Designated Person", 2),
                   _rating("Primary and Non-Contributory wording for Scheduled Entities", 2)])
    assert len(rows) == 2


def test_a_class_read_again_without_its_description_is_one_row():
    rows = _rated([_rating("Additional Insured - Designated Person", 2)], [_rating(None, 2)])
    assert len(rows) == 1


def test_a_description_cut_short_is_the_same_class():
    rows = _rated([_rating("Additional Insured - Designated Person", 2)], [_rating("Additional Insured -", 2)])
    assert len(rows) == 1
