"""Premium lines keep their vehicle (decision 2026-12-07, the perfect-answer ceiling).

The declarations group reads the premium and not the vehicles, so a premium line may not link its vehicle; taught
with nothing naming it, "PIP $8.00" for vehicle 3 and for vehicle 9 were one row to the merge, and one auto policy's
221 premium lines served as 56. The model now writes the vehicle's printed number (a field only the model view
holds), and the merge keeps the lines apart by it, links them, and removes it.
"""

from __future__ import annotations

from common.schemas import resolved_schema
from data_pipeline.dataset_builder.policy_windows import with_premium_vehicle_numbers
from serving.policy_merge import PolicyWindow, link_premium_vehicles, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


# --------------------------------------------------------------------------
# The model view
# --------------------------------------------------------------------------


def _premium_item_fields(lob):
    return resolved_schema("policy", None, lob, "decl")["$defs"]["PremiumItem"]["properties"]


def test_a_line_with_vehicles_lets_the_model_name_a_premium_lines_vehicle():
    assert "vehicle_number" in _premium_item_fields("auto")


def test_a_line_without_vehicles_is_not_asked_for_one():
    for lob in ("gl", "wc", "boppr"):
        assert "vehicle_number" not in _premium_item_fields(lob)


def test_the_clients_schema_is_not_changed():
    from common.schemas import _schema_for_key, schema_key

    client = _schema_for_key(schema_key("policy", None, "auto"))
    assert "vehicle_number" not in client["$defs"]["PremiumItem"]["properties"]


# --------------------------------------------------------------------------
# Training: the gold's link becomes the vehicle's printed number
# --------------------------------------------------------------------------


def _gold():
    return {
        "vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("001", 6, 1)},
                     {"unit_id": "veh_2", "vehicle_number": _v("002", 6, 2)},
                     {"unit_id": "veh_3", "vin": _v("1HGCM82633A004352", 6)}],
        "premium": {"items": [
            {"description": _v("Terrorism Coverage", 5), "amount": _v("$377.00", 5, 377), "unit_type": "policy"},
            {"description": _v("Personal Injury Protection", 9), "amount": _v("$8.00", 9, 8),
             "unit_type": "coverage", "applies_to": ["veh_1"]},
            {"description": _v("Personal Injury Protection", 13), "amount": _v("$8.00", 13, 8),
             "unit_type": "coverage", "applies_to": ["veh_2"]},
            {"description": _v("Medical Payments", 14), "amount": _v("$5.00", 14, 5),
             "unit_type": "coverage", "applies_to": ["veh_3"]},
            {"description": _v("Fleet Charge", 15), "amount": _v("$50.00", 15, 50),
             "unit_type": "vehicle", "applies_to": ["veh_1", "veh_2"]},
        ]},
    }


def test_a_premium_line_of_one_vehicle_is_taught_its_number_on_its_own_page():
    items = with_premium_vehicle_numbers(_gold(), "auto")["premium"]["items"]
    assert "vehicle_number" not in items[0]                                   # the whole policy's
    assert items[1]["vehicle_number"] == {"raw": "001", "parsed": 1, "page_ref": [9]}
    assert items[2]["vehicle_number"]["raw"] == "002"
    assert "vehicle_number" not in items[3]                                   # its vehicle prints no number
    assert "vehicle_number" not in items[4]                                   # two vehicles: no one number


def test_a_number_its_page_does_not_print_is_not_taught():
    items = with_premium_vehicle_numbers(_gold(), "auto", printed_pages=lambda value: {13})["premium"]["items"]
    assert "vehicle_number" not in items[1]
    assert items[2]["vehicle_number"]["page_ref"] == [13]


def test_the_gold_is_not_changed_and_other_lines_are_left_alone():
    gold = _gold()
    with_premium_vehicle_numbers(gold, "auto")
    assert "vehicle_number" not in gold["premium"]["items"][1]
    assert with_premium_vehicle_numbers(gold, "gl") is gold


# --------------------------------------------------------------------------
# Serving: the number keeps two vehicles' lines apart, then becomes the link
# --------------------------------------------------------------------------


def _vehicles(*numbers, page):
    return [{"unit_id": f"veh_{i}", "vehicle_number": _v(n, page)} for i, n in enumerate(numbers, start=1)]


def _line(description, amount, page, number=None):
    row = {"description": _v(description, page), "amount": _v(amount, page, float(amount.strip("$"))),
           "unit_type": "coverage" if number else "policy"}
    if number:
        row["vehicle_number"] = _v(number, page)
    return row


def test_two_vehicles_identical_lines_stay_two_rows_and_are_linked():
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[6, 7], extraction={"vehicles": _vehicles("001", "002", "003", page=6)}),
        PolicyWindow(group="decl", pages=[5, 6, 7, 8, 9, 10], leads=True, extraction={"premium": {"items": [
            _line("Terrorism Coverage", "$377.00", 5), _line("Personal Injury Protection", "$8.00", 9, "001")]}}),
        PolicyWindow(group="decl", pages=[10, 11, 12, 13], extraction={"premium": {"items": [
            _line("Personal Injury Protection", "$8.00", 13, "002"),
            _line("Personal Injury Protection", "$8.00", 13, "3")]}}),
    ], lob="auto")
    items = merged.extraction["premium"]["items"]
    assert [item.get("applies_to") for item in items] == [None, ["veh_1"], ["veh_2"], ["veh_3"]]
    assert not any("vehicle_number" in item for item in items)               # the client's schema, as served


def test_a_line_read_twice_through_a_shared_page_is_one_row():
    shared = _line("Terrorism Coverage", "$377.00", 5)
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[5, 6], extraction={"vehicles": _vehicles("001", page=6)}),
        PolicyWindow(group="decl", pages=[1, 2, 3, 4, 5], leads=True, extraction={"premium": {"items": [dict(shared)]}}),
        PolicyWindow(group="decl", pages=[5, 6, 7], extraction={"premium": {"items": [
            dict(shared), _line("Personal Injury Protection", "$8.00", 6, "001")]}}),
    ], lob="auto")
    items = merged.extraction["premium"]["items"]
    assert len(items) == 2
    assert items[1]["applies_to"] == ["veh_1"]


def test_a_number_no_vehicle_has_links_nothing_and_is_reported():
    extraction = {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("001", 6)}],
                  "premium": {"items": [_line("Personal Injury Protection", "$8.00", 9, "007")]}}
    assert link_premium_vehicles(extraction) == ["premium.items[0].vehicle_number=007"]
    assert "applies_to" not in extraction["premium"]["items"][0]
    assert "vehicle_number" not in extraction["premium"]["items"][0]


def test_a_link_the_line_already_has_is_kept():
    item = {**_line("Personal Injury Protection", "$8.00", 9, "001"), "applies_to": ["veh_2"]}
    extraction = {"vehicles": _vehicles("001", "002", page=6), "premium": {"items": [item]}}
    assert link_premium_vehicles(extraction) == []
    assert extraction["premium"]["items"][0]["applies_to"] == ["veh_2"]


# --------------------------------------------------------------------------
# End to end: a gold through the training targets and the merge
# --------------------------------------------------------------------------


def test_a_perfect_answer_keeps_every_premium_line():
    from contracts.window_plan import PolicyWindowPlan
    from data_pipeline.dataset_builder.policy_windows import TargetReport, window_target

    gold = _gold()
    gold["premium"]["items"] = gold["premium"]["items"][:3]
    plans = [PolicyWindowPlan("decl", 0, (5, 6, 7, 8, 9, 10), single=False, leads=True),
             PolicyWindowPlan("decl", 1, (10, 11, 12, 13, 14, 15), single=False),
             PolicyWindowPlan("arrays", 0, (5, 6, 7, 8, 9, 10), single=False),
             PolicyWindowPlan("arrays", 1, (10, 11, 12, 13, 14, 15), single=False)]
    windows = [PolicyWindow(group=p.group, pages=list(p.pages), leads=p.leads,
                            extraction=window_target(gold, "auto", p, TargetReport())) for p in plans]
    items = merge_policy_windows(windows, lob="auto").extraction["premium"]["items"]
    assert len(items) == 3
    assert sorted(tuple(item.get("applies_to") or ()) for item in items) == [(), ("veh_1",), ("veh_2",)]
