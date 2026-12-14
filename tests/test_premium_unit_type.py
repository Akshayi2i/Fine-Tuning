"""premium.items[].unit_type as the schema reads it (user, 2026-12-13: "code derives it").

CHANGELOG_auto.md ("How a business auto policy is held"): an auto's premium BY COVERAGE is a premium item with
``unit_type: coverage``, ``coverage_code`` and ``applies_to`` the vehicle; the auto's TOTAL is a ``unit_type: vehicle``
item. The cycle-3 labels disagreed (auto items for one coverage on one vehicle: 622 "vehicle", 576 "coverage"; personal
auto, dwelling fire and homeowners empty). The rule runs in the shared label rules, so the labels and a served answer
end up the same. The first version (2026-12-13) put a coverage on a vehicle as "vehicle"; corrected 2026-12-14."""

from __future__ import annotations

from contracts.label_rules import apply_label_rules, derive_premium_unit_types


def _amount(value: int) -> dict:
    return {"raw": f"${value}", "parsed": value, "confidence": {"score": 1.0, "source": "vlm"}, "page_ref": [1],
            "flagged": False}


def _gold(*items: dict) -> dict:
    return {
        "vehicles": [{"unit_id": "veh_1"}, {"unit_id": "veh_2"}],
        "buildings": [{"unit_id": "bldg_1"}],
        "locations": [{"unit_id": "loc_1"}],
        "premium": {"items": [{"amount": _amount(100), **item} for item in items]},
    }


def _types(gold: dict) -> list:
    return [item.get("unit_type") for item in gold["premium"]["items"]]


def test_a_coverage_premium_on_a_vehicle_is_a_coverage_premium_whatever_the_label_said():
    gold = _gold({"coverage_code": "X_VEHICLE_LIABILITY", "applies_to": ["veh_1"], "unit_type": "coverage"},
                 {"coverage_code": "X_VEHICLE_LIABILITY", "applies_to": ["veh_2"], "unit_type": "vehicle"},
                 {"coverage_code": "X_COLLISION", "applies_to": ["veh_1"]})
    notes = derive_premium_unit_types(gold)
    assert _types(gold) == ["coverage", "coverage", "coverage"]
    assert [kind for kind, _ in notes] == ["premium unit type from its link"] * 2   # the one already right: no note


def test_a_unit_total_with_no_coverage_code_takes_the_unit_type():
    gold = _gold({"applies_to": ["veh_1"]}, {"applies_to": ["bldg_1"], "unit_type": "coverage"},
                 {"applies_to": ["loc_1"]}, {"applies_to": ["veh_1", "veh_2"]})
    derive_premium_unit_types(gold)
    assert _types(gold) == ["vehicle", "building", "location", "vehicle"]


def test_a_coverage_premium_with_no_unit_is_a_coverage_premium():
    gold = _gold({"coverage_code": "X_TERRORISM"}, {"coverage_code": "X_DWELLING", "applies_to": ["bldg_1"]})
    derive_premium_unit_types(gold)
    assert _types(gold) == ["coverage", "coverage"]


def test_what_cannot_be_settled_is_left_as_labelled():
    gold = _gold({"unit_type": "policy"},                                  # no code, no link
                 {},                                                       # no code, no link, no label
                 {"applies_to": ["veh_1", "bldg_1"]},                      # no code, units of two kinds
                 {"applies_to": ["veh_9"], "unit_type": "part"})           # no code, a unit not in the answer
    assert derive_premium_unit_types(gold) == []
    assert _types(gold) == ["policy", None, None, "part"]


def test_an_answer_with_no_premium_is_left_alone():
    gold = {"vehicles": [{"unit_id": "veh_1"}]}
    assert derive_premium_unit_types(gold) == [] and gold == {"vehicles": [{"unit_id": "veh_1"}]}


def test_the_unit_type_follows_a_link_the_rules_move_from_a_location_to_its_building():
    gold = _gold({"applies_to": ["loc_1"], "unit_type": "location"})
    apply_label_rules(gold, {})
    assert gold["premium"]["items"][0]["applies_to"] == ["bldg_1"] and _types(gold) == ["building"]


def test_the_shared_rules_apply_it_so_labels_and_served_answers_agree():
    gold = _gold({"coverage_code": "X_VEHICLE_LIABILITY", "applies_to": ["veh_1"], "unit_type": "vehicle"})
    notes = apply_label_rules(gold, {})
    assert _types(gold) == ["coverage"]
    assert ("premium unit type from its link", "premium.items[0].unit_type 'vehicle' -> 'coverage'") in notes
