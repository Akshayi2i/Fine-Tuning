"""One vehicle read as two: same VIN, two numbers (smoke check 2026-12-13, auto policy_0002).

The model numbered the GMC "1" from page 1's "Vehicle 001 Is Eliminated" and "2" from page 7's schedule, where
the number is printed on the VIN's own row. The merge kept both rows. Now rows of one VIN that differ only in
their number join under the number cited on a page the VIN is cited on - and stay apart whenever that is not
one row, or anything else differs.
"""

from __future__ import annotations

import copy

from common.canonical import values_view
from serving.policy_merge import PolicyWindow, merge_policy_windows

VIN = "1GTR9AEF9MZ118307"


def _v(raw, *pages, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": list(pages)}


def _merge(*windows):
    built = [PolicyWindow("arrays", sorted({p for p in pages}), copy.deepcopy(answer)) for pages, answer in windows]
    return merge_policy_windows(built, lob="personal_auto")


def _declarations(number="1", number_page=1, vin_page=3, **extra):
    return ([1, 3], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v(number, number_page),
                                   "year": _v("2021", vin_page, parsed=2021), "make": _v("GMC", vin_page),
                                   "vin": _v(VIN, vin_page), **extra}],
                     "coverages": [{"coverage_id": "cov_1", "coverage_name": _v("Collision", 1),
                                    "applies_to": ["veh_1"], "premium": _v("$521.00", 1, parsed=521.0)}]})


def _schedule(number="2", page=7, **extra):
    return ([7], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v(number, page),
                                "year": _v("2021", page, parsed=2021), "make": _v("GMC", page),
                                "model": _v("SIERRA", page), "vin": _v(VIN, page), **extra}]})


def test_one_vin_with_two_numbers_is_one_vehicle_numbered_as_printed_beside_its_vin():
    merged = _merge(_declarations(), _schedule())
    vehicles = merged.extraction["vehicles"]
    assert len(vehicles) == 1
    vehicle = values_view(vehicles[0])
    assert vehicle["vehicle_number"] == "2" and vehicle["vin"] == VIN and vehicle["model"] == "SIERRA"
    # The coverage read beside the dropped number follows its vehicle.
    coverage, = merged.extraction["coverages"]
    assert coverage["applies_to"] == [vehicles[0]["unit_id"]]


def test_the_order_the_windows_come_in_does_not_change_the_number():
    merged = _merge(_schedule(), _declarations())
    assert [values_view(v["vehicle_number"]) for v in merged.extraction["vehicles"]] == ["2"]


def test_no_number_beside_the_vin_leaves_both_rows():
    """Neither number is cited where the VIN is: which is the vehicle's cannot be known."""
    elsewhere = ([6, 7], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("2", 6), "vin": _v(VIN, 7),
                                        "make": _v("GMC", 7)}]})
    assert len(_merge(_declarations(), elsewhere).extraction["vehicles"]) == 2


def test_both_numbers_beside_the_vin_leaves_both_rows():
    merged = _merge(_declarations(number_page=3), _schedule())
    assert len(merged.extraction["vehicles"]) == 2


def test_another_difference_keeps_them_apart():
    differs = ([7], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("2", 7),
                                   "year": _v("2022", 7, parsed=2022), "make": _v("GMC", 7), "vin": _v(VIN, 7)}]})
    assert len(_merge(_declarations(), differs).extraction["vehicles"]) == 2


def test_a_short_vin_is_never_joined_on():
    short = "8307"
    first = ([1, 3], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("1", 1), "vin": _v(short, 3)}]})
    second = ([7], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("2", 7), "vin": _v(short, 7)}]})
    assert len(_merge(first, second).extraction["vehicles"]) == 2


def test_two_vehicles_with_their_own_vins_are_untouched():
    other = ([7], {"vehicles": [{"unit_id": "veh_1", "vehicle_number": _v("3", 7), "vin": _v("5FPYK3F56TB046544", 7),
                                 "make": _v("HOND", 7)}]})
    merged = _merge(_declarations(number_page=3), other)
    assert sorted(values_view(v["vehicle_number"]) for v in merged.extraction["vehicles"]) == ["1", "3"]
