"""The auto and gl rows the perfect-answer test lost (2026-12-07).

* A. Two lenders of one name at different addresses are two parties: the merge compared a row's own values and never
  its address, so "M&T Bank" at a Buffalo PO box and at a Baltimore one became one.
* B. One coverage read by two windows that each saw some of its vehicles is one row, its links united.
* C. A rating row is taught where its class is printed, not on the declarations page that prints only its state.
* D. A party's rank and address read away from its name join the party whose address it is.
"""

from __future__ import annotations

from contracts.window_plan import PolicyWindowPlan
from data_pipeline.dataset_builder.policy_windows import TargetReport, window_target
from serving.policy_merge import (
    MergedPolicy,
    PolicyWindow,
    _disagree,
    join_owned_pieces,
    merge_policy_windows,
)


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


def _address(street, city, state, page):
    return {"street": _v(street, page), "city": _v(city, page), "state": _v(state, page)}


def _party(name, street, city, state, page, rank=None):
    row = {"role": "loss_payee", "name": _v(name, page), "address": _address(street, city, state, page)}
    if rank is not None:
        row["rank"] = _v(rank, page)
    return row


# --------------------------------------------------------------------------
# A. A nested block is compared
# --------------------------------------------------------------------------


def test_two_lenders_of_one_name_at_different_addresses_stay_two():
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[7], leads=True,
                     extraction={"interested_parties": [_party("M&T Bank", "PO BOX 767", "BUFFALO", "NY", 7)]}),
        PolicyWindow(group="arrays", pages=[10], extraction={
            "interested_parties": [_party("M & T BANK", "PO BOX 37258", "BALTIMORE", "MD", 10)]}),
    ], lob="auto")
    streets = sorted(p["address"]["street"]["raw"] for p in merged.extraction["interested_parties"])
    assert streets == ["PO BOX 37258", "PO BOX 767"]


def test_one_lender_read_twice_at_one_address_is_one():
    merged = merge_policy_windows([
        PolicyWindow(group="arrays", pages=[6, 7], leads=True,
                     extraction={"interested_parties": [_party("ALLY FINANCIAL", "PO BOX 8143", "COCKEYSVILLE", "MD", 7)]}),
        PolicyWindow(group="arrays", pages=[7, 8], extraction={
            "interested_parties": [_party("ALLY FINANCIAL", "PO BOX 8143", "COCKEYSVILLE", "MD", 7)]}),
    ], lob="auto")
    assert len(merged.extraction["interested_parties"]) == 1


def test_disagree_reads_a_nested_block_and_ignores_what_only_one_states():
    a = {"name": _v("M&T Bank", 7), "address": _address("PO BOX 767", "BUFFALO", "NY", 7)}
    b = {"name": _v("M&T Bank", 10), "address": _address("PO BOX 37258", "BALTIMORE", "MD", 10)}
    c = {"name": _v("M&T Bank", 3)}
    assert _disagree(a, b, "interested_parties")
    assert not _disagree(a, c, "interested_parties")


# --------------------------------------------------------------------------
# B. One coverage, its vehicles read by two windows
# --------------------------------------------------------------------------


def _vehicles(*numbers, page):
    return [{"unit_id": f"veh_{i}", "vehicle_number": _v(n, page, int(n))} for i, n in enumerate(numbers, start=1)]


def _pip(page, links, amount="$100,000"):
    return {"coverage_id": "cov_1", "coverage_code": "AU_ADDITIONAL_PIP",
            "coverage_name": _v("ADDITIONAL PERSONAL INJURY PROTECTION", page), "applies_to": links,
            "limits": [{"limit_type": "per_person", "amount": _v(amount, page)}]}


def _pip_windows(second_amount="$100,000", second_numbers=("2", "3")):
    return merge_policy_windows([
        PolicyWindow(group="arrays", pages=[15, 16], leads=True, extraction={
            "vehicles": _vehicles("1", "2", page=15), "coverages": [_pip(15, ["veh_1", "veh_2"])]}),
        PolicyWindow(group="arrays", pages=[16, 17], extraction={
            "vehicles": _vehicles(*second_numbers, page=16),
            "coverages": [_pip(16, ["veh_1", "veh_2"], second_amount)]}),
    ], lob="auto").extraction


def test_one_coverage_whose_vehicles_two_windows_read_is_one_row():
    out = _pip_windows()
    assert len(out["coverages"]) == 1
    assert len(out["coverages"][0]["applies_to"]) == 3


def test_a_coverage_with_other_limits_stays_its_own_row():
    assert len(_pip_windows(second_amount="$50,000")["coverages"]) == 2


def test_a_coverage_on_other_vehicles_stays_its_own_row():
    assert len(_pip_windows(second_numbers=("3", "4"))["coverages"]) == 2


# --------------------------------------------------------------------------
# C. A rating row is taught where its class is printed
# --------------------------------------------------------------------------


_RATED = {"rating_exposures": [{
    "location_ref": "loc_1", "state": _v("PA", 1), "class_code": _v("12841", 18),
    "class_description": _v("Florists", 18), "exposure_amount": _v("2,923", 18, 2923), "premium": _v("$31.00", 18, 31.0)}]}


def _taught(pages):
    plan = PolicyWindowPlan("arrays", 0, tuple(pages), single=False)
    return window_target(_RATED, "gl", plan, TargetReport()).get("rating_exposures")


def test_the_declarations_window_does_not_teach_a_rating_row_of_only_its_state():
    assert not _taught([1, 2, 3])


def test_the_rating_schedule_window_teaches_the_row():
    rows = _taught([17, 18, 19])
    assert rows and rows[0]["class_code"]["raw"] == "12841"


# --------------------------------------------------------------------------
# D. A party's piece joins by its address
# --------------------------------------------------------------------------


def test_a_partys_rank_and_address_join_the_party_at_that_address():
    report = MergedPolicy()
    parties = [_party("ADIRONDACK BANK", "185 GENESEE STREET", "Utica", "NY", 3),
               _party("ADMAR SUPPLE AND ITS AFFILIATES", "1950 BRIGHTON HENRIETTA", "Rochester", "NY", 3),
               {"role": "loss_payee", "rank": _v("2", 7),
                "address": _address("1950 BRIGHTON HENRIETTA", "Rochester", "NY", 7)}]
    extraction = {"interested_parties": parties}
    join_owned_pieces(extraction, report, "gl")
    rows = extraction["interested_parties"]
    assert len(rows) == 2
    assert rows[1]["rank"]["raw"] == "2"


def test_a_piece_of_only_a_rank_stays_apart():
    report = MergedPolicy()
    extraction = {"interested_parties": [
        _party("ADIRONDACK BANK", "185 GENESEE STREET", "Utica", "NY", 3),
        _party("ADMAR SUPPLE AND ITS AFFILIATES", "1950 BRIGHTON HENRIETTA", "Rochester", "NY", 3),
        {"role": "loss_payee", "rank": _v("3", 7)}]}
    join_owned_pieces(extraction, report, "gl")
    assert len(extraction["interested_parties"]) == 3
