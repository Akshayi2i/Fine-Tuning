"""A health plan read by several windows is one plan (perfect-answer ceiling, health, 2026-12-07).

* A plan's name joins its rows: ``plan_name`` was not an identifier the merge trusted, so a plan read by three
  windows stayed three rows.
* A window that shows a plan's contribution and rate but not its name teaches a piece with no name. It joins the
  one named plan that states one of its values the same and nothing different; otherwise it stays as it is.
"""

from __future__ import annotations

from serving.policy_merge import MergedPolicy, PolicyWindow, join_owned_pieces, merge_policy_windows


def _v(raw, page, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


def _plan(page, name=None, plan_type="std", **values):
    row = {"plan_id": "plan_1", "plan_type": plan_type}
    if name is not None:
        row["plan_name"] = _v(name, page)
    for key, raw in values.items():
        row[key] = _v(raw, page)
    return row


def _plans(*windows):
    return merge_policy_windows([
        PolicyWindow(group="lineblk", pages=pages, leads=index == 0, extraction={"benefit_plans": list(rows)})
        for index, (pages, rows) in enumerate(windows)
    ], lob="health").extraction["benefit_plans"]


def _two_plans():
    return [_plan(4, "Statutory Benefits", rate="2.23", rate_basis="per Male"),
            _plan(4, "Paid Family Leave Rider", plan_type="other", rate="0.373%")]


def test_a_plan_read_by_three_windows_is_one_plan():
    plans = _plans(([1, 2, 3, 4], [_plan(4, "Statutory Benefits", rate="2.10")]),
                   ([19, 20, 21], [_plan(21, "Statutory Benefits", contribution="Noncontributory")]),
                   ([23, 24, 25], [_plan(24, "Statutory Benefits")]))
    assert len(plans) == 1
    assert plans[0]["contribution"]["raw"] == "Noncontributory"


def test_two_plans_of_different_names_stay_two():
    assert len(_plans(([1, 2, 3, 4], _two_plans()))) == 2


def test_two_plans_of_one_name_and_different_rates_stay_two():
    plans = _plans(([1, 2, 3, 4], [_plan(4, "Statutory Benefits", rate="2.23")]),
                   ([10, 11], [_plan(11, "Statutory Benefits", rate="2.62")]))
    assert len(plans) == 2


def test_a_piece_with_no_name_joins_the_one_plan_it_matches():
    """The contribution on page 19 and the rate on page 20: only the statutory plan has that rate."""
    plans = _plans(([1, 2, 3, 4], _two_plans()),
                   ([17, 18, 19, 20], [_plan(20, contribution="Noncontributory", rate="2.23")]))
    assert len(plans) == 2
    statutory = next(p for p in plans if p["plan_name"]["raw"] == "Statutory Benefits")
    assert statutory["contribution"]["raw"] == "Noncontributory"


def test_a_piece_matching_two_plans_stays_apart():
    plans = _plans(([1, 2, 3, 4], [_plan(4, "Plan A", rate="1.00"), _plan(4, "Plan B", rate="1.00")]),
                   ([10, 11], [_plan(11, contribution="Noncontributory", rate="1.00")]))
    assert len(plans) == 3


def test_a_piece_sharing_no_value_stays_apart():
    plans = _plans(([1, 2, 3, 4], _two_plans()), ([25, 26], [_plan(26, maximum_benefit="$170")]))
    assert len(plans) == 3


def test_a_piece_whose_type_differs_is_not_joined():
    """It states the statutory plan's rate, but the other plan's type: which plan it is cannot be told."""
    plans = _plans(([1, 2, 3, 4], _two_plans()),
                   ([17, 18, 19, 20], [_plan(20, plan_type="other", contribution="Noncontributory", rate="2.23")]))
    assert len(plans) == 3


def test_the_join_is_flagged_for_a_person():
    report = MergedPolicy()
    extraction = {"benefit_plans": [*_two_plans(), _plan(20, contribution="Noncontributory", rate="2.23")]}
    join_owned_pieces(extraction, report, "health")
    assert len(extraction["benefit_plans"]) == 2
    assert "benefit_plans:joined_without_identifier" in report.review_flags


def test_forms_are_left_to_their_own_join():
    report = MergedPolicy()
    forms = [{"form_number": _v("WC 00 04 04", 3), "title": _v("Pending Rate Change", 3)},
             {"form_number": _v("WC 00 04 19", 3), "title": _v("Premium Due Date", 3)},
             {"title": _v("Pending Rate Change", 18)}]
    extraction = {"forms_and_endorsements": forms}
    join_owned_pieces(extraction, report, "wc")
    assert len(extraction["forms_and_endorsements"]) == 3
