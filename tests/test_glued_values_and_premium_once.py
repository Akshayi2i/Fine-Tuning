"""Two serving switches, both off until measured and approved (2026-12-21):

* ``printed_values.glued_min_chars`` - a value run into the word beside it in the page's text counts as printed
  (common.grounding._glued_on);
* ``conventions.premium_written_once`` - a premium item repeating a coverage row's premium is dropped from a served
  answer, as the labels drop it (contracts.label_rules.drop_premiums_written_twice)."""

from __future__ import annotations

import copy

import pytest

import serving.printed_values as printed_values
from common.config import ConfigError, serving_config
from common.grounding import ground_tolerant
from contracts.label_rules import drop_premiums_written_twice
from serving.conventions import conform, premium_written_once
from serving.printed_values import hold_to_printed

FILL = " ".join(f"word{i}" for i in range(40))


def _page(line: str) -> dict[int, str]:
    return {1: f"{line}\n{FILL}"}


def _fv(raw, page=1, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


# --------------------------------------------------------------------------
# A value run into its neighbour
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("raw", "line"), [
    ("Springfield", "Mailing Address 12 Main St SpringfieldMA 01101"),           # letters run on after it
    ("12/31/2026", "Policy Period 01/01/2026 to 12/31/2026Policy Number X"),     # a date into a word
    ("PA-2026-0042", "Policy NumberPA-2026-0042 Period"),                         # a word into it
    ("01/15/2025", "Effective01/15/2025To 01/15/2026"),                           # both sides
])
def test_a_value_run_into_the_word_beside_it_is_printed_only_with_the_switch(raw, line):
    assert not ground_tolerant(raw, [1], _page(line)).printed
    assert ground_tolerant(raw, [1], _page(line), glued_min_chars=6).printed


@pytest.mark.parametrize(("raw", "line"), [
    ("12345", "Account 9912345 here"),               # a digit into a digit is another number
    ("234.00", "Total Premium $1,234.00 due"),       # never a piece of a longer figure
    ("Acme", "Insured AcmeCorp Holdings"),           # a short word inside a word
])
def test_what_a_run_on_cannot_be_stays_unprinted(raw, line):
    assert not ground_tolerant(raw, [1], _page(line), glued_min_chars=4).printed


def test_a_value_shorter_than_the_switch_is_not_looked_for_run_on():
    page = _page("Forms CG 00 01Commercial General Liability Coverage Form")
    assert ground_tolerant("CG 00 01", [1], page, glued_min_chars=6).printed       # 6 letters and digits
    assert not ground_tolerant("CG 00 01", [1], page, glued_min_chars=8).printed


def test_the_switch_is_off_by_default_and_refuses_what_is_not_a_count(monkeypatch):
    assert printed_values.configured_glued_min_chars() is None                    # the repo's config: null
    for bad in (True, "6", 1, 0, 6.0):
        monkeypatch.setitem(serving_config(), "printed_values", {"mode": "strict", "glued_min_chars": bad})
        with pytest.raises(ConfigError, match="glued_min_chars"):
            printed_values.configured_glued_min_chars()
    monkeypatch.setitem(serving_config(), "printed_values", {"mode": "strict", "glued_min_chars": 6})
    assert printed_values.configured_glued_min_chars() == 6


def _glued_answer():
    return {"policy": {"policy_number": _fv("PA-2026-0042"), "effective_date": _fv("01/15/2025")},
            "carrier": {"name": _fv("Granite Mutual Insurance Company")}}


GLUED_PAGES = {1: "DECLARATIONS Granite Mutual Insurance Company\nPolicy NumberPA-2026-0042 Period\n"
                  f"Effective01/15/2025To 01/15/2026\n{FILL}"}


def test_strict_serving_keeps_a_run_on_value_only_with_the_switch_on(monkeypatch):
    off = hold_to_printed(_glued_answer(), {}, GLUED_PAGES)
    assert off.extraction["policy"]["policy_number"] is None                       # taken out, as before
    assert "policy.policy_number:not_printed_removed" in off.flags

    monkeypatch.setitem(serving_config(), "printed_values", {"mode": "strict", "glued_min_chars": 6})
    on = hold_to_printed(_glued_answer(), {}, GLUED_PAGES)
    assert on.extraction["policy"]["policy_number"]["raw"] == "PA-2026-0042"
    assert on.extraction["policy"]["effective_date"]["raw"] == "01/15/2025"
    assert not any(flag.endswith("not_printed_removed") for flag in on.flags)


def test_a_value_no_page_prints_is_still_taken_out_with_the_switch_on(monkeypatch):
    monkeypatch.setitem(serving_config(), "printed_values", {"mode": "strict", "glued_min_chars": 4})
    answer = _glued_answer()
    answer["policy"]["policy_number"] = _fv("PA-2026-9999")
    held = hold_to_printed(answer, {}, GLUED_PAGES)
    assert held.extraction["policy"]["policy_number"] is None


def test_the_fields_first_check_reads_the_same_switch():
    import inspect

    source = inspect.getsource(printed_values.hold_result_to_printed)
    assert "configured_glued_min_chars()" in source


# --------------------------------------------------------------------------
# A coverage's premium written once
# --------------------------------------------------------------------------


def _money(amount: int, page: int = 2):
    return {"raw": f"${amount:,}", "parsed": float(amount), "page_ref": [page]}


def _premium_answer():
    return {
        "vehicles": [{"unit_id": "veh_1"}, {"unit_id": "veh_2"}],
        "coverages": [
            {"coverage_id": "cov_1", "coverage_code": "COLL", "applies_to": ["veh_1"], "premium": _money(410)},
            {"coverage_id": "cov_2", "coverage_code": "COLL", "applies_to": ["veh_2"], "premium": _money(390)},
            {"coverage_id": "cov_3", "coverage_code": "BI", "applies_to": ["veh_1"]},          # no premium of its own
        ],
        "premium": {"total": _money(1500), "items": [
            {"unit_type": "coverage", "coverage_code": "COLL", "applies_to": ["veh_1"], "amount": _money(410)},
            {"unit_type": "coverage", "coverage_code": "BI", "applies_to": ["veh_1"], "amount": _money(700)},
            {"unit_type": "coverage", "coverage_code": "COLL", "amount": _money(800)},          # the two rows' sum
            {"unit_type": "vehicle", "applies_to": ["veh_2"], "amount": _money(390)},           # not a coverage item
        ]},
    }


def test_an_item_repeating_a_coverage_row_premium_or_its_sum_is_dropped_the_rest_stay():
    answer = _premium_answer()
    notes, moved = drop_premiums_written_twice(answer)
    assert [kind for kind, _ in notes] == ["premium written twice", "premium written twice"]
    assert [(i.get("coverage_code"), i["amount"]["parsed"]) for i in answer["premium"]["items"]] == [
        ("BI", 700.0), (None, 390.0)]
    assert moved == {1: 0, 3: 1}


def test_nothing_to_drop_changes_nothing():
    answer = _premium_answer()
    answer["premium"]["items"] = answer["premium"]["items"][1:2]
    before = copy.deepcopy(answer)
    assert drop_premiums_written_twice(answer) == ([], {})
    assert answer == before


def test_the_labels_bundling_still_drops_them_through_the_shared_rule():
    import inspect

    from data_pipeline.ingestion import prepare_bundles

    assert "drop_premiums_written_twice(gold)" in inspect.getsource(prepare_bundles.corrected_gold)


PREMIUM_PAGES = {1: f"DECLARATIONS\n{FILL}", 2: f"COLL $410 $390 BI $700 COLL $800 Total $1,500\n{FILL}"}


def _premium_spans():
    return {f"premium.items[{index}].amount": f"span-{index}" for index in range(4)} | {"premium.total": "span-total"}


def test_served_answers_keep_every_item_while_the_switch_is_off():
    assert premium_written_once() is False                                          # the repo's config: false
    out = conform(_premium_answer(), _premium_spans(), PREMIUM_PAGES, native=True)
    assert len(out.extraction["premium"]["items"]) == 4
    assert out.spans == _premium_spans()


def test_with_the_switch_on_a_served_answer_drops_them_and_the_spans_follow(monkeypatch):
    monkeypatch.setitem(serving_config(), "conventions", {"premium_written_once": True})
    out = conform(_premium_answer(), _premium_spans(), PREMIUM_PAGES, native=True)
    assert [(i.get("coverage_code"), i["amount"]["parsed"]) for i in out.extraction["premium"]["items"]] == [
        ("BI", 700.0), (None, 390.0)]
    assert out.spans == {"premium.items[0].amount": "span-1", "premium.items[1].amount": "span-3",
                         "premium.total": "span-total"}
    assert sum(1 for kind, _ in out.notes if kind == "premium written twice") == 2


def test_the_premium_switch_refuses_what_is_not_true_or_false(monkeypatch):
    for bad in ("yes", 1, None):
        monkeypatch.setitem(serving_config(), "conventions", {"premium_written_once": bad})
        with pytest.raises(ConfigError, match="premium_written_once"):
            premium_written_once()
    monkeypatch.setitem(serving_config(), "conventions", {})
    assert premium_written_once() is False                                          # unset: off
