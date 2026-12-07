"""Scoring compares a field by the type its schema declares (accuracy plan, stage 0.1)."""

from __future__ import annotations

import pytest

from common.normalize import normalize_identifier, normalize_state, values_match
from evaluation.metrics.field_accuracy import score_fields, scoring_kind, values_agree


def test_two_numbers_are_compared_as_numbers_whatever_the_field_is_called():
    # premium.total and year_built are read as text by their names: 957 vs 957.0 was "wrong".
    assert values_match(957, 957.0, field_path="premium.total")
    assert values_match(1955, 1955.0, field_path="buildings[0].year_built")
    assert not values_match(957, 958.0, field_path="premium.total")
    assert not values_match(True, 1, field_path="flags.ok")       # a flag is not a number


def test_a_person_name_matches_whatever_the_token_order():
    # "Last, First" vs "First Last": normalize_entity_name drops the comma but kept
    # token order, so a correct reading scored wrong on every personal line.
    assert values_match("Smith, John", "John Smith", field_path="named_insured.primary_name")
    assert values_match("John Smith", "Smith John", field_path="additional_named_insureds[0].name")
    # A dropped or added word is still a miss (a multiset, not a set): two genuinely
    # different entities that share words are not collapsed.
    assert not values_match("Rivera Fabrication", "Rivera Fabrication Holdings",
                            field_path="named_insured.primary_name")
    # An organisation still matches with legal suffixes stripped and abbreviations expanded.
    assert values_match("Acme Mfg LLC", "ACME MANUFACTURING", field_path="carrier.name")


def test_a_quantity_as_string_matches_the_same_number_under_a_text_field():
    # stories_count is read as text by its name; "957" vs 957.0 and "1,250" vs 1250
    # were scored wrong though they are the same quantity.
    assert values_match("957", 957.0, field_path="buildings[0].stories_count")
    assert values_match("1,250", 1250, field_path="buildings[0].square_footage_text")
    assert values_match(5, "5.0", field_path="buildings[0].units")
    # A leading-zero code is NOT a quantity: "007" must stay distinct from "7".
    assert not values_match("007", "7", field_path="buildings[0].zone_code")
    # Genuinely different numbers still differ.
    assert not values_match("957", 958.0, field_path="buildings[0].stories_count")


def test_coverage_name_and_form_title_are_reported_apart_not_in_the_headline():
    # A coverage is identified by its code and figures, a form by its number;
    # their name/title are scored by MEANING but kept out of the headline field
    # match, so a phrasing difference does not mark a right answer wrong
    # (B4, user decision 2026-12-07). Just these two fields.
    expected = {
        "policy": {"policy_number": "WC-1"},
        "coverages": [{"coverage_name": "Bodily Injury Liability", "coverage_code": "BI"}],
        "forms": [{"form_title": "Commercial General Liability Coverage Form", "form_number": "CG0001"}],
    }
    got = {
        "policy": {"policy_number": "WC-1"},
        "coverages": [{"coverage_name": "Liability, Bodily Injury", "coverage_code": "BI"}],
        "forms": [{"form_title": "CGL Form", "form_number": "CG0001"}],
    }
    report = score_fields(expected, got, skip_lists=False)
    headline = {r.field_path for r in report.results}
    assert not any(p.endswith(("coverage_name", "form_title")) for p in headline)
    # The three real fields (policy number, coverage code, form number) all match,
    # so the headline is a clean 1.0 - the name and title no longer drag it.
    assert report.total == 3
    assert report.normalized_match == 1.0
    # They ride alongside in `soft`, scored by meaning: the reordered coverage
    # name matches; the genuinely shortened form title does not.
    soft = {r.field_path.rsplit(".", 1)[-1]: r.correct for r in report.soft}
    assert soft == {"coverage_name": True, "form_title": False}
    assert report.soft_match == 0.5


def test_a_street_address_matches_across_usps_abbreviations():
    assert values_match("123 Main St", "123 Main Street",
                        field_path="named_insured.mailing_address.street")
    assert values_match("500 Oak Ave Ste 200", "500 Oak Avenue Suite 200",
                        field_path="locations[0].address.street")
    assert values_match("10 N Elm Blvd", "10 North Elm Boulevard",
                        field_path="locations[0].address.street")
    # A leading street-type word names the street, so it is not rewritten:
    # "St Louis Ave" stays "st louis avenue", never "street louis avenue".
    assert values_match("St Louis Ave", "St Louis Avenue",
                        field_path="locations[0].address.street")
    # Genuinely different addresses still differ.
    assert not values_match("123 Main St", "125 Main St",
                            field_path="locations[0].address.street")
    assert not values_match("123 Main St", "123 Main Ave",
                            field_path="locations[0].address.street")


def test_a_state_matches_its_full_name_and_its_code():
    # "California" and "CA" are one value; a correct reading was marked wrong when
    # the gold held the name and the model the code (or the reverse).
    assert values_match("California", "CA", field_path="named_insured.mailing_address.state")
    assert values_match("CA", "california", field_path="locations[0].address.state")
    assert values_match("new york", "NY", field_path="garaging_address.state")
    # Different states still differ, whether named or coded.
    assert not values_match("California", "Colorado", field_path="x.state")
    assert not values_match("CA", "CO", field_path="home_state")
    # normalize_state reads a name or a code and nothing else (a non-state value
    # returns None, so the scorer falls back to text rather than forcing a match).
    assert normalize_state("California") == "CA" and normalize_state("ca") == "CA"
    assert normalize_state("Nowhere City") is None


def test_a_percentage_matches_the_same_number_however_it_is_written():
    # "80%", "80" and 80.0 are one value; the % sign and the string/float form had
    # marked a right answer wrong.
    assert values_match("80%", 80.0, field_path="coverages[0].coinsurance_percentage")
    assert values_match("80%", "80.0", field_path="x.rate_percentage")
    assert values_match("80%", 80, field_path="x.participation_pct")
    # A proportion is NOT assumed equal to a percent (that could hide a real
    # error), and different percentages still differ.
    assert not values_match("80%", 0.8, field_path="x.coinsurance_percentage")
    assert not values_match("80%", "70%", field_path="x.rate_percentage")


def test_an_identifier_read_as_a_decimal_is_the_whole_number():
    assert normalize_identifier(1.0) == "1"
    assert values_match(1, 1.0, field_path="locations[0].location_number")
    assert not values_match(10, 1.0, field_path="locations[0].location_number")


@pytest.mark.parametrize(("path", "kind"), [
    ("premium.total", "currency"),
    ("coverages[coverage_code=hocova].limits[#1].amount", "currency"),
    ("buildings[0].year_built", "number"),
    ("policy.effective_date", "date"),
    ("carrier.name", None),                    # not a typed value: left to the name
])
def test_the_scoring_kind_is_the_declared_type(path, kind):
    assert scoring_kind(path) == kind


def test_a_printed_amount_matches_its_number_on_a_money_field():
    assert not values_match("$831.00", 831.0, field_path="premium.total")   # by name: text
    assert values_agree("$831.00", 831.0, "premium.total")                   # by type: money
    assert values_agree("Included*", "Included*", "coverages[0].premium")    # unparseable: as text


def test_a_correct_number_scores_correct_and_exact_never_exceeds_it():
    report = score_fields({"premium": {"total": 957}, "policy": {"term_months": 12}},
                          {"premium": {"total": 957.0}, "policy": {"term_months": "twelve"}})
    by_path = {r.field_path: r for r in report.results}
    assert by_path["premium.total"].correct
    assert all(r.correct or not r.exact for r in report.results)
    assert report.exact_match <= report.normalized_match
