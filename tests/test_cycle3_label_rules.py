"""The cycle 3 labelling rules (user, 2026-11-19): what the label preparation fixes by itself, and what the gold
checker lists for a person."""

from __future__ import annotations

from data_pipeline.ingestion.label_rules import (
    BROKEN_CHARACTER,
    BROKEN_CHARACTER_LEFT,
    apply_cycle3_rules,
    apply_label_rules,
    clear_code_descriptions,
    clear_premiums_without_amount,
    repair_broken_characters,
    strip_form_ref_editions,
)
from scripts.check_golds import check_gold, cycle3_findings, template_form_ref_findings


def _env(value, pages=(1,)):
    return {"raw": None if value is None else str(value), "parsed": value, "page_ref": list(pages)}


def _form(number, edition=None, title="Some Endorsement"):
    return {"form_number": _env(number), "edition_date": _env(edition) if edition else None, "title": _env(title)}


# --- R2: coverage form references written as the forms list's number --------------------------------------------

def test_a_form_reference_loses_the_edition_its_form_prints():
    gold = {"forms_and_endorsements": [_form("SP 30 18", "10 18")],
            "coverages": [{"coverage_name": _env("Hired Auto"), "form_refs": ["SP 30 18 10 18"]}]}
    notes = strip_form_ref_editions(gold)
    assert gold["coverages"][0]["form_refs"] == ["SP 30 18"]
    assert notes == [("form reference edition removed", "coverages[0].form_refs[0] 'SP 30 18 10 18' -> 'SP 30 18'")]


def test_a_form_reference_spelled_with_other_spacing_takes_the_forms_list_spelling():
    gold = {"forms_and_endorsements": [_form("CG 20 18", "04 13")],
            "coverages": [{"form_refs": ["CG20180413", "CG 20 18"]}]}
    strip_form_ref_editions(gold)
    assert gold["coverages"][0]["form_refs"] == ["CG 20 18", "CG 20 18"]


def test_a_reference_already_in_the_forms_list_or_unknown_is_left_alone():
    gold = {"forms_and_endorsements": [_form("CG20180413")],
            "coverages": [{"form_refs": ["CG20180413", "XX 99 99 01 20"]}]}
    assert strip_form_ref_editions(gold) == []
    assert gold["coverages"][0]["form_refs"] == ["CG20180413", "XX 99 99 01 20"]


def test_an_enveloped_reference_is_changed_in_raw_and_parsed():
    ref = _env("SP 30 18 10 18")
    gold = {"forms_and_endorsements": [_form("SP 30 18", "10 18")], "coverages": [{"form_refs": [ref]}]}
    strip_form_ref_editions(gold)
    assert (ref["raw"], ref["parsed"]) == ("SP 30 18", "SP 30 18")


# --- R5, R3 ---------------------------------------------------------------------------------------------------------

def test_a_class_code_written_as_the_description_is_emptied():
    gold = {"rating_exposures": [{"class_code": _env("768606"), "class_description": _env("768606")},
                                 {"class_code": _env("41650"), "class_description": _env("Restaurants")}]}
    notes = clear_code_descriptions(gold)
    assert "class_description" not in gold["rating_exposures"][0]
    assert gold["rating_exposures"][1]["class_description"]["raw"] == "Restaurants"
    assert len(notes) == 1


def test_a_premium_printed_as_a_word_is_emptied_and_an_amount_kept():
    gold = {"coverages": [{"premium": _env("Included")}, {"premium": _env("$1,250")}, {"premium": None}]}
    notes = clear_premiums_without_amount(gold)
    assert "premium" not in gold["coverages"][0]
    assert gold["coverages"][1]["premium"]["raw"] == "$1,250"
    assert notes == [("premium without an amount", "coverages[0].premium 'Included' emptied")]


# --- R8: broken characters --------------------------------------------------------------------------------------

def test_a_broken_character_takes_the_one_its_page_prints():
    value = _env(f"Spectrum{BROKEN_CHARACTER} Business Owner{BROKEN_CHARACTER}s Policy", pages=(2,))
    gold = {"policy": {"policy_type": value}}
    notes = repair_broken_characters(gold, {1: "nothing", 2: "SPEC\nSpectrum® Business\nOwner’s Policy"})
    assert value["raw"] == value["parsed"] == "Spectrum® Business Owner’s Policy"
    assert notes[0][0] == "broken character repaired"


def test_a_broken_character_no_text_settles_is_listed_and_left():
    broken = f"Owner{BROKEN_CHARACTER}s"
    gold = {"a": _env(broken), "b": _env(broken)}
    pages = {1: f"Owner{BROKEN_CHARACTER}s"}            # the text layer holds the broken character itself
    notes = repair_broken_characters(gold, pages)
    assert gold["a"]["raw"] == broken
    assert {kind for kind, _ in notes} == {BROKEN_CHARACTER_LEFT}


def test_two_spellings_that_fit_leave_the_value_for_a_person():
    gold = {"a": _env(f"Owner{BROKEN_CHARACTER}s")}
    notes = repair_broken_characters(gold, {1: "Owner's and Owner’s"})
    assert notes[0][0] == BROKEN_CHARACTER_LEFT


# --- where they run ---------------------------------------------------------------------------------------------

def test_the_shared_rules_used_by_serving_and_the_gate_do_not_apply_them():
    gold = {"forms_and_endorsements": [_form("SP 30 18", "10 18")],
            "coverages": [{"coverage_name": _env("Hired Auto"), "form_refs": ["SP 30 18 10 18"]}],
            "rating_exposures": [{"class_code": _env("768606"), "class_description": _env("768606")}]}
    apply_label_rules(gold, {})
    assert gold["coverages"][0]["form_refs"] == ["SP 30 18 10 18"]
    assert gold["rating_exposures"][0]["class_description"]["raw"] == "768606"
    assert {kind for kind, _ in apply_cycle3_rules(gold, {})} == {"form reference edition removed",
                                                                  "class code as description"}


# --- the checker's hints for a person ---------------------------------------------------------------------------

def _rules(findings):
    return {rule.split(":")[0] + ":" + rule.split(":")[1][:20] for rule, _, _ in findings}


def test_the_checker_lists_rows_and_values_a_person_should_look_at():
    gold = {
        "forms_and_endorsements": [_form("IL 00 17"), {"form_number": None, "title": _env("24/7 Claim Reporting")},
                                   {"form_number": None, "title": None}],
        "coverages": [{"coverage_name": None, "coverage_code": "GL_X", "form_refs": ["ZZ 1"]},
                      {"coverage_name": _env("Hired Auto"), "coverage_code": "GL_HA"}],
        "premium": {"items": [{"unit_type": "coverage", "coverage_code": "GL_HA", "amount": _env("$50", (3,))}]},
        "rating_exposures": [{"class_code": _env("41650", (2,))}, {}],     # the rating table is on page 2
        "policy": {}, "document": {},
    }
    pages = {1: "Date Printed: 01/02/2026", 2: "Rates  Pr/Co  All Other", 3: "Countersigned by",
             4: "Name of Officer  Title  Included"}
    rules = [rule for rule, _, _ in cycle3_findings(gold, pages, lob="wc")]
    assert any(r.startswith("R1:") for r in rules)
    assert sum(r.startswith("R9:") for r in rules) == 3      # form, coverage, rating row
    assert any(r.startswith("R2: a coverage form reference not in") for r in rules)
    assert not any(r.startswith("R3:") for r in rules)       # the premium list's place, never asked for twice
    assert any(r.startswith("R4:") for r in rules)
    assert any(r.startswith("R6: Pr/Co") for r in rules)
    assert sum(r.startswith("R7:") for r in rules) == 3      # print date, countersignature, officers


def test_a_premium_in_the_premium_list_is_not_asked_for_on_its_coverage_and_a_unit_row_needs_no_name():
    # CHANGELOG_auto.md: a vehicle's premium by coverage is a premium item, "not counted a second time in coverages[]"
    # (2026-12-14: all 87 such hints on the originals had the amount there already). A coverage on a vehicle is printed
    # under its name only as a column header.
    gold = {
        "coverages": [{"coverage_name": _env("Liability"), "coverage_code": "X_LIAB", "applies_to": ["veh_1"]},
                      {"coverage_name": _env("Liability"), "coverage_code": "X_LIAB", "applies_to": ["veh_2"]},
                      {"coverage_name": _env("Collision"), "coverage_code": "X_COLL", "applies_to": ["veh_1"]}],
        "premium": {"items": [
            {"unit_type": "coverage", "coverage_code": "X_LIAB", "applies_to": ["veh_1"], "amount": _env("$44", (21,))},
            {"unit_type": "coverage", "coverage_code": "X_LIAB", "applies_to": ["veh_2"], "amount": _env("$61", (22,))},
            {"unit_type": "coverage", "coverage_code": "X_COLL", "applies_to": ["veh_1"], "amount": _env("$10", (21,))},
            {"unit_type": "coverage", "coverage_code": "X_COLL", "applies_to": ["veh_1"], "amount": _env("$12", (23,))},
        ]},
        "policy": {}, "document": {},
    }
    assert not [r for r, _, _ in cycle3_findings(gold, {}, lob="auto") if r.startswith("R3")]
    gold["coverages"][0].pop("coverage_name")
    gold["coverages"].append({"coverage_code": "X_TERRORISM"})                     # a policy-level row with no name
    named = [where for rule, where, _ in cycle3_findings(gold, {}, lob="auto") if "no coverage name" in rule]
    assert named == ["coverages[3]"]


def test_a_policy_minimum_is_flagged_only_when_the_policy_prints_a_minimum_per_coverage_part():
    gold = {"premium": {"minimum": _env("$455", (5,))}, "policy": {}, "document": {}}
    two_parts = {4: "MINIMUM PREMIUM FOR PROPERTY COVERAGE PART: $50",
                 5: "MINIMUM PREMIUM FOR GENERAL LIABILITY COVERAGE PART:\n$455"}
    one_minimum = {3: "MINIMUM PREMIUM $ 345   DEPOSIT PREMIUM $ 995"}
    assert any(r.startswith("R11:") for r, _, _ in cycle3_findings(gold, two_parts, lob="boppr"))
    assert not any(r.startswith("R11:") for r, _, _ in cycle3_findings(gold, one_minimum, lob="wc"))
    empty = {"premium": {}, "policy": {}, "document": {}}
    assert not any(r.startswith("R11:") for r, _, _ in cycle3_findings(empty, two_parts, lob="boppr"))


def test_a_complete_gold_gets_no_hint():
    gold = {"forms_and_endorsements": [_form("IL 00 17")],
            "coverages": [{"coverage_name": _env("Hired Auto"), "form_refs": ["IL 00 17"]}],
            "policy": {"policy_type": _env("Spectrum")}, "document": {}}
    assert cycle3_findings(gold, {1: "Business Owner's Policy"}, lob="gl") == []


def test_the_checker_reports_what_the_preparation_would_fix():
    gold = {"forms_and_endorsements": [_form("SP 30 18", "10 18")],
            "coverages": [{"coverage_name": _env("Hired Auto"), "form_refs": ["SP 30 18 10 18"]}],
            "policy": {"policy_type": _env("Spectrum")}}
    findings = check_gold(gold, {}, lob="gl")
    assert any(f["rule"] == "R2: a coverage form reference carries its edition" for f in findings)
    assert gold["coverages"][0]["form_refs"] == ["SP 30 18 10 18"]          # the checker never edits


def test_one_template_labelled_two_ways_is_flagged_on_the_odd_one():
    def cov(linked):
        return {"coverage_name": _env("x"), "form_refs": ["A 1"] if linked else []}
    golds = {"hartford_bopgl_policy": {"coverages": [cov(False)] * 4},
             "hartford_bopgl_policy_1": {"coverages": [cov(True)] * 4},
             "other_policy": {"coverages": [cov(False)] * 4}}
    flagged = template_form_ref_findings(golds)
    assert [document for document, _ in flagged] == ["hartford_bopgl_policy"]


def test_shares_far_below_the_templates_best_are_flagged():
    def gold(linked, total):
        return {"coverages": [{"form_refs": ["A 1"] if i < linked else []} for i in range(total)]}
    golds = {"hartford_bopgl_policy": gold(0, 65), "hartford_bopgl_policy_1": gold(0, 66),
             "hartford_bopgl_policy_2": gold(27, 64), "hartford_bopgl_policy_7": gold(30, 69)}
    assert sorted(document for document, _ in template_form_ref_findings(golds)) == [
        "hartford_bopgl_policy", "hartford_bopgl_policy_1"]


def test_a_reference_the_preparation_fixes_is_not_listed_as_missing_from_the_forms_list():
    gold = {"forms_and_endorsements": [_form("SP 30 18", "10 18")],
            "coverages": [{"coverage_name": _env("Hired Auto"), "form_refs": ["SP 30 18 10 18", "ZZ 9"]}],
            "policy": {"policy_type": _env("Spectrum")}}
    missing = [f["detail"] for f in check_gold(gold, {}, lob="gl")
               if f["rule"] == "R2: a coverage form reference not in the forms list"]
    assert missing == ["'ZZ 9'"]


# --- Approved 2026-11-20: scoring and edition reading -------------------------------------------------------------

def test_an_underscore_edition_reads_as_month_and_year():
    from data_pipeline.ingestion.label_rules import edition_mm_yy

    assert edition_mm_yy("01_24") == "01/24"
    assert edition_mm_yy("(10_20)") == "10/20"
    assert edition_mm_yy("1.0") is None


def test_a_coverage_form_reference_with_its_edition_on_one_side_only_scores_as_the_same_form():
    from evaluation.metrics.form_editions import FORM_REF_EDITION, align_form_editions

    label = {"coverages": [{"coverage_name": "Hired Auto", "form_refs": ["SP 30 18 10 18", "CG20180413", "ZZ 1"]}]}
    answer = {"coverages": [{"coverage_name": "Hired Auto", "form_refs": ["SP 30 18", "CG 20 18", "ZZ 2"]}]}
    aligned, moved = align_form_editions(label, answer)
    assert aligned["coverages"][0]["form_refs"] == ["SP 30 18", "CG 20 18", "ZZ 1"]
    assert moved[FORM_REF_EDITION] == 2
    assert label["coverages"][0]["form_refs"][0] == "SP 30 18 10 18"          # the caller's label is not changed


def test_another_form_or_edition_in_a_form_reference_is_not_aligned():
    from evaluation.metrics.form_editions import align_form_editions

    label = {"coverages": [{"form_refs": ["SP 30 18 10 18", "SP 30 19"]}]}
    answer = {"coverages": [{"form_refs": ["SP 30 18 10 20", "SP 30 1"]}]}
    aligned, moved = align_form_editions(label, answer)
    assert aligned["coverages"][0]["form_refs"] == ["SP 30 18 10 18", "SP 30 19"] and not moved


def test_the_decoder_lets_a_date_end_after_a_two_digit_year_and_serving_writes_it_whole():
    """Approved 2026-11-20: v4 read Merchants' printed "07/11/25" as "07/11/2555" in every reading - held to four
    digits, the decoder made it add two - and the date, found on no page, was taken out."""
    import json
    import re

    from common.canonical import compact_schema, expand_answer, with_output_dates
    from common.schemas import load_schema

    schema = json.dumps(compact_schema(load_schema("policy", None, "wc")))
    assert "/[0-9]{4}$" not in schema and "/([0-9]{2}|[0-9]{4})$" in schema
    pattern = re.compile("^(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/([0-9]{2}|[0-9]{4})$")
    assert pattern.match("07/11/25") and pattern.match("07/11/2025") and not pattern.match("07/11/255")
    served = with_output_dates(expand_answer({"policy": {"effective_date": {"v": "07/11/25", "p": [3]}}}))
    assert served["policy"]["effective_date"] == {"raw": "07/11/25", "parsed": "07/11/2025", "page_ref": [3]}


def test_training_targets_still_write_four_digit_years():
    from common.canonical import to_compact_answer

    target = to_compact_answer({"effective_date": {"raw": "07/11/25", "parsed": "07/11/2025", "page_ref": [3]}})
    assert target["effective_date"] == {"r": "07/11/25", "v": "07/11/2025", "p": [3]}


# --------------------------------------------------------------------------
# One shape per value (user, 2026-11-23): parsed only; raw stays as printed
# --------------------------------------------------------------------------


def test_a_whole_amount_is_written_whole_and_a_decimal_kept():
    from data_pipeline.ingestion.label_rules import normalise_value_shapes

    gold = {"coverages": [{"limits": [{"amount": {"raw": "$1,000,000", "parsed": 1000000.0, "page_ref": [2]}},
                                      {"amount": {"raw": "$1,250.50", "parsed": 1250.5, "page_ref": [2]}}],
                           "premium": {"raw": "$400", "parsed": 400, "page_ref": [2]}}],
            "rating_exposures": [{"rate": {"raw": "2.000", "parsed": 2.0, "page_ref": [3]}}]}
    notes = normalise_value_shapes(gold)
    limits = gold["coverages"][0]["limits"]
    assert limits[0]["amount"]["parsed"] == 1000000 and isinstance(limits[0]["amount"]["parsed"], int)
    assert limits[0]["amount"]["raw"] == "$1,000,000"                  # as printed, untouched
    assert limits[1]["amount"]["parsed"] == 1250.5
    assert gold["rating_exposures"][0]["rate"]["parsed"] == 2 and isinstance(gold["rating_exposures"][0]["rate"]["parsed"], int)
    assert [kind for kind, _ in notes] == ["whole number written whole"] * 2


def test_a_value_in_capitals_keeps_its_capitals():
    """Title case was dropped on 2026-12-04: the model is shown these fields as text and told never to change
    capitals (tests/test_fix_b4_prompt_gold_alignment.py)."""
    from data_pipeline.ingestion.label_rules import normalise_value_shapes

    def insured(value):
        return {"named_insured": {"entity_type": {"raw": value, "parsed": value, "page_ref": [1]}}}

    for printed in ("CORPORATION", "LIMITED LIABILITY COMPANY", "LLC", "Individual", "JOINT VENTURE OR PARTNERSHIP"):
        gold = insured(printed)
        assert normalise_value_shapes(gold) == []
        assert gold["named_insured"]["entity_type"]["parsed"] == printed
        assert gold["named_insured"]["entity_type"]["raw"] == printed
    listed = {"carrier": {"admitted_status": {"raw": "Surplus Lines", "parsed": "surplus_lines", "page_ref": [1]}},
              "named_insured": {"mailing_address": {"state": {"raw": "NY", "parsed": "NY", "page_ref": [1]}}}}
    assert normalise_value_shapes(listed) == []                       # values a list holds are left alone


# --- R10: premium names as printed (user, 2026-12-13) ----------------------------------------------------------------

def _premium(*names, pages=(2,)):
    return {"premium": {"items": [{"description": _env(name, pages), "amount": _env("$1", pages)} for name in names]}}


def test_a_premium_name_takes_the_word_its_page_prints_after_it():
    from data_pipeline.ingestion.label_rules import premium_names_as_printed

    gold = _premium("Liability", "Supp UM/UIM", "Comp")
    page = "Liability Premium  Supp UM/UIM Premium  Comp Deductible  Comp Premium\n$1443 $122 $500 $385"
    notes = premium_names_as_printed(gold, {2: page})
    assert [i["description"]["raw"] for i in gold["premium"]["items"]] == [
        "Liability Premium", "Supp UM/UIM Premium", "Comp Premium"]
    assert gold["premium"]["items"][0]["description"]["parsed"] == "Liability Premium"
    assert notes[0] == ("premium name as printed", "premium.items[0].description 'Liability' -> 'Liability Premium'")


def test_a_premium_name_keeps_the_pages_case_for_the_word():
    from data_pipeline.ingestion.label_rules import premium_names_as_printed

    gold = _premium("LIABILITY")
    premium_names_as_printed(gold, {2: "LIABILITY PREMIUM 1,443"})
    assert gold["premium"]["items"][0]["description"]["raw"] == "LIABILITY PREMIUM"


def test_a_name_the_page_does_not_print_with_the_word_or_already_holding_it_is_left_alone():
    from data_pipeline.ingestion.label_rules import premium_names_as_printed

    gold = _premium("Collision", "Liability Premium", "Med Pay", "Pay")
    pages = {2: "Collision 760\nLiability Premium 1,443\nMed Pay Premium 37"}
    premium_names_as_printed(gold, pages)
    assert [i["description"]["raw"] for i in gold["premium"]["items"]] == [
        "Collision", "Liability Premium", "Med Pay Premium", "Pay"]      # "Pay" is part of "Med Pay", not a name
    other_page = _premium("Liability", pages=(3,))
    assert premium_names_as_printed(other_page, {2: "Liability Premium"}) == []
    assert premium_names_as_printed(_premium("Liability"), {}) == []    # a scan before its OCR settles nothing


def test_premium_names_run_with_the_other_cycle3_rules():
    gold = _premium("Liability")
    assert ("premium name as printed", "premium.items[0].description 'Liability' -> 'Liability Premium'") in (
        apply_cycle3_rules(gold, {2: "Liability Premium $1443"}))


def test_a_premium_name_is_never_decided_across_lines_or_on_a_scans_ocr():
    """Merchants prints "PIP" over a "LIMIT | PREMIUM" sub-heading (page image, 2026-12-13): its text puts the words
    on two lines, and OCR of a scan of it wrote "PIP PREMIUM" in one cell. "PIP" stays in both."""
    from data_pipeline.ingestion.label_rules import premium_names_as_printed

    gold = _premium("PIP")
    assert premium_names_as_printed(gold, {2: "LIABILITY\nPIP\nPREMIUM\n37.00"}) == []
    assert premium_names_as_printed(gold, {2: "<td>PIP PREMIUM</td>"}, scanned={2}) == []
    assert gold["premium"]["items"][0]["description"]["raw"] == "PIP"


# --- R11: an extra field the line's schema names is moved into its field (user, 2026-12-13) -------------------------

def _extra(label, value, page=1):
    """An extra field as a delivered gold holds it: a full envelope, its confidence included (the schema needs it)."""
    full = {**_env(value, (page,)), "confidence": {"score": 1.0, "source": "vlm"}, "flagged": False}
    return {"label": label, "value": full, "page_ref": [page]}


def test_an_extra_field_named_by_the_schemas_alias_moves_into_its_empty_field():
    from data_pipeline.ingestion.label_rules import move_extra_fields_by_alias

    gold = {"policy": {"policy_number": _env("P-1")}, "carrier": {"name": _env("Mercury")},
            "additional_fields": [_extra("Tier Code", "A3"), _extra("Carrier website", "mercury.com"),
                                  _extra("Garage Color", "Red")]}
    notes = move_extra_fields_by_alias(gold, "personal_auto")
    assert gold["policy"]["rating_tier"]["raw"] == "A3"
    assert gold["carrier"]["web_address"]["raw"] == "mercury.com"
    assert [e["label"] for e in gold["additional_fields"]] == ["Garage Color"]
    assert {d.split("-> ")[1] for _, d in notes} == {"policy.rating_tier (schema alias)",
                                                     "carrier.web_address (schema alias)"}


def test_an_extra_field_stays_when_its_move_is_in_any_doubt():
    from data_pipeline.ingestion.label_rules import move_extra_fields_by_alias

    filled = {"policy": {"rating_tier": _env("B1")}, "additional_fields": [_extra("Tier", "A3")]}
    assert move_extra_fields_by_alias(filled, "personal_auto") == []              # the field holds a value
    twice = {"policy": {}, "additional_fields": [_extra("Tier", "A3"), _extra("Policy Tier", "A4")]}
    assert move_extra_fields_by_alias(twice, "personal_auto") == []               # two entries name one field
    no_block = {"additional_fields": [_extra("Carrier website", "mercury.com")]}
    assert move_extra_fields_by_alias(no_block, "personal_auto") == []            # its block is not in the gold
    not_a_number = {"policy": {}, "additional_fields": [_extra("Term", "Annual")]}
    assert move_extra_fields_by_alias(not_a_number, "personal_auto") == []        # term_months holds a number
    assert not_a_number["policy"] == {} and len(not_a_number["additional_fields"]) == 1
    assert move_extra_fields_by_alias({"policy": {}, "additional_fields": [_extra("Tier", "A3")]}, None) == []


def test_a_number_printed_with_words_moves_as_its_figure():
    from data_pipeline.ingestion.label_rules import move_extra_fields_by_alias

    gold = {"policy": {}, "additional_fields": [_extra("Term", "12 Months")]}
    move_extra_fields_by_alias(gold, "personal_auto")
    assert (gold["policy"]["term_months"]["raw"], gold["policy"]["term_months"]["parsed"]) == ("12 Months", 12)
    assert "additional_fields" not in gold


def test_the_products_column_is_looked_for_on_the_rating_pages_in_the_ways_tables_print_it():
    # Pilot of 2026-12-14: "Products-Completed Operations Hazard" in a form's wording flagged a policy whose rating
    # table (page 3) has no such column; tables print "Prod/Ops Rate" or "Products / Completed Operations".
    def r6(pages):
        gold = {"rating_exposures": [{"class_code": _env("91340", (3,))}], "policy": {}, "document": {}}
        return [rule for rule, _, _ in cycle3_findings(gold, pages, lob="gl") if rule.startswith("R6")]

    assert r6({3: "Class Code  Exposure  Premium", 17: "f. Products-Completed Operations Hazard"}) == []
    for header in ("Prem Rate  Prod/Ops Rate", "Products / Completed Operations", "Rates  Pr/Co  All Other"):
        assert r6({3: header}) == ["R6: Pr/Co and All Other columns may be printed, no rating component labelled"]


def test_a_products_limit_is_no_products_column_and_a_header_over_two_lines_is_one():
    # Re-check of 2026-12-14: "Products/Completed Operations Aggregate limit" is a limit; "Prod./" above "Comp. Ops."
    # is the column header.
    def r6(text):
        gold = {"rating_exposures": [{"class_code": _env("91340", (2,))}], "policy": {}, "document": {}}
        return [rule for rule, _, _ in cycle3_findings(gold, {2: text}, lob="gl") if rule.startswith("R6")]

    assert r6("General Aggregate Limit (other than products/completed operations)\n"
              "Products/Completed Operations Aggregate limit\nGeneral Liability Premium") == []
    assert r6("Rates\nPrem./ \nOps.\nProd./ \nComp. Ops.") != []


def test_a_written_out_products_header_counts_and_a_premises_row_under_a_premises_column_is_labelled_right():
    # Re-check of 2026-12-14: "Prod/Completed Ops" is the products column; a premises row under "Premise/Operations".
    def r6(text, component=None):
        row = {"class_code": _env("91340", (2,))}
        if component:
            row["rating_component"] = component
        gold = {"rating_exposures": [row], "policy": {}, "document": {}}
        return [rule for rule, _, _ in cycle3_findings(gold, {2: text}, lob="gl") if rule.startswith("R6")]

    assert r6("Premises  Prod/Completed Ops  Premium  Rate") != []
    assert r6("RATED/PER  PREMIUM BASED ON  Premise/Operations", "premises_operations") == []
    assert r6("Class  Premium", "premises_operations") == [
        "R6: rating component labelled, no Pr/Co column found in the text"]
