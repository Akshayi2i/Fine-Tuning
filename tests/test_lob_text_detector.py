"""The text line-of-business detector (workstream A1; spec Documentation/LOB_DETECTION_AND_PACKAGE_READ.md §1).

Synthetic page text in the shapes MinerU writes (headings, form numbers, HTML table rows). What is
proved: each kind of policy resolves to its line from printed evidence; a package reads every page
and maps each part to its pages; a single sure line stops early; confusable lines that are close
stay not sure; every quote is the page's own text; the rules file refuses what it cannot read.
"""

from __future__ import annotations

import copy

import pytest

from common.lob import adapter_lines
from serving.lob_detection.text_detector import (
    LobSignalsError,
    detect_from_text,
    detectable_lines,
    load_signals,
    page_evidence,
)

FILLER = "This page continues the policy wording. Conditions apply as stated in the form."


def _doc(*pages: str, total: int | None = None) -> dict[int, str]:
    texts = {i + 1: text for i, text in enumerate(pages)}
    for page in range(len(pages) + 1, (total or len(pages)) + 1):
        texts[page] = FILLER
    return texts


def _assert_quotes_verbatim(result, texts):
    for finding in result.findings:
        for ev in finding.evidence:
            assert ev.quote and ev.quote in texts[ev.page], (ev, texts[ev.page][:200])


def _finding(result, line):
    return next(f for f in result.findings if f.line == line)


# --------------------------------------------------------------------------
# The rules file
# --------------------------------------------------------------------------


def test_the_rules_file_loads_and_every_line_is_canonical_and_served():
    signals = load_signals()
    comp = signals["_compiled"]
    named = {line for rule in (*comp.title_rules, *comp.indirect_rules, *comp.package_rules) for line in rule.lines}
    named |= {line for lines, _ in comp.prefixes.values() for line in lines}
    named |= {line for lines in comp.form_numbers.values() for line in lines}
    assert named <= detectable_lines() <= adapter_lines()
    assert "other" not in named
    # every served line is detected or has a reason written down
    assert detectable_lines() <= named | set(comp.not_detected)
    for line in ("gl", "property", "auto", "wc", "boppr", "bopgl", "homeowners", "dwelling_fire",
                 "personal_auto", "motorcycle", "recreational_vehicle", "ocean_marine", "personal_umbrella",
                 "umbrella", "inland_marine", "builders_risk", "commercial_fire", "flood", "cyber",
                 "directors_officers", "professional_eo", "pl", "health", "commercial_package",
                 "mobile_homeowners", "comprehensive_personal_liability", "life"):
        assert line in named, line


def test_the_rules_file_is_cached_per_file():
    assert load_signals() is load_signals()


def _raw():
    data = copy.deepcopy(load_signals())
    data.pop("_compiled")
    return data


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["lines"].__setitem__("other", {"titles": ["OTHER POLICY"]}), "catch-all"),
    (lambda d: d["lines"].__setitem__("watercraft", {"titles": ["BOAT POLICY"]}), "ocean_marine"),
    (lambda d: d["lines"].__setitem__("spaceship", {"titles": ["SPACE POLICY"]}), "not a line"),
    (lambda d: d["lines"]["gl"]["titles"].append({"regex": "COMMERCIAL (GENERAL"}), "does not compile"),
    (lambda d: d["thresholds"].__setitem__("uncertain", 0.95), "uncertain < sure"),
    (lambda d: d["weights"].__setitem__("title", 1.5), "between 0 and 1"),
    (lambda d: d["not_detected"].pop("crime_fidelity"), "crime_fidelity"),
    (lambda d: d["not_detected"].__setitem__("gl", "why"), "one or the other"),
    (lambda d: d["lines"]["gl"].__setitem__("titels", ["X"]), "keys must be among"),
    (lambda d: d["form_prefixes"].__setitem__("ZZ", {"lines": ["other"]}), "catch-all"),
    (lambda d: d["indirect"].append(dict(d["indirect"][0])), "used twice"),
])
def test_the_rules_file_refuses_what_it_cannot_read(mutate, message):
    data = _raw()
    mutate(data)
    with pytest.raises(LobSignalsError, match=message):
        detect_from_text({1: "x"}, signals=data)


def test_a_raw_rules_mapping_is_compiled_and_used():
    result = detect_from_text({1: "WORKERS COMPENSATION AND EMPLOYERS LIABILITY INSURANCE POLICY"}, signals=_raw())
    assert result.line == "wc"


# --------------------------------------------------------------------------
# One line per kind
# --------------------------------------------------------------------------


def test_general_liability_is_sure_from_its_declarations_and_forms():
    texts = _doc("# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\n\nForms: CG 00 01 04 13, "
                 "CG 21 47 12 07, IL 00 17 11 98", total=5)
    result = detect_from_text(texts)
    assert result.source == "text"
    assert result.line == "gl" and not result.package
    assert result.confidence >= 0.85
    gl = _finding(result, "gl")
    assert {e.signal for e in gl.evidence} == {"title", "form_number:CG 00 01", "form_prefix:CG"}
    assert gl.pages == (1,)
    _assert_quotes_verbatim(result, texts)


def test_workers_compensation_from_the_information_page():
    texts = _doc("WORKERS' COMPENSATION AND EMPLOYERS' LIABILITY INSURANCE POLICY\nINFORMATION PAGE\n"
                 "WC 00 00 00 A\nItem 3.A Workers Compensation Insurance: Part One of the policy applies")
    result = detect_from_text(texts)
    assert result.line == "wc"
    assert any(e.signal == "form_number:WC 00 00 00" for e in _finding(result, "wc").evidence)
    _assert_quotes_verbatim(result, texts)


def test_business_auto_and_personal_auto_are_told_apart_and_the_vin_follows_the_title():
    business = _doc("BUSINESS AUTO DECLARATIONS\nITEM TWO - SCHEDULE OF COVERAGES AND COVERED AUTOS\n"
                    "Covered Auto Symbols 1, 7, 8, 9\nForm CA 00 01 10 13\nVIN 1FTFW1E50MFA00001")
    result = detect_from_text(business)
    assert result.line == "auto"
    assert "personal_auto" not in result.lines
    vin = next(e for e in _finding(result, "auto").evidence if e.signal == "indirect:vin")
    assert vin.quote == "VIN"

    personal = _doc("PERSONAL AUTO POLICY DECLARATIONS\nPP 00 01 01 05\nListed Drivers: Jane Roe\n"
                    "Vehicle Identification Number 2HGFC2F59JH000002")
    result = detect_from_text(personal)
    assert result.line == "personal_auto"
    assert "auto" not in result.lines
    _assert_quotes_verbatim(result, personal)


def test_homeowners_dwelling_fire_and_mobile_homeowners_are_told_apart():
    home = _doc("HOMEOWNERS POLICY DECLARATIONS\nHO 00 03 05 11\nOwner occupied: Yes\n"
                "SECTION I - PROPERTY COVERAGES\nSECTION II - LIABILITY COVERAGES")
    result = detect_from_text(home)
    assert result.line == "homeowners"
    assert not ({"boppr", "bopgl"} & set(result.lines)), "a homeowners section heading is not a BOP part"

    dwelling = _doc("DWELLING FIRE POLICY DECLARATIONS\nDP 00 03 07 14\nTenant occupied\nFair Rental Value $12,000")
    result = detect_from_text(dwelling)
    assert result.line == "dwelling_fire"

    mobile = _doc("MOBILE HOMEOWNERS POLICY DECLARATIONS\nYear of manufactured home: 2004\nMH 04 01 01 14\n"
                  "HO 00 03 05 11")
    result = detect_from_text(mobile)
    assert result.line == "mobile_homeowners"
    assert "homeowners" not in result.lines, "the HO form yields to the titled mobile home line"
    assert any("(from homeowners)" in e.signal for e in _finding(result, "mobile_homeowners").evidence)
    for texts in (home, dwelling, mobile):
        _assert_quotes_verbatim(detect_from_text(texts), texts)


def test_a_builders_risk_title_takes_the_commercial_property_forms():
    texts = _doc("COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS\nBUILDERS RISK COVERAGE FORM CP 00 20 10 12\n"
                 "CP 10 30 09 17 Causes Of Loss - Special Form")
    result = detect_from_text(texts)
    assert result.line == "builders_risk"
    assert "property" not in result.lines


def test_flood_life_and_comprehensive_personal_liability():
    flood = _doc("STANDARD FLOOD INSURANCE POLICY\nDwelling Form\nFlood Zone AE\nNational Flood Insurance Program")
    assert detect_from_text(flood).line == "flood"

    life = _doc("TERM LIFE INSURANCE POLICY\nPolicy Data Page\nFace Amount $500,000\nDeath Benefit Option A\n"
                "Primary Beneficiary: Spouse")
    result = detect_from_text(life)
    assert result.line == "life"
    assert result.line in adapter_lines()

    cpl = _doc("COMPREHENSIVE PERSONAL LIABILITY POLICY DECLARATIONS\nCoverage L - Personal Liability $300,000")
    result = detect_from_text(cpl)
    assert result.line == "comprehensive_personal_liability"
    for texts in (flood, life, cpl):
        _assert_quotes_verbatim(detect_from_text(texts), texts)


def test_a_denied_coverage_is_not_a_title():
    texts = _doc("HOMEOWNERS POLICY DECLARATIONS\nThis policy is not a standard flood insurance policy.")
    result = detect_from_text(texts)
    assert result.line == "homeowners"
    assert "flood" not in result.lines


def test_a_personal_umbrella_title_is_not_read_as_a_commercial_umbrella():
    texts = _doc("PERSONAL UMBRELLA POLICY\nSchedule of Underlying Insurance\nRetained Limit $1,000")
    result = detect_from_text(texts)
    assert result.line == "personal_umbrella"
    assert "umbrella" not in result.lines


def test_matching_ignores_case_and_line_breaks_and_quotes_the_printed_text():
    text = "Commercial  General\nLiability Coverage Part"
    evidence = page_evidence(3, text)
    assert [(e.line, e.page, e.signal) for e in evidence] == [("gl", 3, "title")]
    assert evidence[0].quote == text


def test_the_word_prefilter_never_changes_a_match():
    """The prefilter skips a regex only when a word it needs is missing from the page."""
    import dataclasses

    comp = load_signals()["_compiled"]

    def strip(rules):
        return tuple(dataclasses.replace(r, patterns=tuple(dataclasses.replace(p, needs=()) for p in r.patterns))
                     for r in rules)

    bare = dataclasses.replace(comp, title_rules=strip(comp.title_rules), indirect_rules=strip(comp.indirect_rules),
                               package_rules=strip(comp.package_rules),
                               part_names=tuple((ln, dataclasses.replace(p, needs=())) for ln, p in comp.part_names))
    pages = [*_CPP, "Experience Mod 0.9, Garaged location 3, VIN 123, motor homes, Personal & Advertising Injury",
             "MOBILE HOMEOWNERS POLICY DECLARATIONS - Builder's Risk Coverage Form - Workers' Compensation and "
             "Employers' Liability Insurance Policy Information Page"]
    for i, text in enumerate(pages, start=1):
        assert page_evidence(i, text) == page_evidence(i, text, {"_compiled": bare})


def test_a_zip_code_and_a_short_wc_number_are_not_forms():
    assert page_evidence(1, "Mailing address: 100 Main St, San Francisco, CA 94107") == []
    assert page_evidence(1, "Reference WC 12 34") == []


# --------------------------------------------------------------------------
# Indirect evidence
# --------------------------------------------------------------------------


def test_an_indirect_only_document_resolves_when_the_clues_are_many():
    texts = _doc("Experience Modification Factor 0.87\nEstimated Annual Remuneration $420,000\n"
                 "Class 5403 Carpentry payroll $120,000",
                 "Bodily Injury by Accident $100,000 each accident\nBodily Injury by Disease $500,000 policy limit\n"
                 "Other States Insurance: all states except ND, OH, WA, WY")
    result = detect_from_text(texts)
    assert result.line == "wc"
    assert any("indirect clues only" in note for note in result.notes)
    _assert_quotes_verbatim(result, texts)


def test_a_weak_indirect_document_stays_not_sure():
    texts = _doc("Total payroll for the period: $80,000", total=3)
    result = detect_from_text(texts)
    assert result.line is None
    assert result.lines == ("wc",)
    assert result.confidence < 0.5
    assert result.pages_read == (1, 2, 3)
    assert any("below sure" in note for note in result.notes)


# --------------------------------------------------------------------------
# Reading on, and stopping
# --------------------------------------------------------------------------


def test_a_clue_only_on_page_seven_is_found_and_reading_stops_there():
    texts = _doc(*([FILLER] * 6), "WORKERS COMPENSATION AND EMPLOYERS LIABILITY POLICY", total=10)
    result = detect_from_text(texts)
    assert result.line == "wc"
    assert result.pages_read == (1, 2, 3, 4, 5, 6, 7)
    assert _finding(result, "wc").pages == (7,)


def test_a_single_sure_line_stops_early_unless_told_to_read_on():
    texts = _doc("COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS", total=5)
    assert detect_from_text(texts).pages_read == (1,)
    assert detect_from_text(texts, stop_when_sure=False).pages_read == (1, 2, 3, 4, 5)


def test_max_pages_caps_the_reading_and_says_so():
    texts = _doc(*([FILLER] * 6), "WORKERS COMPENSATION AND EMPLOYERS LIABILITY POLICY")
    result = detect_from_text(texts, max_pages=3)
    assert result.pages_read == (1, 2, 3)
    assert result.line is None
    assert any("max_pages" in note for note in result.notes)


def test_pages_are_read_in_ascending_order_whatever_the_mapping_order():
    texts = {3: FILLER, 1: FILLER, 2: "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS"}
    result = detect_from_text(texts)
    assert result.pages_read == (1, 2)
    assert result.line == "gl"


def test_nothing_found_says_so():
    result = detect_from_text(_doc(FILLER, FILLER))
    assert result.findings == () and result.line is None and result.confidence == 0.0
    assert any("no line evidence" in note for note in result.notes)


def test_a_bad_page_number_or_text_is_refused():
    with pytest.raises(ValueError):
        detect_from_text({0: "x"})
    with pytest.raises(TypeError):
        detect_from_text({1: b"bytes"})
    with pytest.raises(ValueError):
        detect_from_text({1: "x"}, max_pages=0)


# --------------------------------------------------------------------------
# Packages
# --------------------------------------------------------------------------


def test_a_businessowners_policy_printing_both_parts_is_a_package_of_boppr_and_bopgl():
    texts = _doc("BUSINESSOWNERS POLICY DECLARATIONS\nForms: BP 00 03 07 13, BP 04 17 01 10",
                 "SECTION I - PROPERTY\nA. Coverage\nWe will pay for direct physical loss of or damage to Covered Property",
                 FILLER,
                 "SECTION II - LIABILITY\nA. Coverages\n1. Business Liability",
                 FILLER)
    result = detect_from_text(texts)
    assert result.package
    assert set(result.lines) == {"boppr", "bopgl"}
    assert result.line is None
    assert result.pages_read == (1, 2, 3, 4, 5)
    assert 2 in _finding(result, "boppr").pages and 4 not in _finding(result, "boppr").pages
    assert 4 in _finding(result, "bopgl").pages and 2 not in _finding(result, "bopgl").pages
    _assert_quotes_verbatim(result, texts)


def test_a_businessowners_property_policy_alone_is_boppr():
    texts = _doc("BUSINESSOWNERS PROPERTY DECLARATIONS\nBP 00 03 07 13\nSECTION I - PROPERTY")
    result = detect_from_text(texts)
    assert not result.package
    assert result.line == "boppr"
    assert "bopgl" not in result.lines, "the shared BP form goes to the titled part only"


_CPP = (
    "# COMMON POLICY DECLARATIONS\nIL DS 00 09 07\nNamed Insured: Acme Widgets LLC\n"
    "<table><tr><td>Coverage Parts</td><td>Premium</td></tr>"
    "<tr><td>Commercial General Liability Coverage Part</td><td>$4,210.00</td></tr>"
    "<tr><td>Commercial Property Coverage Part</td><td>$2,980.00</td></tr>"
    "<tr><td>Commercial Auto Coverage Part</td><td>$6,115.00</td></tr></table>",
    "# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nEach Occurrence Limit $1,000,000\n"
    "General Aggregate Limit $2,000,000\nCG 00 01 04 13",
    "# COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS\nBuilding $1,200,000\nCP 00 10 10 12",
    "Premises 1, Building 1: Construction: Joisted masonry. Protection Class 3.",
    "# BUSINESS AUTO DECLARATIONS\nCA 00 01 10 13\nSchedule of Covered Autos",
    "THIS ENDORSEMENT CHANGES THE POLICY. PLEASE READ IT CAREFULLY.\nNUCLEAR ENERGY LIABILITY EXCLUSION\n"
    "This endorsement modifies insurance provided under the following:\nCOMMERCIAL AUTO COVERAGE PART\n"
    "COMMERCIAL GENERAL LIABILITY COVERAGE PART\nCOMMERCIAL INLAND MARINE COVERAGE PART\n"
    "EQUIPMENT BREAKDOWN COVERAGE PART\nCOMMERCIAL PROPERTY COVERAGE PART\nIL 00 21 09 08",
)


def test_a_commercial_package_reads_every_page_and_maps_each_part_to_its_pages():
    texts = _doc(*_CPP)
    result = detect_from_text(texts)
    assert result.package
    assert result.line is None
    assert set(result.lines) == {"gl", "property", "auto"}
    assert "commercial_package" not in result.lines, "the container is never a part"
    assert result.pages_read == (1, 2, 3, 4, 5, 6)
    assert _finding(result, "gl").pages == (1, 2)
    assert _finding(result, "property").pages[:2] == (1, 3)
    assert _finding(result, "auto").pages == (1, 5)
    assert not ({"inland_marine", "equipment_breakdown"} & set(result.lines)), \
        "an interline endorsement's list of parts is not the policy's parts"
    assert [f.score for f in result.findings] == sorted((f.score for f in result.findings), reverse=True)
    assert result.confidence == result.findings[0].score
    declared = [e for e in _finding(result, "property").evidence if e.signal == "declarations_part"]
    assert declared and declared[0].page == 1
    _assert_quotes_verbatim(result, texts)


def test_page_evidence_reports_the_package_clues_of_a_common_declarations_page():
    evidence = page_evidence(1, _CPP[0])
    signals = {e.signal for e in evidence}
    assert {"package:common_policy_declarations", "package:il_ds_00", "package:parts_listing"} <= signals
    assert {e.line for e in evidence if e.signal == "declarations_part"} == {"gl", "property", "auto"}
    assert all(e.quote in _CPP[0] for e in evidence)


def test_a_monoline_iso_policy_with_common_declarations_reads_on_but_is_not_a_package():
    texts = _doc("COMMON POLICY DECLARATIONS\nIL DS 00 09 07",
                 "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nCG 00 01 04 13",
                 _CPP[5], FILLER)
    result = detect_from_text(texts)
    assert not result.package
    assert result.line == "gl"
    assert result.pages_read == (1, 2, 3, 4), "a package clue makes it read every page"
    assert any("fewer than two parts" in note for note in result.notes)


def test_a_policy_calling_itself_a_package_with_one_part_found_is_not_sure():
    texts = _doc("COMMERCIAL PACKAGE POLICY", "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS")
    result = detect_from_text(texts)
    assert not result.package
    assert result.line is None
    assert "commercial_package" in result.lines and "gl" in result.lines


def test_a_common_declarations_form_listing_parts_without_premiums_is_not_a_package():
    """Seen on a real CGL: the common declarations prints every coverage part as a label."""
    texts = _doc("COMMON POLICY DECLARATIONS\nPage 1 of 2\nCommercial Property Coverage Part\n"
                 "Commercial General Liability Coverage Part\nCommercial Auto Coverage Part\nTOTAL ADVANCE PREMIUM",
                 "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nCG 00 01 04 13")
    result = detect_from_text(texts)
    assert not result.package
    assert result.line == "gl"
    assert result.lines == ("gl",)


def test_a_title_inside_a_sentence_is_a_mention_not_a_part():
    """Seen on a real CGL: an endorsement cross-referencing another line's coverage form."""
    texts = _doc("COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nCG 00 01 04 13",
                 "This endorsement amends SECTION III - LIMITS OF INSURANCE of the Errors and Omissions Insurance "
                 "Coverage Form and the Liquor Liability Coverage Form.")
    result = detect_from_text(texts, stop_when_sure=False)
    assert not result.package
    assert result.line == "gl"
    eo = _finding(result, "professional_eo")
    assert [e.signal for e in eo.evidence] == ["mention"]
    assert eo.score == pytest.approx(0.30)


def test_a_policy_calling_itself_businessowners_gives_its_liability_clues_to_bopgl():
    """Seen on a real carrier BOP with proprietary forms: liability limits, no ISO part titles."""
    texts = _doc("Business Owners Policy\nGeneral Aggregate Limit $2,000,000\nDamage To Premises Rented To You "
                 "$300,000\nProducts-Completed Operations Aggregate $2,000,000\nPersonal and Advertising Injury "
                 "$1,000,000")
    result = detect_from_text(texts)
    assert "gl" not in result.lines
    assert result.lines[0] == "bopgl"


def test_crime_forms_are_noted_not_detected():
    texts = _doc("COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nCR 00 21 11 15", FILLER)
    result = detect_from_text(texts)
    assert result.line == "gl"
    assert any(note.startswith("CR forms printed") for note in result.notes)


# --------------------------------------------------------------------------
# Confusable lines
# --------------------------------------------------------------------------


def test_confusable_autos_that_are_close_stay_not_sure():
    texts = _doc("VIN 1FTFW1E50MFA00001\nGaraging address: 12 Elm St")
    result = detect_from_text(texts)
    assert result.line is None
    assert {"auto", "personal_auto"} <= set(result.lines)
    assert any("confusable" in note for note in result.notes)


def test_two_titled_lines_of_one_confusable_group_are_neither_a_package_nor_sure():
    texts = _doc("HOMEOWNERS POLICY DECLARATIONS", "DWELLING FIRE POLICY DECLARATIONS")
    result = detect_from_text(texts, stop_when_sure=False)
    assert not result.package
    assert result.line is None
    assert any("confusable" in note for note in result.notes)


def test_detected_lines_are_always_canonical_adapter_lines():
    for texts in (_doc(*_CPP), _doc("BOAT POLICY DECLARATIONS\nHull Identification Number ABC12345D404"),
                  _doc("MOTORCYCLE POLICY DECLARATIONS\nPP 00 01 01 05")):
        result = detect_from_text(texts)
        assert set(result.lines) <= detectable_lines()
        assert "other" not in result.lines
    assert detect_from_text(_doc("BOAT POLICY DECLARATIONS\nHull Identification Number ABC")).line == "ocean_marine"
    assert detect_from_text(_doc("MOTORCYCLE POLICY DECLARATIONS\nPP 00 01 01 05")).line == "motorcycle"
