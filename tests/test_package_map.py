"""Package map and line confirmation (design steps 1-2, workstream A4): no GPU, a fake evidence function
and a fake model. Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pytest

from serving.lob_detection.types import Evidence
from serving.package.package_map import (
    PackageMapError,
    build_package_map,
    check_package_map,
    confirm_choices,
    confirm_lines,
    confirm_pages,
)
from serving.package.types import FLAG_LINE_ADDED, FLAG_LINE_DROPPED, PackageMap

_TAG = re.compile(r"@(\w+)(?::([\d.]+))?(?:/(\S+))?")


def fake_evidence(page: int, text: str, signals: dict | None = None) -> list[Evidence]:
    """``@line[:weight][/signal]`` in the text is one clue (weight 1, signal ``title`` by default)."""
    return [Evidence(line=m.group(1), page=page, quote=m.group(0), signal=m.group(3) or "title",
                     weight=float(m.group(2) or 1.0)) for m in _TAG.finditer(text)]


def build(texts: dict[int, str], page_count: int | None = None, **kwargs) -> PackageMap:
    return build_package_map(texts, page_count=page_count or max(texts), evidence_fn=fake_evidence, **kwargs)


def every_page_once(package_map: PackageMap) -> None:
    placed = list(package_map.common_pages) + [p for pages in package_map.pages_by_line.values() for p in pages]
    assert sorted(placed) == list(range(1, package_map.page_count + 1))
    assert set(package_map.page_sources) == set(range(1, package_map.page_count + 1))


GL_PROPERTY_AUTO = {
    1: "COMMON POLICY DECLARATIONS\nNamed insured ACME\nCoverage parts: @gl @property @auto",
    2: "IL 00 17 COMMON POLICY CONDITIONS\nCancellation ...",
    3: "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS @gl:3/title",
    4: "CG 00 01 Commercial General Liability Coverage Form @gl/form_prefix:CG",
    5: "SECTION IV - CONDITIONS continued ...",
    6: "COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS @property:3",
    7: "Building and personal property schedule continued",
    8: "BUSINESS AUTO DECLARATIONS @auto:3",
    9: "Schedule of covered autos continued",
    10: "IL 09 85 Disclosure pursuant to terrorism risk insurance act",
}


def test_gl_property_auto_package_with_common_declarations_and_forms() -> None:
    package_map = build(GL_PROPERTY_AUTO)
    assert package_map.lines == ("gl", "property", "auto")
    assert package_map.pages_by_line == {"gl": (3, 4, 5), "property": (6, 7), "auto": (8, 9)}
    assert package_map.common_pages == (1, 2, 10)
    assert package_map.declarations_page == 1
    assert package_map.part_pages("property") == (1, 6, 7)
    assert set(package_map.page_sources.values()) == {"markdown"}
    every_page_once(package_map)


def test_pages_with_no_evidence_continue_the_part_before() -> None:
    package_map = build({1: "@gl:3", 2: "more", 3: "more", 4: "@wc:3", 5: "more"})
    assert package_map.pages_by_line == {"gl": (1, 2, 3), "wc": (4, 5)}
    assert package_map.common_pages == ()


def test_pages_before_the_first_part_are_common() -> None:
    package_map = build({1: "cover letter", 2: "table of contents", 3: "@gl:3", 4: "more"})
    assert package_map.common_pages == (1, 2)
    assert package_map.pages_by_line == {"gl": (3, 4)}


def test_a_common_form_continues_as_common_until_the_next_banner() -> None:
    package_map = build({1: "@gl:3", 2: "IL 00 21 nuclear energy exclusion", 3: "its second page", 4: "@gl/form"})
    assert package_map.pages_by_line == {"gl": (1, 4)}
    assert package_map.common_pages == (2, 3)


def test_line_evidence_beats_a_common_form_number_on_the_same_page() -> None:
    package_map = build({1: "@gl:3 forms: CG 00 01, IL 00 17"})
    assert package_map.pages_by_line == {"gl": (1,)}


def test_markdown_missing_or_empty_reads_the_text_layer() -> None:
    package_map = build({1: "@gl:3", 2: "  ", 4: "more"}, page_count=4,
                        text_layer={2: "@auto:3", 3: "garaging schedule continued"})
    assert package_map.page_sources == {1: "markdown", 2: "text_layer", 3: "text_layer", 4: "markdown"}
    assert package_map.pages_by_line == {"gl": (1,), "auto": (2, 3, 4)}


def test_page_with_neither_text_is_recorded_and_placed() -> None:
    hinted = build({1: "@gl:3", 3: "more"}, page_count=3, lines_hint=["gl"])
    assert hinted.page_sources[2] == "line_hint"
    assert hinted.pages_by_line == {"gl": (1, 2, 3)}

    unhinted = build({1: "@gl:3", 3: "more"}, page_count=3)
    assert unhinted.page_sources[2] == "unassigned"
    assert unhinted.common_pages == (2,)
    assert unhinted.pages_by_line == {"gl": (1, 3)}       # the part runs past the unreadable page
    assert any("no text for page(s) 2" in note for note in unhinted.notes)


@pytest.mark.parametrize("texts, page_count", [
    ({1: "@gl:3"}, 1),
    ({}, 1),
    ({}, 5),
    ({1: "@gl:3", 2: "@property:3"}, 9),
    ({1: "", 2: "   "}, 2),
    ({3: "@auto"}, 3),
])
def test_invariant_every_page_exactly_once_on_odd_inputs(texts: dict[int, str], page_count: int) -> None:
    package_map = build_package_map(texts, page_count=page_count, evidence_fn=fake_evidence)
    every_page_once(package_map)
    assert package_map.all_pages() == tuple(range(1, page_count + 1))
    # A declarations page is a common page, or there is none (R2 M6: a part's own page is no common one).
    assert package_map.declarations_page is None or package_map.declarations_page in package_map.common_pages


def test_empty_texts_give_a_map_of_common_pages_and_declarations_page_one() -> None:
    package_map = build_package_map({}, page_count=4, evidence_fn=fake_evidence)
    assert package_map.lines == ()
    assert package_map.common_pages == (1, 2, 3, 4)
    assert package_map.declarations_page == 1
    assert set(package_map.page_sources.values()) == {"unassigned"}


def test_bad_input_is_refused() -> None:
    with pytest.raises(PackageMapError):
        build_package_map({1: "x"}, page_count=0, evidence_fn=fake_evidence)
    with pytest.raises(PackageMapError):
        build_package_map({1: "x", 4: "y"}, page_count=3, evidence_fn=fake_evidence)
    with pytest.raises(PackageMapError):
        build_package_map({1: "x"}, page_count=1, lines_hint=["not_a_line"], evidence_fn=fake_evidence)


def test_check_package_map_refuses_a_lost_or_doubled_page_or_a_non_canonical_line() -> None:
    sources = {1: "markdown", 2: "markdown"}
    with pytest.raises(PackageMapError, match="loses"):
        check_package_map(PackageMap(page_count=2, lines=("gl",), pages_by_line={"gl": (1,)}, page_sources=sources))
    with pytest.raises(PackageMapError, match="more than once"):
        check_package_map(PackageMap(page_count=2, lines=("gl",), pages_by_line={"gl": (1, 2)}, common_pages=(2,),
                                     page_sources=sources))
    with pytest.raises(PackageMapError, match="canonical"):
        check_package_map(PackageMap(page_count=2, lines=("classic_auto",), pages_by_line={"classic_auto": (1, 2)},
                                     page_sources=sources))
    with pytest.raises(PackageMapError, match="canonical"):
        check_package_map(PackageMap(page_count=2, lines=("commercial_package",),
                                     pages_by_line={"commercial_package": (1, 2)}, page_sources=sources))


def test_evidence_lines_are_canonical_and_unknown_ones_ignored() -> None:
    package_map = build({1: "@classic_auto:3", 2: "@martian_line:9", 3: "@commercial_package/package:master"})
    assert package_map.lines == ("personal_auto",)
    assert package_map.pages_by_line == {"personal_auto": (1, 2)}
    assert 3 in package_map.common_pages
    assert any("martian_line" in note for note in package_map.notes)


def test_two_lines_with_similar_weight_go_to_the_stronger_with_a_note() -> None:
    package_map = build({1: "@gl:3 @property:2.5"})
    assert package_map.pages_by_line == {"gl": (1,)}
    assert any("similar weight" in note and "gl" in note for note in package_map.notes)


def test_a_tie_keeps_the_running_part() -> None:
    package_map = build({1: "@property:3", 2: "@gl:2 @property:2"})
    assert package_map.pages_by_line == {"property": (1, 2)}


def test_a_page_of_several_lines_beside_common_forms_is_a_common_schedule() -> None:
    package_map = build({1: "@gl:3", 2: "Forms schedule: @gl:2 @property:2 @auto:2 IL 00 17 IL 00 21", 3: "@auto:3"})
    assert 2 in package_map.common_pages
    assert any("common schedule" in note for note in package_map.notes)


def test_indirect_evidence_does_not_start_or_switch_a_part() -> None:
    package_map = build({1: "payroll by class @wc/indirect:payroll", 2: "@gl:3", 3: "VIN @auto:2/indirect:vin"})
    assert package_map.common_pages == (1,)
    assert package_map.pages_by_line == {"gl": (2, 3)}


def test_master_page_lists_its_parts_and_is_common_even_with_strong_evidence() -> None:
    package_map = build({1: "@gl:3", 2: "COMMON POLICY DECLARATIONS @gl:5 @property:5", 3: "@property:3"})
    assert package_map.declarations_page == 2
    assert 2 in package_map.common_pages


def test_master_title_in_a_forms_schedule_body_is_not_the_master_page() -> None:
    body = "GL FORMS SCHEDULE @gl:3\n" + "x" * 800 + "\nIL DS 00 09 08 Common Policy Declarations\n" + "y" * 400
    package_map = build({1: body})
    assert package_map.pages_by_line == {"gl": (1,)}


def test_businessowners_with_property_and_liability_parts_is_boppr_and_bopgl() -> None:
    package_map = build({
        1: "BUSINESSOWNERS POLICY DECLARATIONS @business_owners:3",
        2: "SECTION I - PROPERTY @property:3",
        3: "property continued",
        4: "SECTION II - LIABILITY @gl:3",
        5: "liability continued",
    })
    assert package_map.lines == ("boppr", "bopgl")
    assert package_map.pages_by_line == {"boppr": (2, 3), "bopgl": (4, 5)}
    assert package_map.common_pages == (1,)
    assert package_map.declarations_page == 1                 # the window plan's declarations rule
    assert any("businessowners" in note for note in package_map.notes)


def test_bop_parts_named_directly() -> None:
    package_map = build({1: "@boppr:3", 2: "more", 3: "@bopgl:3"})
    assert package_map.lines == ("boppr", "bopgl")
    assert package_map.pages_by_line == {"boppr": (1, 2), "bopgl": (3,)}


def test_property_outside_a_businessowners_policy_stays_property() -> None:
    package_map = build({1: "@property:3", 2: "@gl:3"})
    assert package_map.lines == ("property", "gl")


def test_hinted_line_with_no_page_is_kept_only_when_the_master_lists_it() -> None:
    texts = {1: "COMMON POLICY DECLARATIONS @gl @inland_marine", 2: "@gl:3"}
    kept = build(texts, lines_hint=["gl", "inland_marine"])
    assert kept.lines == ("gl", "inland_marine")
    assert kept.pages_by_line["inland_marine"] == ()
    assert any("inland_marine" in note and "kept" in note for note in kept.notes)
    every_page_once(kept)

    nowhere = build(texts, lines_hint=["gl", "wc"])
    assert nowhere.lines == ("gl",)
    assert any("wc" in note and "not added" in note for note in nowhere.notes)


def test_master_line_without_pages_or_hint_is_noted_not_added() -> None:
    package_map = build({1: "COMMON POLICY DECLARATIONS @gl @crime_fidelity", 2: "@gl:3"})
    assert package_map.lines == ("gl",)
    assert any("crime_fidelity" in note for note in package_map.notes)


def test_hint_commercial_package_is_not_a_part_line() -> None:
    package_map = build({1: "@gl:3"}, lines_hint=["commercial_package"])
    assert package_map.lines == ("gl",)
    assert any("commercial_package" in note for note in package_map.notes)


def test_declarations_page_rule() -> None:
    master = build({1: "letter", 2: "@gl:3 declarations", 3: "COMMON POLICY DECLARATIONS"})
    assert master.declarations_page == 3                     # the master page first
    planned = build({1: "letter", 2: "@gl:3 General liability declarations", 3: "more"})
    # contracts.window_plan's rule finds page 2 - but it is the gl part's own page, not a common one (R2 M6).
    assert planned.declarations_page is None and any("belongs to the gl part" in n for n in planned.notes)
    neither = build({1: "letter", 2: "@gl:3"})
    assert neither.declarations_page == 1                    # else page 1


# --- confirm_lines ---------------------------------------------------------------------------------


@dataclass
class FakeGeneration:
    text: str


class FakeModel:
    def __init__(self, answer: str | Exception) -> None:
        self.answer = answer
        self.calls: list[dict] = []

    def generate(self, model, messages, **kwargs):
        self.calls.append({"model": model, "messages": messages, **kwargs})
        if isinstance(self.answer, Exception):
            raise self.answer
        return FakeGeneration(self.answer)


IMAGES = [f"page{n}.png" for n in range(1, 11)]


def confirm(package_map: PackageMap, answer: str | Exception, **kwargs) -> tuple[PackageMap, FakeModel]:
    fake = FakeModel(answer)
    texts = kwargs.pop("page_texts", GL_PROPERTY_AUTO)
    return confirm_lines(package_map, model="the-model", generate=fake.generate, image_paths=IMAGES,
                         page_texts=texts, **kwargs), fake


def test_confirm_agreeing_changes_nothing_and_sends_one_structured_base_call() -> None:
    package_map = build(GL_PROPERTY_AUTO)
    confirmed, fake = confirm(package_map, json.dumps({"lines": ["gl", "property", "auto"], "notes": ""}))
    assert confirmed.lines == package_map.lines and confirmed.flags == ()
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["adapter"] == ""                              # NO_ADAPTER: the base
    assert call["json_schema"]["properties"]["lines"]["items"]["enum"] == confirm_choices()
    assert "commercial_package" not in confirm_choices()
    shown = [b["image"] for b in call["messages"][1]["content"] if b["type"] == "image"]
    assert shown == ["page1.png", "page3.png", "page6.png", "page8.png"]
    assert confirm_pages(package_map) == [1, 3, 6, 8]
    texts = [b["text"] for b in call["messages"][1]["content"] if b["type"] == "text"]
    assert texts[0].startswith("<page 1 of 10>") and "COMMON POLICY DECLARATIONS" in texts[0]
    system = call["messages"][0]["content"]
    assert "`gl` - pages 3-5" in system and '"lines"' in system


def test_confirm_adds_a_line_with_no_pages_and_flags_it() -> None:
    package_map = build(GL_PROPERTY_AUTO)
    confirmed, _ = confirm(package_map, json.dumps({"lines": ["gl", "property", "auto", "umbrella"],
                                                    "notes": "umbrella listed"}))
    assert confirmed.lines == ("gl", "property", "auto", "umbrella")
    assert confirmed.pages_by_line["umbrella"] == ()
    assert confirmed.flags == (FLAG_LINE_ADDED,)
    assert "model: umbrella listed" in confirmed.notes
    every_page_once(confirmed)


def test_confirm_drop_flags_but_keeps_the_pages() -> None:
    package_map = build(GL_PROPERTY_AUTO)
    confirmed, _ = confirm(package_map, json.dumps({"lines": ["gl", "property"], "notes": ""}))
    assert confirmed.lines == ("gl", "property", "auto")
    assert confirmed.pages_by_line["auto"] == (8, 9)
    assert confirmed.flags == (FLAG_LINE_DROPPED,)
    assert any("left out auto" in note for note in confirmed.notes)


@pytest.mark.parametrize("answer", [
    RuntimeError("engine down"),
    "not json",
    json.dumps({"lines": "gl"}),
    json.dumps({"lines": ["martian_line"], "notes": ""}),
])
def test_confirm_failure_leaves_the_map_unchanged_with_a_note(answer) -> None:
    package_map = build(GL_PROPERTY_AUTO)
    confirmed, _ = confirm(package_map, answer)
    assert confirmed.lines == package_map.lines
    assert confirmed.pages_by_line == package_map.pages_by_line
    assert confirmed.flags == ()
    assert confirmed.notes[-1].startswith("confirm call failed")


def test_confirm_image_only_and_named_adapter() -> None:
    package_map = build(GL_PROPERTY_AUTO)
    _, fake = confirm(package_map, json.dumps({"lines": ["gl", "property", "auto"], "notes": ""}),
                      page_texts=None, adapter="policy-v4")
    call = fake.calls[0]
    assert call["adapter"] == "policy-v4"
    texts = [b["text"] for b in call["messages"][1]["content"] if b["type"] == "text"]
    assert texts == ["<page 1 of 10>", "<page 3 of 10>", "<page 6 of 10>", "<page 8 of 10>"]


def test_confirm_on_a_map_with_no_lines_shows_the_declarations_page() -> None:
    package_map = build_package_map({}, page_count=2, evidence_fn=fake_evidence)
    confirmed, fake = confirm(package_map, json.dumps({"lines": ["gl"], "notes": ""}), page_texts={})
    assert confirm_pages(package_map) == [1]
    assert confirmed.lines == ("gl",) and confirmed.flags == (FLAG_LINE_ADDED,)
    every_page_once(confirmed)


def test_confirm_refuses_too_few_images() -> None:
    package_map = build(GL_PROPERTY_AUTO)
    with pytest.raises(PackageMapError):
        confirm_lines(package_map, model=None, generate=FakeModel("{}").generate, image_paths=IMAGES[:3],
                      page_texts=None)
