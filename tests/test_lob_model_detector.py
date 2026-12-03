"""The model line-of-business detector (workstream A2; spec
Documentation/LOB_DETECTION_AND_PACKAGE_READ.md section 1): it reads page groups
until sure, quotes its evidence, and every quote is checked against the page text.
A fake ``generate`` answers per page group - no GPU, no model.
"""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace

import jsonschema
import pytest

from serving.lob_detection.model_detector import (
    IMAGE_ONLY_CAP,
    NOTE_GROUP_FAILED,
    NOTE_NO_ANSWER,
    NOTE_PACKAGE_UNSUPPORTED,
    NOTE_QUOTE_NEIGHBOUR,
    NOTE_QUOTE_NOT_FOUND,
    NOTE_UNVERIFIABLE,
    UNVERIFIED_CAP,
    DetectionAnswerError,
    detect_with_model,
    detection_answer,
    detection_lines,
    detection_meanings,
    detection_messages,
    detection_schema,
    parse_detection,
    render_detection_prompt,
    verify_quotes,
)

WC_TITLE = "WORKERS COMPENSATION AND EMPLOYERS LIABILITY INSURANCE POLICY"
GL_TITLE = "Commercial General Liability Declarations"
PROPERTY_TITLE = "Commercial Property Coverage Part Declarations"


def _pages(count: int, **printed: str) -> dict[int, str]:
    """``count`` pages of filler text, with ``printed`` (``p3="..."``) on the pages named."""
    texts = {page: f"Page {page} of the policy. Conditions and definitions apply." for page in range(1, count + 1)}
    for key, text in printed.items():
        texts[int(key[1:])] += "\n\n" + text
    return texts


def _answer(*lines: tuple[str, float, list[tuple[int, str]]], package: bool = False,
            reasoning: str = "Read from the pages.") -> str:
    return json.dumps({
        "lines": [{"line": line, "confidence": confidence,
                   "evidence": [{"page": page, "quote": quote} for page, quote in evidence]}
                  for line, confidence, evidence in lines],
        "package": package, "reasoning": reasoning,
    })


NOTHING = _answer(reasoning="These pages name no line.")


class FakeGenerate:
    """Answers each page group from ``answers`` (keyed by the group's first page), and records the calls."""

    def __init__(self, answers: dict[int, object], default: object = NOTHING) -> None:
        self.answers = answers
        self.default = default
        self.calls: list[dict] = []

    def __call__(self, model, messages, **kwargs):
        markers = [re.match(r"<page (\d+) of (\d+)>", block["text"]) for block in messages[1]["content"]
                   if block["type"] == "text"]
        pages = [int(m.group(1)) for m in markers if m]
        self.calls.append({"pages": pages, "messages": messages, **kwargs})
        answer = self.answers.get(pages[0], self.default)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, SimpleNamespace):
            return answer
        return SimpleNamespace(text=answer, tokens=[], token_logprobs=[])


def _images(count: int) -> list[str]:
    return [f"/tmp/page-{page}.png" for page in range(1, count + 1)]


def _detect(generate: FakeGenerate, count: int, texts: dict[int, str] | None, **kwargs):
    return detect_with_model("model", generate, image_paths=_images(count), page_texts=texts, **kwargs)


# --------------------------------------------------------------------------
# Reading until sure
# --------------------------------------------------------------------------


def test_a_line_plain_on_page_one_stops_after_the_first_group():
    texts = _pages(12, p1=WC_TITLE)
    generate = FakeGenerate({1: _answer(("wc", 0.97, [(1, WC_TITLE)]))})

    result = _detect(generate, 12, texts)

    assert [call["pages"] for call in generate.calls] == [[1, 2, 3, 4]]
    assert result.source == "model"
    assert (result.line, result.confidence, result.package) == ("wc", 0.97, False)
    assert result.pages_read == (1, 2, 3, 4)
    assert result.findings[0].evidence[0].quote == WC_TITLE
    assert result.findings[0].pages == (1,)
    assert result.reasoning == "Read from the pages."


def test_a_clue_only_on_pages_nine_and_ten_is_read_on_until_found():
    texts = _pages(14, p9="Each Occurrence Limit $1,000,000", p10="Products-Completed Operations Aggregate")
    generate = FakeGenerate({9: _answer(("gl", 0.93, [(9, "Each Occurrence Limit $1,000,000"),
                                                      (10, "Products-Completed Operations Aggregate")]))})

    result = _detect(generate, 14, texts)

    assert [call["pages"][0] for call in generate.calls] == [1, 5, 9]
    assert result.line == "gl"
    assert result.pages_read == tuple(range(1, 13))
    assert result.findings[0].pages == (9, 10)


def test_an_invented_quote_is_dropped_and_its_line_cannot_be_sure():
    texts = _pages(8, p1="Declarations")
    generate = FakeGenerate({1: _answer(("gl", 0.95, [(1, GL_TITLE)]))})

    result = _detect(generate, 8, texts)

    assert result.line is None
    assert result.findings[0].line == "gl"
    assert result.findings[0].score == UNVERIFIED_CAP
    assert result.findings[0].evidence == ()
    assert any(NOTE_QUOTE_NOT_FOUND in note for note in result.notes)
    assert len(generate.calls) == 2                 # not sure: it read on to the end


def test_a_quote_printed_on_the_neighbouring_page_is_kept_with_a_note_but_never_makes_a_line_sure():
    texts = _pages(4, p3=GL_TITLE)
    generate = FakeGenerate({1: _answer(("gl", 0.95, [(2, GL_TITLE)]))})

    result = _detect(generate, 4, texts)

    # Kept as evidence on the page that prints it, but a neighbour page's quote never counts toward sure (R1 M1).
    assert result.line is None and result.findings[0].line == "gl"
    evidence = result.findings[0].evidence[0]
    assert (evidence.page, evidence.signal) == (3, "model:neighbour_page")
    assert any(NOTE_QUOTE_NEIGHBOUR in note and "page 2" in note and "page 3" in note for note in result.notes)


def test_two_pages_away_is_not_a_neighbour():
    texts = _pages(4, p4=GL_TITLE)
    generate = FakeGenerate({1: _answer(("gl", 0.95, [(2, GL_TITLE)]))})

    result = _detect(generate, 4, texts)

    assert result.line is None and result.findings[0].score == UNVERIFIED_CAP


def test_image_only_quotes_cannot_be_verified_so_the_line_is_capped_below_sure():
    generate = FakeGenerate({1: _answer(("wc", 0.98, [(1, WC_TITLE)]))})

    result = _detect(generate, 6, None)

    assert result.line is None
    assert result.findings[0].score == IMAGE_ONLY_CAP
    assert result.findings[0].evidence[0].signal == "model:unverified"
    assert any(NOTE_UNVERIFIABLE in note for note in result.notes)
    # The question carried no page text: each marker stands alone.
    user = generate.calls[0]["messages"][1]["content"]
    assert [block["text"] for block in user if block["type"] == "text"] == [
        "<page 1 of 6>", "<page 2 of 6>", "<page 3 of 6>", "<page 4 of 6>"]
    assert "No page text is given here" in generate.calls[0]["messages"][0]["content"]


def test_a_package_keeps_reading_and_returns_every_part():
    texts = _pages(12, p1=GL_TITLE, p2=PROPERTY_TITLE, p10="Business Auto Declarations")
    generate = FakeGenerate({
        1: _answer(("gl", 0.95, [(1, GL_TITLE)]), ("property", 0.92, [(2, PROPERTY_TITLE)]), package=True),
        9: _answer(("auto", 0.91, [(10, "Business Auto Declarations")]), package=True,
                   reasoning="The auto part."),
    })

    result = _detect(generate, 12, texts)

    assert len(generate.calls) == 3                 # every page read to find every part
    assert result.package is True and result.line is None
    assert set(result.lines) == {"gl", "property", "auto"}
    assert result.lines[0] == "gl"                  # strongest first
    assert result.confidence == 0.92                # as sure as its second part
    assert result.reasoning == "The auto part."     # the last group's reasoning
    assert dict((f.line, f.pages) for f in result.findings)["auto"] == (10,)


def test_two_sure_lines_are_a_package_even_when_the_model_did_not_say_so():
    texts = _pages(8, p1="SECTION I - BUSINESSOWNERS PROPERTY COVERAGE",
                   p2="SECTION II - BUSINESSOWNERS LIABILITY COVERAGE")
    generate = FakeGenerate({1: _answer(("boppr", 0.95, [(1, "Businessowners Property Coverage")]),
                                        ("bopgl", 0.94, [(2, "SECTION II - BUSINESSOWNERS LIABILITY COVERAGE")]))})

    result = _detect(generate, 8, texts)

    assert result.package is True and set(result.lines) == {"boppr", "bopgl"}
    assert len(generate.calls) == 2


def test_a_package_claim_with_one_verified_line_is_not_reported_as_a_package():
    texts = _pages(4, p1=GL_TITLE)
    generate = FakeGenerate({1: _answer(("gl", 0.95, [(1, GL_TITLE)]), package=True)})

    result = _detect(generate, 4, texts)

    assert result.package is False and result.line == "gl"
    assert any(NOTE_PACKAGE_UNSUPPORTED in note for note in result.notes)


def test_an_unreadable_group_is_noted_and_skipped():
    texts = _pages(8, p5=WC_TITLE)
    generate = FakeGenerate({1: "I think this is a workers comp policy.",
                             5: _answer(("wc", 0.96, [(5, WC_TITLE)]))})

    result = _detect(generate, 8, texts)

    assert result.line == "wc"
    assert result.pages_read == (5, 6, 7, 8)
    assert any(note.startswith(f"{NOTE_GROUP_FAILED}: pages 1-4") for note in result.notes)
    assert not any("workers comp policy" in note for note in result.notes)   # the answer is not quoted


def test_a_failed_call_is_noted_and_every_group_failing_is_an_empty_result():
    generate = FakeGenerate({}, default=RuntimeError("engine down"))

    result = _detect(generate, 6, _pages(6))

    assert len(generate.calls) == 2
    assert (result.findings, result.pages_read, result.line, result.package) == ((), (), None, False)
    assert sum(NOTE_GROUP_FAILED in note for note in result.notes) == 2
    assert any(NOTE_NO_ANSWER in note for note in result.notes)


def test_the_base_model_reads_with_the_schema_by_default_and_an_adapter_when_named():
    from inference_core.model_runner import NO_ADAPTER

    texts = _pages(2, p1=WC_TITLE)
    generate = FakeGenerate({1: _answer(("wc", 0.97, [(1, WC_TITLE)]))})
    _detect(generate, 2, texts, lines=["gl", "wc"])
    _detect(generate, 2, texts, lines=["gl", "wc"], adapter="policy-v4")

    assert [call["adapter"] for call in generate.calls] == [NO_ADAPTER, "policy-v4"]
    assert generate.calls[0]["json_schema"] == detection_schema(["gl", "wc"])


def test_sure_reads_only_the_confidence_of_a_group_whose_quote_was_verified():
    texts = {page: text for page, text in _pages(8, p1=GL_TITLE).items() if page <= 4}   # 5-8 carry no text
    generate = FakeGenerate({1: _answer(("gl", 0.4, [(1, GL_TITLE)])),
                             5: _answer(("gl", 0.95, [(6, "Each Occurrence Limit")]))})

    result = _detect(generate, 8, texts, sure=0.55)

    assert result.findings[0].score == IMAGE_ONLY_CAP       # 0.6 from the unverifiable group
    assert result.line is None and result.confidence == IMAGE_ONLY_CAP


def test_max_pages_stops_the_reading():
    generate = FakeGenerate({})

    result = _detect(generate, 20, _pages(20), batch_pages=3, max_pages=7)

    assert [call["pages"] for call in generate.calls] == [[1, 2, 3], [4, 5, 6], [7]]
    assert result.pages_read == tuple(range(1, 8)) and result.line is None and result.findings == ()


def test_a_line_outside_the_candidates_is_dropped_and_another_spelling_is_read_as_its_line():
    texts = _pages(2, p1="Comprehensive Personal Liability Declarations")
    generate = FakeGenerate({1: _answer(("crop_hail", 0.9, [(1, "Declarations")]),
                                        ("cpl", 0.95, [(1, "Comprehensive Personal Liability Declarations")]))})

    result = _detect(generate, 2, texts)

    assert result.line == "comprehensive_personal_liability"
    assert result.lines == ("comprehensive_personal_liability",)


def test_the_lines_token_probability_lowers_a_confident_claim():
    text = _answer(("wc", 0.97, [(1, WC_TITLE)]))
    tokens = list(text)
    start = text.index('"wc"') + 1
    logprobs = [math.log(0.8) if start <= index < start + 2 else 0.0 for index in range(len(tokens))]

    answer, _ = parse_detection(text, ["wc"], tokens=tokens, logprobs=logprobs)

    assert answer["lines"][0]["confidence"] == pytest.approx(0.64)          # 0.8 * 0.8 < 0.97
    texts = _pages(4, p1=WC_TITLE)
    generate = FakeGenerate({1: SimpleNamespace(text=text, tokens=tokens, token_logprobs=logprobs)})
    assert _detect(generate, 4, texts).line is None                         # 0.64 is not sure


# --------------------------------------------------------------------------
# Checking quotes
# --------------------------------------------------------------------------


def test_quotes_match_with_case_whitespace_punctuation_and_html_ignored():
    # The last line is wc's own evidence (the text detector's experience-mod clue): the line keeps its confidence.
    texts = {1: "<table><tr><td>WORKERS'</td><td>Compensation</td></tr></table> Limit: 1,000,000 &amp; more\n"
                "Experience Modification 0.92"}
    answer = {"lines": [{"line": "wc", "confidence": 0.95,
                         "evidence": [{"page": 1, "quote": "workers  compensation"},
                                      {"page": 1, "quote": "limit 1000000 & more"},
                                      {"page": 1, "quote": "EXPERIENCE  modification"}]}],
              "package": False, "reasoning": ""}

    cleaned, notes = verify_quotes(answer, texts)

    assert [ev["check"] for ev in cleaned["lines"][0]["evidence"]] == ["page", "page", "page"]
    assert [ev["strong"] for ev in cleaned["lines"][0]["evidence"]] == [False, False, True]
    assert cleaned["lines"][0]["confidence"] == 0.95 and notes == []


def test_a_line_whose_quotes_are_printed_but_none_its_own_evidence_is_capped_and_noted():
    # Round 3 (decided): boilerplate, or words the text detector credits to no line or another, never make a line
    # sure - capped at UNVERIFIED_CAP with lob:model_quote_not_line_evidence (a flag: it holds the job).
    from serving.lob_detection.model_detector import NOTE_NOT_LINE_EVIDENCE, UNVERIFIED_CAP

    texts = {1: "Policy Number: GLP 4410287\nAll other terms and conditions remain unchanged."}
    answer = {"lines": [{"line": "cyber", "confidence": 0.97,
                         "evidence": [{"page": 1, "quote": "Policy Number"},
                                      {"page": 1, "quote": "All other terms and conditions remain unchanged"}]}],
              "package": False, "reasoning": ""}
    cleaned, notes = verify_quotes(answer, texts)
    assert cleaned["lines"][0]["confidence"] == UNVERIFIED_CAP
    assert [ev["check"] for ev in cleaned["lines"][0]["evidence"]] == ["page", "page"]
    assert any(note.startswith(NOTE_NOT_LINE_EVIDENCE) for note in notes)


def test_a_short_quote_must_match_whole_words_and_a_tiny_one_is_no_evidence():
    texts = {1: "The policy covers the boatyard."}
    answer = {"lines": [{"line": "ocean_marine", "confidence": 0.95,
                         "evidence": [{"page": 1, "quote": "boat"}, {"page": 1, "quote": "TH"}]}],
              "package": False, "reasoning": ""}

    cleaned, notes = verify_quotes(answer, texts)

    assert cleaned["lines"][0]["evidence"] == [] and cleaned["lines"][0]["confidence"] == UNVERIFIED_CAP
    assert sum(NOTE_QUOTE_NOT_FOUND in note for note in notes) == 2


def test_a_quote_on_a_page_without_text_is_unverifiable_not_invented():
    texts = {1: "Declarations", 5: "Schedule"}
    answer = {"lines": [{"line": "wc", "confidence": 0.95, "evidence": [{"page": 3, "quote": WC_TITLE}]}],
              "package": False, "reasoning": ""}

    cleaned, notes = verify_quotes(answer, texts)

    assert cleaned["lines"][0]["evidence"][0]["check"] == "unverifiable"
    assert cleaned["lines"][0]["confidence"] == IMAGE_ONLY_CAP
    assert any(NOTE_UNVERIFIABLE in note for note in notes)


# --------------------------------------------------------------------------
# The question and its answer
# --------------------------------------------------------------------------


def test_the_messages_interleave_each_page_image_with_its_marker_and_text():
    messages = detection_messages(["a.png", "b.png"], ["Page five text", "  "], [5, 6], 9, ["gl", "wc"])

    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    content = messages[1]["content"]
    assert [block["type"] for block in content] == ["image", "text", "image", "text"]
    assert content[0]["image"] == "a.png"
    assert content[1]["text"] == "<page 5 of 9>\n\nPage five text"
    assert content[3]["text"].startswith("<page 6 of 9>\n\n(no OCR text")
    with pytest.raises(ValueError):
        detection_messages(["a.png"], ["x", "y"], [1], 1, ["gl"])


def test_the_schema_enum_is_the_candidate_lines_and_other():
    schema = detection_schema(["wc", "gl", "wc"])
    item = schema["properties"]["lines"]["items"]

    assert item["properties"]["line"]["enum"] == ["wc", "gl", "other"]
    assert schema["required"] == ["lines", "package", "reasoning"]
    assert detection_lines(None)[-1] == "other"
    from common.lob import adapter_lines
    assert set(detection_schema(None)["properties"]["lines"]["items"]["properties"]["line"]["enum"]) == set(
        adapter_lines())


def test_a_training_target_round_trips_and_matches_the_schema():
    target = detection_answer(
        [{"evidence": [{"quote": GL_TITLE, "page": 1}], "confidence": 0.95, "line": "gl"},
         {"line": "property", "confidence": 0.9, "evidence": [{"page": 2, "quote": PROPERTY_TITLE}]}],
        True, "A liability part and a property part.",
    )

    payload = json.loads(target)
    jsonschema.validate(payload, detection_schema(None))
    assert list(payload) == ["lines", "package", "reasoning"]
    assert list(payload["lines"][0]) == ["line", "confidence", "evidence"]
    assert list(payload["lines"][0]["evidence"][0]) == ["page", "quote"]
    assert target == detection_answer(payload["lines"], True, "A liability part and a property part.")
    parsed, notes = parse_detection(target, ["gl", "property"])
    assert parsed == {"lines": payload["lines"], "package": True,
                      "reasoning": "A liability part and a property part."} and notes == []


@pytest.mark.parametrize("bad", [
    [{"line": "crop_hail", "confidence": 0.9, "evidence": []}],
    [{"line": "gl", "confidence": 1.5, "evidence": []}],
    [{"line": "gl", "confidence": 0.9, "evidence": [{"page": 0, "quote": "x"}]}],
])
def test_a_target_the_decoder_could_not_write_is_refused(bad):
    with pytest.raises(DetectionAnswerError):
        detection_answer(bad, False, "")


def test_the_prompt_renders_every_adapter_line_with_its_meaning():
    from common.lob import adapter_lines

    meanings = detection_meanings()
    for text in (True, False):
        prompt = render_detection_prompt(detection_lines(None), text=text)
        for line in adapter_lines() - {"other"}:
            assert f"- `{line}` - {meanings[line]}" in prompt
        assert "- `other` - only when" in prompt
        assert '"package": false' in prompt and "copied exactly as printed" in prompt
        assert "{" + '"lines"' in prompt


def test_a_subset_prompt_names_only_its_lines():
    prompt = render_detection_prompt(["gl", "wc"], text=True)

    assert "`homeowners`" not in prompt and "`auto`" not in prompt
    assert "`gl`" in prompt and "`wc`" in prompt


def test_every_adapter_line_has_a_meaning():
    from common.lob import adapter_lines

    assert adapter_lines() <= set(detection_meanings())
    with pytest.raises(ValueError):
        detection_lines(["gl", "no_such_line"])


def test_the_new_meanings_quote_no_label_carriers_print():
    """The detector chooses a line by what it IS (master 1.4), as tests/test_lob_detection.py checks the rest."""
    from common import aliases
    from common.lob import fallback_schema_lines
    from tests.test_schema2_model_view import _common_model_aliases

    meanings = detection_meanings()
    text = " ".join(meanings[line] for line in fallback_schema_lines() if line in meanings).casefold()
    labels = {a for entry in aliases.load_registry("policy").values() for a in entry.aliases}
    for lob in ("homeowners", "personal_auto", "ocean_marine"):
        labels |= _common_model_aliases(lob)
    leaked = sorted(a for a in labels if " " in a and len(a) > 12 and a.casefold() in text)
    assert not leaked, leaked[:5]
