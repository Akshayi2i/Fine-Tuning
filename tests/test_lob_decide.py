"""The line-of-business decision chain (serving/lob_detection/decide.py, decision 2026-12-03).

Every row of the decision table (Documentation/LOB_DETECTION_AND_PACKAGE_READ.md section 1), the caller's
line and its cross-check, the modes, the settings, and the page text read progressively and never twice.
The detectors are fakes: no OCR, no model, no GPU.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from common.config import ConfigError
from serving.lob_detection.decide import (
    CachingReader,
    DetectionError,
    DetectionSettings,
    ProgressivePages,
    decide_lob,
    decision_record,
    detection_settings,
    needs_detection,
    package_output,
    read_decided_package,
    reading_hint,
    record_decision,
)
from serving.lob_detection.types import (
    FLAG_CALLER_DISAGREES,
    FLAG_DETECTED_MODEL,
    FLAG_DETECTED_TEXT,
    FLAG_DISAGREE,
    FLAG_PACKAGE,
    FLAG_UNCERTAIN,
    FLAG_UNDETECTED,
    DetectorResult,
    Evidence,
    LineFinding,
    LobDecision,
)

ON = DetectionSettings(mode="on")
SHADOW = DetectionSettings(mode="shadow")
OFF = DetectionSettings(mode="off")
TEXTS = {1: "COMMERCIAL GENERAL LIABILITY DECLARATIONS", 2: "CG 00 01", 3: "Conditions"}
IMAGES = ["p1.png", "p2.png", "p3.png"]
#: The base model the fake model detector is asked with.
BASE = object()


def found(source, line=None, confidence=0.0, *, findings=(), package=False):
    """A detector's result: ``findings`` as (line, score) pairs, each with one piece of evidence."""
    rows = tuple(LineFinding(name, score, evidence=(Evidence(name, 1, f"{source} says {name}", source),),
                             pages=(1,)) for name, score in findings)
    return DetectorResult(source=source, findings=rows, line=line, confidence=confidence, package=package,
                          pages_read=(1,))


def sure_text(line="gl", confidence=0.95):
    return found("text", line, confidence, findings=[(line, confidence)])


def sure_model(line="gl", confidence=0.95):
    return found("model", line, confidence, findings=[(line, confidence)])


class Detector:
    """A fake detector: answers ``result`` (or raises it), and records how it was asked."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def decide(text, model_result, settings=ON, *, caller=None, model=BASE, texts=TEXTS):
    text_detect, model_detect = Detector(text), Detector(model_result)
    decision = decide_lob(caller, page_texts=texts, image_paths=IMAGES, model=model, generate=lambda *a, **k: None,
                          settings=settings, text_detect=text_detect, model_detect=model_detect)
    return decision, text_detect, model_detect


# --------------------------------------------------------------------------
# The decision table, row by row (mode on: what goes straight through)
# --------------------------------------------------------------------------


def test_text_sure_and_the_model_agreeing_goes_straight_through_when_on():
    decision, _t, _m = decide(sure_text("gl"), sure_model("gl"))
    assert decision.lob == "gl" and decision.source == "text" and decision.flags == (FLAG_DETECTED_TEXT,)
    assert decision.needs_review is False and decision.shadow is False
    # The evidence that decided it: the text's and the model's for gl.
    assert {e.signal for e in decision.evidence} == {"text", "model"}


def test_text_sure_and_the_model_naming_another_keeps_the_literal_evidence_and_holds():
    decision, _t, _m = decide(sure_text("gl"), sure_model("property"))
    assert decision.lob == "gl" and decision.source == "text"
    assert FLAG_DISAGREE in decision.flags and decision.needs_review is True
    assert decision.details["model_line"] == "property"
    assert {e.line for e in decision.evidence} == {"gl"}


@pytest.mark.parametrize("model_result", [found("model", None, 0.4, findings=[("gl", 0.4)]),
                                          RuntimeError("the model server went away")],
                         ids=["model-not-sure", "model-failed"])
def test_the_text_alone_is_held_however_sure_even_when_on(model_result):
    # G5 (spec section 7): only the text and the model agreeing go straight through; there is no
    # "text alone" bar any more.
    held, _t, _m = decide(sure_text("gl", 0.93), model_result)
    assert held.lob == "gl" and held.flags == (FLAG_DETECTED_TEXT,) and held.needs_review is True
    strong, _t, _m = decide(sure_text("gl", 0.99), model_result)
    assert strong.lob == "gl" and strong.flags == (FLAG_DETECTED_TEXT,) and strong.needs_review is True
    shadowed, _t, _m = decide(sure_text("gl", 0.99), model_result, SHADOW)
    assert shadowed.needs_review is True and shadowed.shadow is True


def test_a_failed_model_detector_is_noted_not_raised():
    decision, _t, _m = decide(sure_text("gl", 0.93), RuntimeError("boom"))
    assert decision.details["model"] == "failed: RuntimeError" and decision.model is None


def test_with_no_base_model_the_model_detector_is_not_run_and_said_so():
    decision, _t, model_detect = decide(sure_text("gl", 0.93), sure_model("gl"), model=None)
    assert not model_detect.calls and decision.details["model"].startswith("not run")
    assert decision.needs_review is True                                   # the text alone is always held


@pytest.mark.parametrize("text", [found("text", None, 0.5, findings=[("homeowners", 0.5)]), found("text")],
                         ids=["text-not-sure", "text-nothing"])
def test_the_model_alone_decides_but_is_held_even_when_on(text):
    decision, _t, _m = decide(text, sure_model("dwelling_fire"))
    assert decision.lob == "dwelling_fire" and decision.source == "model"
    assert decision.flags == (FLAG_DETECTED_MODEL,) and decision.needs_review is True    # G5: only agreement passes


def test_text_nothing_and_the_model_not_sure_reads_the_models_best_held():
    decision, _t, _m = decide(found("text"), found("model", None, 0.7, findings=[("gl", 0.7)]))
    assert decision.lob == "gl" and decision.source == "model" and decision.flags == (FLAG_UNCERTAIN,)
    assert decision.needs_review is True


def test_text_not_sure_and_the_model_failed_reads_the_texts_best_held():
    decision, _t, _m = decide(found("text", None, 0.6, findings=[("wc", 0.6)]), RuntimeError("down"))
    assert decision.lob == "wc" and decision.source == "text" and decision.flags == (FLAG_UNCERTAIN,)
    assert decision.needs_review is True and decision.details["model"] == "failed: RuntimeError"


def test_detector_notes_naming_a_flag_become_flags_of_the_decision():
    model_result = replace(sure_model("gl"), notes=("lob:model_quote_not_found: gl quote on page 2 is not printed",
                                                    "lob:model_quote_neighbour_page: printed on page 3",
                                                    "lob:model_quote_not_found: another", "a plain note"))
    text = replace(sure_text("gl"), notes=("best line gl at 0.95",))
    decision, _t, _m = decide(text, model_result)
    assert decision.flags == (FLAG_DETECTED_TEXT, "lob:model_quote_not_found", "lob:model_quote_neighbour_page")
    # A doubt flag holds the job even when both detectors agree and are sure (R1 H2): no silent mistake.
    assert decision.needs_review is True
    failed, _t, _m = decide(found("text"), replace(found("model"), notes=("lob:model_no_answer: no group read",)))
    assert failed.flags == (FLAG_UNDETECTED, "lob:model_no_answer")


def test_neither_sure_reads_the_best_of_either_and_holds():
    decision, _t, _m = decide(found("text", None, 0.55, findings=[("homeowners", 0.55)]),
                              found("model", None, 0.7, findings=[("dwelling_fire", 0.7)]))
    assert decision.lob == "dwelling_fire" and decision.source == "model" and decision.confidence == 0.7
    assert decision.flags == (FLAG_UNCERTAIN,) and decision.needs_review is True


def test_neither_sure_on_a_tie_the_text_wins_and_a_weak_model_is_no_candidate():
    tie, _t, _m = decide(found("text", None, 0.7, findings=[("homeowners", 0.7)]),
                         found("model", None, 0.7, findings=[("dwelling_fire", 0.7)]))
    assert tie.lob == "homeowners" and tie.source == "text"
    weak, _t, _m = decide(found("text"), found("model", None, 0.3, findings=[("dwelling_fire", 0.3)]))
    assert weak.lob is None                                                 # below model_uncertain: noise


def test_nothing_from_either_is_the_fallback_flagged_and_held():
    decision, _t, _m = decide(found("text"), found("model"))
    assert decision.lob is None and decision.source == "fallback"
    assert decision.flags == (FLAG_UNDETECTED,) and decision.needs_review is True


@pytest.mark.parametrize("who", ["text", "model"])
def test_a_package_from_either_is_a_list_of_lines_always_held(who):
    package = found(who, None, 0.9, findings=[("boppr", 0.9), ("bopgl", 0.85)], package=True)
    text = package if who == "text" else found("text")
    model_result = package if who == "model" else found("model")
    decision, _t, _m = decide(text, model_result)
    assert decision.package is True and decision.lob == ["boppr", "bopgl"]
    assert decision.package_lines == ("boppr", "bopgl") and decision.source == who
    assert decision.flags == (FLAG_PACKAGE,) and decision.needs_review is True      # even in mode on


def test_a_package_one_detector_reads_against_a_sure_single_line_outside_it_is_flagged():
    package = found("text", None, 0.9, findings=[("gl", 0.9), ("property", 0.85)], package=True)
    decision, _t, _m = decide(package, sure_model("wc"))
    assert decision.package and decision.flags == (FLAG_PACKAGE, FLAG_DISAGREE)


def test_a_package_naming_one_served_line_is_no_package():
    lonely = found("text", None, 0.9, findings=[("gl", 0.9), ("underwater_basket_weaving", 0.8)], package=True)
    decision, _t, _m = decide(lonely, sure_model("gl"))
    assert decision.package is False and decision.lob == "gl" and "package_note" in decision.details


def test_lines_come_only_from_the_adapter_lines():
    decision, _t, _m = decide(found("text", "underwater_basket_weaving", 0.99,
                                    findings=[("underwater_basket_weaving", 0.99)]), found("model"))
    assert decision.lob is None and decision.flags == (FLAG_UNDETECTED,)


def test_the_detectors_are_asked_as_the_settings_say():
    settings = DetectionSettings(mode="on", batch_pages=2, max_pages=6, model_sure=0.8, model_uncertain=0.5)
    _d, text_detect, model_detect = decide(sure_text(), sure_model(), settings)
    # First until sure; then, before anything goes straight through, every page (R1 H1).
    (_a, first), (_b, every) = text_detect.calls
    assert first == {"stop_when_sure": True, "max_pages": 6} and every == {"stop_when_sure": False, "max_pages": None}
    (_args, model_kwargs), = model_detect.calls
    assert model_kwargs["batch_pages"] == 2 and model_kwargs["max_pages"] == 6 and model_kwargs["sure"] == 0.8
    assert model_kwargs["adapter"] is None and "gl" in model_kwargs["lines"]             # the base, every line


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------


def test_shadow_holds_every_detected_decision():
    decision, _t, _m = decide(sure_text("gl"), sure_model("gl"), SHADOW)
    assert decision.lob == "gl" and decision.needs_review is True and decision.shadow is True
    nothing, _t, _m = decide(found("text"), found("model"), SHADOW)
    assert nothing.lob is None and nothing.needs_review is True


def test_off_refuses_a_policy_with_no_caller_line_and_never_detects():
    with pytest.raises(DetectionError, match="detection is off"):
        decide(sure_text(), sure_model(), OFF)
    decision, text_detect, model_detect = decide(sure_text("wc"), sure_model("wc"), OFF, caller="gl")
    assert decision == LobDecision(lob="gl", source="caller") and not text_detect.calls and not model_detect.calls


# --------------------------------------------------------------------------
# The caller's line
# --------------------------------------------------------------------------


@pytest.fixture
def signals(monkeypatch):
    """The text detector's rules file thresholds: margin 0.25, 0.35 within a confusable group."""
    import sys
    from types import ModuleType

    module = ModuleType("serving.lob_detection.text_detector")
    module.load_signals = lambda: {"thresholds": {"margin": 0.25, "confusable_margin": 0.35},
                                   "confusable_groups": [{"lines": ["homeowners", "dwelling_fire",
                                                                    "mobile_homeowners"]}]}
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_the_callers_line_is_used_and_a_sure_other_line_with_nothing_for_it_is_flagged():
    decision, _t, model_detect = decide(sure_text("wc", 0.95), sure_model("wc"), caller="gl")
    assert decision.lob == "gl" and decision.source == "caller"                  # never overridden
    assert decision.flags == (FLAG_CALLER_DISAGREES,) and decision.needs_review is True
    assert {e.line for e in decision.evidence} == {"wc"} and not model_detect.calls   # a cheap check: text only


def test_the_caller_is_flagged_when_another_line_leads_its_own_by_the_margin(signals):
    leads = found("text", "wc", 0.95, findings=[("wc", 0.95), ("gl", 0.6)])            # 0.35 >= 0.25
    decision, _t, _m = decide(leads, None, caller="gl")
    assert decision.flags == (FLAG_CALLER_DISAGREES,) and decision.lob == "gl" and decision.needs_review


def test_the_caller_is_not_flagged_when_its_line_is_close_behind(signals):
    close = found("text", "wc", 0.95, findings=[("wc", 0.95), ("gl", 0.8)])             # 0.15 < 0.25
    decision, _t, _m = decide(close, None, caller="gl")
    assert decision.flags == () and decision.needs_review is False and decision.text is close
    assert "under the margin" in decision.details["caller_check"]


def test_a_confusable_pair_is_held_to_its_wider_margin(signals):
    flagged = found("text", "dwelling_fire", 0.95, findings=[("dwelling_fire", 0.95), ("homeowners", 0.55)])
    decision, _t, _m = decide(flagged, None, caller="homeowners")                       # 0.40 >= 0.35
    assert decision.flags == (FLAG_CALLER_DISAGREES,)
    close = found("text", "dwelling_fire", 0.95, findings=[("dwelling_fire", 0.95), ("homeowners", 0.65)])
    decision, _t, _m = decide(close, None, caller="homeowners")                         # 0.30 < 0.35
    assert decision.flags == ()


def test_without_the_rules_file_the_text_detectors_sure_stands(monkeypatch):
    # The rules file cannot be read (A3 was built before configs/shared/lob_signals.yaml existed; since the
    # merge it does, so its failure is made here): the detector's own "sure" then stands.
    import sys
    from types import ModuleType

    module = ModuleType("serving.lob_detection.text_detector")

    def unreadable():
        raise FileNotFoundError("configs/shared/lob_signals.yaml")

    module.load_signals = unreadable
    monkeypatch.setitem(sys.modules, module.__name__, module)
    text = found("text", "wc", 0.95, findings=[("wc", 0.95), ("gl", 0.8)])
    decision, _t, _m = decide(text, None, caller="gl")
    assert decision.flags == (FLAG_CALLER_DISAGREES,) and "caller_margin" in decision.details


def test_the_caller_check_can_be_turned_off_and_needs_text():
    settings = replace(ON, caller_check=False)
    decision, text_detect, _m = decide(sure_text("wc"), None, settings, caller="gl")
    assert decision == LobDecision(lob="gl", source="caller") and not text_detect.calls
    no_text, text_detect, _m = decide(sure_text("wc"), None, caller="gl", texts={})
    assert no_text.flags == () and not text_detect.calls


def test_a_failed_caller_check_leaves_the_callers_line_and_says_so():
    decision, _t, _m = decide(RuntimeError("no rules"), None, caller="gl")
    # The caller's line stands; the check that could not run is flagged and the job held (R1 L1).
    assert decision.lob == "gl" and decision.details["text"] == "failed: RuntimeError"
    assert decision.flags == ("lob:text_detector_failed",) and decision.needs_review is True


def test_a_callers_list_is_a_package_held_for_review():
    decision, text_detect, _m = decide(sure_text(), sure_model(), caller=["gl", "auto"])
    assert decision.package and decision.lob == ["gl", "auto"] and decision.source == "caller"
    assert decision.flags == (FLAG_PACKAGE,) and decision.needs_review and not text_detect.calls


def test_a_callers_commercial_package_has_its_parts_detected():
    parts = found("text", None, 0.9, findings=[("gl", 0.9), ("property", 0.9)], package=True)
    decision, _t, _m = decide(parts, found("model"), caller="commercial_package")
    assert decision.package and decision.lob == ["gl", "property"]
    assert decision.details["caller_lob"] == "commercial_package" and decision.needs_review
    none_found, _t, _m = decide(found("text"), found("model"), caller="commercial_package")
    assert none_found.lob == "commercial_package" and not none_found.package and none_found.flags == ()


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


def test_the_shipped_settings_are_shadow_with_the_documented_defaults():
    settings = detection_settings()
    assert settings == DetectionSettings(mode="shadow", text_sure=0.90, model_sure=0.90,
                                         model_uncertain=0.60, batch_pages=4, max_pages=None, caller_check=True)


def test_settings_are_read_from_the_block_and_absent_means_the_defaults():
    config = {"routing": {"lob_detection": {"mode": "on", "batch_pages": 8, "max_pages": 20}}}
    assert detection_settings(config) == DetectionSettings(mode="on", batch_pages=8, max_pages=20)
    assert detection_settings({"routing": {}}) == DetectionSettings()


@pytest.mark.parametrize("block, why", [
    ({"mode": "maybe"}, "mode"),
    ({"text_sure": 1.5}, "text_sure"),
    ({"text_sure_alone": 0.97}, "unknown setting"),        # removed (G5): a stale config is refused, not ignored
    ({"model_uncertain": 0.95}, "model_uncertain"),
    ({"batch_pages": 0}, "batch_pages"),
    ({"max_pages": 0}, "max_pages"),
    ({"caller_check": "yes"}, "caller_check"),
    ({"text_sur": 0.9}, "unknown setting"),
    ("shadow", "mapping"),
], ids=["mode", "range", "text-sure-alone-removed", "uncertain-above-sure", "batch", "max-pages", "caller-check",
        "misspelt", "not-a-mapping"])
def test_a_malformed_block_is_refused(block, why):
    with pytest.raises(ConfigError, match=why):
        detection_settings({"routing": {"lob_detection": block}})


def test_the_classifier_detection_and_the_chain_are_never_both_on():
    with pytest.raises(ConfigError, match="both on"):
        detection_settings({"routing": {"detect_lob": True}})                    # the block absent: shadow
    with pytest.raises(ConfigError, match="both on"):
        detection_settings({"routing": {"detect_lob": True, "lob_detection": {"mode": "on"}}})
    kept = detection_settings({"routing": {"detect_lob": True, "lob_detection": {"mode": "off"}}})
    assert kept.mode == "off"


def test_needs_detection():
    assert needs_detection(None, SHADOW) and needs_detection("commercial_package", ON)
    assert not needs_detection(None, OFF) and not needs_detection("gl", ON)
    assert not needs_detection(None, ON, allow_lob_fallback=True)            # the caller chose the fallback


# --------------------------------------------------------------------------
# What the reading does with a decision
# --------------------------------------------------------------------------


def _result():
    return SimpleNamespace(route_info={"lob_source": "caller"}, line_of_business={"lines": ["gl"]},
                           review_flags=["x:low_confidence"])


def test_a_held_decision_puts_its_flags_in_the_result_so_it_is_never_straight_through():
    decision, _t, _m = decide(found("text"), found("model"))
    result = record_decision(_result(), decision)
    assert FLAG_UNDETECTED in result.review_flags and result.route_info["lob_source"] == "fallback"
    assert result.route_info["lob_detection"]["needs_review"] is True and result.line_of_business["lines"] == []


def test_a_straight_through_decision_records_the_line_without_flags():
    decision, _t, _m = decide(sure_text("gl"), sure_model("gl"))
    result = record_decision(_result(), decision)
    assert result.review_flags == ["x:low_confidence"]
    assert result.line_of_business["source"] == "text" and result.line_of_business["lines"] == ["gl"]


def test_a_callers_plain_line_leaves_the_result_as_it_was():
    result = _result()
    assert record_decision(result, LobDecision(lob="gl", source="caller")).route_info == {"lob_source": "caller"}
    flagged = record_decision(_result(), LobDecision(lob="gl", source="caller", flags=(FLAG_CALLER_DISAGREES,),
                                                     needs_review=True))
    assert FLAG_CALLER_DISAGREES in flagged.review_flags and flagged.line_of_business == {"lines": ["gl"]}


def test_decision_record_is_json_safe():
    import json

    decision, _t, _m = decide(sure_text("gl", 0.93), RuntimeError("x"))
    record = decision_record(decision)
    assert json.loads(json.dumps(record))["details"]["model"] == "failed: RuntimeError"


def test_a_line_with_no_schema_is_read_with_the_line_named_hint_whoever_named_it():
    from common.prompts import render_hint

    life = render_hint("line_named", line="life")
    assert reading_hint(LobDecision(lob="life", source="text")) == life
    assert reading_hint(LobDecision(lob="gl", source="text")) is None                  # a schema of its own
    # A caller's no-schema line too: every training row of such a line carries the hint (A6).
    assert reading_hint(LobDecision(lob="life", source="caller")) == life
    assert reading_hint(LobDecision(lob="commercial_package", source="text")) is None
    assert reading_hint(LobDecision(lob=None, source="fallback")) is None
    assert reading_hint(LobDecision(lob=["gl", "life"], source="caller", package=True)) is None


def _map(lines=("gl", "property")):
    return SimpleNamespace(page_count=3, lines=lines, pages_by_line={"gl": (2,), "property": (3,)},
                           common_pages=(1,), declarations_page=1, notes=(), flags=())


def test_a_package_is_mapped_confirmed_and_read_through_the_hooks():
    calls = {}

    def build_map(texts, *, page_count, lines_hint):
        calls["map"] = (dict(texts), page_count, lines_hint)
        return _map()

    def confirm(package_map, *, model, generate, image_paths, page_texts):
        calls["confirm"] = (model, image_paths)
        return package_map

    def read(**kwargs):
        calls["read"] = kwargs
        return "the package read"

    decision = LobDecision(lob=["gl", "property"], source="text", package=True, package_lines=("gl", "property"),
                           flags=(FLAG_PACKAGE,), needs_review=True)
    out = read_decided_package(decision, source_id="d1", name="a.pdf", image_paths=IMAGES, page_texts=TEXTS,
                               modality_mode="image_only", model="base", classifier="c", calibration="k",
                               adapter=None, generate=lambda *a, **k: None, build_map=build_map, confirm=confirm,
                               read=read)
    assert out == "the package read"
    assert calls["map"] == (TEXTS, 3, ("gl", "property")) and calls["confirm"] == ("base", IMAGES)
    assert calls["read"]["package_map"].lines == ("gl", "property") and calls["read"]["adapter"] is None
    with pytest.raises(ValueError, match="single line"):
        read_decided_package(LobDecision(lob="gl", source="text"), source_id="d1", name=None, image_paths=IMAGES,
                             page_texts=TEXTS, modality_mode="image_only", model=None, classifier=None,
                             calibration=None, adapter=None)


def test_a_package_output_is_held_with_every_flag():
    part = SimpleNamespace(line="gl", schema_key="gl", pages=(1, 2), model="base", flags=("package:part_invalid",),
                           error=None, extraction={"coverages": [{}]}, compare=None, printed_checked=True)
    read = SimpleNamespace(extraction={"policy": {}, "lob_parts": [{"part_id": "part_1", "lob": "gl"}]},
                           package_map=_map(), parts=(part,), flags=("route:package_fallback",), needs_review=True)
    decision = LobDecision(lob=["gl", "property"], source="text", package=True, package_lines=("gl", "property"),
                           flags=(FLAG_PACKAGE,), needs_review=True)
    out = package_output(read, decision)
    assert out["needs_review"] is True
    assert out["review_flags"] == ["lob:package", "package:part_invalid", "route:package_fallback"]
    # The read's summary is package_merge.package_summary's (one summary, not two).
    assert out["package"]["map"]["pages_by_line"] == {"gl": [2], "property": [3]}
    assert out["package"]["parts"][0] == {"line": "gl", "part_id": "part_1", "schema_key": "gl", "pages": [1, 2],
                                          "model": "base", "flags": ["package:part_invalid"], "error": None,
                                          "rows": {"coverages": 1}, "compare": False, "printed_checked": True}
    assert out["package"]["comparison"] == [] and out["package"]["unmerged_parts"] == []


# --------------------------------------------------------------------------
# Page text read as the detectors ask, and never twice
# --------------------------------------------------------------------------


class Reader:
    """A served MinerU as fields first calls it: renders, and text for the pages asked."""

    def __init__(self, pages=10):
        self.pages = pages
        self.asked = []
        self.rendered = 0

    def read(self, pdf, pages_dir, *, name, with_text, publish_pages=None):
        self.rendered += 1
        return {"images": [f"p{n}.png" for n in range(1, self.pages + 1)]}

    def ocr_text(self, pdf, *, name, page_count=None, gate=None, pages=None):
        self.asked.append(pages)
        numbers = pages or list(range(1, (page_count or self.pages) + 1))
        texts = {n: f"text of page {n}" for n in numbers}
        return {"pages": list(texts.values()), "texts": texts, "info": {"version": "4.0.12"}, "seconds": 0.1}


def test_pages_are_read_from_page_1_in_growing_runs_only_when_asked():
    reader = Reader(pages=20)
    cache = CachingReader(reader)
    texts = ProgressivePages(cache.pages_reader(b"%PDF", name="a.pdf"), 20, run_pages=4)
    assert len(texts) == 20 and 20 in texts and 21 not in texts and reader.asked == []   # nothing read yet
    assert texts[1] == "text of page 1" and texts[4] == "text of page 4"
    assert texts[5] == "text of page 5" and texts[13] == "text of page 13"
    assert reader.asked == [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19, 20]]
    assert texts.runs == reader.asked and sorted(texts.read()) == list(range(1, 21))
    with pytest.raises(KeyError):
        texts[0]


def test_a_detector_sure_early_costs_one_short_run():
    reader = Reader(pages=200)
    texts = ProgressivePages(CachingReader(reader).pages_reader(b"%PDF", name="a.pdf"), 200, run_pages=4)

    def detector(page_texts, *, stop_when_sure, max_pages):
        for page in page_texts:
            if "page 2" in page_texts[page]:
                return sure_text("gl")
        return found("text")

    decide_lob(None, page_texts=texts, image_paths=[], settings=ON, text_detect=detector, model=None)
    assert reader.asked == [[1, 2, 3, 4]]


def test_every_page_read_for_detection_is_reused_and_the_rest_read_once():
    reader = Reader(pages=6)
    cache = CachingReader(reader)
    texts = ProgressivePages(cache.pages_reader(b"%PDF", name="a.pdf"), 6, run_pages=2)
    texts[1]                                                                # detection reads pages 1-2
    checked = cache.ocr_text(b"%PDF", name="a.pdf", pages=[2, 5])           # the fields' check: only 5 is new
    assert checked["texts"] == {2: "text of page 2", 5: "text of page 5"} and reader.asked[-1] == [5]
    rest = cache.ocr_text(b"%PDF", name="a.pdf", page_count=6, gate=lambda: None)   # the full text: 3, 4, 6
    assert reader.asked[-1] == [3, 4, 6] and sorted(rest["texts"]) == [1, 2, 3, 4, 5, 6]
    again = cache.ocr_text(b"%PDF", name="a.pdf", pages=[1, 6])
    assert len(reader.asked) == 3 and again["info"] == {"version": "4.0.12"}            # nothing read twice
    assert texts.read_all() == {n: f"text of page {n}" for n in range(1, 7)} and len(reader.asked) == 3


def test_a_call_asking_nothing_read_goes_through_as_it_came_and_renders_happen_once(tmp_path):
    reader = Reader(pages=3)
    cache = CachingReader(reader)
    cache.ocr_text(b"%PDF", name="a.pdf", page_count=3)
    assert reader.asked == [None]
    cache.read(b"%PDF", tmp_path, name="a.pdf", with_text=False)
    cache.read(b"%PDF", tmp_path, name="a.pdf", with_text=False, publish_pages=None)
    assert reader.rendered == 1
    with pytest.raises(ValueError, match="renders pages only"):
        cache.read(b"%PDF", tmp_path / "other", name="a.pdf", with_text=True)


def test_a_reader_that_leaves_out_a_page_is_refused():
    texts = ProgressivePages(lambda pages: {pages[0]: "only one"}, 5, run_pages=4)
    with pytest.raises(RuntimeError, match="no text for page"):
        texts[1]
