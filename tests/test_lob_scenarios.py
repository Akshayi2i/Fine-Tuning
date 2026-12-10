"""Black-box scenario tests for line-of-business detection and the hinted package read (testing agent T1).

Written from the build spec (Documentation/LOB_DETECTION_AND_PACKAGE_READ.md, the interfaces of section 4)
and the design (Documentation/Review Docs/ARCH_cpkge_hinted_read.html), never from the build code: each test
says what the routine must do, so a wrong line or a lost page fails here whoever built it.

The scenario documents are JSON files in tests/fixtures/lob_scenarios/ (page texts, the caller's line, the
mode, a scripted model, the expected outcome); the catalogue in plain English is
Documentation/LOB_TEST_SCENARIOS.md. A module not built yet skips the tests that need it (``_need``: a
module that exists but fails to import is an error, not a skip). The fixture checks, the hint wording and
the Phase-1 shapes run today.

Invariants checked wherever they apply:
- no page lost in a package map (``all_pages() == 1..page_count``, each page in one place);
- a decided line is always in ``common.lob.adapter_lines()``;
- a decision the caller did not make never goes straight through in mode ``shadow``;
- every evidence quote a detector keeps is printed on the page it names;
- a package always needs review.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import re
import struct
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from common.lob import adapter_lines, fallback_schema_lines, lob_lines
from common.prompts import render_hint
from common.schemas import iter_validation_errors, schema_key
from serving.lob_detection import types as T
from serving.package import types as PT

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "lob_scenarios"
NO_SCHEMA_LINES = frozenset(fallback_schema_lines()) - {"commercial_package"}
RELEASE_ADAPTER = "policy-adapter-v4"

#: The lines the brief requires a no-caller scenario for (spec section 1, confusable pairs included).
REQUIRED_LINES = {
    "gl", "wc", "auto", "personal_auto", "homeowners", "dwelling_fire", "mobile_homeowners", "motorcycle",
    "recreational_vehicle", "umbrella", "personal_umbrella", "pl", "professional_eo", "directors_officers",
    "cyber", "flood", "builders_risk", "inland_marine", "ocean_marine", "health", "life",
    "comprehensive_personal_liability", "property", "boppr", "bopgl",
}
DECISION_FLAGS = {v for k, v in vars(T).items() if k.startswith("FLAG_") and isinstance(v, str)}
#: Flags that are information, not doubt (spec section 9, R1 H2): any other flag holds the job.
INFORMATIONAL_FLAGS = {T.FLAG_DETECTED_TEXT, T.FLAG_DETECTED_MODEL, "lob:model_quote_neighbour_page"}
#: Flags that mean "a person must look": a decision carrying one is never straight through.
REVIEW_FLAGS = {T.FLAG_UNCERTAIN, T.FLAG_UNDETECTED, T.FLAG_DISAGREE, T.FLAG_PACKAGE}


# --------------------------------------------------------------------------- loading


def _load() -> dict[str, dict[str, Any]]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(FIXTURES.glob("*.json"))}


SCENARIOS = _load()


def _ids(pred) -> list[str]:
    return [sid for sid, s in SCENARIOS.items() if pred(s)]


def _texts(s: Mapping[str, Any]) -> dict[int, str]:
    return {i + 1: t for i, t in enumerate(s["pages"])}


def _need(name: str):
    """The module, or a skip when it is not built yet. A module that exists but fails to import raises."""
    if importlib.util.find_spec(name) is None:
        pytest.skip(f"{name} is not built yet (runs once the integrator merges it)")
    return importlib.import_module(name)


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _printed(quote: str, page_text: str | None) -> bool:
    """Whether a quote is on the page: whitespace runs and case aside (OCR breaks lines anywhere)."""
    return bool(page_text) and bool(_norm(quote)) and _norm(quote) in _norm(page_text)


def _lines(lob: object) -> frozenset[str]:
    return lob_lines(lob)


# --------------------------------------------------------------------------- fakes

_PNG_CACHE: bytes | None = None


def _png() -> bytes:
    """A valid 8x8 grey PNG (a page image the detector may open)."""
    global _PNG_CACHE
    if _PNG_CACHE is None:
        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        raw = b"".join(b"\x00" + b"\xc8" * 8 for _ in range(8))
        _PNG_CACHE = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0))
                      + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return _PNG_CACHE


def _images(tmp_path: Path, sid: str, count: int) -> list[str]:
    out = []
    for page in range(1, count + 1):
        path = tmp_path / f"{sid}-pg{page:04d}.png"
        path.write_bytes(_png())
        out.append(str(path))
    return out


class _FakeModel:
    """Stands in for the loaded model: the scripted generate below answers for it."""

    is_base = True
    name = "fake-base"


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Path):
        yield str(obj)
    elif isinstance(obj, Mapping):
        for value in obj.values():
            yield from _strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _strings(value)


def _generation(text: str):
    from inference_core.model_runner import Generation

    return Generation(text=text, finish_reason="stop")


class ScriptedGenerate:
    """A model that answers by the pages it is shown: the first scripted answer whose ``on_pages`` the call
    holds, else the default. Which pages a call holds is read from the messages (the page images' names,
    else ``<page N of M>`` markers, else the page texts). Records every call."""

    def __init__(self, script: Mapping[str, Any], page_texts: Mapping[int, str]):
        self.fail = bool(script.get("fail"))
        self.answers = list(script.get("answers") or [])
        self.default = script.get("default") or {"lines": [], "package": False, "reasoning": "nothing"}
        self.texts = dict(page_texts)
        self.calls: list[dict[str, Any]] = []

    def pages_in(self, messages: Any) -> set[int]:
        blob = "\n".join(_strings(messages))
        found = {int(m) for m in re.findall(r"-pg(\d{4})\.png", blob)}
        if not found:
            found = {int(m) for m in re.findall(r"<page (\d+) of \d+>", blob)}
        if not found:
            found = {p for p, t in self.texts.items() if t.strip() and _norm(t)[:120] in _norm(blob)}
        return found

    def answer_for(self, pages: set[int]) -> dict[str, Any]:
        for entry in self.answers:
            if pages & set(entry["on_pages"]):
                return entry["answer"]
        return self.default

    def __call__(self, model: Any, messages: Any, *args: Any, **kwargs: Any):
        pages = self.pages_in(messages)
        self.calls.append({"pages": pages, "kwargs": kwargs})
        if self.fail:
            raise RuntimeError("the model endpoint is down (scripted failure)")
        return _generation(json.dumps(self.answer_for(pages)))


class _RecordingDetector:
    """A fake text_detect / model_detect for the decision table: returns a set result, records calls."""

    def __init__(self, result: Any = None, exc: BaseException | None = None):
        self.result, self.exc, self.calls = result, exc, []

    def __call__(self, *args: Any, **kwargs: Any):
        self.calls.append((args, kwargs))
        if self.exc is not None:
            raise self.exc
        return self.result


# --------------------------------------------------------------------------- invariants


def _evidence_printed(evidence: Iterable[T.Evidence], texts: Mapping[int, str] | None, where: str) -> None:
    for ev in evidence:
        page_text = (texts or {}).get(ev.page)
        if not (page_text or "").strip():
            continue  # no text to hold it to (image only): the detector caps its confidence instead
        assert _printed(ev.quote, page_text), f"{where}: evidence {ev.quote!r} is not printed on page {ev.page}"


def _detector_invariants(r: T.DetectorResult, texts: Mapping[int, str] | None, source: str) -> None:
    assert isinstance(r, T.DetectorResult)
    assert r.source == source
    pages = set(texts or {}) or None
    scores = [f.score for f in r.findings]
    assert scores == sorted(scores, reverse=True), f"findings not strongest first: {scores}"
    for f in r.findings:
        assert f.line in adapter_lines(), f"finding names {f.line!r}, not a line the adapter serves"
        assert 0.0 <= f.score <= 1.0
        if pages:
            assert set(f.pages) <= pages, f"{f.line} claims pages {f.pages} outside the document"
        _evidence_printed(f.evidence, texts, f"{source} detector")
    if r.line is not None:
        assert r.line in adapter_lines()
        assert r.line in r.lines, "the single answer is not among the findings"
        assert not r.package, "a package answer has no single line (types.DetectorResult.line)"
    assert 0.0 <= r.confidence <= 1.0
    if pages:
        assert set(r.pages_read) <= pages
    assert list(r.pages_read) == sorted(r.pages_read), "pages are read in order"


def _decision_invariants(d: T.LobDecision, *, caller: object, mode: str, texts: Mapping[int, str] | None,
                         invented: Iterable[tuple[int, str]] = ()) -> None:
    assert isinstance(d, T.LobDecision)
    decided = _lines(d.lob)
    assert decided <= adapter_lines(), f"decided {sorted(decided)}: not lines the adapter serves"
    assert 0.0 <= d.confidence <= 1.0
    json.dumps(d.summary())  # the job record and the result carry it
    assert all(":" in f for f in d.flags), f"flags are namespaced (lob:..., package:...): {d.flags}"
    unknown = {f for f in d.flags if f.startswith("lob:")} - _known_lob_flags()
    assert not unknown, f"lob flags no module defines: {unknown}"
    if caller is not None and _lines(caller) == {"commercial_package"} and d.source != "caller":
        # spec section 2: its parts were found by detection; the decision says who found them
        assert d.source in ("text", "model") and d.package and len(decided) >= 2 and d.needs_review, d
    elif caller is not None:
        assert d.source == "caller", "a caller's line is used, always"
        if _lines(caller) == {"commercial_package"}:
            # spec section 2: a commercial_package with no parts known runs package detection to find them
            assert decided == {"commercial_package"} or (d.package and len(decided) >= 2), d.lob
        else:
            assert decided == _lines(caller), f"caller sent {caller!r}, the reading uses {d.lob!r}: never overridden"
    else:
        if d.lob is None:
            assert d.source == "fallback"
            assert schema_key("policy", None, d.lob) == "policy"
        if mode == "shadow":
            assert d.needs_review, "shadow: every detected job is held for review"
            assert d.shadow is True, "G1: LobDecision.shadow marks a line detection chose in mode shadow"
    if d.source == "fallback":
        assert d.lob is None and d.needs_review
    if d.package or len(decided) > 1:
        assert d.needs_review, "a package always needs review"
        assert T.FLAG_PACKAGE in d.flags or caller is not None
    if set(d.flags) & REVIEW_FLAGS:
        assert d.needs_review, f"flags {d.flags} without review"
    if set(d.flags) - INFORMATIONAL_FLAGS:
        assert d.needs_review, f"R1 H2: any flag but the informational ones holds the job: {d.flags}"
    _evidence_printed(d.evidence, texts, "decision")
    for detector in (d.text, d.model):
        if detector is not None:
            for f in detector.findings:
                _evidence_printed(f.evidence, texts, f"decision.{detector.source}")
    kept = {(e.page, _norm(e.quote)) for e in d.evidence}
    if d.model is not None:
        kept |= {(e.page, _norm(e.quote)) for f in d.model.findings for e in f.evidence}
    for page, quote in invented:
        assert (page, _norm(quote)) not in kept, f"the invented quote {quote!r} (page {page}) was kept"


def _known_lob_flags() -> set[str]:
    """The decision flags of types.py, and the model detector's note flags, which become decision flags
    (spec section 7, G6)."""
    known = set(DECISION_FLAGS)
    if importlib.util.find_spec("serving.lob_detection.model_detector") is not None:
        md = importlib.import_module("serving.lob_detection.model_detector")
        known |= {v for k, v in vars(md).items() if k.startswith(("NOTE_", "FLAG_")) and isinstance(v, str)
                  and v.startswith("lob:")}
    return known


def _map_invariants(m: PT.PackageMap, page_count: int, *, package: bool = True) -> None:
    assert isinstance(m, PT.PackageMap)
    assert m.page_count == page_count
    assert m.all_pages() == tuple(range(1, page_count + 1)), f"pages lost: {sorted(set(range(1, page_count + 1)) - set(m.all_pages()))}"
    seen: dict[int, str] = {}
    for where, pages in [("common", m.common_pages), *m.pages_by_line.items()]:
        for page in pages:
            assert page not in seen, f"page {page} placed twice ({seen[page]} and {where})"
            seen[page] = where
    assert set(m.lines) <= adapter_lines()
    assert len(set(m.lines)) == len(m.lines)
    assert set(m.pages_by_line) <= set(m.lines), "pages for a line the map does not list"
    if m.declarations_page is not None:
        assert m.declarations_page in m.common_pages, "R2 M6: the declarations page is a common page or None"
    for line, pages in (getattr(m, "shared_pages", None) or {}).items():
        assert line in m.lines and set(pages) <= set(m.common_pages), f"shared pages {line}: {pages}"
    for page, source in m.page_sources.items():
        assert 1 <= page <= page_count
        assert source in ("markdown", "text_layer", "line_hint", "model", "unassigned")
    firsts = [min(m.pages_by_line[n]) for n in m.lines if m.pages_by_line.get(n)]
    assert firsts == sorted(firsts), f"lines are listed in document order: {m.lines}"


# --------------------------------------------------------------------------- fixture checks (run today)


def test_catalogue_has_40_plus_scenarios():
    assert len(SCENARIOS) >= 40


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_fixture_is_well_formed(sid):
    s = SCENARIOS[sid]
    assert s["id"] == sid
    for key in ("category", "situation", "why", "pages", "image_only", "caller_lob", "mode", "model_script", "expect"):
        assert key in s, f"{sid}: {key} missing"
    assert s["mode"] in ("off", "shadow", "on")
    assert s["pages"], f"{sid}: no pages"
    texts = _texts(s)
    script = s["model_script"]
    invented = {(p, q) for p, q in script["invented_quotes"]}
    for ans in [a["answer"] for a in script["answers"]] + [script["default"]]:
        assert set(ans) == {"lines", "package", "reasoning"}
        for item in ans["lines"]:
            assert item["line"] in adapter_lines(), f"{sid}: model script names {item['line']!r}"
            assert 0.0 <= item["confidence"] <= 1.0
            for ev in item["evidence"]:
                on_page = ev["quote"] in texts.get(ev["page"], "")
                assert on_page != ((ev["page"], ev["quote"]) in invented), f"{sid}: quote {ev} misfiled"


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_fixture_expected_lines_are_adapter_lines(sid):
    s = SCENARIOS[sid]
    e = s["expect"]
    named: set[str] = set()
    d = e.get("decision", {})
    if d.get("line"):
        named.add(d["line"])
    named |= set(d.get("line_in", [])) | set(d.get("package_lines", []))
    named |= set(e.get("text", {}).get("package_lines", []))
    if e.get("text", {}).get("line"):
        named.add(e["text"]["line"])
    named |= set(e.get("text", {}).get("top_in", []))
    pm = e.get("package_map", {})
    named |= set(pm.get("lines", [])) | set(pm.get("lines_hint", [])) | set(pm.get("pages_by_line", {}))
    for line in named:
        assert line in adapter_lines(), f"{sid}: expected line {line!r} is not an adapter line"
        assert _lines(line) == {line}, f"{sid}: {line!r} is not a canonical name"
    if s["caller_lob"] is not None:
        assert _lines(s["caller_lob"]) <= adapter_lines(), f"{sid}: the caller's line reads as no adapter line"


@pytest.mark.parametrize("sid", _ids(lambda s: "schema_key" in s["expect"] and s["expect"]["schema_key"]))
def test_fixture_schema_key_matches_common_schemas(sid):
    """The schema the decided line selects (common.schemas.schema_key) - the extraction afterwards uses it."""
    e = SCENARIOS[sid]["expect"]
    d = e.get("decision", {})
    lob = d["line"] if "line" in d else (d.get("package_lines") or SCENARIOS[sid]["caller_lob"])
    assert schema_key("policy", None, lob) == e["schema_key"]


@pytest.mark.parametrize("sid", _ids(lambda s: s["expect"].get("line_named_hint")))
def test_fixture_line_named_hint_renders(sid):
    line = SCENARIOS[sid]["expect"]["line_named_hint"]
    assert line in NO_SCHEMA_LINES
    assert schema_key("policy", None, line) == "policy"
    hint = render_hint("line_named", line=line)
    assert f"({line})" in hint


@pytest.mark.parametrize("sid", _ids(lambda s: s["expect"].get("package_map", {}).get("exact")))
def test_fixture_package_pages_partition_the_document(sid):
    s = SCENARIOS[sid]
    pm = s["expect"]["package_map"]
    placed = list(pm["common_pages"]) + [p for pages in pm["pages_by_line"].values() for p in pages]
    assert sorted(placed) == list(range(1, len(s["pages"]) + 1)), f"{sid}: expected map places a page twice or never"


def test_catalogue_covers_every_required_line():
    decided: set[str] = set()
    for s in SCENARIOS.values():
        if s["caller_lob"] is None:
            d = s["expect"].get("decision", {})
            decided |= {d["line"]} if d.get("line") else set()
            decided |= set(d.get("package_lines", []))
    missing = REQUIRED_LINES - decided
    assert not missing, f"no no-caller scenario decides {sorted(missing)}"


def test_catalogue_document_lists_every_scenario():
    doc = (Path(__file__).resolve().parent.parent / "Documentation" / "LOB_TEST_SCENARIOS.md").read_text(encoding="utf-8")
    missing = [sid for sid in SCENARIOS if sid not in doc]
    assert not missing, f"Documentation/LOB_TEST_SCENARIOS.md does not describe {missing}"


# --------------------------------------------------------------------------- Phase-1 plumbing (run today)


def test_flag_names_are_the_spec_names():
    assert T.FLAG_CALLER_DISAGREES == "lob:caller_disagrees"
    assert T.FLAG_UNCERTAIN == "lob:uncertain"
    assert T.FLAG_UNDETECTED == "lob:undetected"
    assert T.FLAG_DISAGREE == "lob:detectors_disagree"
    assert T.FLAG_QUOTE_NOT_FOUND == "lob:model_quote_not_found"
    assert T.FLAG_PACKAGE == "lob:package"
    assert PT.FLAG_PART_FAILED == "package:part_failed"
    assert PT.FLAG_PART_INVALID == "package:part_invalid"
    assert PT.FLAG_LINE_ADDED == "package:line_added_by_model"
    assert PT.FLAG_LINE_DROPPED == "package:line_dropped_by_model"
    assert PT.FLAG_PACKAGE_FALLBACK == "route:package_fallback"


def test_package_map_part_pages_add_the_declarations_page():
    m = PT.PackageMap(page_count=10, lines=("property", "gl", "auto"),
                      pages_by_line={"property": (4, 5, 6), "gl": (7, 8), "auto": (9, 10)},
                      common_pages=(1, 2, 3), declarations_page=1)
    assert m.all_pages() == tuple(range(1, 11))
    assert m.part_pages("gl") == (1, 7, 8)
    assert m.part_pages("auto") == (1, 9, 10)
    assert m.part_pages("cyber") == (1,), "a line with no pages is read over the declarations page alone"


def test_extraction_request_carries_hint_pages_and_adapter():
    from serving.pipeline import ExtractionRequest

    req = ExtractionRequest(source_id="x", image_paths=["a.png"])
    assert req.hint is None and req.read_pages is None and req.adapter_override is None


@pytest.mark.parametrize("line", sorted(adapter_lines()))
def test_package_part_hint_names_its_line(line):
    hint = render_hint("package_part", line=line, declarations_page=2)
    assert f"({line})" in hint and "page 2" in hint


def test_package_common_hint_names_every_line_and_its_pages():
    hint = render_hint("package_common", lines=["property", "gl", "auto"],
                       pages_by_line={"property": [4, 5, 6], "gl": [7, 8], "auto": [9, 10]})
    for line, pages in (("property", "pages 4-6"), ("gl", "pages 7-8"), ("auto", "pages 9-10")):
        assert f"({line})" in hint and pages in hint


@pytest.mark.parametrize("line", sorted(NO_SCHEMA_LINES))
def test_line_named_hint_for_each_no_schema_line(line):
    hint = render_hint("line_named", line=line)
    assert f"({line})" in hint and "general" in hint


def test_line_named_hint_article_reads_correctly():
    """'a other' was fixed in prompts/hints/context.jinja (spec section 7): the article follows the title."""
    assert " a other " not in render_hint("line_named", line="other")
    assert "an other policy" in render_hint("line_named", line="other")


def test_hint_is_sent_after_the_pages():
    from inference_core.input_builder import build_messages

    hint = render_hint("package_part", line="gl", declarations_page=1)
    built = build_messages("policy", ["p1.png", "p7.png"], ["Page one text", "Page seven text"], "ocr_plus_image",
                           lob="gl", page_numbers=[1, 7], total_pages=10, hint=hint, check_resolution_parity=False)
    user = next(m for m in built.messages if m["role"] == "user")["content"]
    hint_at = next(i for i, c in enumerate(user) if c.get("type") == "text" and hint in c.get("text", ""))
    last_page = max(i for i, c in enumerate(user) if c.get("type") == "image" or "Page seven text" in c.get("text", ""))
    assert hint_at > last_page, "the hint comes after every page"


# --------------------------------------------------------------------------- A1: text detector


@pytest.mark.parametrize("sid", _ids(lambda s: "text" in s["expect"]))
def test_text_detector_scenario(sid):
    td = _need("serving.lob_detection.text_detector")
    s = SCENARIOS[sid]
    texts = _texts(s)
    exp = s["expect"]["text"]
    r = td.detect_from_text(texts)
    _detector_invariants(r, texts, "text")
    why = f"{sid}: line={r.line} package={r.package} findings={[(f.line, round(f.score, 3)) for f in r.findings]}"
    if "line" in exp:
        if exp["line"] is None:
            assert r.line is None and not r.package, why
        else:
            assert r.line == exp["line"], why
    if "top_in" in exp:
        assert r.findings and r.findings[0].line in exp["top_in"], why
    if exp.get("not_package"):
        assert not r.package, why
    for other in exp.get("not_lines", []):
        assert r.line != other, why
        strongest = {f.line: f.score for f in r.findings}
        if other in strongest and exp.get("line"):
            assert strongest[other] < strongest.get(exp["line"], 0.0), f"{why}: {other} outweighs {exp['line']}"
    for other in exp.get("not_lines_top", []):
        assert not r.findings or r.findings[0].line != other, why
    if "package_lines" in exp:
        assert r.package, why
        assert set(exp["package_lines"]) <= set(r.lines), why
        for f in r.findings:
            if f.line in exp["package_lines"]:
                assert f.pages, f"{why}: the {f.line} part has no pages (input to the package map)"
    if "reads_page" in exp:
        assert exp["reads_page"] in r.pages_read, why
    if exp.get("reads_all_pages"):
        assert set(r.pages_read) == set(texts), f"{why}: a package signal makes it read every page"


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_text_detector_invariants_every_scenario(sid):
    td = _need("serving.lob_detection.text_detector")
    texts = _texts(SCENARIOS[sid])
    first = td.detect_from_text(texts)
    _detector_invariants(first, texts, "text")
    assert td.detect_from_text(texts) == first, "the same pages must give the same answer"
    full = td.detect_from_text(texts, stop_when_sure=False)
    _detector_invariants(full, texts, "text")
    assert set(full.pages_read) == set(texts), "stop_when_sure=False reads every page"


def test_text_detector_stops_when_sure_and_no_package_signal():
    td = _need("serving.lob_detection.text_detector")
    gl = SCENARIOS["D01_gl"]["pages"][0]
    filler = [p for i, p in enumerate(SCENARIOS["L01_line_on_page_12_of_30"]["pages"]) if i != 11]
    texts = {i + 1: t for i, t in enumerate([gl, *filler])}
    assert len(texts) == 30
    stopped = td.detect_from_text(texts)
    assert stopped.line == "gl"
    assert len(stopped.pages_read) < 30, "sure on page 1 with no package signal: it stops"
    assert td.detect_from_text(texts, stop_when_sure=False).line == "gl"


def test_text_detector_max_pages_is_honoured():
    td = _need("serving.lob_detection.text_detector")
    texts = _texts(SCENARIOS["L01_line_on_page_12_of_30"])
    r = td.detect_from_text(texts, max_pages=5)
    assert set(r.pages_read) <= {1, 2, 3, 4, 5}
    assert r.line is None, "the GL title is on page 12, past max_pages"


def test_text_detector_default_has_no_page_limit():
    td = _need("serving.lob_detection.text_detector")
    texts = _texts(SCENARIOS["L01_line_on_page_12_of_30"])
    r = td.detect_from_text(texts)
    assert r.line == "gl" and 12 in r.pages_read


def test_page_evidence_quotes_the_page():
    td = _need("serving.lob_detection.text_detector")
    text = SCENARIOS["D02_wc"]["pages"][0]
    ev = td.page_evidence(7, text)
    assert ev, "a WC information page gives evidence"
    assert {e.page for e in ev} == {7}, "evidence carries the document's own page number"
    assert "wc" in {e.line for e in ev}
    for e in ev:
        assert e.line in adapter_lines() and _printed(e.quote, text) and e.signal and e.weight > 0


def test_page_evidence_of_an_empty_page_is_empty():
    td = _need("serving.lob_detection.text_detector")
    assert td.page_evidence(1, "") == []
    assert td.page_evidence(1, "   \n ") == []


def test_signals_file_loads_and_refuses_a_missing_file(tmp_path):
    td = _need("serving.lob_detection.text_detector")
    signals = td.load_signals()
    assert isinstance(signals, dict) and signals
    with pytest.raises(Exception):  # noqa: B017 - which error is the builder's; that it refuses is the spec's
        td.load_signals(tmp_path / "no_such_rules.yaml")


# --------------------------------------------------------------------------- A2: model detector


def _run_model(md, s, tmp_path, *, texts_arg="auto", **kwargs):
    texts = _texts(s)
    if texts_arg == "auto":
        texts_arg = None if s["image_only"] else texts
    paths = _images(tmp_path, s["id"], len(texts))
    gen = ScriptedGenerate(s["model_script"], texts)
    r = md.detect_with_model(_FakeModel(), gen, image_paths=paths, page_texts=texts_arg, **kwargs)
    return r, gen, texts_arg


@pytest.mark.parametrize("sid", _ids(lambda s: not s["model_script"]["fail"] and s["mode"] != "off"))
def test_model_detector_keeps_only_printed_quotes(sid, tmp_path):
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS[sid]
    r, gen, texts_arg = _run_model(md, s, tmp_path)
    _detector_invariants(r, texts_arg, "model")
    assert gen.calls, "the model detector made no call"
    for call in gen.calls:
        assert call["kwargs"].get("adapter", "") in ("", None), "adapter=None reads with the base (NO_ADAPTER)"
    kept = {(e.page, _norm(e.quote)) for f in r.findings for e in f.evidence}
    for page, quote in s["model_script"]["invented_quotes"]:
        assert (page, _norm(quote)) not in kept, f"{sid}: invented quote {quote!r} kept"
    if s["image_only"]:
        assert r.line is None or r.confidence < 0.9, "image only: confidence capped below sure"


def test_model_detector_reads_on_to_page_12(tmp_path):
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS["L01_line_on_page_12_of_30"]
    r, gen, _ = _run_model(md, s, tmp_path, batch_pages=4)
    assert r.line == "gl"
    assert 12 in r.pages_read
    assert len(gen.calls) == 3, f"groups of 4 pages, sure in the third: {[sorted(c['pages']) for c in gen.calls]}"
    assert max(r.pages_read) == 12, "stops when sure"


def test_model_detector_max_pages(tmp_path):
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS["L01_line_on_page_12_of_30"]
    r, gen, _ = _run_model(md, s, tmp_path, batch_pages=4, max_pages=4)
    assert len(gen.calls) == 1 and set(r.pages_read) <= {1, 2, 3, 4}
    assert r.line is None


def test_model_detector_passes_the_named_adapter(tmp_path):
    md = _need("serving.lob_detection.model_detector")
    r, gen, _ = _run_model(md, SCENARIOS["D01_gl"], tmp_path, adapter=RELEASE_ADAPTER)
    assert gen.calls and all(c["kwargs"].get("adapter") == RELEASE_ADAPTER for c in gen.calls)


def test_model_detector_image_only_is_capped_below_sure(tmp_path):
    md = _need("serving.lob_detection.model_detector")
    r, gen, _ = _run_model(md, SCENARIOS["M04_image_only_scan"], tmp_path, sure=0.9)
    assert r.line is None or r.confidence < 0.9


def test_model_detector_sure_with_verified_quote(tmp_path):
    md = _need("serving.lob_detection.model_detector")
    r, _, texts = _run_model(md, SCENARIOS["D19_ocean_marine_boat"], tmp_path, sure=0.9)
    assert r.line == "ocean_marine" and r.confidence >= 0.9
    assert any(_printed(e.quote, texts[e.page]) for f in r.findings for e in f.evidence)


def test_verify_quotes_drops_invented_and_wrong_page():
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS["M02_model_quote_wrong_page"]
    texts = _texts(s)
    raw = s["model_script"]["answers"][0]["answer"]
    cleaned, rejected = md.verify_quotes(json.loads(json.dumps(raw)), texts)
    kept = [(ev["page"], ev["quote"]) for item in cleaned["lines"] for ev in item["evidence"]]
    assert (1, "WORKERS COMPENSATION AND EMPLOYERS LIABILITY INSURANCE POLICY") not in kept
    assert (3, "WORKERS COMPENSATION AND EMPLOYERS LIABILITY INSURANCE POLICY") in kept
    assert len(rejected) == 1


def test_verify_quotes_keeps_every_real_quote():
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS["P01_commercial_package_gl_property_auto"]
    raw = s["model_script"]["answers"][0]["answer"]
    cleaned, rejected = md.verify_quotes(json.loads(json.dumps(raw)), _texts(s))
    assert rejected == []
    assert sum(len(i["evidence"]) for i in cleaned["lines"]) == 3


def test_verify_quotes_invented_only():
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS["M01_model_invents_quote"]
    cleaned, rejected = md.verify_quotes(json.loads(json.dumps(s["model_script"]["default"])), _texts(s))
    assert len(rejected) == 1
    assert all(not item["evidence"] for item in cleaned["lines"])


def test_detection_schema_holds_the_answer_to_the_lines():
    jsonschema = pytest.importorskip("jsonschema")
    md = _need("serving.lob_detection.model_detector")
    lines = sorted(adapter_lines())
    schema = md.detection_schema(lines)
    good = {"lines": [{"line": "gl", "confidence": 0.9, "evidence": [{"page": 1, "quote": "CG 00 01"}]}],
            "package": False, "reasoning": "title"}
    jsonschema.validate(good, schema)
    bad = json.loads(json.dumps(good))
    bad["lines"][0]["line"] = "garage_keepers"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)
    target = md.detection_answer(good["lines"], False, "title")
    jsonschema.validate(json.loads(target), schema)
    assert json.loads(target)["lines"][0]["line"] == "gl"


def test_detection_messages_show_the_pages(tmp_path):
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS["D01_gl"]
    texts = s["pages"]
    paths = _images(tmp_path, s["id"], len(texts))
    msgs = md.detection_messages(paths, texts, [1, 2, 3], 3, sorted(adapter_lines()))
    blob = "\n".join(_strings(msgs))
    assert all(p in blob for p in paths)
    assert "Riverbend Hardware LLC" in blob
    image_only = "\n".join(_strings(md.detection_messages(paths, None, [1, 2, 3], 3, sorted(adapter_lines()))))
    assert "Riverbend Hardware LLC" not in image_only, "image only: no OCR text in the prompt"


# --------------------------------------------------------------------------- A3: decision chain (scenarios)


def _settings_for(decide, mode: str):
    return dataclasses.replace(decide.detection_settings(), mode=mode)


def _decide_scenario(s, tmp_path):
    decide = _need("serving.lob_detection.decide")
    _need("serving.lob_detection.text_detector")
    _need("serving.lob_detection.model_detector")
    texts = _texts(s)
    if s["image_only"]:
        texts_arg = None
    elif s["expect"].get("empty_ocr"):
        texts_arg = dict.fromkeys(texts, "")
    else:
        texts_arg = texts
    paths = _images(tmp_path, s["id"], len(texts))
    gen = ScriptedGenerate(s["model_script"], texts)
    d = decide.decide_lob(s["caller_lob"], page_texts=texts_arg, image_paths=paths, model=_FakeModel(),
                          generate=gen, settings=_settings_for(decide, s["mode"]))
    return d, gen, texts_arg


def _check_expected(d: T.LobDecision, exp: Mapping[str, Any], sid: str) -> None:
    why = f"{sid}: lob={d.lob!r} source={d.source} flags={d.flags} review={d.needs_review} conf={d.confidence:.3f}"
    if "line" in exp:
        if exp["line"] is None:
            assert d.lob is None, why
        else:
            assert _lines(d.lob) == {exp["line"]}, why
    if "line_in" in exp:
        assert len(_lines(d.lob)) == 1 and _lines(d.lob) <= set(exp["line_in"]), why
    if "package_lines" in exp:
        assert _lines(d.lob) == set(exp["package_lines"]), why
        assert set(d.package_lines) == set(exp["package_lines"]), why
    if "source" in exp:
        assert d.source == exp["source"], why
    if "source_in" in exp:
        assert d.source in exp["source_in"], why
    for flag in exp.get("flags_include", []):
        assert flag in d.flags, f"{why}: missing {flag}"
    for flag in exp.get("flags_exclude", []):
        assert flag not in d.flags, f"{why}: must not carry {flag}"
    if exp.get("flags_any"):
        assert set(exp["flags_any"]) & set(d.flags), f"{why}: none of {exp['flags_any']}"
    if "needs_review" in exp:
        assert d.needs_review is exp["needs_review"], why
    if "package" in exp:
        assert d.package is exp["package"], why
    if exp.get("line_not") == "cyber_sure":
        assert not (_lines(d.lob) == {"cyber"} and T.FLAG_DETECTED_MODEL in d.flags
                    and T.FLAG_UNCERTAIN not in d.flags), f"{why}: decided on an invented quote"


@pytest.mark.parametrize("sid", _ids(lambda s: "decision" in s["expect"] and not s["expect"]["decision"].get("off_refused")))
def test_decision_scenario(sid, tmp_path):
    s = SCENARIOS[sid]
    d, gen, texts_arg = _decide_scenario(s, tmp_path)
    _check_expected(d, s["expect"]["decision"], sid)
    _decision_invariants(d, caller=s["caller_lob"], mode=s["mode"], texts=texts_arg,
                         invented=[tuple(x) for x in s["model_script"]["invented_quotes"]])
    if s["expect"].get("model_not_called"):
        assert gen.calls == [], f"{sid}: the model detector ran ({len(gen.calls)} calls) where it must not"
    if s["caller_lob"] is None and s["mode"] != "off":
        assert gen.calls or s["model_script"]["fail"], f"{sid}: no caller line, the model detector always runs"
    if "schema_key" in s["expect"] and s["expect"]["schema_key"]:
        assert schema_key("policy", None, d.lob) == s["expect"]["schema_key"], f"{sid}: read with the wrong schema"


@pytest.mark.parametrize("sid", _ids(lambda s: s["expect"].get("line_named_hint")))
def test_no_schema_line_gets_line_named_hint(sid, tmp_path):
    reads = _need("serving.package.package_reads")
    s = SCENARIOS[sid]
    d, _, _ = _decide_scenario(s, tmp_path)
    line = s["expect"]["line_named_hint"]
    assert reads.line_named_hint(d.lob) == render_hint("line_named", line=line)


def test_mode_off_without_caller_spends_nothing(tmp_path):
    decide = _need("serving.lob_detection.decide")
    s = SCENARIOS["O03_mode_off_no_caller"]
    texts = _texts(s)
    gen = ScriptedGenerate(s["model_script"], texts)
    model_detect = _RecordingDetector(T.DetectorResult(source="model"))
    try:
        d = decide.decide_lob(None, page_texts=texts, image_paths=_images(tmp_path, s["id"], len(texts)),
                              model=_FakeModel(), generate=gen, settings=_settings_for(decide, "off"),
                              model_detect=model_detect)
    except Exception:  # noqa: BLE001 - "no lob = refused": refusing is the spec's behaviour
        d = None
    assert gen.calls == [] and model_detect.calls == [], "mode off: no detection call"
    if d is not None:
        assert d.lob is None, "mode off: no line is invented"


# --------------------------------------------------------------------------- A3: the decision table, pure


_GL = "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS"
_WC = "Experience Modification Factor: 0.87"
_PR = "COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS"
_AU = "BUSINESS AUTO DECLARATIONS"
_HO = "A - Dwelling"
_TABLE_TEXTS = {1: SCENARIOS["D01_gl"]["pages"][0], 2: SCENARIOS["I01_wc_payroll_only"]["pages"][0],
                3: SCENARIOS["D23_property"]["pages"][0], 4: SCENARIOS["D03_auto_business"]["pages"][0],
                5: SCENARIOS["U03_homeowners_or_dwelling_weak"]["pages"][0]}
_QUOTE = {"gl": (1, _GL), "wc": (2, _WC), "property": (3, _PR), "auto": (4, _AU), "homeowners": (5, _HO),
          "dwelling_fire": (5, _HO)}


def _finding(line: str, score: float, signal: str, with_evidence: bool = True) -> T.LineFinding:
    page, quote = _QUOTE[line]
    ev = (T.Evidence(line, page, quote, signal, 1.0),) if with_evidence else ()
    return T.LineFinding(line, score, ev, (page,))


def _text(line: str | None = None, conf: float = 0.99, *, weak: tuple[tuple[str, float], ...] = (),
          package: tuple[str, ...] = ()) -> T.DetectorResult:
    findings = []
    if package:
        findings = [_finding(n, 0.95, "title") for n in package]
        return T.DetectorResult("text", tuple(findings), tuple(_TABLE_TEXTS), True, None, 0.95)
    if line:
        findings.append(_finding(line, conf, "title"))
    findings += [_finding(n, c, "indirect") for n, c in weak]
    findings.sort(key=lambda f: -f.score)
    sure = line is not None and conf >= 0.9
    return T.DetectorResult("text", tuple(findings), tuple(_TABLE_TEXTS), False, line if sure else None,
                            conf if line else (findings[0].score if findings else 0.0))


def _model(line: str | None = None, conf: float = 0.95, *, package: tuple[str, ...] = (),
           evidence: bool = True, notes: tuple[str, ...] = ()) -> T.DetectorResult:
    result = _model_result(line, conf, package=package, evidence=evidence)
    return dataclasses.replace(result, notes=notes) if notes else result


def _model_result(line: str | None, conf: float, *, package: tuple[str, ...], evidence: bool) -> T.DetectorResult:
    if package:
        findings = tuple(_finding(n, 0.95, "model") for n in package)
        return T.DetectorResult("model", findings, tuple(_TABLE_TEXTS), True, None, 0.95, "a package")
    if line is None:
        return T.DetectorResult("model", (), tuple(_TABLE_TEXTS), False, None, 0.0, "nothing named")
    sure = conf >= 0.9
    return T.DetectorResult("model", (_finding(line, conf, "model", evidence),), tuple(_TABLE_TEXTS), False,
                            line if sure else None, conf, "read the pages")


_FAIL = RuntimeError("model call failed")

#: (id, caller, text result, model result or exception, mode, settings overrides, expected)
TABLE = [
    ("agree_on", None, _text("gl"), _model("gl"), "on", {},
     {"line": "gl", "source": "text", "flags_include": [T.FLAG_DETECTED_TEXT], "needs_review": False,
      "flags_exclude": [T.FLAG_DISAGREE, T.FLAG_UNCERTAIN]}),
    ("agree_on_text_below_alone", None, _text("gl", 0.92), _model("gl"), "on", {},
     {"line": "gl", "source": "text", "needs_review": False}),
    ("agree_shadow", None, _text("gl"), _model("gl"), "shadow", {},
     {"line": "gl", "source": "text", "flags_include": [T.FLAG_DETECTED_TEXT], "needs_review": True}),
    ("agree_on_quote_not_found_note_held", None, _text("gl"),
     _model("gl", notes=("pages 1-4: lob:model_quote_not_found: gl quote cited on page 3 is not printed there; dropped",)),
     "on", {}, {"line": "gl", "flags_include": [T.FLAG_QUOTE_NOT_FOUND], "needs_review": True}),
    ("agree_on_package_unsupported_note_held", None, _text("gl"),
     _model("gl", notes=("pages 1-4: lob:model_package_unsupported: the model named a package of one known line",)),
     "on", {}, {"line": "gl", "flags_include": ["lob:model_package_unsupported"], "needs_review": True}),
    ("agree_on_group_failed_note_held", None, _text("gl"),
     _model("gl", notes=("pages 5-8: lob:model_group_failed: the model's answer failed (RuntimeError)",)),
     "on", {}, {"line": "gl", "flags_include": ["lob:model_group_failed"], "needs_review": True}),
    ("agree_on_neighbour_note_straight_through", None, _text("gl"),
     _model("gl", notes=("pages 1-4: lob:model_quote_neighbour_page: gl quote cited on page 2 is printed on page 1",)),
     "on", {}, {"line": "gl", "needs_review": False}),
    ("disagree_on", None, _text("gl"), _model("auto"), "on", {},
     {"line": "gl", "source": "text", "flags_include": [T.FLAG_DISAGREE], "needs_review": True}),
    ("text_alone_on_high", None, _text("gl", 0.99), _model("gl", 0.5), "on", {},
     {"line": "gl", "source": "text", "flags_include": [T.FLAG_DETECTED_TEXT], "needs_review": True}),
    ("text_alone_on_low", None, _text("gl", 0.92), _model("gl", 0.5), "on", {},
     {"line": "gl", "source": "text", "flags_include": [T.FLAG_DETECTED_TEXT], "needs_review": True}),
    ("text_alone_model_nothing_on_low", None, _text("gl", 0.92), _model(None), "on", {},
     {"line": "gl", "source": "text", "needs_review": True}),
    ("text_alone_shadow", None, _text("gl", 0.99), _model("gl", 0.5), "shadow", {},
     {"line": "gl", "source": "text", "needs_review": True}),
    ("model_failed_on_high", None, _text("gl", 0.99), _FAIL, "on", {},
     {"line": "gl", "source": "text", "flags_include": [T.FLAG_DETECTED_TEXT], "needs_review": True}),
    ("text_unsure_model_failed_on", None, _text(None, weak=(("gl", 0.5),)), _FAIL, "on", {},
     {"line": "gl", "flags_include": [T.FLAG_UNCERTAIN], "needs_review": True}),
    ("text_nothing_model_unsure_on", None, _text(None), _model("gl", 0.6), "on", {},
     {"line": "gl", "flags_include": [T.FLAG_UNCERTAIN], "needs_review": True}),
    ("model_alone_sure_on", None, _text(None, weak=(("gl", 0.5),)), _model("wc"), "on", {},
     {"line": "wc", "source": "model", "flags_include": [T.FLAG_DETECTED_MODEL], "needs_review": True}),
    ("model_failed_on_low", None, _text("gl", 0.92), _FAIL, "on", {},
     {"line": "gl", "source": "text", "needs_review": True}),
    ("model_decides_shadow", None, _text(None, weak=(("gl", 0.5),)), _model("wc"), "shadow", {},
     {"line": "wc", "source": "model", "flags_include": [T.FLAG_DETECTED_MODEL], "needs_review": True}),
    ("model_decides_text_nothing", None, _text(None), _model("wc"), "shadow", {},
     {"line": "wc", "source": "model", "flags_include": [T.FLAG_DETECTED_MODEL], "needs_review": True}),
    ("model_sure_without_quotes_on", None, _text(None, weak=(("gl", 0.5),)), _model("wc", evidence=False), "on", {},
     {"needs_review": True}),
    ("both_unsure_on", None, _text(None, weak=(("gl", 0.5),)), _model("gl", 0.6), "on", {},
     {"line": "gl", "flags_include": [T.FLAG_UNCERTAIN], "needs_review": True}),
    ("both_unsure_best_of_either_on", None, _text(None, weak=(("homeowners", 0.5),)), _model("dwelling_fire", 0.75),
     "on", {}, {"line": "dwelling_fire", "flags_include": [T.FLAG_UNCERTAIN], "needs_review": True}),
    ("nothing_on", None, _text(None), _model(None), "on", {},
     {"line": None, "source": "fallback", "flags_include": [T.FLAG_UNDETECTED], "needs_review": True}),
    ("nothing_model_failed_on", None, _text(None), _FAIL, "on", {},
     {"line": None, "source": "fallback", "flags_include": [T.FLAG_UNDETECTED], "needs_review": True}),
    ("package_from_text_on", None, _text(package=("property", "gl")), _model("gl"), "on", {},
     {"package": True, "flags_include": [T.FLAG_PACKAGE], "needs_review": True, "lines_superset": ["gl", "property"]}),
    ("package_from_model_on", None, _text("gl"), _model(package=("gl", "auto")), "on", {},
     {"package": True, "flags_include": [T.FLAG_PACKAGE], "needs_review": True, "lines_superset": ["gl", "auto"]}),
    ("package_both_on", None, _text(package=("property", "gl", "auto")), _model(package=("property", "gl", "auto")),
     "on", {}, {"package_lines": ["property", "gl", "auto"], "package": True, "flags_include": [T.FLAG_PACKAGE],
                "needs_review": True}),
    ("caller_agrees_shadow", "gl", _text("gl"), _model("gl"), "shadow", {},
     {"line": "gl", "source": "caller", "flags_exclude": [T.FLAG_CALLER_DISAGREES], "needs_review": False,
      "model_not_called": True}),
    ("caller_agrees_on", "gl", _text("gl"), _model("gl"), "on", {},
     {"line": "gl", "source": "caller", "needs_review": False, "model_not_called": True}),
    ("caller_disagrees", "wc", _text("gl"), _model("gl"), "shadow", {},
     {"line": "wc", "source": "caller", "flags_include": [T.FLAG_CALLER_DISAGREES], "model_not_called": True}),
    ("caller_found_weakly_still_flagged", "wc", _text("gl", weak=(("wc", 0.3),)), _model("gl"), "shadow", {},
     {"line": "wc", "source": "caller", "flags_include": [T.FLAG_CALLER_DISAGREES], "model_not_called": True}),
    ("caller_text_unsure_no_flag", "wc", _text(None, weak=(("gl", 0.5),)), _model("gl"), "shadow", {},
     {"line": "wc", "source": "caller", "flags_exclude": [T.FLAG_CALLER_DISAGREES], "model_not_called": True}),
    ("caller_check_off", "wc", _text("gl"), _model("gl"), "shadow", {"caller_check": False},
     {"line": "wc", "source": "caller", "flags_exclude": [T.FLAG_CALLER_DISAGREES], "model_not_called": True,
      "text_not_called": True}),
    ("caller_CGL_is_gl", "CGL", _text("gl"), _model("gl"), "shadow", {},
     {"line": "gl", "source": "caller", "flags_exclude": [T.FLAG_CALLER_DISAGREES], "model_not_called": True}),
    ("caller_workers_comp_is_wc", "workers_comp", _text(None, weak=(("wc", 0.6),)), _model("wc"), "shadow", {},
     {"line": "wc", "source": "caller", "flags_exclude": [T.FLAG_CALLER_DISAGREES], "model_not_called": True}),
    ("caller_in_package_no_flag", "gl", _text(package=("property", "gl")), _model("gl"), "shadow", {},
     {"line": "gl", "source": "caller", "flags_exclude": [T.FLAG_CALLER_DISAGREES], "model_not_called": True}),
    ("caller_mode_off", "wc", _text("gl"), _model("gl"), "off", {},
     {"line": "wc", "source": "caller", "model_not_called": True}),
    ("caller_list_package", ["gl", "property"], _text(package=("property", "gl")), _model("gl"), "shadow", {},
     {"package_lines_caller": ["gl", "property"], "source": "caller", "model_not_called": True}),
]


def _table_settings(decide, mode: str, **overrides):
    # text_sure_alone was removed with G5 (integrator task 3): no text-alone bar exists any more.
    values = {"mode": mode, "text_sure": 0.9, "model_sure": 0.9, "model_uncertain": 0.6,
              "batch_pages": 4, "max_pages": None, "caller_check": True}
    values.update(overrides)
    return decide.DetectionSettings(**values)


@pytest.mark.parametrize(("caller", "text_result", "model_result", "mode", "overrides", "exp"),
                         [row[1:] for row in TABLE], ids=[row[0] for row in TABLE])
def test_decision_table(caller, text_result, model_result, mode, overrides, exp, tmp_path):
    decide = _need("serving.lob_detection.decide")
    text_detect = _RecordingDetector(text_result)
    model_detect = (_RecordingDetector(exc=model_result) if isinstance(model_result, BaseException)
                    else _RecordingDetector(model_result))

    def no_generate(*_a, **_k):
        raise AssertionError("decide_lob called the model directly; the model detector is injected")

    d = decide.decide_lob(caller, page_texts=_TABLE_TEXTS, image_paths=_images(tmp_path, "table", len(_TABLE_TEXTS)),
                          model=_FakeModel(), generate=no_generate, settings=_table_settings(decide, mode, **overrides),
                          text_detect=text_detect, model_detect=model_detect)
    _check_expected(d, exp, "table")
    if "lines_superset" in exp:
        assert set(exp["lines_superset"]) <= _lines(d.lob), d.lob
    if "package_lines_caller" in exp:
        assert _lines(d.lob) == set(exp["package_lines_caller"])
    if exp.get("model_not_called"):
        assert model_detect.calls == [], "a caller's line: the model detector does not run"
    if exp.get("text_not_called"):
        assert text_detect.calls == [], "caller_check off: no cross-check"
    if caller is None and mode != "off":
        assert model_detect.calls, "no caller line: the model detector always runs"
    _decision_invariants(d, caller=caller, mode=mode, texts=_TABLE_TEXTS)


def test_detection_settings_defaults():
    decide = _need("serving.lob_detection.decide")
    s = decide.detection_settings()
    assert s.mode == "shadow", "until measured (D4), mode shadow"
    assert s.max_pages is None, "no page limit by default (D5)"
    assert s.batch_pages == 4
    assert 0 < s.model_uncertain < s.model_sure <= 1
    assert 0 < s.text_sure <= 1
    assert not hasattr(s, "text_sure_alone"), "G5: only text and model agreeing go straight through"


# --------------------------------------------------------------------------- A4: package map


def _build_map(pm, s, **overrides):
    texts = _texts(s)
    kwargs: dict[str, Any] = {"page_count": len(texts)}
    if "lines_hint" in s["expect"].get("package_map", {}):
        kwargs["lines_hint"] = tuple(s["expect"]["package_map"]["lines_hint"])
    tl = s["expect"].get("package_map", {}).get("text_layer")
    if tl:
        kwargs["text_layer"] = {int(k): v for k, v in tl.items()}
    kwargs.update(overrides)
    return pm.build_package_map(texts, **kwargs)


@pytest.mark.parametrize("sid", _ids(lambda s: "package_map" in s["expect"]))
def test_package_map_scenario(sid):
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    s = SCENARIOS[sid]
    exp = s["expect"]["package_map"]
    m = _build_map(pm, s)
    _map_invariants(m, len(s["pages"]))
    why = f"{sid}: lines={m.lines} pages={m.pages_by_line} common={m.common_pages} decl={m.declarations_page}"
    if "lines" in exp:
        assert set(m.lines) == set(exp["lines"]), why
    if exp.get("exact"):
        assert {k: tuple(v) for k, v in m.pages_by_line.items() if v} == \
            {k: tuple(v) for k, v in exp["pages_by_line"].items()}, why
        assert tuple(m.common_pages) == tuple(exp["common_pages"]), why
        order = sorted(exp["pages_by_line"], key=lambda n: min(exp["pages_by_line"][n]))
        assert tuple(m.lines) == tuple(order), f"{why}: document order"
    for line, pages in exp.get("pages_by_line_contains", {}).items():
        assert set(pages) <= set(m.pages_by_line.get(line, ())), why
    if "declarations_page" in exp:
        assert m.declarations_page == exp["declarations_page"], why
    for page, source in exp.get("page_sources", {}).items():
        assert m.page_sources.get(int(page)) == source, why
    for page in exp.get("common_contains", []):
        assert page in m.common_pages, why
    for line, pages in exp.get("shared", {}).items():
        shared = set((getattr(m, "shared_pages", None) or {}).get(line, ()))
        assert set(pages) <= shared, f"{why}: shared={getattr(m, 'shared_pages', None)}"
        assert set(pages) <= set(m.part_pages(line)), f"{why}: the {line} read is not given its shared page(s)"
    for flag in exp.get("flags_include", []):
        assert flag in m.flags, f"{why}: flags={m.flags}"
    if exp.get("phantom_line"):
        line = exp["phantom_line"]
        if line in m.lines:
            assert not m.pages_by_line.get(line), why
            assert m.notes or m.flags, f"{why}: {line} is listed with no page and nothing says so"


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_package_map_never_loses_a_page(sid):
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    s = SCENARIOS[sid]
    m = pm.build_package_map(_texts(s), page_count=len(s["pages"]))
    is_package = bool(s["expect"].get("decision", {}).get("package") or s["expect"].get("package_map"))
    _map_invariants(m, len(s["pages"]), package=is_package)


def test_package_map_with_no_text_at_all_uses_the_hint():
    """A package found from the images alone (no OCR, no text layer): the line hint is the only evidence
    (spec section 2: 'Backups ... the PDF text layer, then the line hint')."""
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    m = pm.build_package_map(dict.fromkeys(range(1, 7), ""), page_count=6, lines_hint=("gl", "property"))
    _map_invariants(m, 6)
    assert set(m.lines) == {"gl", "property"}


def test_package_map_pages_missing_from_the_markdown_are_placed():
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    texts = {k: v for k, v in _texts(SCENARIOS["P01_commercial_package_gl_property_auto"]).items() if k <= 8}
    m = pm.build_package_map(texts, page_count=12)
    _map_invariants(m, 12)


def test_package_map_continuation_with_injected_evidence():
    """A page with no banner continues the part before it; the page before any part is common."""
    pm = _need("serving.package.package_map")
    texts = {1: "Declarations of the policy", 2: "banner two", 3: "more of two", 4: "banner four", 5: "more of four"}
    claims = {2: "gl", 4: "property"}

    def evidence_fn(page, text, signals=None):
        line = claims.get(page)
        return [T.Evidence(line, page, text, "title", 3.0)] if line else []

    m = pm.build_package_map(texts, page_count=5, evidence_fn=evidence_fn)
    _map_invariants(m, 5)
    assert tuple(m.pages_by_line.get("gl", ())) == (2, 3)
    assert tuple(m.pages_by_line.get("property", ())) == (4, 5)
    assert 1 in m.common_pages
    assert m.lines == ("gl", "property")


def _p01_map(pm) -> PT.PackageMap:
    s = SCENARIOS["P01_commercial_package_gl_property_auto"]
    return pm.build_package_map(_texts(s), page_count=len(s["pages"]))


def _confirm(pm, m, answer, tmp_path):
    s = SCENARIOS["P01_commercial_package_gl_property_auto"]
    texts = _texts(s)
    gen = ScriptedGenerate({"fail": False, "answers": [], "default": answer}, texts)
    out = pm.confirm_lines(m, model=_FakeModel(), generate=gen, image_paths=_images(tmp_path, s["id"], len(texts)),
                           page_texts=texts)
    return out, gen


def _detection(*lines: tuple[str, str]) -> dict[str, Any]:
    """The confirm call's answer: ``{"lines": [...], "notes": str}`` (package_map.confirm_schema)."""
    return {"lines": [n for n, _q in lines], "notes": "the common declarations list these coverage parts"}


def test_confirm_lines_drop_keeps_the_pages(tmp_path):
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    m = _p01_map(pm)
    assert "auto" in m.lines
    out, gen = _confirm(pm, m, _detection(("property", "Commercial Property Coverage Part"),
                                          ("gl", "Commercial General Liability Coverage Part")), tmp_path)
    assert len(gen.calls) == 1, "one short model call"
    _map_invariants(out, m.page_count)
    assert PT.FLAG_LINE_DROPPED in out.flags
    assert out.all_pages() == m.all_pages(), "a dropped line's pages are kept"
    # A4 keeps the dropped line listed and read (flagged for the reviewer) rather than lose its part:
    # either way its pages stay where a read sees them.
    if "auto" in out.lines:
        assert out.pages_by_line["auto"] == m.pages_by_line["auto"]
    else:
        assert set(m.pages_by_line["auto"]) <= set(out.common_pages)


def test_confirm_lines_no_change(tmp_path):
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    m = _p01_map(pm)
    out, _ = _confirm(pm, m, _detection(("property", "Commercial Property Coverage Part"),
                                        ("gl", "Commercial General Liability Coverage Part"),
                                        ("auto", "Commercial Auto Coverage Part")), tmp_path)
    _map_invariants(out, m.page_count)
    assert set(out.lines) == set(m.lines)
    assert PT.FLAG_LINE_ADDED not in out.flags and PT.FLAG_LINE_DROPPED not in out.flags
    assert out.pages_by_line == m.pages_by_line


def test_confirm_lines_add(tmp_path):
    pm = _need("serving.package.package_map")
    _need("serving.lob_detection.text_detector")
    s = SCENARIOS["P01_commercial_package_gl_property_auto"]
    texts = {k: v for k, v in _texts(s).items() if k <= 8}  # the auto pages are gone; page 1 still lists auto
    m = pm.build_package_map(texts, page_count=8)
    gen = ScriptedGenerate({"fail": False, "answers": [], "default": _detection(
        ("property", "Commercial Property Coverage Part"), ("gl", "Commercial General Liability Coverage Part"),
        ("auto", "Commercial Auto Coverage Part"))}, texts)
    out = pm.confirm_lines(m, model=_FakeModel(), generate=gen, image_paths=_images(tmp_path, "add", 8),
                           page_texts=texts)
    _map_invariants(out, 8)
    assert "auto" in out.lines
    if "auto" not in m.lines:
        assert PT.FLAG_LINE_ADDED in out.flags


# --------------------------------------------------------------------------- A5: package reads + merge


def _fv(value: str, page: int) -> dict[str, Any]:
    return {"raw": value, "parsed": value, "confidence": {"score": 0.95, "source": "vlm"}, "page_ref": [page],
            "flagged": False}


def _envelope(marker: str = "") -> dict[str, Any]:
    return {"carrier": {"name": _fv("Great Plains Insurance Group", 1)},
            "named_insured": {"primary_name": _fv("Riverbend Hardware LLC" + marker, 1)},
            "policy": {"policy_number": _fv("CPP 8800123", 1), "effective_date": _fv("01/01/2026", 1),
                       "expiration_date": _fv("01/01/2027", 1)}}


def _common_answer(lines: Iterable[str] = ("property", "gl", "auto")) -> dict[str, Any]:
    """The common read: the envelope, and lob_parts naming the package's parts (the D1 common gold)."""
    out = _envelope()
    out["lob_parts"] = [{"part_id": f"part_{i}", "lob": n} for i, n in enumerate(lines, 1)]
    return out


def _part_answer(line: str, marker: str = "") -> dict[str, Any]:
    """One line's part read on its own: it numbers its own ids from 1 (loc_1, cov_1) as any read does."""
    out = _envelope(marker)
    out["document"] = {"doc_type": "policy_check"}
    out["lob_parts"] = [{"part_id": "part_1", "lob": line}]
    if line == "gl":
        out["coverages"] = [{"coverage_id": "cov_1", "coverage_code": "GL_BI_PD", "part": "part_1",
                             "coverage_name": _fv("Each Occurrence Limit" + marker, 7)}]
        out["locations"] = [{"unit_id": "loc_1", "part": "part_1", "location_label": _fv("GL Location 1", 8)}]
    elif line == "property":
        out["coverages"] = [{"coverage_id": "cov_1", "coverage_code": "PR_BUILDING", "applies_to": ["bldg_1"],
                             "coverage_name": _fv("Building" + marker, 4)}]
        out["locations"] = [{"unit_id": "loc_1", "location_label": _fv("Property Premises 1", 5)}]
        out["buildings"] = [{"unit_id": "bldg_1", "location_ref": "loc_1"}]
    elif line == "auto":
        out["coverages"] = [{"coverage_id": "cov_1", "coverage_code": "X_VEHICLE_LIABILITY", "applies_to": ["veh_1"],
                             "coverage_name": _fv("Covered Autos Liability" + marker, 9)}]
        out["vehicles"] = [{"unit_id": "veh_1", "vin": _fv("1GC4YNEY5MF123456", 10)}]
    elif line == "crime_fidelity":
        out.pop("document")
        out.pop("lob_parts")
        out["additional_fields"] = [{"name": "crime_part_marker", "value": _fv("CRIME-PART", 5)}]
    elif line == "mobile_homeowners":
        # Since 2026-12-10 a mobile-home part reads the homeowners file (common.schemas.SHARED_SCHEMA_LINES).
        out["coverages"] = [{"coverage_id": "cov_1", "coverage_code": "HO_COV_A",
                             "coverage_name": _fv("Coverage A - Dwelling" + marker, 3)}]
    else:
        raise AssertionError(line)
    return out


_CODE_LINE = {"GL_BI_PD": "gl", "PR_BUILDING": "property", "X_VEHICLE_LIABILITY": "auto", "HO_COV_A": "mobile_homeowners"}
_UNIT_KEYS = ("locations", "buildings", "vehicles", "drivers")


@pytest.mark.parametrize("line", ["gl", "property", "auto"])
def test_fake_part_answers_are_valid_for_their_schema(line):
    """The fake reads below are realistic: each part answer passes its own line's schema (runs today)."""
    assert list(iter_validation_errors(_part_answer(line), "policy", None, line)) == []
    assert list(iter_validation_errors(_part_answer(line, " [adapter]"), "policy", None, line)) == []


def test_fake_common_and_no_schema_answers_are_valid_for_fallback():
    assert list(iter_validation_errors(_common_answer(), "policy", None, None)) == []
    assert list(iter_validation_errors(_part_answer("mobile_homeowners"), "policy", None, None)) == []
    bad = _part_answer("property")
    bad["coverages"][0]["coverage_code"] = "Building"
    assert list(iter_validation_errors(bad, "policy", None, "property")), "the invalid answer must be invalid"


P01_MAP = PT.PackageMap(page_count=10, lines=("property", "gl", "auto"),
                        pages_by_line={"property": (4, 5, 6), "gl": (7, 8), "auto": (9, 10)},
                        common_pages=(1, 2, 3), declarations_page=1,
                        page_sources=dict.fromkeys(range(1, 11), "markdown"))
MH_MAP = PT.PackageMap(page_count=6, lines=("property", "mobile_homeowners"),
                       pages_by_line={"property": (2, 3, 4), "mobile_homeowners": (5, 6)},
                       common_pages=(1,), declarations_page=1)


class FakeExtract:
    """Stands in for serving.pipeline.extract: answers by the request's line and adapter, records requests."""

    def __init__(self, package_map: PT.PackageMap, *, fail: Iterable[str] = (), invalid: Iterable[str] = ()):
        self.map, self.fail, self.invalid = package_map, set(fail), set(invalid)
        self.requests: list[Any] = []

    def __call__(self, *args: Any, **kwargs: Any):
        from inference_core.model_runner import NO_ADAPTER
        from serving.pipeline import ExtractionRequest, ExtractionResult, PipelineError

        req = next(a for a in [*args, *kwargs.values()] if isinstance(a, ExtractionRequest))
        self.requests.append(req)
        found = _lines(req.known_lob)
        line = next(iter(found)) if len(found) == 1 and next(iter(found)) in self.map.lines else None
        marker = " [adapter]" if req.adapter_override not in (None, NO_ADAPTER) else ""
        if line in self.fail:
            raise PipelineError(f"{req.source_id}: the {line} part read failed (scripted)")
        extraction = _common_answer(self.map.lines) if line is None else _part_answer(line, marker)
        errors: list[str] = []
        if line in self.invalid:
            extraction["coverages"][0]["coverage_code"] = "Building"
            errors = list(iter_validation_errors(extraction, "policy", None, line))
        return ExtractionResult(source_id=req.source_id, doc_type="policy", model_version="fake",
                                mode=req.modality_mode, schema_valid=not errors, overall_confidence=0.9,
                                extraction=extraction, validation_errors=errors)


def _read(reads, package_map, *, read="hinted", part_model="base", adapter=RELEASE_ADAPTER, fail=(), invalid=(),
          tmp_path=None):
    texts = {p: f"page {p} text of the package" for p in range(1, package_map.page_count + 1)}
    paths = _images(tmp_path, "pkg", package_map.page_count)
    fake = FakeExtract(package_map, fail=fail, invalid=invalid)
    out = reads.read_package(source_id="pkg-1", name="pkg-1.pdf", image_paths=paths, page_texts=texts,
                             modality_mode="ocr_plus_image", package_map=package_map, model=_FakeModel(),
                             classifier=None, calibration=None, adapter=adapter,
                             settings=reads.PackageSettings(read=read, part_model=part_model), extract_fn=fake)
    return out, fake, paths, texts


def _common_requests(fake, package_map):
    return [r for r in fake.requests if not (_lines(r.known_lob) & set(package_map.lines))
            or len(_lines(r.known_lob)) != 1]


def _part_requests(fake, line):
    return [r for r in fake.requests if _lines(r.known_lob) == {line}]


def _merged_invariants(read: PT.PackageRead, package_map: PT.PackageMap, ok_lines: Iterable[str]) -> None:
    assert isinstance(read, PT.PackageRead)
    assert read.needs_review is True, "a package is never delivered straight through"
    assert PT.FLAG_PACKAGE_FALLBACK in read.flags
    x = read.extraction
    env = _envelope()
    for block, key in (("carrier", "name"), ("named_insured", "primary_name"), ("policy", "policy_number"),
                       ("policy", "effective_date"), ("policy", "expiration_date")):
        assert (x.get(block) or {}).get(key, {}).get("raw") == env[block][key]["raw"], f"{block}.{key} not from the common read"
    parts = x.get("lob_parts") or []
    ids = [p["part_id"] for p in parts]
    assert len(ids) == len(set(ids)) and all(re.fullmatch(r"part_[0-9]+", i) for i in ids), parts
    by_line = {p["lob"]: p["part_id"] for p in parts}
    assert len(by_line) == len(parts), f"one lob_parts entry per line: {parts}"
    ok = set(ok_lines)
    assert ok <= set(by_line), f"lob_parts {parts} misses {sorted(ok - set(by_line))}"
    assert set(by_line) <= set(package_map.lines)
    coverages = x.get("coverages") or []
    cov_ids = [c["coverage_id"] for c in coverages]
    assert len(cov_ids) == len(set(cov_ids)), f"coverage ids are unique in the document: {cov_ids}"
    lines_with_cov = sorted(_CODE_LINE[c["coverage_code"]] for c in coverages)
    assert lines_with_cov == sorted(ok), f"every part's coverages kept, none twice: {lines_with_cov}"
    for c in coverages:
        assert c.get("part") == by_line[_CODE_LINE[c["coverage_code"]]], f"coverage {c} tagged with the wrong part"
    units = {}
    for key in _UNIT_KEYS:
        for u in x.get(key) or []:
            assert u["unit_id"] not in units, f"unit id {u['unit_id']} twice in the merged document"
            units[u["unit_id"]] = u
            assert u.get("part") in by_line.values(), f"{key} {u} carries no part"
    expected_units = {"gl": 1, "property": 2, "auto": 1, "mobile_homeowners": 0}
    assert len(units) == sum(expected_units[n] for n in ok), f"units lost or duplicated: {sorted(units)}"
    for c in coverages:
        for ref in c.get("applies_to") or []:
            assert ref in units, f"coverage {c['coverage_id']} applies to {ref}, which the merge lost or renamed"
            assert units[ref].get("part") == c.get("part"), f"{ref} belongs to another part than its coverage"
    for b in x.get("buildings") or []:
        if b.get("location_ref"):
            loc = units.get(b["location_ref"])
            assert loc is not None and loc.get("part") == b.get("part"), f"building {b} points at another part's location"
    for u in x.get("vehicles") or []:
        assert u["part"] == by_line["auto"]
    for loc in x.get("locations") or []:
        label = loc["location_label"]["raw"]
        assert loc["part"] == by_line["gl" if label.startswith("GL") else "property"], f"location {label} misfiled"


def test_read_package_hinted_base(tmp_path):
    reads = _need("serving.package.package_reads")
    from inference_core.model_runner import NO_ADAPTER

    out, fake, paths, texts = _read(reads, P01_MAP, part_model="base", tmp_path=tmp_path)
    assert len(fake.requests) == 4, "one common read + one read per line"
    common = _common_requests(fake, P01_MAP)
    assert len(common) == 1
    c = common[0]
    assert schema_key("policy", None, c.known_lob) == "policy", "the common read is against _fallback.json"
    assert c.hint == render_hint("package_common", lines=list(P01_MAP.lines), pages_by_line=dict(P01_MAP.pages_by_line))
    assert set(c.read_pages or ()) == set(P01_MAP.common_pages)
    assert c.adapter_override == NO_ADAPTER, "the common read is the base model's under base/both (G20)"
    for line in P01_MAP.lines:
        (r,) = _part_requests(fake, line)
        assert schema_key("policy", None, r.known_lob) == schema_key("policy", None, line)
        assert r.hint == render_hint("package_part", line=line, declarations_page=1)
        assert tuple(r.read_pages) == P01_MAP.part_pages(line)
        assert r.adapter_override == NO_ADAPTER
    for r in fake.requests:
        assert r.source_id == "pkg-1"
        assert list(r.image_paths) == paths, "page numbers stay the document's own: every image is passed"
        assert dict(r.page_texts) == texts
    read_pages = set().union(*(set(r.read_pages or range(1, 11)) for r in fake.requests))
    assert read_pages == set(range(1, 11)), f"pages no read is given: {sorted(set(range(1, 11)) - read_pages)}"
    by_line = {p.line: p for p in out.parts}
    assert set(P01_MAP.lines) <= set(by_line)
    for line in P01_MAP.lines:
        p = by_line[line]
        assert p.schema_key == schema_key("policy", None, line)
        assert tuple(p.pages) == P01_MAP.part_pages(line)
        assert p.model == "base" and p.compare is None and p.extraction is not None and p.error is None
    _merged_invariants(out, P01_MAP, P01_MAP.lines)
    assert "[adapter]" not in json.dumps(out.extraction)


def test_read_package_part_model_both(tmp_path):
    reads = _need("serving.package.package_reads")
    from inference_core.model_runner import NO_ADAPTER

    out, fake, _, _ = _read(reads, P01_MAP, part_model="both", tmp_path=tmp_path)
    for line in P01_MAP.lines:
        overrides = sorted(r.adapter_override for r in _part_requests(fake, line))
        assert overrides == sorted([NO_ADAPTER, RELEASE_ADAPTER]), f"{line}: base and adapter reads"
    assert len(_common_requests(fake, P01_MAP)) == 1
    for p in out.parts:
        if p.line in P01_MAP.lines:
            assert p.model == "base", "both: the base answer is the output"
            assert p.compare is not None and "[adapter]" in json.dumps(p.compare), "the adapter answer kept beside"
            assert "[adapter]" not in json.dumps(p.extraction)
    assert "[adapter]" not in json.dumps(out.extraction)
    _merged_invariants(out, P01_MAP, P01_MAP.lines)


def test_read_package_part_model_adapter(tmp_path):
    reads = _need("serving.package.package_reads")
    out, fake, _, _ = _read(reads, P01_MAP, part_model="adapter", tmp_path=tmp_path)
    for line in P01_MAP.lines:
        (r,) = _part_requests(fake, line)
        assert r.adapter_override == RELEASE_ADAPTER
    assert _common_requests(fake, P01_MAP)[0].adapter_override == RELEASE_ADAPTER, "G20: adapter under adapter"
    for p in out.parts:
        if p.line in P01_MAP.lines:
            assert p.model == "adapter"
    assert "[adapter]" in json.dumps(out.extraction["coverages"])


def test_read_package_both_without_a_release_adapter_reads_base_only(tmp_path):
    reads = _need("serving.package.package_reads")
    from inference_core.model_runner import NO_ADAPTER

    out, fake, _, _ = _read(reads, P01_MAP, part_model="both", adapter=None, tmp_path=tmp_path)
    for line in P01_MAP.lines:
        assert [r.adapter_override for r in _part_requests(fake, line)] == [NO_ADAPTER], "adapter None: base only"
    _merged_invariants(out, P01_MAP, P01_MAP.lines)


def test_read_package_one_part_fails_rest_kept(tmp_path):
    reads = _need("serving.package.package_reads")
    out, _, _, _ = _read(reads, P01_MAP, fail={"auto"}, tmp_path=tmp_path)
    assert PT.FLAG_PART_FAILED in out.flags
    auto = next(p for p in out.parts if p.line == "auto")
    assert auto.extraction is None and auto.error
    _merged_invariants(out, P01_MAP, ["property", "gl"])


def test_read_package_invalid_part_flagged_rest_kept(tmp_path):
    reads = _need("serving.package.package_reads")
    out, _, _, _ = _read(reads, P01_MAP, invalid={"property"}, tmp_path=tmp_path)
    assert PT.FLAG_PART_INVALID in out.flags
    assert out.needs_review
    codes = {c["coverage_code"] for c in out.extraction.get("coverages") or []}
    assert {"GL_BI_PD", "X_VEHICLE_LIABILITY"} <= codes, "the valid parts are kept"


def test_read_package_mobile_home_part_reads_the_homeowners_file(tmp_path):
    reads = _need("serving.package.package_reads")
    out, fake, _, _ = _read(reads, MH_MAP, tmp_path=tmp_path)
    (mh,) = _part_requests(fake, "mobile_homeowners")
    # Since 2026-12-10 mobile_homeowners reads the homeowners file as a line of its own (SHARED_SCHEMA_LINES).
    assert schema_key("policy", None, mh.known_lob) == "policy:mobile_homeowners"
    assert mh.hint == render_hint("package_part", line="mobile_homeowners", declarations_page=1)
    assert tuple(mh.read_pages) == MH_MAP.part_pages("mobile_homeowners")
    (pr,) = _part_requests(fake, "property")
    assert schema_key("policy", None, pr.known_lob) == "policy:property"
    parts = {p.line: p for p in out.parts}
    assert parts["mobile_homeowners"].schema_key == "policy:mobile_homeowners"
    assert parts["property"].schema_key == "policy:property"
    assert out.needs_review and PT.FLAG_PART_INVALID not in out.flags


def test_read_package_mode_parts_has_no_common_read_and_no_hints(tmp_path):
    reads = _need("serving.package.package_reads")
    out, fake, _, _ = _read(reads, P01_MAP, read="parts", part_model="base", tmp_path=tmp_path)
    assert all(len(_lines(r.known_lob)) == 1 for r in fake.requests), "parts: no common read"
    assert sorted(next(iter(_lines(r.known_lob))) for r in fake.requests) == sorted(P01_MAP.lines)
    # No hint text: "" is package_reads.NO_HINT, "deliberately none" - the window read then adds no line_named
    # hint either (R2 L4, integrator); None would let it add one for a no-schema part.
    assert all(not r.hint for r in fake.requests), "parts: no hints"
    assert out.needs_review


def test_read_package_mode_fallback_is_one_read(tmp_path):
    reads = _need("serving.package.package_reads")
    out, fake, _, _ = _read(reads, P01_MAP, read="fallback", tmp_path=tmp_path)
    assert len(fake.requests) == 1
    (r,) = fake.requests
    assert schema_key("policy", None, r.known_lob) == "policy"
    assert r.read_pages is None or set(r.read_pages) == set(range(1, 11)), "the whole document"
    assert out.needs_review


def test_package_settings_defaults_and_refusal(monkeypatch):
    reads = _need("serving.package.package_reads")
    monkeypatch.delenv("FIDEON_PACKAGE_READ", raising=False)
    monkeypatch.delenv("FIDEON_PACKAGE_PART_MODEL", raising=False)
    s = reads.package_settings()
    assert s.read == "hinted"
    assert s.part_model == "both", "D2: part model default both (the design page says base - see the catalogue)"
    monkeypatch.setenv("FIDEON_PACKAGE_READ", "parts")
    monkeypatch.setenv("FIDEON_PACKAGE_PART_MODEL", "adapter")
    s = reads.package_settings()
    assert (s.read, s.part_model) == ("parts", "adapter")
    monkeypatch.setenv("FIDEON_PACKAGE_READ", "hint")
    with pytest.raises(Exception):  # noqa: B017 - an unknown mode is refused, never read as a default
        reads.package_settings()


@pytest.mark.parametrize("lob", sorted(NO_SCHEMA_LINES) + ["cpl", "LIFE", "comprehensive_personal_Liability"])
def test_line_named_hint_for_no_schema_lines(lob):
    reads = _need("serving.package.package_reads")
    line = next(iter(_lines(lob)))
    assert reads.line_named_hint(lob) == render_hint("line_named", line=line)


@pytest.mark.parametrize("lob", ["gl", "homeowners", "personal_auto", "CGL", None, ["gl", "property"],
                                 "commercial_package", "Mobile_Home", ["mobile_homeowners", "property"]])
def test_line_named_hint_is_none_otherwise(lob):
    reads = _need("serving.package.package_reads")
    assert reads.line_named_hint(lob) is None


def _part_result(line, extraction, model="base", flags=(), error=None):
    pages = P01_MAP.common_pages if line is None else P01_MAP.part_pages(line)
    return PT.PartResult(line=line, schema_key=schema_key("policy", None, line), pages=tuple(pages),
                         extraction=extraction, model=model, flags=tuple(flags), error=error)


def test_merge_package_tags_every_item_and_keeps_ids_unique():
    merge = _need("serving.package.package_merge")
    common = _part_result(None, _common_answer())
    parts = [_part_result(n, _part_answer(n)) for n in P01_MAP.lines]
    out = merge.merge_package(common, parts, P01_MAP)
    _merged_invariants(out, P01_MAP, P01_MAP.lines)
    assert merge.merge_package(common, parts, P01_MAP).extraction == out.extraction, "the same reads merge the same"


def test_merge_package_failed_part_flagged_rest_kept():
    merge = _need("serving.package.package_merge")
    common = _part_result(None, _common_answer())
    parts = [_part_result("property", _part_answer("property")), _part_result("gl", _part_answer("gl")),
             _part_result("auto", None, error="read failed")]
    out = merge.merge_package(common, parts, P01_MAP)
    assert PT.FLAG_PART_FAILED in out.flags
    _merged_invariants(out, P01_MAP, ["property", "gl"])


def test_merge_package_validates_each_part_against_its_own_schema():
    merge = _need("serving.package.package_merge")
    bad = _part_answer("gl")
    bad["coverages"][0]["coverage_code"] = "Each Occurrence"
    out = merge.merge_package(_part_result(None, _common_answer()),
                              [_part_result("property", _part_answer("property")), _part_result("gl", bad),
                               _part_result("auto", _part_answer("auto"))], P01_MAP)
    assert PT.FLAG_PART_INVALID in out.flags
    assert out.needs_review
    # a part valid for its own schema but not for _fallback (locations, vehicles) is NOT invalid
    clean = merge.merge_package(_part_result(None, _common_answer()),
                                [_part_result(n, _part_answer(n)) for n in P01_MAP.lines], P01_MAP)
    assert PT.FLAG_PART_INVALID not in clean.flags, "each part is held to its own schema, not to _fallback.json"


def test_read_package_line_without_pages_is_flagged(tmp_path):
    """G15 (spec section 7): a part found on no page is read over the declarations page alone - flagged
    package:line_without_pages so the reviewer knows that part came from one page."""
    reads = _need("serving.package.package_reads")
    m = PT.PackageMap(page_count=6, lines=("property", "gl", "auto"),
                      pages_by_line={"property": (3, 4), "gl": (5, 6), "auto": ()},
                      common_pages=(1, 2), declarations_page=1)
    out, fake, _, _ = _read(reads, m, part_model="base", tmp_path=tmp_path)
    assert "package:line_without_pages" in out.flags, out.flags
    assert out.needs_review


def test_read_package_common_read_fails_flagged_parts_kept(tmp_path):
    """G19 (spec section 7): a failed common read is flagged package:common_failed, the parts kept."""
    reads = _need("serving.package.package_reads")
    out, _, _, _ = _read(reads, P01_MAP, part_model="base", fail={None}, tmp_path=tmp_path)
    assert "package:common_failed" in out.flags, out.flags
    assert out.needs_review
    codes = {c["coverage_code"] for c in out.extraction.get("coverages") or []}
    assert {"GL_BI_PD", "PR_BUILDING", "X_VEHICLE_LIABILITY"} <= codes, "every part kept"


def test_read_package_with_a_map_of_no_lines_does_not_crash(tmp_path):
    """A package whose map found no part (an image-only scan): the read must return a flagged, reviewed
    result (or refuse with the package's own error), never crash on the hint."""
    reads = _need("serving.package.package_reads")
    m = PT.PackageMap(page_count=4, lines=(), pages_by_line={}, common_pages=(1, 2, 3, 4), declarations_page=1)
    try:
        out, _, _, _ = _read(reads, m, part_model="base", tmp_path=tmp_path)
    except reads.PackageReadError:
        return
    assert out.needs_review and out.flags


@pytest.mark.parametrize("sid", _ids(lambda s: s["expect"].get("schema_key") is not None
                                     and not s["expect"].get("decision", {}).get("package")
                                     and "decision" in s["expect"]))
def test_extraction_request_uses_the_decided_schema_and_hint(sid, tmp_path):
    """What the extraction afterwards is given (serving.pipeline.request_for_decision): exactly the decided
    line's schema, and the line_named hint for a policy of one line with no schema - caller-sent or
    detected alike, as every training row of such a line carries it (spec section 2;
    data_pipeline/dataset_builder/build_jsonl.py adds line_named_hint for each such document)."""
    from serving.pipeline import ExtractionRequest

    pipeline = importlib.import_module("serving.pipeline")
    if not hasattr(pipeline, "request_for_decision"):
        pytest.skip("serving.pipeline.request_for_decision is not built yet")
    s = SCENARIOS[sid]
    d, _, texts_arg = _decide_scenario(s, tmp_path)
    request = ExtractionRequest(source_id=sid, image_paths=_images(tmp_path, sid, len(s["pages"])),
                                page_texts=dict(texts_arg or {}), known_lob=s["caller_lob"])
    read = pipeline.request_for_decision(request, d)
    assert schema_key("policy", None, read.known_lob) == s["expect"]["schema_key"], f"{sid}: wrong schema"
    line = s["expect"].get("line_named_hint")
    expected_hint = render_hint("line_named", line=line) if line else None
    assert read.hint == expected_hint, f"{sid}: hint {read.hint!r}, expected {expected_hint!r}"


# --------------------------------------------------------------------------- after reviews R1 / R2 (spec section 9)


@pytest.mark.parametrize("sid", _ids(lambda s: "recheck" in s["expect"]))
def test_recheck_on_full_text(sid):
    """Phase 2 reads every page anyway: a detected single line is checked again over all of them (R1 H1)."""
    decide = _need("serving.lob_detection.decide")
    s = SCENARIOS[sid]
    exp = s["expect"]["recheck"]
    flags, why = decide.recheck_on_full_text(exp["lob"], _texts(s), _settings_for(decide, s["mode"]))
    for flag in exp["flags_include"]:
        assert flag in flags, f"{sid}: {flags} {why}"
    if not exp["flags_include"]:
        assert flags == (), f"{sid}: a true single line re-read in full must agree: {flags} {why}"


@pytest.mark.parametrize("sid", _ids(lambda s: s["expect"].get("model", {}).get("not_sure_of")))
def test_model_detector_weak_quote_is_not_sure(sid, tmp_path):
    """A quote of one word or digits only is printed nearly everywhere: never what makes a line sure (R1 M1)."""
    md = _need("serving.lob_detection.model_detector")
    s = SCENARIOS[sid]
    line = s["expect"]["model"]["not_sure_of"]
    r, _, _ = _run_model(md, s, tmp_path, sure=0.9)
    assert not (r.line == line and r.confidence >= 0.9), f"{sid}: sure of {line} on {r.findings}"


def test_unavailable_package_reads_once_and_holds(tmp_path):
    """A package that cannot be read part by part (no base model, a merged engine): read once against
    _fallback.json, flagged lob:package_read_unavailable, held - never refused (R1 M4b)."""
    decide = _need("serving.lob_detection.decide")
    detected, _, _ = _decide_scenario(SCENARIOS["P01_commercial_package_gl_property_auto"], tmp_path)
    assert detected.package
    out = decide.unavailable_package(detected, "no base model")
    assert out.package is False and out.needs_review is True
    assert T.FLAG_PACKAGE_READ_UNAVAILABLE in out.flags
    assert schema_key("policy", None, out.lob) == "policy", "read once against _fallback.json"
    caller, _, _ = _decide_scenario(SCENARIOS["P05_commercial_package_caller"], tmp_path)
    out = decide.unavailable_package(caller, "merged engine")
    assert _lines(out.lob) == {"commercial_package"}, "the caller's commercial_package is kept"
    assert T.FLAG_PACKAGE_READ_UNAVAILABLE in out.flags and out.needs_review
    listed = T.LobDecision(lob=["gl", "property"], source="caller", package=True, package_lines=("gl", "property"),
                           flags=(T.FLAG_PACKAGE,), needs_review=True)
    out = decide.unavailable_package(listed, "no base model")
    assert _lines(out.lob) == {"gl", "property"} and out.needs_review
    assert schema_key("policy", None, out.lob) == "policy"


CRIME_MAP = PT.PackageMap(page_count=6, lines=("gl", "crime_fidelity"),
                          pages_by_line={"gl": (2, 3, 4), "crime_fidelity": (5, 6)}, common_pages=(1,),
                          declarations_page=1)


def _package_decision(lines: tuple[str, ...]) -> T.LobDecision:
    return T.LobDecision(lob=list(lines), source="text", confidence=0.95, package=True, package_lines=lines,
                         flags=(T.FLAG_PACKAGE,), needs_review=True)


def test_package_output_delivers_unmerged_crime_part(tmp_path):
    """A part whose line is not on the common model (crime_fidelity) cannot be merged into the one JSON: it is
    delivered whole in output.package.unmerged_parts, never read and dropped (R2 H2)."""
    reads = _need("serving.package.package_reads")
    decide = _need("serving.lob_detection.decide")
    out, fake, _, _ = _read(reads, CRIME_MAP, part_model="base", tmp_path=tmp_path)
    served = decide.package_output(out, _package_decision(CRIME_MAP.lines))
    assert served["needs_review"] is True
    unmerged = served["package"]["unmerged_parts"]
    assert [u["line"] for u in unmerged] == ["crime_fidelity"], unmerged
    assert "CRIME-PART" in json.dumps(unmerged[0]["extraction"]), "the crime answer itself is delivered"
    assert list(unmerged[0]["pages"]) == list(CRIME_MAP.part_pages("crime_fidelity"))
    assert "CRIME-PART" not in json.dumps(served["extraction"])
    assert "package:part_not_merged" in served["review_flags"]
    codes = {c["coverage_code"] for c in served["extraction"].get("coverages") or []}
    assert "GL_BI_PD" in codes, "the gl part is merged"


def test_package_output_delivers_the_comparison_under_both(tmp_path):
    """Part model both (D2): the adapter's answer per part is delivered in output.package.comparison (R2 H1);
    the served JSON is the base model's."""
    reads = _need("serving.package.package_reads")
    decide = _need("serving.lob_detection.decide")
    out, _, _, _ = _read(reads, P01_MAP, part_model="both", tmp_path=tmp_path)
    served = decide.package_output(out, _package_decision(P01_MAP.lines))
    comparison = served["package"]["comparison"]
    assert sorted(c["line"] for c in comparison) == sorted(P01_MAP.lines), comparison
    for c in comparison:
        assert c["model"] == "adapter" and c["adapter"] == RELEASE_ADAPTER
        assert "[adapter]" in json.dumps(c["extraction"])
    assert "[adapter]" not in json.dumps(served["extraction"])


def test_shared_schedule_page_is_read_by_its_part(tmp_path):
    """R2 M7 through the read: the premises schedule left common (page 5) is in the property read's pages;
    every page is given to some read."""
    pm = _need("serving.package.package_map")
    reads = _need("serving.package.package_reads")
    s = SCENARIOS["P06_shared_schedule_page"]
    m = pm.build_package_map(_texts(s), page_count=len(s["pages"]))
    out, fake, _, _ = _read(reads, m, part_model="base", tmp_path=tmp_path)
    (prop,) = _part_requests(fake, "property")
    assert 5 in set(prop.read_pages), f"property read pages {prop.read_pages}; map {m}"
    read_pages = set().union(*(set(r.read_pages or range(1, m.page_count + 1)) for r in fake.requests))
    assert read_pages == set(range(1, m.page_count + 1))


# R2 M8: the import refuses package golds that disagree with their page map.

class _NoWrites:
    """A storage client the refusal must come before: any use of it means the bundle was accepted."""

    def __getattr__(self, name):
        raise _Accepted(name)


class _Accepted(Exception):
    pass


def _package_bundle(tmp_path: Path, *, common_parts=("property", "gl", "auto"), gl_page: int = 7,
                    gl_lob_parts=("gl",)) -> Path:
    folder = tmp_path / "pkg_bundle"
    folder.mkdir()
    texts = _texts(SCENARIOS["P01_commercial_package_gl_property_auto"])
    for page, text in texts.items():
        (folder / f"page_{page}.png").write_bytes(_png())
        (folder / f"page_{page}.md").write_text(text, encoding="utf-8")
    common = _common_answer(common_parts)
    (folder / "golden.json").write_text(json.dumps(common), encoding="utf-8")
    for line in ("property", "gl", "auto"):
        gold = _part_answer(line)
        if line == "gl":
            gold["coverages"][0]["coverage_name"]["page_ref"] = [gl_page]
            gold["lob_parts"] = [{"part_id": f"part_{i}", "lob": n} for i, n in enumerate(gl_lob_parts, 1)]
        (folder / f"golden.part.{line}.json").write_text(json.dumps(gold), encoding="utf-8")
    parts = {"declarations_page": 1, "common_pages": [1, 2, 3],
             "parts": [{"line": "property", "pages": [4, 5, 6]}, {"line": "gl", "pages": [7, 8]},
                       {"line": "auto", "pages": [9, 10]}]}
    (folder / "parts.json").write_text(json.dumps(parts), encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps({"lob": "commercial_package", "reviewer_id": "t1-reviewer", "review_date": "2026-12-03"}), encoding="utf-8")
    return folder


def _import(folder: Path):
    ip = _need("data_pipeline.ingestion.import_prepared")
    doc = ip.read_prepared(folder)
    return ip, lambda: ip.import_document(doc, "policy", _NoWrites(), mineru_version="4.2.3")


def test_import_accepts_a_package_whose_golds_agree(tmp_path):
    """The control: the same bundle with agreeing golds passes every check and reaches storage."""
    _ip, run = _import(_package_bundle(tmp_path))
    with pytest.raises(_Accepted):
        run()


def test_import_refuses_common_lob_parts_that_disagree_with_parts_json(tmp_path):
    ip, run = _import(_package_bundle(tmp_path, common_parts=("property", "gl")))
    with pytest.raises(ip.ImportError_, match="lob_parts"):
        run()


def test_import_refuses_a_part_gold_naming_another_line(tmp_path):
    ip, run = _import(_package_bundle(tmp_path, gl_lob_parts=("property",)))
    with pytest.raises(ip.ImportError_, match="lob_parts"):
        run()


def test_import_refuses_a_part_gold_citing_a_page_outside_its_part(tmp_path):
    ip, run = _import(_package_bundle(tmp_path, gl_page=9))   # page 9 is the auto part's
    with pytest.raises(ip.ImportError_, match="cites page"):
        run()
