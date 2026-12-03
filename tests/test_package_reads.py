"""The package reads (serving.package.package_reads): the common read and one read per line part, each one
extract call with the right pages, line, hint and model; the settings; the no-schema line hint.

A fake extract_fn records every request and answers with canned extractions; no model.
"""

from __future__ import annotations

import pytest

from common.prompts import render_hint
from inference_core.model_runner import NO_ADAPTER
from serving.package.package_reads import (
    FLAG_NO_ADAPTER_TO_COMPARE,
    PackageReadError,
    PackageSettings,
    PackageSettingsError,
    line_named_hint,
    package_settings,
    read_package,
)
from serving.package.types import FLAG_PACKAGE_FALLBACK, FLAG_PART_FAILED, FLAG_PART_INVALID
from serving.pipeline import ExtractionResult
from tests.test_package_merge import common_doc, gl_doc, package_map, property_doc

ADAPTER = "policy-v5"


class FakeExtract:
    """Answers each request by its line; ``fail`` names lines (None: the common read) whose read raises,
    ``bad`` lines answered with a schema-invalid extraction."""

    def __init__(self, fail=(), bad=(), route_adapter=None):
        self.requests = []
        self.settings = []
        self.fail, self.bad, self.route_adapter = set(fail), set(bad), route_adapter

    def __call__(self, request, model, classifier, calibration, *, settings=None):
        self.requests.append(request)
        self.settings.append(settings)
        line = request.known_lob
        if line in self.fail:
            raise RuntimeError(f"window failed for {line}")
        answer = {None: common_doc, "gl": gl_doc, "property": property_doc}[line]()
        if line in self.bad:
            answer["named_insured"]["primary_name"]["confidence"]["source"] = "guess"
        if request.adapter_override:
            answer["carrier"]["name"]["raw"] = "read by the adapter"
        return ExtractionResult(source_id=request.source_id, doc_type="policy", model_version="m", mode="image_only",
                                schema_valid=True, overall_confidence=0.9, extraction=answer,
                                review_flags=[f"read:{line}"], route_info={"adapter": self.route_adapter})


def read(fake, part_model="base", mode="hinted", adapter=ADAPTER, pmap=None, **kw):
    return read_package(
        source_id="doc-1", name="pkg.pdf", image_paths=[f"p{i}.png" for i in range(1, 7)],
        page_texts={i: f"page {i}" for i in range(1, 7)}, modality_mode="ocr_plus_image",
        package_map=pmap or package_map(), model=object(), classifier=object(), calibration={},
        adapter=adapter, settings=PackageSettings(read=mode, part_model=part_model), extract_fn=fake, **kw)


# --------------------------------------------------------------------------
# hinted
# --------------------------------------------------------------------------


def test_hinted_is_one_common_read_and_one_read_per_part():
    fake = FakeExtract()
    result = read(fake, part_model="base")
    common, gl, prop = fake.requests
    pmap = package_map()
    assert common.known_lob is None and common.read_pages == (1, 2)
    assert common.hint == render_hint("package_common", lines=pmap.lines, pages_by_line=pmap.pages_by_line)
    assert common.adapter_override == NO_ADAPTER
    assert (gl.known_lob, gl.read_pages) == ("gl", (1, 3, 4))
    assert (prop.known_lob, prop.read_pages) == ("property", (1, 5, 6))
    assert gl.hint == render_hint("package_part", line="gl", declarations_page=1)
    assert prop.hint == render_hint("package_part", line="property", declarations_page=1)
    assert gl.adapter_override == NO_ADAPTER and prop.adapter_override == NO_ADAPTER
    for request in fake.requests:
        assert request.allow_lob_fallback and request.known_doc_type == "policy"
        assert request.source_id == "doc-1" and request.source_file_name == "pkg.pdf"
        assert request.modality_mode == "ocr_plus_image" and len(request.image_paths) == 6
    assert [p.model for p in result.parts] == ["base", "base", "base"]
    assert result.needs_review and result.flags[0] == FLAG_PACKAGE_FALLBACK
    assert [p["lob"] for p in result.extraction["lob_parts"]] == ["gl", "property"]


def test_the_reads_never_detect_a_line_and_keep_an_invalid_answer():
    from serving.read_settings import ReadSettings

    fake = FakeExtract()
    read(fake, read_settings=ReadSettings(detect_lob=True, strict_schema=False, review_threshold=0.5))
    assert all(s.detect_lob is False for s in fake.settings)
    assert all(s.review_threshold == 0.5 for s in fake.settings)
    fake = FakeExtract()
    read(fake)
    assert all(s.strict_schema is False and s.detect_lob is False for s in fake.settings)


def test_both_doubles_the_part_reads_and_keeps_the_adapters_answer():
    fake = FakeExtract()
    result = read(fake, part_model="both")
    assert [(r.known_lob, r.adapter_override) for r in fake.requests] == [
        (None, NO_ADAPTER), ("gl", NO_ADAPTER), ("gl", ADAPTER), ("property", NO_ADAPTER), ("property", ADAPTER)]
    gl = next(p for p in result.parts if p.line == "gl")
    assert gl.model == "base"
    assert gl.extraction["carrier"]["name"]["raw"] == "Acme Mutual"            # the base answer is the output
    assert gl.compare["model"] == "adapter" and gl.compare["adapter"] == ADAPTER
    assert gl.compare["extraction"]["carrier"]["name"]["raw"] == "read by the adapter"
    assert gl.compare["error"] is None
    assert result.extraction["carrier"]["name"]["raw"] == "Acme Mutual"


def test_both_keeps_a_failed_adapter_read_beside_the_base_answer():
    class AdapterFails(FakeExtract):
        def __call__(self, request, *a, **kw):
            if request.adapter_override == ADAPTER:
                self.requests.append(request)
                raise RuntimeError("adapter not loaded")
            return super().__call__(request, *a, **kw)

    result = read(AdapterFails(), part_model="both")
    gl = next(p for p in result.parts if p.line == "gl")
    assert gl.extraction is not None and gl.compare["extraction"] is None
    assert "adapter not loaded" in gl.compare["error"]
    assert FLAG_PART_FAILED not in result.flags


def test_both_with_no_adapter_reads_the_base_only_flagged():
    fake = FakeExtract()
    result = read(fake, part_model="both", adapter=None)
    assert len(fake.requests) == 3 and all(r.adapter_override == NO_ADAPTER for r in fake.requests)
    assert FLAG_NO_ADAPTER_TO_COMPARE in result.flags
    assert all(p.compare is None for p in result.parts)


def test_adapter_reads_every_part_and_the_common_read_with_the_adapter():
    fake = FakeExtract()
    result = read(fake, part_model="adapter")
    assert [r.adapter_override for r in fake.requests] == [ADAPTER, ADAPTER, ADAPTER]
    assert [p.model for p in result.parts] == ["adapter", "adapter", "adapter"]


def test_adapter_with_no_adapter_is_refused_before_any_read():
    fake = FakeExtract()
    with pytest.raises(PackageReadError, match="no release adapter"):
        read(fake, part_model="adapter", adapter=None)
    assert fake.requests == []


def test_a_failing_part_is_flagged_and_the_rest_kept():
    result = read(FakeExtract(fail={"property"}), part_model="base")
    prop = next(p for p in result.parts if p.line == "property")
    assert prop.extraction is None and prop.flags == (FLAG_PART_FAILED,)
    assert "window failed for property" in prop.error and prop.pages == (1, 5, 6)
    assert FLAG_PART_FAILED in result.flags
    assert any(c["coverage_code"] == "GL_EACH_OCC" for c in result.extraction["coverages"])


def test_a_failing_common_read_keeps_the_parts():
    result = read(FakeExtract(fail={None}), part_model="base")
    assert result.parts[0].line is None and result.parts[0].extraction is None
    assert FLAG_PART_FAILED in result.flags
    assert result.extraction["policy"]["policy_number"]["raw"] == "CPP 100"


def test_nothing_read_is_refused():
    with pytest.raises(PackageReadError, match="no read of the package succeeded"):
        read(FakeExtract(fail={None, "gl", "property"}), part_model="base")


def test_an_invalid_part_is_flagged_and_kept():
    result = read(FakeExtract(bad={"gl"}), part_model="base")
    gl = next(p for p in result.parts if p.line == "gl")
    assert FLAG_PART_INVALID in gl.flags and FLAG_PART_INVALID in result.flags
    assert gl.extraction is not None


def test_a_part_reads_its_review_flags_into_its_record():
    result = read(FakeExtract(), part_model="base")
    assert [p.flags for p in result.parts] == [("read:None",), ("read:gl",), ("read:property",)]


def test_no_common_page_reads_the_declarations_page_then_every_page():
    from dataclasses import replace

    fake = FakeExtract()
    read(fake, pmap=replace(package_map(), common_pages=()))
    assert fake.requests[0].read_pages == (1,)
    fake = FakeExtract()
    result = read(fake, pmap=replace(package_map(), common_pages=(), declarations_page=None))
    assert fake.requests[0].read_pages is None
    assert result.parts[0].pages == (1, 2, 3, 4, 5, 6)
    assert any("common read reads every page" in n for n in result.package_map.notes)
    assert fake.requests[1].hint == render_hint("package_part", line="gl", declarations_page=None)


def test_a_part_with_no_pages_fails_without_a_read():
    from dataclasses import replace

    fake = FakeExtract()
    pmap = replace(package_map(), pages_by_line={"gl": (3, 4), "property": ()}, declarations_page=None,
                   common_pages=(1, 2, 5, 6))
    result = read(fake, pmap=pmap)
    assert [r.known_lob for r in fake.requests] == [None, "gl"]
    prop = next(p for p in result.parts if p.line == "property")
    assert prop.extraction is None and "no page" in prop.error


# --------------------------------------------------------------------------
# fallback and parts
# --------------------------------------------------------------------------


def test_fallback_is_one_whole_document_read_with_no_hint():
    fake = FakeExtract(route_adapter=None)
    result = read(fake, mode="fallback", part_model="both")
    (request,) = fake.requests
    assert request.known_lob is None and request.hint is None and request.read_pages is None
    assert request.adapter_override is None and request.allow_lob_fallback
    assert result.extraction == common_doc()
    assert [p.line for p in result.parts] == [None] and result.parts[0].model == "base"
    assert result.flags == (FLAG_PACKAGE_FALLBACK, "package:map_flag") and result.needs_review


def test_fallback_reports_the_adapter_the_routing_chose_and_raises_a_failure():
    result = read(FakeExtract(route_adapter="policy-v4"), mode="fallback")
    assert result.parts[0].model == "adapter"
    with pytest.raises(RuntimeError, match="window failed"):
        read(FakeExtract(fail={None}), mode="fallback")


def test_parts_is_one_read_per_line_with_no_hint_and_no_common_read():
    fake = FakeExtract()
    result = read(fake, mode="parts", part_model="base")
    # No hint: "" is "deliberately none", so the window read adds no line_named hint either (R2 L4).
    assert [(r.known_lob, r.read_pages, r.hint) for r in fake.requests] == [
        ("gl", (1, 3, 4), ""), ("property", (1, 5, 6), "")]
    assert [p.line for p in result.parts] == ["gl", "property"]
    assert result.extraction["named_insured"]["primary_name"]["raw"] == "Main Street Bakery LLC"


def test_parts_follows_the_part_model():
    fake = FakeExtract()
    read(fake, mode="parts", part_model="both")
    assert [(r.known_lob, r.adapter_override) for r in fake.requests] == [
        ("gl", NO_ADAPTER), ("gl", ADAPTER), ("property", NO_ADAPTER), ("property", ADAPTER)]


# --------------------------------------------------------------------------
# settings and the no-schema line hint
# --------------------------------------------------------------------------


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("FIDEON_PACKAGE_READ", raising=False)
    monkeypatch.delenv("FIDEON_PACKAGE_PART_MODEL", raising=False)
    assert package_settings() == PackageSettings(read="hinted", part_model="both")
    monkeypatch.setenv("FIDEON_PACKAGE_READ", "")
    assert package_settings().read == "hinted"


@pytest.mark.parametrize("read_mode", ["hinted", "fallback", "parts", " Parts "])
@pytest.mark.parametrize("part_model", ["base", "adapter", "both", "BOTH"])
def test_settings_read_from_the_environment(monkeypatch, read_mode, part_model):
    monkeypatch.setenv("FIDEON_PACKAGE_READ", read_mode)
    monkeypatch.setenv("FIDEON_PACKAGE_PART_MODEL", part_model)
    assert package_settings() == PackageSettings(read=read_mode.strip().lower(), part_model=part_model.lower())


@pytest.mark.parametrize(("name", "value"), [("FIDEON_PACKAGE_READ", "hinted_v2"),
                                             ("FIDEON_PACKAGE_READ", "whole"),
                                             ("FIDEON_PACKAGE_PART_MODEL", "lora"),
                                             ("FIDEON_PACKAGE_PART_MODEL", "base,adapter")])
def test_unknown_settings_are_refused(monkeypatch, name, value):
    monkeypatch.delenv("FIDEON_PACKAGE_READ", raising=False)
    monkeypatch.delenv("FIDEON_PACKAGE_PART_MODEL", raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(PackageSettingsError, match=name):
        package_settings()


def test_settings_refuse_an_unknown_mode_when_built_directly():
    with pytest.raises(PackageSettingsError):
        PackageSettings(read="hinted", part_model="large")


@pytest.mark.parametrize(("lob", "line"), [("mobile_homeowners", "mobile_homeowners"),
                                           ("cpl", "comprehensive_personal_liability"),
                                           ("comprehensive_personal_liability", "comprehensive_personal_liability"),
                                           ("life", "life"), ("other", "other"), (["life"], "life")])
def test_line_named_hint_for_a_line_with_no_schema(lob, line):
    hint = line_named_hint(lob)
    assert hint == render_hint("line_named", line=line)
    assert f"({line})" in hint


@pytest.mark.parametrize("lob", ["gl", "commercial_package", "property", None, ["gl", "property"],
                                 ["life", "other"], "not_a_line"])
def test_no_line_named_hint_otherwise(lob):
    assert line_named_hint(lob) is None
