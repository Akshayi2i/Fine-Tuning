"""Fix set C (approved 2026-12-04): what the test Extraction API and the Azure service put in a result.

1. The test server says whether the adapter's training prompt is this code's (``prompt_matches_training``),
   warning at start on a mismatch - never refusing.
2. An image_only job's values are held to MinerU's text (shown to the model: images only).
3. A fields-first job whose caller line the full text disagrees with says so in its summary.
4. A package is filed under the model its merged answer came from, by production's rule.
5. A package's output carries the keys of a single line's output.
6. The Azure result's keys are published in openapi.json.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import pytest

from tests import test_extract_server as es
from tests.test_lob_wiring import Detectors, PackageHooks, _submit_without_lob, package, use_settings

#: The keys of a single line's output (serving.pipeline.ExtractionResult.as_dict), Loss Runs' extra aside.
SINGLE_LINE_KEYS = ["source_id", "doc_type", "model_version", "mode", "schema_valid", "overall_confidence",
                    "line_of_business", "extraction", "fields", "list_fields", "pages_used", "review_flags", "route",
                    "text_coverage"]


def _service(tmp_path, model=None, **kwargs):
    from testing.extract_server import ExtractService

    return ExtractService(model or es._answering("PA-1", 1), kwargs.pop("ocr", None) or es.fake_ocr(), tmp_path,
                          start=False, **kwargs)


# --------------------------------------------------------------------------
# 1. The training prompt's fingerprint
# --------------------------------------------------------------------------


def test_the_prompt_check_is_unknown_without_a_record_and_warns_on_a_mismatch(tmp_path, caplog):
    from common.prompts import prompt_hash
    from testing.extract_server import prompt_matches_training, recorded_prompt_hash

    assert recorded_prompt_hash(None) is None and prompt_matches_training(None) is None
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps({"release_id": "v9", "prompt_hash": prompt_hash()}), encoding="utf-8")
    assert prompt_matches_training(recorded_prompt_hash(bundle)) is True
    bundle.write_text(json.dumps({"release_id": "v9"}), encoding="utf-8")         # a bundle with no hash recorded
    assert recorded_prompt_hash(bundle) is None
    with caplog.at_level(logging.WARNING, logger="testing.extract_server"):
        assert prompt_matches_training("0" * 64) is False
    assert "trained with prompt hash 000000000000" in caplog.text


def test_every_result_says_whether_the_prompt_matches_training(tmp_path):
    from testing.extract_server import slim_result

    for matches in (None, False):
        service = _service(tmp_path / str(matches), prompt_matches=matches)
        job = service.submit(es.PDF, name="a.pdf", lob="personal_auto")
        service.run(job)
        assert job.status == "done", job.error
        assert job.summary["prompt_matches_training"] is matches
        full = json.loads(service.full_result_path(job).read_text(encoding="utf-8"))
        assert slim_result(full)["prompt_matches_training"] is matches
    # Fields first too.
    service = _service(tmp_path / "ff", prompt_matches=True, ocr=es._FieldsFirstReader(),
                       default_mode="fields_first")
    job = service.submit(es.PDF, name="a.pdf", lob="personal_auto")
    service.run(job)
    assert job.summary["prompt_matches_training"] is True


def test_a_release_bundle_with_the_base_model_is_refused_up_front(tmp_path):
    from testing.extract_server import main

    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--release-bundle", str(bundle)])


# --------------------------------------------------------------------------
# 2. image_only: held to the page text, shown none of it
# --------------------------------------------------------------------------


def test_an_image_only_answer_is_held_to_minerus_text(tmp_path):
    # "PA-999" is printed on no page; "PA-1" is printed on page 1.
    invented = _service(tmp_path / "invented", model=es._answering("PA-999", 1))
    job = invented.submit(es.PDF, name="scan.pdf", lob="personal_auto", mode="image_only")
    invented.run(job)
    assert job.status == "done", job.error
    full = json.loads(invented.full_result_path(job).read_text(encoding="utf-8"))
    number = full["extraction"]["policy"]["policy_number"]
    assert number is None or number.get("raw") is None
    assert "policy.policy_number:not_printed_removed" in full["review_flags_all"]
    assert "printed_values:no_page_text" not in full["review_flags_all"]
    # The full-text tier is still not built from text the model never read.
    assert full["text_coverage"] is None

    printed = _service(tmp_path / "printed")
    job = printed.submit(es.PDF, name="scan.pdf", lob="personal_auto", mode="image_only")
    printed.run(job)
    full = json.loads(printed.full_result_path(job).read_text(encoding="utf-8"))
    assert full["extraction"]["policy"]["policy_number"]["raw"] == "PA-1"


def test_image_only_prompts_carry_no_page_text(tmp_path):
    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from inference_core.model_runner import EchoBackend, load_model

    backend = EchoBackend(es.ANSWER)
    model = load_model("base", BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw"),
                       backend_impl=backend)
    service = _service(tmp_path, model=model)
    job = service.submit(es.PDF, name="scan.pdf", lob="personal_auto", mode="image_only")
    service.run(job)
    assert job.status == "done", job.error
    assert backend.calls
    sent = json.dumps([call["messages"] for call in backend.calls])
    for text in es.PAGES:
        assert text.splitlines()[0] not in sent


# --------------------------------------------------------------------------
# 3. Fields first: the caller's line checked on the full text, in the summary
# --------------------------------------------------------------------------


def test_a_fields_first_callers_line_the_text_disagrees_with_is_held_in_the_summary(tmp_path, monkeypatch):
    from testing.extract_server import slim_result

    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, rules=(("PART B", "homeowners"),))
    service = _service(tmp_path, ocr=es._FieldsFirstReader(), default_mode="fields_first")
    job = service.submit(es.PDF, name="a.pdf", lob="personal_auto")
    service.run(job)
    assert job.status == "fields_ready", job.error
    assert "needs_review" not in job.summary                     # the caller's line, read as sent
    service.add_text(job)
    assert job.status == "done" and job.error is None
    assert job.summary["needs_review"] is True and job.summary["read_as"] == "personal_auto"
    assert job.summary["lob_detection"]["source"] == "caller"
    assert "lob:caller_disagrees" in job.summary["lob_detection"]["flags"]
    slim = slim_result(json.loads(service.full_result_path(job).read_text(encoding="utf-8")))
    assert slim["needs_review"] is True and slim["lob_detection"] == job.detection
    assert "lob:caller_disagrees" in slim["review_flags"]


# --------------------------------------------------------------------------
# 4 and 5. A package: its model label, and its output's keys
# --------------------------------------------------------------------------


@pytest.mark.parametrize("part_model, label", [("", "base"), ("both", "base"), ("base", "base"),
                                               ("adapter", "policy-v9")])
def test_a_package_is_filed_under_the_model_its_answer_came_from(tmp_path, monkeypatch, part_model, label):
    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, text_answer=package("text", ["gl", "property"]))
    hooks = PackageHooks(monkeypatch)
    monkeypatch.setenv("FIDEON_PACKAGE_PART_MODEL", part_model)
    base = es._answering("PA-1", 1)
    adapter = dataclasses.replace(base, tag="policy-v9")            # the server's --adapter model
    service = _service(tmp_path, model=adapter, lob_model=base, package_adapter="policy-v9")
    job = service.submit(es.PDF, name="pkg.pdf", lob="")
    service.run(job)
    assert job.status == "done", job.error
    assert job.summary["model"] == label
    assert hooks.calls["read"]["model"] is base and hooks.calls["read"]["adapter"] == "policy-v9"
    full = json.loads(service.full_result_path(job).read_text(encoding="utf-8"))
    assert full["model"] == full["model_version"] == label
    assert full["mode"] == "ocr_plus_image" and full["source_id"] == job.id


def test_a_package_output_carries_a_single_lines_keys():
    from serving.lob_detection.decide import package_output
    from serving.lob_detection.types import LobDecision
    from serving.package.types import PackageMap, PackageRead, PartResult
    from serving.pipeline import ExtractionResult

    single = ExtractionResult(source_id="d", doc_type="policy", model_version="base", mode="image_only",
                              schema_valid=True, overall_confidence=0.9).as_dict()
    assert list(single) == SINGLE_LINE_KEYS
    pmap = PackageMap(page_count=4, lines=("gl", "property"), pages_by_line={"gl": (2,), "property": (3, 4)},
                      common_pages=(1,), declarations_page=1)
    parts = (PartResult(line=None, schema_key="_fallback", pages=(1,), extraction={}, model="base"),
             PartResult(line="gl", schema_key="gl", pages=(1, 2), extraction={}, model="base"),
             PartResult(line="property", schema_key="property", pages=(1, 3, 4), extraction=None, model="base",
                        error="x"))
    read = PackageRead(extraction={"policy": {}}, package_map=pmap, parts=parts)
    decision = LobDecision(lob=["gl", "property"], source="text", package=True, package_lines=("gl", "property"),
                           flags=("lob:package",), needs_review=True)
    out = package_output(read, decision, source_id="d", model_version="base", mode="image_only")
    assert list(out) == [*SINGLE_LINE_KEYS, "needs_review", "package"]
    assert out["source_id"] == "d" and out["model_version"] == "base" and out["mode"] == "image_only"
    assert out["pages_used"] == [1, 2, 3, 4]
    # Nothing measures these for the merged answer: null, never made up.
    for unmeasured in ("schema_valid", "overall_confidence", "fields", "list_fields", "text_coverage"):
        assert out[unmeasured] is None
    assert out["route"]["package_read"] is True and out["needs_review"] is True
    # The RunPod handler writes its own source_id in front (serving.vllm_entrypoint): not replaced by a None.
    handler = {"source_id": "req-1", **package_output(read, decision)}
    assert handler["source_id"] == "req-1" and set(handler) == set(out)


def test_the_azure_workers_package_output_carries_a_single_lines_keys(tmp_path, monkeypatch):
    pytest.importorskip("fastapi", reason="the [service] extra is not installed")
    pytest.importorskip("httpx", reason="the [service] extra is not installed")
    from tests import test_azure_service as az

    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, text_answer=package("text", ["boppr", "bopgl"]))
    PackageHooks(monkeypatch)
    service = az.Service(tmp_path, base_model=True)
    job_id = _submit_without_lob(service, az).json()["job_id"]
    service.worker().poll_once()
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    output = final["output"]
    assert list(output) == [*SINGLE_LINE_KEYS, "needs_review", "package"]
    assert output["source_id"] == job_id and output["model_version"] == final["model"] == "base"
    assert output["mode"] == "image_only" and output["pages_used"] == [1, 2]


# --------------------------------------------------------------------------
# 6. The Azure result's keys in the contract
# --------------------------------------------------------------------------


def test_every_key_of_an_azure_result_is_published_in_the_contract():
    pytest.importorskip("fastapi", reason="the [service] extra is not installed")
    from azure_service.api import RESULT_SCHEMA
    from azure_service.worker import Worker
    from scripts.export_openapi import CONTRACT

    record = {"job_id": "j", "status": "done", "lob_detection": {"lob": "gl"}, "needs_review": True}
    keys = set(Worker._result(None, record, None, final=True))
    assert keys == set(RESULT_SCHEMA["properties"])
    assert set(RESULT_SCHEMA["required"]) == keys - {"lob_detection", "needs_review"}
    assert set(RESULT_SCHEMA["properties"]["output"]["properties"]) == {*SINGLE_LINE_KEYS, "needs_review", "package"}
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    published = contract["paths"]["/v1/extractions/{job_id}/result"]["get"]["responses"]["200"]
    assert published["content"]["application/json"]["schema"] == RESULT_SCHEMA
    assert all(spec.get("description") for spec in RESULT_SCHEMA["properties"].values())

