"""The line decision wired into every place extraction runs (decision 2026-12-03): the Azure API and worker,
the testing extraction server, the RunPod handler, and serving.pipeline.resolve_lob.

The detectors and the package read are fakes installed as their modules (``text_detector``,
``model_detector``, ``package_map``, ``package_reads``), so the real decision chain runs on them: no OCR, no
model, no GPU.
"""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from serving.lob_detection.decide import DetectionSettings
from serving.lob_detection.types import DetectorResult, Evidence, LineFinding, LobDecision
from serving.package.types import PackageMap, PackageRead, PartResult

PERSONAL_AUTO = "Personal Auto Policy Declarations"


def sure(source, line, pages=(1,), confidence=0.95):
    finding = LineFinding(line, confidence, evidence=(Evidence(line, pages[0], f"quote for {line}", source),),
                          pages=tuple(pages))
    return DetectorResult(source=source, findings=(finding,), line=line, confidence=confidence, pages_read=pages)


def package(source, lines):
    findings = tuple(LineFinding(line, 0.9, evidence=(Evidence(line, 1, line, source),)) for line in lines)
    return DetectorResult(source=source, findings=findings, package=True, confidence=0.9)


class Detectors:
    """The fake text and model detectors, installed as their modules.

    The text detector reads ``page_texts`` page by page, in order, and is sure at the first page printing a
    rule's text - so only the pages it needed are read. The model detector answers ``model_answer`` and
    records the model it was asked with."""

    def __init__(self, monkeypatch, *, rules=((PERSONAL_AUTO, "personal_auto"),), model_answer=None,
                 text_answer=None):
        self.rules = list(rules)
        self.model_answer = model_answer or DetectorResult(source="model")
        self.text_answer = text_answer
        self.text_pages: list[int] = []
        self.model_calls: list[dict] = []
        text = ModuleType("serving.lob_detection.text_detector")
        text.detect_from_text = self.detect_from_text
        model = ModuleType("serving.lob_detection.model_detector")
        model.detect_with_model = self.detect_with_model
        monkeypatch.setitem(sys.modules, text.__name__, text)
        monkeypatch.setitem(sys.modules, model.__name__, model)

    def detect_from_text(self, page_texts, *, stop_when_sure=True, max_pages=None):
        if self.text_answer is not None:
            return self.text_answer
        for page in page_texts:
            self.text_pages.append(page)
            for needle, line in self.rules:
                if needle in page_texts[page]:
                    return sure("text", line, (page,))
        return DetectorResult(source="text", pages_read=tuple(self.text_pages))

    def detect_with_model(self, model, generate, **kwargs):
        self.model_calls.append({"model": model, **kwargs})
        return self.model_answer


class PackageHooks:
    """The fake package map and package read, installed as their modules."""

    def __init__(self, monkeypatch):
        self.calls: dict[str, dict] = {}
        maps = ModuleType("serving.package.package_map")
        maps.build_package_map = self.build_package_map
        maps.confirm_lines = self.confirm_lines
        reads = ModuleType("serving.package.package_reads")
        reads.read_package = self.read_package
        reads.line_named_hint = lambda lob: f"This is a {lob} policy." if lob == "life" else None
        # The real settings (the Azure worker reads the part model from them before the read).
        from serving.package.package_reads import package_settings

        reads.package_settings = package_settings
        monkeypatch.setitem(sys.modules, maps.__name__, maps)
        monkeypatch.setitem(sys.modules, reads.__name__, reads)

    def build_package_map(self, texts, *, page_count, lines_hint=()):
        self.calls["map"] = {"texts": dict(texts), "page_count": page_count, "lines_hint": tuple(lines_hint)}
        return PackageMap(page_count=page_count, lines=tuple(lines_hint),
                          pages_by_line={lines_hint[0]: (2,), lines_hint[1]: (3,)}, common_pages=(1,),
                          declarations_page=1)

    def confirm_lines(self, package_map, *, model, generate, image_paths, page_texts, adapter=None):
        self.calls["confirm"] = {"model": model, "pages": len(image_paths)}
        return package_map

    def read_package(self, **kwargs):
        self.calls["read"] = kwargs
        part = PartResult(line=kwargs["package_map"].lines[0], schema_key="gl", pages=(1, 2),
                          extraction={"policy": {}}, model="base")
        return PackageRead(extraction={"policy": {"policy_number": {"raw": "PK-1"}}},
                           package_map=kwargs["package_map"], parts=(part,), flags=("route:package_fallback",))


def use_settings(monkeypatch, **values):
    """``routing.lob_detection`` as these settings, wherever it is read."""
    settings = DetectionSettings(**values)
    monkeypatch.setattr("serving.lob_detection.decide.detection_settings", lambda config=None: settings)
    return settings


# --------------------------------------------------------------------------
# serving.pipeline
# --------------------------------------------------------------------------


def test_resolve_lob_reads_the_requests_text_and_the_caller_line_is_unchanged(monkeypatch):
    from serving.pipeline import ExtractionRequest, request_for_decision, resolve_lob

    detectors = Detectors(monkeypatch)
    request = ExtractionRequest(source_id="p1", image_paths=["a.png", "b.png"], modality_mode="image_only",
                                printed_texts={1: "x", 2: PERSONAL_AUTO})
    decision = resolve_lob(request, settings=DetectionSettings(mode="on"))
    assert decision.lob == "personal_auto" and detectors.text_pages == [1, 2]
    read = request_for_decision(request, decision)
    assert read.known_lob == "personal_auto" and read.allow_lob_fallback is False and read.hint is None

    caller = ExtractionRequest(source_id="p1", image_paths=["a.png"], page_texts={1: PERSONAL_AUTO}, known_lob="gl")
    kept = request_for_decision(caller, resolve_lob(caller, settings=DetectionSettings(mode="on")))
    assert kept == caller                                                     # the caller's read, untouched


def test_request_for_decision_allows_the_fallback_hints_a_no_schema_line_and_refuses_a_package(monkeypatch):
    from serving.pipeline import ExtractionRequest, PipelineError, request_for_decision

    PackageHooks(monkeypatch)
    request = ExtractionRequest(source_id="p1", image_paths=["a.png"])
    fallback = request_for_decision(request, LobDecision(lob=None, source="fallback", needs_review=True))
    assert fallback.known_lob is None and fallback.allow_lob_fallback is True
    life = request_for_decision(request, LobDecision(lob="life", source="model"))
    assert life.known_lob == "life" and life.hint == "This is a life policy."
    with pytest.raises(PipelineError, match="part by part"):
        request_for_decision(request, LobDecision(lob=["gl", "auto"], source="text", package=True,
                                                  package_lines=("gl", "auto")))


def test_the_serving_thresholds_check_the_detection_settings(monkeypatch):
    from common.config import ConfigError
    from serving import vllm_entrypoint

    monkeypatch.setattr(vllm_entrypoint, "serving_config", lambda: {"routing": {"detect_lob": True}})
    with pytest.raises(ConfigError, match="both on"):
        vllm_entrypoint.serving_thresholds()
    monkeypatch.setattr(vllm_entrypoint, "serving_config",
                        lambda: {"routing": {"detect_lob": True, "lob_detection": {"mode": "off"}}})
    assert vllm_entrypoint.serving_thresholds()["detect_lob"] is True


# --------------------------------------------------------------------------
# The RunPod handler
# --------------------------------------------------------------------------


def _handler_state():
    from serving.vllm_entrypoint import EndpointState

    return EndpointState(model_version="v3", ready=True, calibration=object(), model=SimpleNamespace(tag="base"))


def _capture_extract(monkeypatch):
    from serving import vllm_entrypoint
    from serving.pipeline import ExtractionResult

    seen = {}

    def fake_extract(request, model, classifier, calibration, **kwargs):
        seen["request"] = request
        return ExtractionResult(source_id=request.source_id, doc_type="policy", model_version="v3",
                                mode=request.modality_mode, schema_valid=True, overall_confidence=0.9)

    monkeypatch.setattr(vllm_entrypoint, "extract", fake_extract)
    return seen


PAYLOAD = {"source_id": "p1", "doc_type": "policy", "image_paths": ["a.png", "b.png"],
           "page_texts": {"1": "Declarations", "2": PERSONAL_AUTO}}


def test_the_handler_detects_a_policys_line_and_holds_it_in_shadow(monkeypatch):
    from serving.vllm_entrypoint import handler

    use_settings(monkeypatch, mode="shadow")
    detectors = Detectors(monkeypatch, model_answer=sure("model", "personal_auto"))
    seen = _capture_extract(monkeypatch)
    response = handler({"input": PAYLOAD}, _handler_state())
    assert seen["request"].known_lob == "personal_auto"
    output = response["output"]
    assert output["line_of_business"]["source"] == "text" and output["route"]["lob_source"] == "text"
    assert "lob:detected_text" in output["review_flags"]                        # shadow: held
    assert output["route"]["lob_detection"]["shadow"] is True
    assert detectors.model_calls[0]["model"].tag == "base" and detectors.model_calls[0]["adapter"] is None


def test_the_handler_with_detection_off_or_no_policy_type_reads_as_before(monkeypatch):
    from serving.vllm_entrypoint import handler

    detectors = Detectors(monkeypatch)
    seen = _capture_extract(monkeypatch)
    use_settings(monkeypatch, mode="off")
    handler({"input": {**PAYLOAD, "allow_lob_fallback": True}}, _handler_state())
    assert seen["request"].known_lob is None and detectors.text_pages == []
    use_settings(monkeypatch, mode="on")
    handler({"input": {key: value for key, value in PAYLOAD.items() if key != "doc_type"}}, _handler_state())
    assert seen["request"].known_lob is None and detectors.text_pages == []     # the type is the classifier's


def test_the_handler_reads_a_package_part_by_part(monkeypatch):
    from serving.vllm_entrypoint import handler

    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, text_answer=package("text", ["boppr", "bopgl"]))
    hooks = PackageHooks(monkeypatch)
    seen = _capture_extract(monkeypatch)
    response = handler({"input": PAYLOAD}, _handler_state())
    assert "request" not in seen                                               # no single read
    output = response["output"]
    assert output["needs_review"] is True and output["package"]["map"]["lines"] == ["boppr", "bopgl"]
    assert output["extraction"]["policy"]["policy_number"]["raw"] == "PK-1"
    assert hooks.calls["read"]["page_texts"] == {1: "Declarations", 2: PERSONAL_AUTO}


# --------------------------------------------------------------------------
# The Azure API and worker
# --------------------------------------------------------------------------


@pytest.fixture
def azure(tmp_path):
    pytest.importorskip("fastapi", reason="the [service] extra is not installed")
    pytest.importorskip("httpx", reason="the [service] extra is not installed")
    from tests import test_azure_service as az

    return az, tmp_path


def _submit_without_lob(service, az):
    answer = service.client.post("/v1/extractions", content=az.PDF,
                                 headers={"Authorization": f"Bearer {az.KEY}", "Content-Type": "application/pdf"})
    return answer


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_the_api_takes_a_policy_with_no_line_when_detection_is_on(azure, monkeypatch, mode):
    az, tmp_path = azure
    use_settings(monkeypatch, mode=mode)
    service = az.Service(tmp_path)
    answer = _submit_without_lob(service, az)
    assert answer.status_code == 202, answer.text
    assert service.status(answer.json()["job_id"])["lob"] is None
    refused = service.client.post("/v1/extractions", params={"lob": "underwater_basket_weaving"}, content=az.PDF,
                                  headers={"Authorization": f"Bearer {az.KEY}", "Content-Type": "application/pdf"})
    assert refused.status_code == 400 and "no canonical policy schema" in refused.json()["error"]


def test_the_api_refuses_a_policy_with_no_line_when_detection_is_off(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="off")
    answer = _submit_without_lob(az.Service(tmp_path), az)
    assert answer.status_code == 400 and "lob is required" in answer.json()["error"]


def test_the_worker_detects_reading_text_progressively_and_never_twice(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="shadow", batch_pages=1)
    detectors = Detectors(monkeypatch, model_answer=sure("model", "personal_auto"))
    service = az.Service(tmp_path, base_model=True)
    job_id = _submit_without_lob(service, az).json()["job_id"]
    worker = service.worker()
    assert worker.poll_once()
    view = service.status(job_id)
    assert view["status"] == "fields_ready" and view["lob"] is None
    assert view["lob_detection"]["lob"] == "personal_auto" and view["needs_review"] is True
    assert view["model"] == "policy-v3" and view["route"] == "release"          # the detected line's release
    assert "detect" in view["timings_s"] and view["detect_pages"] == 1
    # Page 1 read for detection, in a run of one; the fields' check on page 1 was answered from it.
    assert service.reader.asked == [[1]] and detectors.text_pages == [1]
    assert detectors.model_calls[0]["model"].tag == "base"                     # the base, no adapter
    fields = service.get(f"/v1/extractions/{job_id}/result").json()
    assert "lob:detected_text" in fields["output"]["review_flags"] and fields["needs_review"] is True
    assert fields["lob_detection"]["source"] == "text"

    assert worker.text_once()
    view = service.status(job_id)
    assert view["status"] == "done", view["error"]
    assert service.reader.asked == [[1], [2, 3]]                               # the rest once, page 1 never again
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    assert final["needs_review"] is True and "lob:detected_text" in final["output"]["review_flags"]
    assert final["output"]["line_of_business"]["source"] == "text"


def test_the_worker_reads_a_policy_nothing_was_found_for_against_the_fallback_held(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, rules=())
    service = az.Service(tmp_path, base_model=True)
    job_id = _submit_without_lob(service, az).json()["job_id"]
    worker = service.worker()
    worker.poll_once()
    worker.text_once()
    view = service.status(job_id)
    assert view["status"] == "done", view["error"]
    assert view["route"] == az.BASE_FALLBACK_ROUTE and view["lob_detection"]["lob"] is None
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    assert "lob:undetected" in final["output"]["review_flags"] and final["needs_review"] is True


def test_the_worker_reads_a_package_part_by_part_and_holds_it(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="on")
    detectors = Detectors(monkeypatch, text_answer=package("text", ["boppr", "bopgl"]))
    hooks = PackageHooks(monkeypatch)
    service = az.Service(tmp_path, base_model=True)
    job_id = _submit_without_lob(service, az).json()["job_id"]
    worker = service.worker()
    worker.poll_once()
    view = service.status(job_id)
    assert view["status"] == "done", view["error"]                            # read whole in phase 1
    assert view["route"] == "package_read" and view["needs_review"] is True
    assert not worker.text_once()                                              # no phase 2
    assert hooks.calls["map"]["page_count"] == 3 and hooks.calls["map"]["lines_hint"] == ("boppr", "bopgl")
    assert hooks.calls["confirm"]["model"].tag == "base" and hooks.calls["read"]["model"].tag == "base"
    assert sorted(hooks.calls["read"]["page_texts"]) == [1, 2, 3]
    # Every page read once: the first run of four covers the three pages; the map read nothing again.
    assert service.reader.asked == [[1, 2, 3]] and detectors.model_calls
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    assert final["final"] is True and final["needs_review"] is True
    assert final["output"]["needs_review"] is True and "lob:package" in final["output"]["review_flags"]
    assert final["output"]["extraction"]["policy"]["policy_number"]["raw"] == "PK-1"


def test_a_package_with_no_base_model_fails_at_once(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, text_answer=package("text", ["boppr", "bopgl"]))
    PackageHooks(monkeypatch)
    service = az.Service(tmp_path)
    job_id = _submit_without_lob(service, az).json()["job_id"]
    service.worker().poll_once()
    view = service.status(job_id)
    assert view["status"] == "failed" and "base model" in view["error"] and view["attempts"] == 1


def test_a_callers_line_is_cross_checked_on_the_full_text_and_flagged_never_overridden(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="on")
    detectors = Detectors(monkeypatch, rules=(("PART B", "homeowners"),))
    service = az.Service(tmp_path)
    job_id = service.submit()["job_id"]                                       # lob=personal_auto
    worker = service.worker()
    worker.poll_once()
    assert service.reader.asked == [[1]] and detectors.text_pages == []        # phase 1 as before
    worker.text_once()
    view = service.status(job_id)
    assert view["status"] == "done" and view["lob"] == "personal_auto" and view["needs_review"] is True
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    assert "lob:caller_disagrees" in final["output"]["review_flags"]
    assert final["lob_detection"]["lob"] == "personal_auto" and final["lob_detection"]["source"] == "caller"
    assert service.reader.asked == [[1], [2, 3]]                               # the check read nothing more


def test_a_job_with_no_line_fails_at_once_when_detection_is_turned_off_after_it_was_taken(azure, monkeypatch):
    az, tmp_path = azure
    use_settings(monkeypatch, mode="shadow")
    service = az.Service(tmp_path)
    job_id = _submit_without_lob(service, az).json()["job_id"]
    use_settings(monkeypatch, mode="off")
    service.worker().poll_once()
    view = service.status(job_id)
    assert view["status"] == "failed" and "detection is off" in view["error"]


# --------------------------------------------------------------------------
# The testing extraction server
# --------------------------------------------------------------------------


@pytest.fixture
def extract_server(tmp_path):
    from tests import test_extract_server as es

    return es, tmp_path


def _service(es, tmp_path, **kwargs):
    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from inference_core.model_runner import EchoBackend, load_model
    from testing.extract_server import ExtractService

    client = BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")
    model = load_model("base", client, backend_impl=EchoBackend(es.ANSWER))
    return ExtractService(model, kwargs.pop("ocr", None) or es.fake_ocr(), tmp_path, start=False, **kwargs)


def test_a_post_with_no_line_is_detected_and_read_as_that_line(extract_server, monkeypatch):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from testing.extract_server import handler_for

    es, tmp_path = extract_server
    use_settings(monkeypatch, mode="shadow")
    detectors = Detectors(monkeypatch, model_answer=sure("model", "personal_auto"))
    service = _service(es, tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(service, "secret-token"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/jobs?name=x.pdf", data=es.PDF,
                                         method="POST", headers={"Authorization": "Bearer secret-token",
                                                                 "Content-Type": "application/pdf"})
        with urllib.request.urlopen(request, timeout=10) as answer:
            posted = json.loads(answer.read())
    finally:
        httpd.shutdown()
    assert answer.status == 202 and posted["lob"] is None
    job = service.job(posted["job"])
    service.run(job)
    assert job.status == "done", job.error
    assert job.summary["read_as"] == "personal_auto" and job.summary["needs_review"] is True
    assert job.summary["lob_detection"]["source"] == "text" and job.view()["lob_detection"]["lob"] == "personal_auto"
    assert job.summary["review_flag_kinds"].get("lob:detected_text") == 1
    assert detectors.model_calls and detectors.model_calls[0]["model"] is service.model


def test_with_the_fallback_asked_for_no_line_is_detected(extract_server, monkeypatch):
    es, tmp_path = extract_server
    use_settings(monkeypatch, mode="on")
    detectors = Detectors(monkeypatch)
    service = _service(es, tmp_path)
    job = service.submit(es.PDF, name="x.pdf", lob="", allow_lob_fallback=True)
    service.run(job)
    assert job.status == "done", job.error
    assert detectors.text_pages == [] and job.detection is None


def test_the_server_refuses_no_line_when_detection_is_off(extract_server, monkeypatch):
    from testing.extract_server import RequestError

    es, tmp_path = extract_server
    use_settings(monkeypatch, mode="off")
    with pytest.raises(RequestError, match="lob is required"):
        _service(es, tmp_path).submit(es.PDF, name="x.pdf", lob="")


def test_a_fields_first_job_with_no_line_reads_its_text_once(extract_server, monkeypatch):
    es, tmp_path = extract_server
    use_settings(monkeypatch, mode="on", batch_pages=1)
    detectors = Detectors(monkeypatch)
    reader = es._FieldsFirstReader()
    service = _service(es, tmp_path, ocr=reader, default_mode="fields_first", lob_model=None)
    job = service.submit(es.PDF, name="x.pdf", lob="")
    service.run(job)
    assert job.status == "fields_ready", job.error
    assert job.summary["read_as"] == "personal_auto" and detectors.text_pages == [1]
    assert reader.asked == [[1]]                                              # detection's page 1 checked the fields
    service.add_text(job)
    assert job.status == "done" and job.error is None
    assert reader.asked == [[1], [2, 3]]


def test_a_server_package_is_read_part_by_part(extract_server, monkeypatch):
    es, tmp_path = extract_server
    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, text_answer=package("text", ["gl", "property"]))
    hooks = PackageHooks(monkeypatch)
    service = _service(es, tmp_path)
    job = service.submit(es.PDF, name="x.pdf", lob="")
    service.run(job)
    assert job.status == "done", job.error
    assert job.summary["package_read"] is True and job.summary["needs_review"] is True
    assert hooks.calls["read"]["model"] is service.model and hooks.calls["read"]["modality_mode"] == "ocr_plus_image"
    stored = json.loads(service.full_result_path(job).read_text(encoding="utf-8"))
    assert stored["package"]["map"]["lines"] == ["gl", "property"] and "lob:package" in stored["review_flags"]
