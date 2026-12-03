"""Measure line-of-business detection before it routes production policies.

**The detection chain** (decision 2026-12-03, Documentation/LOB_DETECTION_AND_PACKAGE_READ.md):
:func:`measure_detection_chain` reads each frozen policy as serving reads a policy sent with no line -
``serving.lob_detection.decide.decide_lob`` with BOTH detectors (the text detector over the page text,
the model detector with the base model, or an adapter to try), at the configured thresholds, decided in
mode ``on`` so the decisions that would go straight through can be seen (``shadow`` holds every one) -
builds the package map for a package, and scores it with :mod:`evaluation.lob_detection_measure`
against the switch-on bar (D4: at most 1% wrong lines among sure decisions, a per-line floor, scans and
held-out carriers held apart, real documents only). ``routing.lob_detection.mode`` stays ``shadow``
until this passes. ``scripts/measure_lob_detection.py`` runs it on the GPU.

**The older classifier detection** (``routing.detect_lob``: the zero-shot classifier's line, which
still works with ``lob_detection.mode: off``) is measured by :func:`measure_lob_detection`, kept as it
was:

A policy that reaches L3 with no line can have its line read by the classifier
(``serving.pipeline._resolve_lob``), and routing then trusts that reading: at or
above the line threshold it goes to the line's adapter and schema with no flag.
Nothing measured how often the reading is right - the golden eval always sends
the known line, and the gate's ``lob_detection_accuracy`` scores another field -
so detection ships off (``routing.detect_lob``) until this has been run.

Each frozen policy with one known line is read as serving would read it with no
line and no L1/L2 hint, and resolved by serving's own :func:`_resolve_lob` at
serving's own thresholds, so the numbers are the routing's, not a copy of it.
The classifier is asked once per document; the threshold sweep replays its
answer. Reported: the per-line report against
:data:`~evaluation.metrics.lob_detection.DETECTION_FLOOR`, the confidently-wrong
rate (a wrong line at or above the line threshold: routed with no flag, the
error nobody reviews), how many documents took each routing source, the same
over scanned and native documents and held-out and seen carriers, and a sweep
of both thresholds to fit them from.
"""

from __future__ import annotations

import copy
import inspect
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from evaluation.metrics.lob_detection import DETECTION_FLOOR, PER_LINE_MIN_SUPPORT, score_lob_detection

#: The thresholds the sweep tries. An uncertain threshold above the line
#: threshold is skipped: no reading could then be uncertain.
SWEEP_LINE_THRESHOLDS: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 0.99)
SWEEP_UNCERTAIN_THRESHOLDS: tuple[float, ...] = (0.40, 0.50, 0.60, 0.70)


@dataclass
class DetectionCase:
    """One policy whose line is known, as serving would receive it without one."""

    source_id: str
    #: The line the policy is, as a registered line name.
    lob: str
    #: The request serving would get - its ``known_lob`` and ``lob_hypothesis``
    #: are withheld whatever this carries.
    request: Any
    #: None when the metadata does not say, so the slice is not reported.
    is_scanned: bool | None = None
    held_out_carrier: bool | None = None


class _ReadOnce:
    """The classifier, asked once per document; its answer - or its failure - replayed.

    The sweep resolves the same reading at many thresholds, and a second
    generation would be another sample, not the same reading.
    """

    def __init__(self, classifier: Any) -> None:
        self._classifier = classifier
        # _resolve_lob asks whether a classifier reads lines at all.
        self.reads_lob = getattr(classifier, "reads_lob", False)
        self.answer: Any = None
        self.failed = False

    def classify(self, image_paths: list[str], ocr_text: str | None) -> Any:
        if self.answer is None:
            try:
                self.answer = self._classifier.classify(image_paths, ocr_text)
            except Exception as exc:  # noqa: BLE001 - replayed, and _resolve_lob handles it
                self.answer, self.failed = exc, True
        if self.failed:
            raise self.answer
        # A copy: the hint reconciliation writes into the classification.
        return copy.deepcopy(self.answer)


def serving_lob_thresholds() -> tuple[float, float]:
    """``(line threshold, uncertain threshold)`` as the endpoint would serve them:

    configs/inference/vllm_serving.yaml, else :func:`serving.pipeline.extract`'s
    own defaults."""
    from serving.pipeline import extract
    from serving.vllm_entrypoint import serving_thresholds

    defaults = inspect.signature(extract).parameters
    tuning = serving_thresholds()
    return (
        tuning.get("lob_confidence_threshold", defaults["lob_confidence_threshold"].default),
        tuning.get("lob_uncertain_threshold", defaults["lob_uncertain_threshold"].default),
    )


def detection_cases(
    documents: Iterable[Any], local_images: Mapping[str, str], *,
    mode: str = "ocr_plus_image", seed: int = 42,
) -> list[DetectionCase]:
    """The frozen policies with one known line, as requests in ``mode``.

    Built as :func:`evaluation.golden_eval.evaluate` builds its requests - the
    same pages, no text for ``image_only`` - with the type sent and the line
    not. ``noisy_ocr_image`` corrupts only the pages the classifier reads, as
    the classify rows it is trained on do (build_jsonl.classify_rows, the same
    seed): the document's budget spread over a long policy would rarely touch
    its opening pages, and the noisy measurement would read clean text. A
    package naming several lines, and a line no longer registered, have no one
    right answer and are left out.
    """
    from data_pipeline.dataset_builder.noisy_ocr_augment import corrupt_ocr_pages
    from serving.doc_type_classifier import CLASSIFIER_PAGES, known_line
    from serving.pipeline import ExtractionRequest

    cases = []
    for doc in documents:
        line = known_line(doc.lob) if doc.doc_type == "policy" and isinstance(doc.lob, str) else None
        if line is None:
            continue
        texts = dict(doc.page_texts)
        if mode == "noisy_ocr_image":
            opening = sorted(texts)[:CLASSIFIER_PAGES]
            corrupted, _details = corrupt_ocr_pages(
                [texts[p] for p in opening], f"{doc.source_id}#classify", seed=seed)
            texts.update(zip(opening, corrupted, strict=True))
        request = ExtractionRequest(
            source_id=doc.source_id,
            image_paths=[local_images[key] for key in doc.image_keys],
            page_texts={} if mode == "image_only" else texts,
            modality_mode=mode,
            known_doc_type="policy",
        )
        cases.append(DetectionCase(doc.source_id, line, request, is_scanned=doc.is_scanned,
                                   held_out_carrier=doc.held_out_carrier))
    return cases


def _resolve(case: DetectionCase, reader: _ReadOnce, line_threshold: float, uncertain_threshold: float) -> Any:
    """Serving's own resolution of ``case`` with no line and no hint."""
    from serving.adapter_router import Route
    from serving.pipeline import _resolve_lob

    # No classification on the route: _resolve_lob reads the line itself, under
    # its own failure handling, as for a caller that named the type alone.
    route_ = Route(doc_type="policy", acord_form=None, adapter=None,
                   schema_doc_type="policy", schema_acord_form=None)
    request = replace(case.request, known_lob=None, lob_hypothesis=None)
    return _resolve_lob(request, reader, route_, detect=True,
                        line_threshold=line_threshold, uncertain_threshold=uncertain_threshold)


def _summary(resolved: Sequence[tuple[DetectionCase, Any]], *, floor: float, min_support: int) -> dict[str, Any]:
    """The report over ``resolved``: per line, against the floor, and how it routed."""
    report = score_lob_detection(
        (case.lob, resolution.lob if isinstance(resolution.lob, str) else None)
        for case, resolution in resolved
    )
    # Routed with no flag to another line's adapter and schema: nobody reviews it.
    confidently_wrong = sum(1 for case, resolution in resolved
                            if resolution.source == "detected" and resolution.lob != case.lob)
    scored = report.scored
    return {
        "documents": scored,
        "overall": None if report.overall is None else round(report.overall, 4),
        "by_line": report.by_line(),
        "below_floor": report.below_floor(floor, min_support=min_support),
        "confidently_wrong": confidently_wrong,
        "confidently_wrong_rate": round(confidently_wrong / scored, 4) if scored else None,
        "sources": dict(sorted(Counter(str(r.source) for _c, r in resolved).items())),
        "confusion": [[expected, got, n] for (expected, got), n
                      in sorted(report.confusion.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))],
    }


def _slices(resolved: Sequence[tuple[DetectionCase, Any]], **kwargs: Any) -> dict[str, Any]:
    """The report over scanned and native documents, and held-out and seen
    carriers, for whichever of the two the metadata records."""
    out: dict[str, Any] = {}
    for attribute, yes, no in (("is_scanned", "scanned", "native"),
                               ("held_out_carrier", "held_out_carrier", "seen_carrier")):
        for name, wanted in ((yes, True), (no, False)):
            subset = [(c, r) for c, r in resolved if getattr(c, attribute) is wanted]
            if subset:
                out[name] = _summary(subset, **kwargs)
    return out


def measure_lob_detection(
    cases: Iterable[DetectionCase],
    classifier: Any,
    *,
    line_threshold: float,
    uncertain_threshold: float,
    floor: float = DETECTION_FLOOR,
    min_support: int = PER_LINE_MIN_SUPPORT,
    line_thresholds: Sequence[float] = SWEEP_LINE_THRESHOLDS,
    uncertain_thresholds: Sequence[float] = SWEEP_UNCERTAIN_THRESHOLDS,
) -> dict[str, Any]:
    """How the line ``classifier`` reads would have routed each of ``cases``.

    ``clears_floor`` is the answer to "can detection be switched on at these
    thresholds": overall accuracy at the floor or above, and no line with
    enough documents below it. A failed read counts as a wrong one, as it
    routes to the fallback at serving.
    """
    from serving.doc_type_classifier import StaticClassifier

    if classifier is None or isinstance(classifier, StaticClassifier):
        raise ValueError("line detection needs a classifier that reads lines; this one never does")

    readers = [(case, _ReadOnce(classifier)) for case in cases]
    kwargs = {"floor": floor, "min_support": min_support}
    resolved = [(case, _resolve(case, reader, line_threshold, uncertain_threshold)) for case, reader in readers]
    body = _summary(resolved, **kwargs)
    body.update({
        "line_threshold": line_threshold,
        "uncertain_threshold": uncertain_threshold,
        "floor": floor,
        "min_support": min_support,
        "clears_floor": body["overall"] is not None and body["overall"] >= floor and not body["below_floor"],
        "read_failures": sum(1 for _case, reader in readers if reader.failed),
        "slices": _slices(resolved, **kwargs),
    })

    sweep = []
    for line_at in line_thresholds:
        for uncertain_at in uncertain_thresholds:
            if uncertain_at > line_at:
                continue
            routed = [(case, _resolve(case, reader, line_at, uncertain_at)) for case, reader in readers]
            summary = _summary(routed, **kwargs)
            total = summary["documents"] or 1
            sources = summary["sources"]
            sweep.append({
                "line_threshold": line_at, "uncertain_threshold": uncertain_at,
                "accuracy": summary["overall"],
                "confidently_wrong_rate": summary["confidently_wrong_rate"],
                "detected_share": round(sources.get("detected", 0) / total, 4),
                "uncertain_share": round(sources.get("detected_uncertain", 0) / total, 4),
                "undetected_share": round(sources.get("undetected", 0) / total, 4),
            })
    body["sweep"] = sweep
    return body


# --------------------------------------------------------------------------
# The detection chain (decision 2026-12-03)
# --------------------------------------------------------------------------

#: What the chain measurement says it measured (the report's ``scope``).
CHAIN_SCOPE = ("the detection chain (decide_lob: text detector + model detector) over the frozen golden eval "
               "set, each policy's line withheld, decided in mode on")


@dataclass
class ChainCase:
    """One frozen policy as the detection chain receives it: no line, its pages, and what it is."""

    source_id: str
    #: Its line, or its part lines for a package (``commercial_package``: a package of unknown parts).
    expected_lob: Any
    page_texts: dict[int, str]
    image_paths: list[str]
    package_expected: bool = False
    #: A package's page map (``parts.json`` shape) when its label metadata holds one.
    parts_expected: dict[str, Any] | None = None
    is_scanned: bool | None = None
    carrier: str | None = None
    held_out_carrier: bool | None = None
    synthetic: bool = False


def chain_cases(
    documents: Iterable[Any], local_images: Mapping[str, str], *, mode: str = "ocr_plus_image", seed: int = 42,
    package_maps: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[ChainCase]:
    """The frozen policies with a known line or package, read as :func:`evaluation.golden_eval.evaluate`
    reads them: the same pages, no text for ``image_only``, every page corrupted for ``noisy_ocr_image``
    (the same call and seed). ``package_maps``: ``{source_id: parts map}`` from the label metadata (the
    frozen metadata does not carry it)."""
    from common.lob import lob_lines
    from data_pipeline.dataset_builder.noisy_ocr_augment import corrupt_ocr_pages
    from serving.lob_detection.decide import COMMERCIAL_PACKAGE

    cases = []
    for doc in documents:
        if doc.doc_type != "policy":
            continue
        lines = lob_lines(doc.lob)
        if not lines:
            continue
        parts = (package_maps or {}).get(doc.source_id)
        texts = dict(doc.page_texts)
        if mode == "noisy_ocr_image":
            corrupted, _details = corrupt_ocr_pages([texts[p] for p in sorted(texts)], doc.source_id, seed=seed)
            texts = dict(zip(sorted(texts), corrupted, strict=True))
        cases.append(ChainCase(
            source_id=doc.source_id, expected_lob=doc.lob,
            page_texts={} if mode == "image_only" else texts,
            image_paths=[local_images[key] for key in doc.image_keys],
            package_expected=bool(parts) or len(lines) >= 2 or lines == {COMMERCIAL_PACKAGE},
            parts_expected=dict(parts) if parts else None, is_scanned=doc.is_scanned, carrier=doc.carrier,
            held_out_carrier=doc.held_out_carrier, synthetic=doc.synthetic))
    return cases


def adapter_model_detect(adapter: str | None) -> Any:
    """The model detector reading with ``adapter`` (a LoRA the loaded model can serve) instead of the base
    model ``decide_lob`` asks for; None: the chain's own detector (the base, ``NO_ADAPTER``)."""
    if not adapter:
        return None
    from serving.lob_detection.model_detector import detect_with_model

    def detect(model: Any, generate: Any, **kwargs: Any) -> Any:
        return detect_with_model(model, generate, **{**kwargs, "adapter": adapter})

    return detect


def measure_detection_chain(
    cases: Iterable[ChainCase],
    *,
    model: Any,
    generate: Any,
    settings: Any = None,
    adapter: str | None = None,
    held_out_carriers: Iterable[str] | None = None,
    bar: Any = None,
    text_detect: Any = None,
    model_detect: Any = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Each case decided by the chain with no line, scored against D4
    (:func:`evaluation.lob_detection_measure.build_report`).

    ``settings``: the configured ``routing.lob_detection`` (its thresholds), decided in mode ``on``.
    ``adapter``: the model detector reads with this LoRA instead of the base. ``text_detect`` /
    ``model_detect``: the detectors (tests); ``progress(i, n, source_id, status)`` is told each result.
    A package decided, or expected, has its package map built (``build_package_map``, the decision's
    lines as the hint) and scored against its ``parts.json`` when known.
    """
    from evaluation.lob_detection_measure import DetectionRecord, build_report, expected_of, outcome_of
    from serving.lob_detection.decide import decide_lob, detection_settings
    from serving.package.package_map import build_package_map

    if model is None:
        raise ValueError("the chain measurement needs the base model for the model detector")
    configured = settings or detection_settings()
    on = replace(configured, mode="on")
    detect = model_detect or adapter_model_detect(adapter)
    cases = list(cases)
    records = []
    for i, case in enumerate(cases, start=1):
        page_count = len(case.image_paths)
        record = DetectionRecord(
            source_id=case.source_id, expected_lob=case.expected_lob, package_expected=case.package_expected,
            parts_expected=case.parts_expected, scanned=case.is_scanned, carrier=case.carrier,
            held_out_carrier=case.held_out_carrier, synthetic=case.synthetic, page_count=page_count or None,
            no_text_pages=tuple(p for p in range(1, page_count + 1) if not (case.page_texts.get(p) or "").strip()))
        try:
            record.decision = decide_lob(None, page_texts=case.page_texts, image_paths=case.image_paths, model=model,
                                         generate=generate, settings=on, text_detect=text_detect,
                                         model_detect=detect)
        except Exception as exc:  # noqa: BLE001 - counted (and it fails the bar); the rest are measured
            record.error = type(exc).__name__
        decision = record.decision
        if decision is not None and (decision.package or expected_of(record).package) and page_count:
            try:
                record.package_map = build_package_map(case.page_texts, page_count=page_count,
                                                       lines_hint=list(decision.package_lines))
            except Exception as exc:  # noqa: BLE001 - counted; a map that cannot be built fails the bar
                record.package_map_error = type(exc).__name__
        records.append(record)
        if progress is not None:
            progress(i, len(cases), case.source_id, outcome_of(record).status if not expected_of(record).unscored
                     else "unscored")
    return build_report(
        records, scope=CHAIN_SCOPE, bar=bar, held_out_carriers=held_out_carriers,
        settings={"configured_mode": configured.mode, "measured_mode": "on", "text_sure": configured.text_sure,
                  "model_sure": configured.model_sure, "model_uncertain": configured.model_uncertain,
                  "batch_pages": configured.batch_pages, "max_pages": configured.max_pages,
                  "model_detector_adapter": adapter or "none (base model)"})
