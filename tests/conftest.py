"""Fixtures shared across test modules."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest


@pytest.fixture
def no_window_overlap(monkeypatch):
    """Plan windows with no page shared between the windows of a split run.

    For tests of what happens at a window boundary - a fragment left without
    its identifier, a link to a row the window does not hold, two halves of a
    row joined by the merge. The configured overlap (``run_overlap_pages``)
    moves those boundaries; the mechanisms they test do not go away with it.
    """
    import common.schema_sections

    monkeypatch.setattr(common.schema_sections, "run_overlap", lambda lob=None: 0)


@pytest.fixture
def three_page_schedule_windows(monkeypatch):
    """Schedule (``arrays``) windows of three pages, as the window-boundary
    fixtures (``fixtures/schema2/personal_auto_6page.json``) were laid out for.

    The page capacity follows from the schema's size: common model 1.7.0
    (2026-12-02) made personal_auto's schedule window two pages in the standard
    format. What these tests check - a row split at a boundary, a link to a row
    another window holds - does not depend on that number.
    """
    import contracts.window_sizing

    real = contracts.window_sizing.pages_per_extraction_call

    def capacity(doc_type, acord_form=None, lob=None, sections=None, **kwargs):
        return 3 if sections == "arrays" else real(doc_type, acord_form, lob, sections, **kwargs)

    monkeypatch.setattr(contracts.window_sizing, "pages_per_extraction_call", capacity)


@pytest.fixture
def every_noisy_reading(monkeypatch):
    """Read every document in noisy_ocr_image, not the configured share of them
    (``golden_noisy_share``, 0.25 since 2026-12-15), for tests of the reading
    itself on a handful of documents: which of them the share takes is another test."""
    from evaluation import golden_eval

    monkeypatch.setattr(golden_eval, "golden_noisy_share", lambda: 1.0)


@pytest.fixture(autouse=True)
def _no_gate_cache(monkeypatch):
    """The gate keeps its readings on the pod's volume so a stopped run can resume. A test must not leave them
    behind, nor take another test's: the cache tests pass their own (tests/test_gate_reading_cache.py)."""
    monkeypatch.setenv("FIDEON_GATE_CACHE", "0")


@pytest.fixture(autouse=True)
def _no_leave_out_list(request, monkeypatch):
    """The shipped configs/corpus_leave_out.yaml names real cycle-3 copies (2026-12-21), which no test's store holds:
    every corpus plan would refuse them. Tests plan with no list; the list's own tests give theirs, and
    ``@pytest.mark.shipped_leave_out`` reads the shipped file."""
    if request.node.get_closest_marker("shipped_leave_out") is None:
        monkeypatch.setattr("orchestration.pipeline_dag.LEAVE_OUT_CONFIG", "corpus_leave_out.absent-in-tests.yaml")


@pytest.fixture(autouse=True)
def _no_ocr_server_list(monkeypatch):
    """On the pod, `scripts/mineru_server.sh start` writes MINERU_URLS (one server per GPU) to the .env pod_run.sh
    loads, and it outranks MINERU_URL. A test that sets or clears MINERU_URL to mean "this server" or "none" must
    not read the pod's list instead; the tests of the list set it themselves."""
    monkeypatch.delenv("MINERU_URLS", raising=False)


@pytest.fixture(autouse=True)
def _format_profile(request, monkeypatch):
    """``@pytest.mark.format_profile("standard")``: the test runs in that format
    profile instead of the shipped one (configs/shared/format.yaml, ``fast``).

    For tests of the standard format's own windows, prompts and answers, which
    stay as they were for any corpus built in it. Everything else runs in the
    shipped profile, the one production reads.
    """
    marker = request.node.get_closest_marker("format_profile")
    if marker is not None:
        import common.config

        profile = marker.args[0]
        monkeypatch.setattr(common.config, "shared_format_config", lambda: {"profile": profile})


@pytest.fixture(autouse=True)
def _pages_read_per_question(request, monkeypatch):
    """``batch.share_page_reading`` is on in the shipped config since 2026-12-17 (user decision). Its run path
    asks the installed ms-swift how rows are dealt to the GPUs (training.row_order.swift_dealing), and the
    laptop has no ms-swift. So tests run with it off, as before that date; the shared-reading tests set it
    themselves (tests/test_shared_pages.py), and ``@pytest.mark.shipped_page_reading`` reads it as shipped."""
    shipped_pages = request.node.get_closest_marker("shipped_page_reading") is not None
    shipped_test = request.node.get_closest_marker("shipped_test_reading") is not None
    shipped_engines = request.node.get_closest_marker("shipped_engine_slots") is not None
    if shipped_pages and shipped_test and shipped_engines:
        return
    import common.config

    real = common.config._profiled_training_config

    def per_question(name, profile):
        cfg = copy.deepcopy(real(name, profile))
        if not shipped_pages and isinstance(cfg.get("batch"), dict) and "share_page_reading" in cfg["batch"]:
            cfg["batch"]["share_page_reading"] = False
        # Time change 13, part only (2026-12-18): the shipped golden eval reads ocr_plus_image on a quarter of
        # the test (golden_ocr_share 0.25). The gate's tests were written for every mode read on every document
        # and the repeat made, and test what they test under that; the shipped reading is
        # ``@pytest.mark.shipped_test_reading`` (tests/test_golden_modes.py).
        evaluation = cfg.get("evaluation")
        if not shipped_test and isinstance(evaluation, dict):
            evaluation.pop("golden_modes", None)
            evaluation.pop("golden_ocr_share", None)
            evaluation["run_to_run_check"] = True
        # Time change 11 (2026-12-18): the shipped readings after training run 3 engines a GPU. The tests of
        # the parallel readings count one a GPU, as they were written; the shipped setting is
        # ``@pytest.mark.shipped_engine_slots`` (tests/test_engine_slots.py).
        if not shipped_engines and isinstance(evaluation, dict):
            evaluation.pop("engines_per_gpu", None)
        return cfg

    monkeypatch.setattr(common.config, "_profiled_training_config", per_question)


@pytest.fixture
def mineru_40_pin(monkeypatch):
    """The OCR pin as it stood until 2026-12-02 (MinerU 4.0.12, tier basic), for the tests whose fake
    MinerU servers speak the 4.0 Tasks API. The shipped pin (4.2.3 standard) speaks 4.1's
    (tests/test_mineru_tasks_41.py); every caller reads the pin when called, so patching the function is enough."""
    import common.config

    monkeypatch.setattr(common.config, "served_mineru", lambda: {"version": "4.0.12", "tier": "basic"})


def _clear_schema_caches() -> None:
    import common.canonical
    import common.model_view
    import common.prompts
    import common.schemas

    for module in (common.schemas, common.model_view, common.prompts, common.canonical):
        for value in vars(module).values():
            if callable(getattr(value, "cache_clear", None)):
                value.cache_clear()


@pytest.fixture
def commercial_package_own_schema(monkeypatch):
    """commercial_package read against the older self-contained commercial_package.json (1.6.0, kept at
    tests/fixtures/schemas), for the tests whose fixtures exercise that file's nested per-location schedule.
    Since 2026-12-10 the shipped commercial_package.json is the _fallback.json envelope plus the common-model
    blocks (decision Akshay). The key is the same, so every schema cache is cleared before and after."""
    import common.schemas

    sources = dict(common.schemas._sources())
    old = Path(__file__).resolve().parent / "fixtures" / "schemas" / "commercial_package_1.6.0.json"
    sources["policy:commercial_package"] = common.schemas._canonical_source(old)
    _clear_schema_caches()
    monkeypatch.setattr(common.schemas, "_sources", lambda: sources)
    yield
    monkeypatch.undo()
    _clear_schema_caches()
