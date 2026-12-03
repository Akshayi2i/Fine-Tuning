"""Fixtures shared across test modules."""

from __future__ import annotations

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


@pytest.fixture(autouse=True)
def _no_gate_cache(monkeypatch):
    """The gate keeps its readings on the pod's volume so a stopped run can resume. A test must not leave them
    behind, nor take another test's: the cache tests pass their own (tests/test_gate_reading_cache.py)."""
    monkeypatch.setenv("FIDEON_GATE_CACHE", "0")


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


@pytest.fixture
def mineru_40_pin(monkeypatch):
    """The OCR pin as it stood until 2026-12-02 (MinerU 4.0.12, tier basic), for the tests whose fake
    MinerU servers speak the 4.0 Tasks API. The shipped pin (4.2.3 standard) speaks 4.1's
    (tests/test_mineru_tasks_41.py); every caller reads the pin when called, so patching the function is enough."""
    import common.config

    monkeypatch.setattr(common.config, "served_mineru", lambda: {"version": "4.0.12", "tier": "basic"})


@pytest.fixture
def commercial_package_own_schema(monkeypatch):
    """commercial_package read against its own file (commercial_package.json, the older self-contained shape),
    as before 2026-12-03, for the tests whose fixtures exercise that file's nested per-location schedule.
    Since then configs/shared/fallback_lines.yaml reads it against _fallback.json; every other line on that
    list stays there. The schema caches are keyed by the schema chosen, so nothing stale carries over."""
    import common.lob

    lines, spellings = common.lob._fallback_config()
    monkeypatch.setattr(common.lob, "_fallback_config",
                        lambda: (lines - {"commercial_package"},
                                 {k: v for k, v in spellings.items() if v != "commercial_package"}))
