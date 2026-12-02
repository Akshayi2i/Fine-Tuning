"""v4 served at MinerU 4.2.3 standard though trained on 4.0.12 basic (decision 2026-12-02, user: "B, switch now
without the check"): the recorded exception in configs/shared/ocr.yaml lets exactly that release, from exactly that
reading, be served at exactly that pin - and nothing else, and never a training corpus."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from contracts.served_release import ServedAdapterError, assert_ocr_pin, ocr_exception_for

PIN = {"version": "4.2.3", "tier": "standard", "read_every_page_by_ocr": True}
V4 = {"mineru_version": "4.0.12", "mineru_tier": "basic", "read_every_page_by_ocr": True}
EXCEPTIONS = [{"release_id": "v4", "trained_on": {"mineru_version": "4.0.12", "mineru_tier": "basic"},
               "served_with": {"version": "4.2.3", "tier": "standard"}}]


def test_the_shipped_pin_file_excepts_v4_from_4_0_12_basic_at_4_2_3_standard():
    from common.config import ocr_release_exceptions

    assert ocr_release_exceptions() == EXCEPTIONS


def test_v4_is_served_at_the_new_pin_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="contracts.served_release"):
        assert_ocr_pin(V4, PIN, release_id="v4", exceptions=EXCEPTIONS)
    assert "v4" in caplog.text and "not measured" in caplog.text
    # A record holding no tier is matched on its version, as the check itself holds it.
    assert_ocr_pin({"mineru_version": "4.0.12"}, PIN, release_id="v4", exceptions=EXCEPTIONS)


@pytest.mark.parametrize("release_id,release_pin,pin", [
    (None, V4, PIN),                                                     # a training corpus: no release named
    ("v5", V4, PIN),                                                     # another release
    ("v4", {**V4, "mineru_version": "4.0.11"}, PIN),                     # v4 from another reading
    ("v4", {**V4, "mineru_tier": "flash"}, PIN),                         # ... or another tier
    ("v4", V4, {**PIN, "tier": "basic"}),                                # served at another pin than recorded
    ("v4", V4, {**PIN, "version": "4.3.0"}),                             # a later pin does not carry it
])
def test_anything_but_the_exact_exception_is_refused_as_before(release_id, release_pin, pin):
    assert ocr_exception_for(release_id, release_pin, pin, EXCEPTIONS) is None
    with pytest.raises(ServedAdapterError, match="MinerU"):
        assert_ocr_pin(release_pin, pin, release_id=release_id, exceptions=EXCEPTIONS)


def test_the_read_every_page_setting_is_held_even_for_v4():
    with pytest.raises(ServedAdapterError, match="read_every_page_by_ocr"):
        assert_ocr_pin({**V4, "read_every_page_by_ocr": False}, PIN, release_id="v4", exceptions=EXCEPTIONS)


def test_promote_and_cold_start_name_the_release_so_v4_passes_there_and_not_elsewhere(monkeypatch):
    import azure_service.runtime as runtime
    import common.config
    from registry_utils.releases import ocr_pin_refusal

    monkeypatch.setattr(common.config, "served_mineru", lambda: {"version": "4.2.3", "tier": "standard"})
    monkeypatch.setattr(common.config, "ocr_release_exceptions", lambda: EXCEPTIONS)
    assert ocr_pin_refusal(V4, release_id="v4") is None              # promote / serving_refusal
    assert "MinerU 4.0.12" in ocr_pin_refusal(V4)                     # a corpus check names no release

    # The Azure worker's cold start: the OCR check passes for v4, and the next checks run.
    reached = []
    for name in ("assert_prompt_hash", "assert_window_plan_served", "assert_base_model_served"):
        monkeypatch.setattr(f"serving.vllm_entrypoint.{name}", lambda plan, _n=name: reached.append(_n))
    release = SimpleNamespace(release_id="v4", served_as="lora_on_base", adapter_dir="adapters/v4", ocr_pin=V4)
    runtime.check_release(SimpleNamespace(release=release))
    assert reached == ["assert_prompt_hash", "assert_window_plan_served", "assert_base_model_served"]
    with pytest.raises(runtime.ColdStartError, match="MinerU 4.0.12"):
        runtime.check_release(SimpleNamespace(release=SimpleNamespace(**{**vars(release), "release_id": "v5"})))
