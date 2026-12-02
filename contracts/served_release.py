"""How the pod's vLLM names a release's adapter, and the OCR pin a release must share with serving
(review A1: moved from ``scripts.served_adapter``, which re-exports them). The Azure worker's cold start checks a
release with them."""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


class ServedAdapterError(RuntimeError):
    """The release cannot be served as a LoRA on the pod's vLLM."""

def lora_name(release_id: str) -> str:
    """The name vLLM serves the release's adapter as, and the routine asks for."""
    return f"policy-{release_id}"

def ocr_exception_for(release_id: str | None, release_pin: dict[str, Any], pin: dict[str, str],
                      exceptions: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """The ``serve_releases_trained_on_other_ocr`` entry (configs/shared/ocr.yaml) that lets
    ``release_id`` be served at ``pin`` though another MinerU read its corpus, or None.

    Only an exact match: that release, trained on that version and tier, served at that version
    and tier. A release that records no tier is matched on its version alone, as
    :func:`assert_ocr_pin` holds it. No release id (a training corpus's check) matches nothing."""
    if not release_id:
        return None
    if exceptions is None:
        from common.config import ocr_release_exceptions

        exceptions = ocr_release_exceptions()
    for entry in exceptions:
        trained_on = entry.get("trained_on") or {}
        served_with = entry.get("served_with") or {}
        if (str(entry.get("release_id")) == str(release_id)
                and trained_on.get("mineru_version") == release_pin.get("mineru_version")
                and release_pin.get("mineru_tier") in (None, trained_on.get("mineru_tier"))
                and served_with.get("version") == pin.get("version")
                and served_with.get("tier") == pin.get("tier")):
            return entry
    return None


def assert_ocr_pin(release_pin: dict[str, Any], pin: dict[str, str], *, release_id: str | None = None,
                   exceptions: list[dict[str, Any]] | None = None) -> None:
    """Refuse a release whose corpus another MinerU read than the one serving reads
    with: another version, or another tier where the corpus recorded one.

    ``release_id`` (serving only): a release named in configs/shared/ocr.yaml
    ``serve_releases_trained_on_other_ocr`` for exactly this reading and this pin is
    served anyway, with a warning (decision 2026-12-02: v4 at 4.2.3 standard). The
    read-every-page setting is held either way."""
    excepted = ocr_exception_for(release_id, release_pin, pin, exceptions)
    if excepted:
        log.warning("release %s was trained on text from MinerU %s/%s and is served at %s/%s by the "
                    "recorded exception in configs/shared/ocr.yaml (serve_releases_trained_on_other_ocr): "
                    "its accuracy, speed and memory at this pin were not measured",
                    release_id, release_pin.get("mineru_version"), release_pin.get("mineru_tier"),
                    pin.get("version"), pin.get("tier"))
    trained = release_pin.get("mineru_version")
    if not excepted and trained != pin["version"]:
        raise ServedAdapterError(
            f"the release was trained on text from MinerU {trained or '(not recorded)'}, but serving reads "
            f"pages with MinerU {pin['version']} (configs/shared/ocr.yaml): its text is formatted otherwise, "
            "input the model never saw. Re-OCR the corpus with the served MinerU and train a new version."
        )
    # The tier, where the corpus recorded one: a reading at another tier was made
    # by other models. An in-process reading records none and is held to its
    # version alone, as find_unprocessed holds it.
    tier = release_pin.get("mineru_tier")
    if not excepted and tier is not None and tier != pin["tier"]:
        raise ServedAdapterError(
            f"the release was trained on text from MinerU {trained} at tier {tier}, but serving reads pages "
            f"at tier {pin['tier']} (configs/shared/ocr.yaml): another tier reads a page with other models. "
            "Re-OCR the corpus with the served MinerU and train a new version."
        )
    # Whether every page was read by OCR, where the corpus recorded it: a model
    # trained on a hybrid PDF's text layer reads OCR text it never saw, and the
    # other way round.
    every_page = release_pin.get("read_every_page_by_ocr")
    if every_page is not None:
        from common.config import ocr_every_page

        serving = pin.get("read_every_page_by_ocr", ocr_every_page())
        if every_page != serving:
            raise ServedAdapterError(
                f"the release was trained on text read with read_every_page_by_ocr {every_page}, but serving "
                f"reads with {serving} (configs/shared/ocr.yaml): a PDF with a text layer is read another "
                "way. Re-OCR the corpus with the served setting and train a new version."
            )
