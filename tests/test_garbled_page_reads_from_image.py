"""The garbled-page read-from-image prompt rule (read_garbled_from_image).

A page whose OCR came back as noise is shown to the model as the blank-page
placeholder, so it reads that page from its image instead of from character soup.
Decided in the one builder training and serving share (inference_core.input_builder),
folded into the prompt hash only when on, and OFF by default - so a model trained
without the rule is byte-for-byte unchanged.
"""

from __future__ import annotations

import pytest

from contracts.page_text import EMPTY_PAGE_TEXT
from inference_core.input_builder import build_messages, build_training_row

PAGE = ["processed/default/policy/policy_0001/page_1.png"]
PAGES2 = [
    "processed/default/policy/policy_0001/page_1.png",
    "processed/default/policy/policy_0001/page_2.png",
]

# >= 30 tokens, no noise, ordinary word lengths: judged, not garbled.
CLEAN = (
    "Commercial General Liability Declarations. Named Insured Acme Manufacturing "
    "Company LLC. Policy Number CPP1234567. Each Occurrence Limit is one million "
    "dollars and the General Aggregate Limit is two million dollars. Premium shown "
    "in the schedule attached to this policy form on the declarations page."
)
# Replacement-character soup: noise ratio well over the bar -> garbled.
GARBLED = " ".join(["abcd�"] * 40)


@pytest.fixture
def rule_on(monkeypatch):
    """Turn read_garbled_from_image on without touching configs/shared/format.yaml,
    so the file's bytes - and therefore the off-state prompt hash - stay unchanged."""
    import common.config

    monkeypatch.setattr(common.config, "read_garbled_from_image", lambda: True)


def _page_text(built, page: int = 1) -> str:
    """The text block that follows page ``page``'s image in the user turn. The
    content is [image, text, image, text, ...], counted from the front, so any
    hint or group block appended after the pages does not shift the index."""
    content = built.messages[1]["content"]
    return content[2 * page - 1]["text"]


# --- off by default ---------------------------------------------------------

def test_off_by_default_a_garbled_page_keeps_its_text():
    built = build_messages("policy", PAGE, [GARBLED], "ocr_plus_image")
    assert GARBLED in _page_text(built)
    assert EMPTY_PAGE_TEXT not in _page_text(built)


def test_off_the_rule_is_absent_from_the_prompt_hash_inputs():
    from common.prompts import python_prompt_text

    assert "READ_GARBLED_FROM_IMAGE" not in python_prompt_text()


# --- on ---------------------------------------------------------------------

def test_on_a_garbled_page_is_read_from_the_image(rule_on):
    text = _page_text(build_messages("policy", PAGE, [GARBLED], "ocr_plus_image"))
    assert text.endswith(EMPTY_PAGE_TEXT)
    assert "abcd" not in text


def test_on_a_clean_page_keeps_its_text(rule_on):
    built = build_messages("policy", PAGE, [CLEAN], "ocr_plus_image")
    assert CLEAN in _page_text(built)
    assert EMPTY_PAGE_TEXT not in _page_text(built)


def test_on_a_blank_page_still_reads_from_the_image(rule_on):
    # The pre-existing blank-page substitution is unchanged.
    assert _page_text(build_messages("policy", PAGE, ["   "], "ocr_plus_image")).endswith(
        EMPTY_PAGE_TEXT
    )


def test_on_only_the_garbled_page_of_a_window_is_substituted(rule_on):
    built = build_messages("policy", PAGES2, [CLEAN, GARBLED], "ocr_plus_image")
    assert CLEAN in _page_text(built, 1)
    assert _page_text(built, 2).endswith(EMPTY_PAGE_TEXT)


def test_on_the_rule_and_its_thresholds_enter_the_prompt_hash(rule_on):
    from common.prompts import python_prompt_text

    folded = python_prompt_text()
    assert "READ_GARBLED_FROM_IMAGE" in folded
    assert folded["READ_GARBLED_FROM_IMAGE"]["max_noise_ratio"] == pytest.approx(0.05)


# --- parity and hash --------------------------------------------------------

def test_training_and_serving_apply_the_same_substitution(rule_on):
    """The corpus row and the served request must substitute identically, or the
    model would be trained on text it is never served (and the reverse)."""
    row = build_training_row(
        "policy", "policy_0001", PAGE, [GARBLED], "ocr_plus_image", '{"insured_name":"X"}'
    )
    served = build_messages("policy", PAGE, [GARBLED], "ocr_plus_image")
    assert row["messages"][1] == served.messages[1]


def test_turning_the_rule_on_moves_the_prompt_hash(monkeypatch):
    """Off -> on must change the prompt hash (so a model trained with the rule is
    only ever served with it); off must leave it where it was (format.yaml is
    untouched and nothing is folded in)."""
    import common.config
    from common.prompts import prompt_hash

    off = prompt_hash()
    monkeypatch.setattr(common.config, "read_garbled_from_image", lambda: True)
    assert prompt_hash() != off
