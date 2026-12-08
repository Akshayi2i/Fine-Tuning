"""The gold-free OCR-quality check (common.ocr_quality)."""

from __future__ import annotations

from common.ocr_quality import (
    MIN_TOKENS_TO_JUDGE,
    assess,
    assess_cached,
    is_garbled,
)

# Real, clean insurance text: ~45 whitespace tokens, ordinary word lengths, no noise.
CLEAN = (
    "Commercial General Liability Coverage Part Declarations. Named Insured Acme "
    "Manufacturing Company LLC. Policy Number CPP 1234567 effective from January "
    "first through December thirty first. Each Occurrence Limit is one million "
    "dollars and the General Aggregate Limit is two million dollars. Premium is "
    "shown in the schedule attached to this policy form."
)


def test_clean_insurance_text_is_judged_and_not_garbled():
    q = assess(CLEAN)
    assert q.judged is True
    assert q.garbled is False
    assert q.tokens >= MIN_TOKENS_TO_JUDGE
    assert q.noise_ratio == 0.0
    assert q.mean_token_length > 3.0


def test_replacement_character_soup_is_garbled_by_noise():
    # 40 tokens, each a real-length word plus one undecodable glyph: mean length
    # and short-token ratio are both fine, so only the noise ratio can flag it.
    text = " ".join(["abcd�"] * 40)
    q = assess(text)
    assert q.judged is True
    assert q.garbled is True
    assert q.noise_ratio > 0.05
    assert q.mean_token_length >= 3.0          # not flagged for length
    assert q.short_token_ratio == 0.0          # not flagged for short tokens


def test_mostly_single_character_tokens_are_garbled():
    text = " ".join(list("abcdefghij") * 5)   # 50 single-char tokens
    q = assess(text)
    assert q.judged is True
    assert q.garbled is True
    assert q.short_token_ratio > 0.60


def test_low_mean_token_length_is_garbled():
    text = " ".join(["ab"] * 40)              # length-2 tokens, no noise, none single
    q = assess(text)
    assert q.judged is True
    assert q.garbled is True
    assert q.mean_token_length < 3.0
    assert q.noise_ratio == 0.0
    assert q.short_token_ratio == 0.0


def test_a_page_too_short_to_judge_is_never_garbled():
    q = assess("Named Insured Acme LLC")       # well under MIN_TOKENS_TO_JUDGE
    assert q.judged is False
    assert q.garbled is False


def test_empty_text_is_not_judged_and_not_garbled():
    q = assess("")
    assert q.judged is False
    assert q.garbled is False
    q2 = assess("   \n\t  ")
    assert q2.judged is False
    assert q2.garbled is False


def test_control_characters_count_as_noise_but_whitespace_does_not():
    # Newlines/tabs are whitespace and must not be counted as noise; a page of
    # clean lines separated by newlines stays clean.
    lined = "\n".join(CLEAN.split(". "))
    assert assess(lined).noise_ratio == 0.0
    # A real control character (NUL) among the glyphs IS noise.
    noisy = " ".join(["word\x00"] * 40)
    assert assess(noisy).noise_ratio > 0.05


def test_thresholds_are_overridable():
    text = " ".join(["abcd�"] * 40)       # garbled by default noise bar
    assert assess(text).garbled is True
    # Relax the noise bar above this text's ratio and it is no longer flagged.
    relaxed = assess(text, max_noise_ratio=0.9)
    assert relaxed.garbled is False
    assert relaxed.judged is True


def test_as_dict_is_rounded_and_complete():
    d = assess(CLEAN).as_dict()
    assert set(d) == {
        "tokens", "noise_ratio", "mean_token_length",
        "short_token_ratio", "judged", "garbled",
    }
    assert d["judged"] is True and d["garbled"] is False


# --- cleanliness ------------------------------------------------------------

def test_cleanliness_is_high_on_a_clean_page():
    assert assess(CLEAN).cleanliness > 0.9


def test_cleanliness_is_zero_on_a_garbled_page():
    assert assess(" ".join(["abcd�"] * 40)).cleanliness == 0.0


def test_cleanliness_is_zero_when_too_short_to_judge():
    assert assess("Named Insured Acme LLC").cleanliness == 0.0


def test_cleanliness_reflects_short_tokens_not_noise_alone():
    # No noise, ordinary mean length, but a high share of lone characters -
    # still not garbled, yet less clean than prose; the score must drop for it.
    text = " ".join((["x"] * 10) + (["Policy", "Number", "Premium", "Limit"] * 10))
    q = assess(text)
    assert q.garbled is False and q.noise_ratio == 0.0
    assert q.cleanliness < 1.0


# --- is_garbled / assess_cached ---------------------------------------------

def test_is_garbled_matches_assess():
    assert is_garbled(" ".join(["abcd�"] * 40)) is True
    assert is_garbled(CLEAN) is False
    assert is_garbled("Named Insured Acme LLC") is False   # too short to judge


def test_assess_cached_memoises_by_text():
    # Same text -> same cached object; the signal is identical to assess().
    first = assess_cached(CLEAN)
    assert assess_cached(CLEAN) is first
    assert first.garbled == assess(CLEAN).garbled
