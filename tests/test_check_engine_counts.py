"""The change-11 check (scripts/check_engine_counts.py): three reading engines a GPU against one, run twice.

A pass is made up here (no GPU on the laptop): its readings, each answer, and the metrics a stand-in scorer gives
it. What is tested is the verdict: the same answers and scores within the normal difference of two one-engine
runs, and faster, is a PASS; anything else is a FAIL; passes that do not answer the same readings cannot be
compared.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from scripts import check_engine_counts as C


@dataclass
class Gen:
    row: dict[str, Any]
    extraction: dict[str, Any] | None
    halves: list[Any] = field(default_factory=list)
    failure_kind: str | None = None
    error: str | None = None


def _row(i: int) -> dict[str, Any]:
    return {"source_id": f"doc{i // 4}", "mode": "image_only", "window_group": "main", "window_index": i % 4,
            "window_pages": [i % 4 + 1]}


def _pass(values: list[str], *, score: float, made_up: float, seconds: float) -> dict[str, Any]:
    gens = [Gen(_row(i), {"named_insured": v}) for i, v in enumerate(values)]
    gens[0].metrics = {"field_normalized_match": score, "hallucination_rate": made_up}  # read by _scorer
    return {"generations": gens, "seconds": seconds}


def _scorer(generations):
    return generations[0].metrics


BASE = [f"name {i}" for i in range(40)]


def _verdict(first, three, second):
    return C.compare({"one_engine_first": first, "three_engines": three, "one_engine_second": second},
                     scorer=_scorer)


def test_same_answers_and_faster_is_a_pass():
    v = _verdict(_pass(BASE, score=0.90, made_up=0.010, seconds=100),
                 _pass(BASE, score=0.90, made_up=0.010, seconds=60),
                 _pass(BASE, score=0.90, made_up=0.010, seconds=95))
    assert v["passed"] and v["answers_neither_one_engine_run_gave"] == 0
    assert "PASS" in C.describe(v) and "keep evaluation.engines_per_gpu: 3" in C.describe(v)


def test_a_changed_answer_fails_when_the_one_engine_runs_agree_on_every_answer():
    changed = BASE[:5] + ["someone else"] + BASE[6:]
    v = _verdict(_pass(BASE, score=0.90, made_up=0.010, seconds=100),
                 _pass(changed, score=0.90, made_up=0.010, seconds=60),
                 _pass(BASE, score=0.90, made_up=0.010, seconds=95))
    assert not v["passed"] and not v["checks"]["same_answers"]
    assert "set evaluation.engines_per_gpu: 1" in C.describe(v)


def test_changes_inside_the_normal_difference_pass():
    """The one-engine runs differ on 2 readings; three engines give 2 answers neither of them gave: inside it."""
    second = BASE[:3] + ["near tie A", "near tie B"] + BASE[5:]
    three = BASE[:10] + ["near tie C", "near tie D"] + BASE[12:]
    v = _verdict(_pass(BASE, score=0.90, made_up=0.010, seconds=100),
                 _pass(three, score=0.899, made_up=0.010, seconds=60),
                 _pass(second, score=0.898, made_up=0.010, seconds=95))
    assert v["answers_the_one_engine_runs_differ_on"] == 2 and v["answers_neither_one_engine_run_gave"] == 2
    assert v["passed"]


def test_a_lower_score_than_the_normal_difference_allows_fails():
    v = _verdict(_pass(BASE, score=0.900, made_up=0.010, seconds=100),
                 _pass(BASE, score=0.895, made_up=0.010, seconds=60),
                 _pass(BASE, score=0.899, made_up=0.010, seconds=95))
    assert v["field_score"]["lowest_allowed"] == pytest.approx(0.8985)
    assert not v["passed"] and not v["checks"]["score_kept"]


def test_a_higher_score_is_no_failure():
    v = _verdict(_pass(BASE, score=0.90, made_up=0.010, seconds=100),
                 _pass(BASE, score=0.93, made_up=0.010, seconds=60),
                 _pass(BASE, score=0.90, made_up=0.010, seconds=95))
    assert v["passed"]


def test_more_made_up_values_fail():
    v = _verdict(_pass(BASE, score=0.90, made_up=0.010, seconds=100),
                 _pass(BASE, score=0.90, made_up=0.013, seconds=60),
                 _pass(BASE, score=0.90, made_up=0.011, seconds=95))
    assert v["made_up_rate"]["highest_allowed"] == pytest.approx(0.012)
    assert not v["passed"] and not v["checks"]["no_more_invented"]


def test_not_faster_than_the_faster_one_engine_run_fails():
    v = _verdict(_pass(BASE, score=0.90, made_up=0.010, seconds=100),
                 _pass(BASE, score=0.90, made_up=0.010, seconds=96),
                 _pass(BASE, score=0.90, made_up=0.010, seconds=95))
    assert not v["passed"] and not v["checks"]["faster"]


def test_passes_over_other_readings_cannot_be_compared():
    with pytest.raises(C.CannotCompare):
        _verdict(_pass(BASE, score=0.9, made_up=0.01, seconds=100),
                 _pass(BASE[:-1], score=0.9, made_up=0.01, seconds=60),
                 _pass(BASE, score=0.9, made_up=0.01, seconds=95))


def test_a_pass_without_its_scores_cannot_be_compared():
    with pytest.raises(C.CannotCompare, match="hallucination_rate"):
        C.compare({name: {"generations": [Gen(_row(0), {"a": 1})], "seconds": 1.0} for name, _ in C.ORDER},
                  scorer=lambda gens: {"field_normalized_match": 0.9})


def test_an_answer_is_its_parsed_json_its_halves_or_what_went_wrong():
    assert C.answer_text(Gen(_row(0), {"b": 1, "a": 2})) == C.answer_text(Gen(_row(0), {"a": 2, "b": 1}))
    whole = Gen(_row(0), None, halves=[Gen(_row(0), {"a": 1}), Gen(_row(0), {"a": 2})])
    assert C.answer_text(whole) != C.answer_text(Gen(_row(0), {"a": 1}))
    assert C.answer_text(Gen(_row(0), None, failure_kind="output")) == "no answer: output"


def test_the_one_engine_runs_come_before_and_after_the_candidate():
    """One engine, three, one: a warm-up advantage helps neither side."""
    assert [name for name, _ in C.ORDER] == ["one_engine_first", "three_engines", "one_engine_second"]
    assert [count for _, count in C.ORDER] == [1, None, 1]


# --- the cards the passes read on (user, 2026-12-19: every test on the four GPUs) ---------------------------------


def test_the_passes_read_on_every_card_selection_reads_on(monkeypatch):
    """No --gpus: the cards selection, calibration and the gate read on - all four on a four-GPU machine."""
    from evaluation import checkpoint_eval
    from training import train

    # a four-GPU machine: torch counts four, so distributed.gpus "auto" trains on four
    monkeypatch.setattr(checkpoint_eval, "scoring_gpus", lambda: ["0", "1", "2", "3"])
    monkeypatch.setattr(train, "training_gpus", lambda distributed: 4)
    assert C.cards(None) == ["0", "1", "2", "3"]
    # the same cards selection reads on (orchestration.pipeline_dag._calibration_gpus, one engine a card)
    from inference_core import engine_slots
    from orchestration import pipeline_dag

    monkeypatch.setattr(engine_slots, "engines_per_gpu", lambda: 1)
    assert pipeline_dag._calibration_gpus() == C.cards(None)


def test_named_cards_are_read_on_as_named():
    assert C.cards("0,1, 2,3") == ["0", "1", "2", "3"]
    assert C.cards("1") == ["1"]
    assert C.cards("") == []


def test_each_pass_gives_every_card_its_engines(monkeypatch):
    """One engine a card for the one-engine passes, three a card for the candidate, on all four cards."""
    from evaluation import checkpoint_eval

    seen: list[list[str]] = []

    @dataclass
    class Done:
        generations: list[Any]
        error: str | None = None

    def fake_generate(**kwargs):
        seen.append(kwargs["gpus"])
        return {kwargs["checkpoints"][0]: Done([Gen(_row(0), {"a": 1})])}

    monkeypatch.setattr(checkpoint_eval, "generate_sharded", fake_generate)
    for engines in (1, 3):
        C.run_pass(rows=[], checkpoint="ck", val_path="v", images_root=None, sample_rows=400,
                   gpus=["0", "1", "2", "3"], engines=engines, work_dir=__import__("pathlib").Path("w"), name="p")
    assert seen[0] == ["0", "1", "2", "3"]
    assert sorted(seen[1]) == sorted(["0", "1", "2", "3", "0#1", "1#1", "2#1", "3#1", "0#2", "1#2", "2#2", "3#2"])
    assert {slot.split("#")[0] for slot in seen[1]} == {"0", "1", "2", "3"}


def test_the_verdict_names_the_cards_it_read_on():
    v = _verdict(_pass(BASE, score=0.8, made_up=0.01, seconds=100),
                 _pass(BASE, score=0.8, made_up=0.01, seconds=50),
                 _pass(BASE, score=0.8, made_up=0.01, seconds=100))
    v["gpus"] = ["0", "1", "2", "3"]
    assert "read on 4 card(s) (0,1,2,3)" in C.describe(v)
