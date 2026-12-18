"""scripts/compare_benchmarks.py: the pod checks of time changes 7, 8 and 9, read from benchmark runs."""

from __future__ import annotations

import json

import pytest

from scripts import compare_benchmarks as CB


def run(tmp_path, name, losses, *, mean=20.0, peak=100.0, card=140.0, steps=30, corpus="c3", rows=8):
    log = tmp_path / f"{name}.jsonl"
    log.write_text("\n".join([json.dumps({"loss": loss, "global_step/max_steps": f"{i + 1}/{steps}"})
                              for i, loss in enumerate(losses)] + ['{"train_runtime": 600}', "not json"]),
                   encoding="utf-8")
    result = tmp_path / f"{name}.json"
    result.write_text(json.dumps({"steps": steps, "corpus_version": corpus, "rows_per_step": rows,
                                  "step_seconds": {"mean": mean}, "peak_memory_gib": peak, "gpu_memory_gib": card,
                                  "log": str(log), "speed": {"liger_kernel": name == "candidate"}}),
                      encoding="utf-8")
    return str(result)


BASE = [2.0 - 0.03 * i for i in range(30)]
OTHER = [x + (0.01 if i % 2 else -0.01) for i, x in enumerate(BASE)]          # today's normal gap: 0.01


def test_a_switch_that_learns_the_same_and_is_faster_passes(tmp_path, capsys):
    same = [x + (0.008 if i % 3 else -0.008) for i, x in enumerate(BASE)]
    code = CB.main(["--base", run(tmp_path, "a", BASE), "--base", run(tmp_path, "b", OTHER, mean=21.0),
                    "--candidate", run(tmp_path, "candidate", same, mean=17.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 0 and verdict["verdict"] == "PASS"
    assert verdict["normal_gap"] == 0.01 and verdict["steps_compared"] == 30
    assert verdict["saved_share"] == round(1 - 17 / 20.5, 4)
    assert verdict["speed_switches"] == {"liger_kernel": True}


def test_a_switch_that_moves_the_loss_fails_however_fast(tmp_path, capsys):
    drifted = [x + 0.1 for x in BASE]
    code = CB.main(["--base", run(tmp_path, "a", BASE), "--base", run(tmp_path, "b", OTHER),
                    "--candidate", run(tmp_path, "candidate", drifted, mean=10.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 1 and not verdict["loss_inside_normal_gap"] and verdict["faster"]


def test_a_switch_no_faster_than_today_fails(tmp_path, capsys):
    code = CB.main(["--base", run(tmp_path, "a", BASE, mean=20.0), "--base", run(tmp_path, "b", OTHER, mean=19.0),
                    "--candidate", run(tmp_path, "candidate", BASE, mean=19.5)])
    assert code == 1 and json.loads(capsys.readouterr().out)["faster"] is False


@pytest.mark.parametrize(("peak", "code"), [(120.0, 0), (125.0, 1)])
def test_change_8_must_also_fit_under_the_share_of_the_card(tmp_path, capsys, peak, code):
    # 120 / 140 = 0.857 fits under 0.88; 125 / 140 = 0.893 does not.
    got = CB.main(["--base", run(tmp_path, "a", BASE), "--base", run(tmp_path, "b", OTHER),
                   "--candidate", run(tmp_path, "candidate", BASE, mean=15.0, peak=peak), "--peak-share", "0.88"])
    assert got == code and json.loads(capsys.readouterr().out)["peak_share_limit"] == 0.88


@pytest.mark.parametrize("change", [{"steps": 20}, {"corpus": "c2"}, {"rows": 16}])
def test_runs_that_measure_different_things_are_not_compared(tmp_path, capsys, change):
    code = CB.main(["--base", run(tmp_path, "a", BASE), "--base", run(tmp_path, "b", OTHER),
                    "--candidate", run(tmp_path, "candidate", BASE, **change)])
    assert code == 2 and "cannot compare" in capsys.readouterr().err


def test_a_moved_log_is_found_by_its_flag(tmp_path, capsys):
    a = run(tmp_path, "a", BASE)
    moved = tmp_path / "moved.jsonl"
    (tmp_path / "a.jsonl").rename(moved)
    assert CB.main(["--base", a, "--base", run(tmp_path, "b", OTHER),
                    "--candidate", run(tmp_path, "candidate", BASE, mean=15.0)]) == 2
    capsys.readouterr()
    assert CB.main(["--base", a, "--base", run(tmp_path, "b", OTHER), "--base-log", str(moved),
                    "--base-log", str(tmp_path / "b.jsonl"),
                    "--candidate", run(tmp_path, "candidate", BASE, mean=15.0)]) == 0
