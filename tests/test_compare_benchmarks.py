"""scripts/compare_benchmarks.py: the pod checks of time changes 7, 8 and 9, read from benchmark runs
(200 steps each since the review of 2026-12-18, and a steady-drift test besides the gap test)."""

from __future__ import annotations

import json
import random

import pytest

from scripts import compare_benchmarks as CB

STEPS = 200


def run(tmp_path, name, losses, *, mean=20.0, peak=100.0, card=140.0, steps=STEPS, corpus="c3", rows=8):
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


CURVE = [2.0 * 0.995 ** i for i in range(STEPS)]


def noisy(seed, shift=0.0, size=0.01):
    """The loss curve as one run logs it: the GPU's own step-by-step noise (spread ``size``), plus ``shift``."""
    rng = random.Random(seed)
    return [x + shift + rng.gauss(0.0, size) for x in CURVE]


A, B = noisy(1), noisy(2)


def leaning(seed, size=0.01, lean=0.9):
    """The loss curve with step noise that leans the same way for several steps in a row."""
    rng, carried, out = random.Random(seed), 0.0, []
    for x in CURVE:
        carried = lean * carried + rng.gauss(0.0, size)
        out.append(x + carried)
    return out


def test_a_switch_that_learns_the_same_and_is_faster_passes(tmp_path, capsys):
    code = CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", B, mean=21.0),
                    "--candidate", run(tmp_path, "candidate", noisy(3), mean=17.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 0 and verdict["verdict"] == "PASS"
    assert verdict["steps_compared"] == STEPS
    assert verdict["loss_inside_normal_gap"] and not verdict["drift"]["steady_drift"]
    assert abs(verdict["drift"]["standard_errors_from_zero"]) < 3
    assert verdict["saved_share"] == round(1 - 17 / 20.5, 4)
    assert verdict["speed_switches"] == {"liger_kernel": True}


def test_a_small_steady_drift_inside_the_normal_gap_fails(tmp_path, capsys):
    # The review's point: always a little higher (0.006, about 0.5% of the loss and under the step noise)
    # stays inside the gap test, and only the drift test catches it. (0.004 until the block averages of
    # 2026-12-18: in 300 trials they catch it 263 times, single steps 285.)
    code = CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", B),
                    "--candidate", run(tmp_path, "candidate", noisy(3, shift=0.006), mean=15.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 1 and verdict["verdict"] == "FAIL"
    assert verdict["loss_inside_normal_gap"] is True
    assert verdict["drift"]["steady_drift"] is True and verdict["drift"]["direction"] == "higher"
    assert verdict["drift"]["standard_errors_from_zero"] > 3


def test_a_steady_drift_downwards_fails_too(tmp_path, capsys):
    # The same maths must give the same loss: lower, steadily, is a change too.
    code = CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", B),
                    "--candidate", run(tmp_path, "candidate", noisy(3, shift=-0.006), mean=15.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 1 and verdict["drift"]["direction"] == "lower" and verdict["drift"]["steady_drift"]


def test_a_switch_that_moves_the_loss_fails_however_fast(tmp_path, capsys):
    code = CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", B),
                    "--candidate", run(tmp_path, "candidate", noisy(3, shift=0.1), mean=10.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 1 and not verdict["loss_inside_normal_gap"] and verdict["faster"]


def test_a_switch_no_faster_than_today_fails(tmp_path, capsys):
    code = CB.main(["--base", run(tmp_path, "a", A, mean=20.0), "--base", run(tmp_path, "b", B, mean=19.0),
                    "--candidate", run(tmp_path, "candidate", noisy(3), mean=19.5)])
    assert code == 1 and json.loads(capsys.readouterr().out)["faster"] is False


@pytest.mark.parametrize(("peak", "code"), [(120.0, 0), (125.0, 1)])
def test_change_8_must_also_fit_under_the_share_of_the_card(tmp_path, capsys, peak, code):
    # 120 / 140 = 0.857 fits under 0.88; 125 / 140 = 0.893 does not.
    got = CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", B),
                   "--candidate", run(tmp_path, "candidate", noisy(3), mean=15.0, peak=peak), "--peak-share", "0.88"])
    assert got == code and json.loads(capsys.readouterr().out)["peak_share_limit"] == 0.88


def test_thirty_steps_are_too_few_to_judge(tmp_path, capsys):
    short = dict(steps=30)
    args = ["--base", run(tmp_path, "a", A[:30], **short), "--base", run(tmp_path, "b", B[:30], **short),
            "--candidate", run(tmp_path, "candidate", noisy(3)[:30], mean=15.0, **short)]
    assert CB.main(args) == 2 and "at least 200" in capsys.readouterr().err
    # Asked for on purpose, a shorter comparison is made.
    assert CB.main([*args, "--min-steps", "30"]) == 0


def test_identical_runs_of_today_are_judged_by_the_floor_alone(tmp_path, capsys):
    # No measured noise: the candidate passes the loss tests only within 0.2% of today's average loss.
    floor = CB.DRIFT_FLOOR * sum(A) / len(A)
    inside = [x + floor / 2 for x in A]
    assert CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", A),
                    "--candidate", run(tmp_path, "candidate", inside, mean=15.0)]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["drift"]["no_measured_noise"] and verdict["drift"]["standard_errors_from_zero"] is None
    outside = [x + floor * 2 for x in A]
    assert CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", A),
                    "--candidate", run(tmp_path, "candidate", outside, mean=15.0)]) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["drift"]["steady_drift"] and not verdict["loss_inside_normal_gap"]
    # Step noise of its own, 0.01 a step, is far past the floor: no noise measured, no pass.
    assert CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", A),
                    "--candidate", run(tmp_path, "candidate", noisy(3), mean=15.0)]) == 1
    # A candidate identical to them too learns the same.
    capsys.readouterr()
    assert CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", A),
                    "--candidate", run(tmp_path, "candidate", A, mean=15.0)]) == 0


def test_runs_whose_steps_lean_together_and_change_nothing_pass(tmp_path, capsys):
    # The code review of 2026-12-18: an error read from single steps assumes they are independent. Here
    # three runs of one setup, noise leaning the same way for steps in a row: single steps put the
    # candidate past 3 errors from 0, block averages do not.
    a, b, c = leaning(7), leaning(8), leaning(9)
    signed = [c[i] - (a[i] + b[i]) / 2 for i in range(STEPS)]
    noise = [a[i] - b[i] for i in range(STEPS)]
    single_step_error = CB.statistics.stdev(noise) * CB.NO_CHANGE_RATIO / STEPS ** 0.5
    assert abs(CB.statistics.fmean(signed) / single_step_error) > 3
    code = CB.main(["--base", run(tmp_path, "a", a), "--base", run(tmp_path, "b", b),
                    "--candidate", run(tmp_path, "candidate", c, mean=15.0)])
    verdict = json.loads(capsys.readouterr().out)
    assert code == 0 and not verdict["drift"]["steady_drift"]
    assert verdict["drift"]["blocks"] == 10 and abs(verdict["drift"]["standard_errors_from_zero"]) <= 3


def test_steps_are_cut_into_blocks_in_a_row():
    assert [len(b) for b in CB.blocks(list(range(200)))] == [20] * 10
    assert [len(b) for b in CB.blocks(list(range(205)))] == [21] * 5 + [20] * 5
    # Never fewer than five blocks: 30 steps make five of six.
    assert [len(b) for b in CB.blocks(list(range(30)))] == [6] * 5
    assert CB.blocks([1.0, 2.0, 3.0]) == [[1.0], [2.0], [3.0]]
    assert sum(CB.blocks(list(range(207)), 20), []) == list(range(207))


@pytest.mark.parametrize("change", [{"steps": 199}, {"corpus": "c2"}, {"rows": 16}])
def test_runs_that_measure_different_things_are_not_compared(tmp_path, capsys, change):
    code = CB.main(["--base", run(tmp_path, "a", A), "--base", run(tmp_path, "b", B),
                    "--candidate", run(tmp_path, "candidate", noisy(3), **change)])
    assert code == 2 and "cannot compare" in capsys.readouterr().err


def test_a_moved_log_is_found_by_its_flag(tmp_path, capsys):
    a = run(tmp_path, "a", A)
    moved = tmp_path / "moved.jsonl"
    (tmp_path / "a.jsonl").rename(moved)
    assert CB.main(["--base", a, "--base", run(tmp_path, "b", B),
                    "--candidate", run(tmp_path, "candidate", noisy(3), mean=15.0)]) == 2
    capsys.readouterr()
    assert CB.main(["--base", a, "--base", run(tmp_path, "b", B), "--base-log", str(moved),
                    "--base-log", str(tmp_path / "b.jsonl"),
                    "--candidate", run(tmp_path, "candidate", noisy(3), mean=15.0)]) == 0
