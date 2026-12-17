"""Which rows a run reads together (training.shared_pages), and the run built on them."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from training import row_order, shared_pages
from training import train as T
from training.length_check import LengthReport
from training.stage_data import StagedData, _window_key


def count(texts):
    return [len(t) for t in texts]          # one token a character


def row(request, pages="<image>\n<page 1 of 2>\nPolicy A\n<image>\n<page 2 of 2>\nPremium\n", images=("1.png", "2.png"),
        answer="{}"):
    return {"messages": [{"role": "system", "content": "You read policies."}, {"role": "user", "content": pages + request},
                         {"role": "assistant", "content": answer}], "images": list(images)}


def staged_file(tmp_path, rows, keys, lengths=None, name="epoch_1.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    key = str(path.resolve())
    return path, {key: keys}, {key: lengths or [1_000] * len(rows)}


def group(tmp_path, rows, keys, lengths=None, max_length=32_768):
    path, names, sizes = staged_file(tmp_path, rows, keys, lengths)
    return shared_pages.group_windows([path], names, sizes, max_length=max_length, count_tokens=count)


def test_the_questions_of_a_window_are_read_together_wherever_they_are_in_the_file(tmp_path):
    rows = [row("# Request: decl"), row("# Request: decl", pages="<image>\nB", images=("3.png",)), row("# Request: forms!")]
    first, second = group(tmp_path, rows, ["a", "b", "a"])
    assert first.rows == (0, 2) and second.rows == (1,)
    # The first row as measured, then only the second's own part: what differs, and the turns' markers.
    assert 1_000 < first.tokens < 1_000 + len("forms!") + len("\0assistant\1{}") + 20
    assert second.tokens == 1_000


def test_rows_whose_pages_differ_are_read_apart(tmp_path):
    other_text = row("# Request: arrays", pages="<image>\n<page 1 of 2>\nPolicy A\nnoise <image>\n<page 2 of 2>\nPremium\n")
    assert [w.rows for w in group(tmp_path, [row("# Request: decl"), other_text], ["a", "a"])] == [(0,), (1,)]
    other_image = row("# Request: arrays", images=("1.png", "9.png"))
    assert [w.rows for w in group(tmp_path, [row("# Request: decl"), other_image], ["a", "a"])] == [(0,), (1,)]


def test_a_window_past_the_length_limit_is_split(tmp_path):
    rows = [row("# decl", answer="x" * 300), row("# arrays", answer="y" * 300), row("# forms", answer="z" * 300)]
    windows = group(tmp_path, rows, ["a"] * 3, lengths=[500, 500, 500], max_length=900)
    assert [w.rows for w in windows] == [(0, 1), (2,)]
    assert all(w.tokens <= 900 for w in windows) and windows[1].tokens == 500


def test_every_row_is_in_one_window_and_epochs_stay_apart(tmp_path):
    files, keys, lengths = [], {}, {}
    for epoch in (1, 2):
        path, k, n = staged_file(tmp_path, [row(f"# {g}") for g in "abc"] + [row("# d", images=("1.png", "4.png"))],
                                 ["w"] * 3 + ["v"], name=f"epoch_{epoch}.jsonl")
        files.append(path), keys.update(k), lengths.update(n)
    windows = shared_pages.group_windows(files, keys, lengths, max_length=9_999, count_tokens=count)
    assert [w.rows for w in windows] == [(0, 1, 2), (3,), (4, 5, 6), (7,)]
    rows, counts = shared_pages.row_sequence(windows, [2, 0, 3, 1])
    assert rows == [4, 5, 6, 0, 1, 2, 7, 3] and counts == [3, 3, 1, 1]


def test_keys_that_do_not_match_the_file_are_refused(tmp_path):
    with pytest.raises(ValueError, match="window keys"):
        group(tmp_path, [row("a"), row("b")], ["a"])


def test_staging_names_a_row_by_document_pages_and_mode():
    base = {"source_id": "d", "modality_mode": "image_only", "window_pages": [1, 2], "sections": "decl"}
    assert _window_key(base) == _window_key({**base, "sections": "forms"})
    for other in ({"source_id": "e"}, {"modality_mode": "ocr_plus_image"}, {"window_pages": [2, 3]}):
        assert _window_key(base) != _window_key({**base, **other})


def test_the_plugin_reads_the_variable_the_launcher_sets():
    source = shared_pages.PLUGIN.read_text(encoding="utf-8")
    assert f'WINDOWS_ENV = "{shared_pages.WINDOWS_ENV}"' in source
    assert T.trainer_environment({shared_pages.WINDOWS_ENV: "x"}) == {shared_pages.WINDOWS_ENV: "x"}


# --- the run ------------------------------------------------------------------


@pytest.fixture
def run(tmp_path, monkeypatch):
    from tests.test_row_order import in_turn

    monkeypatch.setattr(row_order, "swift_dealing", in_turn)
    monkeypatch.setattr(T, "_token_counter", lambda: count)
    rows = [row(f"# Request {g}", pages=f"<image>\npage of {w}\n", images=(f"{w}.png",)) for w in range(12) for g in "abc"]
    path, keys, lengths = staged_file(tmp_path, rows, [str(w) for w in range(12) for _ in "abc"])
    staged = StagedData(epoch_files=[str(path)], windows=keys)
    cfg = copy.deepcopy(T.training_config("unified"))
    cfg["batch"].update(share_page_reading=True, windows_per_step=4)
    swift = T.SwiftConfig({"dataset": [str(path)], "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2,
                           "max_length": 32_768}, env={"NPROC_PER_NODE": "4"})
    return swift, staged, LengthReport(lengths=lengths), cfg, rows


def test_the_run_reads_windows_and_the_plugin_knows_their_sizes(run):
    swift, staged, lengths, cfg, rows = run
    report = T._arrange_rows(swift, staged, lengths, cfg)
    [ordered] = swift.args["dataset"]
    written = [json.loads(line) for line in Path(ordered).read_text(encoding="utf-8").splitlines()]
    counts = json.loads(Path(swift.env[shared_pages.WINDOWS_ENV]).read_text(encoding="utf-8"))
    assert counts == [3] * 12 and sum(counts) == len(written) == len(rows)
    assert all(len({r["images"][0] for r in written[i:i + 3]}) == 1 for i in range(0, 36, 3)), "a window's rows are together"
    assert sorted(map(json.dumps, written)) == sorted(map(json.dumps, rows))
    assert swift.args["external_plugins"] == [str(shared_pages.PLUGIN)] and shared_pages.PLUGIN.is_file()
    assert swift.args["gradient_accumulation_steps"] == 1, "4 windows a step, one on each of 4 GPUs"
    assert swift.args["train_dataloader_shuffle"] is False and swift.args["dataset_shuffle"] is False
    shared = report["shared_pages"]
    assert (shared["windows"], shared["questions"], shared["questions_per_step"]) == (12, 36, 12.0)
    assert shared["tokens_share_of_reading_apart"] < 0.4


def test_the_run_saves_by_its_own_number_of_steps(run):
    swift, *_ = run
    evaluation = {"eval_steps": 50, "evaluations_per_run": 10, "checkpoint_every_steps": 500, "save_total_limit": 4}
    T._window_cadence(swift, {"windows": 34_000, "windows_per_step": 4}, evaluation)
    assert swift.args["eval_steps"] % swift.args["save_steps"] == 0
    assert 850 <= swift.args["eval_steps"] <= 856, "a tenth of 8,500 steps"
    assert swift.args["save_total_limit"] >= T.keep_two_thirds_limit(8_500, swift.args["save_steps"])


def test_both_off_changes_nothing_and_balance_alone_adds_no_plugin(run):
    swift, staged, lengths, cfg, _ = run
    cfg["batch"].update(share_page_reading=False)
    before = copy.deepcopy((swift.args, swift.env))
    assert T._arrange_rows(swift, staged, lengths, cfg) is None and (swift.args, swift.env) == before
    cfg["batch"].update(balance_rows_across_gpus=True)
    assert "shared_pages" not in T._arrange_rows(swift, staged, lengths, cfg)
    assert "external_plugins" not in swift.args and shared_pages.WINDOWS_ENV not in swift.env


@pytest.mark.parametrize(("section", "values", "message"), [
    ("batch", {"share_page_reading": "yes"}, "true or false"),
    ("batch", {"per_device_train_batch_size": 2}, "per_device_train_batch_size: 1"),
    ("batch", {"windows_per_step": None}, "windows_per_step"),
    ("batch", {"windows_per_step": 0}, "windows_per_step"),
    ("memory", {"padding_free": False}, "padding_free"),
    ("memory", {"length_grouped_sampling": True}, "length_grouped_sampling"),
    ("distributed", {"sequence_parallel_size": 2}, "sequence_parallel_size"),
])
def test_settings_it_cannot_run_with_are_refused(section, values, message):
    cfg = copy.deepcopy(T.training_config("unified"))
    cfg["batch"].update(share_page_reading=True)
    cfg[section].update(values)
    with pytest.raises(T.TrainingError, match=message):
        T.shares_pages(cfg)


def test_windows_that_the_gpus_cannot_share_evenly_are_refused_before_staging(monkeypatch):
    cfg = copy.deepcopy(T.training_config("unified"))
    cfg["batch"].update(share_page_reading=True, windows_per_step=4)
    monkeypatch.setattr(T, "training_config", lambda name=None: cfg)
    monkeypatch.setattr(T, "training_gpus", lambda distributed: 8)
    with pytest.raises(T.TrainingError, match="windows_per_step is 4"):
        T.build_training_config(corpus_paths=[f"e{i}" for i in range(4)], output_dir="/o", train_rows=100)


@pytest.mark.shipped_page_reading
def test_shared_reading_is_on_and_row_balance_off():
    # share_page_reading on since 2026-12-17 (user decision); the GPU check still runs before the full run.
    cfg = T.training_config("unified")
    assert cfg["batch"]["share_page_reading"] is True and cfg["batch"]["balance_rows_across_gpus"] is False


def test_the_benchmark_compares_the_two_ways_per_question():
    result = {"rows_per_step": 8, "step_seconds": {"mean": 20.0, "median": 19.0}}
    apart = T.run_time_estimate(result, {}, questions=80_000)
    assert apart == {"questions_per_step": 8, "seconds_per_question": 2.5, "run_steps": 10_000,
                     "training_hours_estimated": 55.56}
    shared = T.run_time_estimate({"rows_per_step": 4, "step_seconds": {"mean": 18.0, "median": 18.0}}, {"shared_pages": {
        "windows": 34_000, "windows_per_step": 4, "questions_per_step": 9.4, "mean_window_tokens": 22_000}}, questions=80_000)
    assert shared["run_steps"] == 8_500 and shared["training_hours_estimated"] == 42.5
    assert shared["tokens_per_step_estimated"] == 88_000 and shared["seconds_per_question"] == pytest.approx(1.915)


# --- the GPU check's own logic --------------------------------------------------


def test_the_gpu_check_passes_on_rounding_and_fails_on_a_leak():
    from scripts.check_shared_pages import pick_windows, verdict

    near = [{"alone": 0.100, "shared": 0.102, "other_kernel": 0.101}]
    assert verdict(near, [0.999])[0]
    assert not verdict([{"alone": 0.100, "shared": 0.080, "other_kernel": 0.101}], [0.999])[0]
    assert not verdict(near, [0.999, 0.90])[0]
    assert pick_windows([1, 3, 2, 3], [900, 10, 70, 20], 3) == [2, 1, 3]
    with pytest.raises(SystemExit, match="nothing to check"):
        pick_windows([1, 1], [5, 5], 3)
