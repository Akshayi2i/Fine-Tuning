"""Each step's rows shared evenly between the GPUs, without changing what a step holds."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest

from training import row_order as R
from training import train as T
from training.length_check import LengthReport
from training.stage_data import StagedData

SIZES = {"rows_per_step": 8, "gpus": 4}


def in_turn(rows: int, per_device: int, gpus: int) -> list[list[int]]:
    """What ms-swift 3.12.6's BatchSamplerShard does with an unshuffled file."""
    return [list(range(gpu, rows // gpus * gpus, gpus)) for gpu in range(gpus)]


def lengths_of(rows: int, seed: int = 7) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1_000, 32_000) for _ in range(rows)]


def test_two_rows_a_gpu_pairs_the_longest_with_the_shortest():
    shares = R.share_rows([10, 80, 30, 60, 20, 70, 40, 50], 4)
    assert sorted(sorted([10, 80, 30, 60, 20, 70, 40, 50][p] for p in s) for s in shares) == [
        [10, 80], [20, 70], [30, 60], [40, 50]]


@pytest.mark.parametrize("gpus", [1, 2, 4, 8])
def test_every_gpu_gets_the_same_number_of_rows(gpus):
    shares = R.share_rows(lengths_of(8), gpus)
    assert [len(s) for s in shares] == [8 // gpus] * gpus
    assert sorted(p for s in shares for p in s) == list(range(8))


def test_rows_that_do_not_split_are_refused():
    with pytest.raises(R.RowOrderError, match="split evenly"):
        R.share_rows([1, 2, 3], 2)
    with pytest.raises(R.RowOrderError, match="a step of 8"):
        R.run_order([1] * 16, rows_per_step=8, gpus=3, seed=1)


@pytest.mark.parametrize("rows", [0, 5, 8, 803])
def test_every_row_is_read_exactly_once(rows):
    order = R.run_order(lengths_of(rows), seed=42, **SIZES)
    assert sorted(order) == list(range(rows))


def test_a_step_holds_the_rows_the_plain_shuffle_gave_it_on_any_number_of_gpus():
    lengths = lengths_of(803)
    plain = list(range(803))
    random.Random(42).shuffle(plain)
    steps = {g: R.run_order(lengths, rows_per_step=8, gpus=g, seed=42) for g in (1, 2, 4, 8)}
    for order in steps.values():
        assert order[800:] == plain[800:], "the rows after the last full step keep the shuffled order"
        for start in range(0, 800, 8):
            assert set(order[start:start + 8]) == set(plain[start:start + 8])


def test_the_same_seed_gives_the_same_order_and_another_seed_another():
    lengths = lengths_of(400)
    assert R.run_order(lengths, seed=42, **SIZES) == R.run_order(lengths, seed=42, **SIZES)
    assert R.run_order(lengths, seed=42, **SIZES) != R.run_order(lengths, seed=43, **SIZES)


def test_gpus_wait_less_and_never_more_in_any_step():
    lengths = lengths_of(4_000)
    order = R.run_order(lengths, seed=42, **SIZES)
    report = R.balance_report(lengths, order, seed=42, **SIZES)
    assert report["waiting_balanced"] - 1 < (report["waiting_unbalanced"] - 1) / 2
    plain = list(range(4_000))
    random.Random(42).shuffle(plain)
    for start in range(0, 4_000, 8):
        slowest = [max(sum(lengths[r] for r in o[start:start + 8][g::4]) for g in range(4)) for o in (order, plain)]
        assert slowest[0] <= slowest[1]


def test_waiting_is_none_on_one_gpu_or_with_equal_rows():
    assert R.waiting(lengths_of(80), range(80), rows_per_step=8, gpus=1) == 1.0
    assert R.waiting([5] * 80, range(80), **SIZES) == 1.0
    assert R.waiting([], [], **SIZES) == 1.0


def test_the_file_holds_every_row_unchanged_in_the_order(tmp_path):
    # Text with characters Python's splitlines() would cut a line at, blank lines, no newline at the end.
    rows = [{"n": n, "text": f"é \x85 {n}"} for n in range(5)]
    body = [json.dumps(r, ensure_ascii=False) for r in rows]
    (tmp_path / "a.jsonl").write_bytes(("\n".join(body[:3]) + "\n\n").encode())
    (tmp_path / "b.jsonl").write_bytes(("\r\n".join(body[3:])).encode())
    out = R.write_ordered([tmp_path / "a.jsonl", tmp_path / "b.jsonl"], [4, 0, 3, 2, 1], tmp_path / "o" / "run.jsonl")
    read = [json.loads(line) for line in out.read_bytes().split(b"\n") if line]
    assert read == [rows[i] for i in (4, 0, 3, 2, 1)]
    assert not list((tmp_path / "o").glob("*.part"))


@pytest.mark.parametrize("order", [[0, 1], [0, 1, 1], [0, 1, 2, 3]])
def test_an_order_that_drops_or_repeats_a_row_is_refused(tmp_path, order):
    (tmp_path / "a.jsonl").write_text("{}\n{}\n{}\n", encoding="utf-8")
    with pytest.raises(R.RowOrderError, match="exactly once"):
        R.write_ordered([tmp_path / "a.jsonl"], order, tmp_path / "run.jsonl")
    assert not (tmp_path / "run.jsonl").exists()


def test_a_trainer_that_deals_rows_another_way_is_refused():
    R.assert_dealing(per_device=1, dealer=in_turn, **SIZES)
    blocks = lambda rows, per_device, gpus: [  # noqa: E731
        list(range(g * rows // gpus, (g + 1) * rows // gpus)) for g in range(gpus)]
    with pytest.raises(R.RowOrderError, match="balance_rows_across_gpus"):
        R.assert_dealing(per_device=1, dealer=blocks, **SIZES)


# --- in the run ---------------------------------------------------------------


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Two staged epoch files, their lengths, and the run's command for 4 GPUs."""
    monkeypatch.setattr(R, "swift_dealing", in_turn)
    lengths, files = LengthReport(), []
    for epoch in (1, 2):
        path = tmp_path / f"epoch_{epoch}.jsonl"
        path.write_text("".join(json.dumps({"id": f"{epoch}-{n}"}) + "\n" for n in range(40)), encoding="utf-8")
        files.append(str(path))
        lengths.lengths[str(path.resolve())] = lengths_of(40, seed=epoch)
    swift = T.SwiftConfig({"dataset": files, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2},
                          env={"NPROC_PER_NODE": "4"})
    cfg = copy.deepcopy(T.training_config("unified"))
    cfg["batch"]["balance_rows_across_gpus"] = True
    return swift, files, lengths, cfg


def test_the_run_reads_one_ordered_file_and_swift_does_not_shuffle_it(staged):
    swift, files, lengths, cfg = staged
    report = T._arrange_rows(swift, StagedData(epoch_files=files), lengths, cfg)["gpu_balance"]
    [ordered] = swift.args["dataset"]
    ids = [json.loads(line)["id"] for line in Path(ordered).read_text(encoding="utf-8").splitlines()]
    assert sorted(ids) == sorted(f"{e}-{n}" for e in (1, 2) for n in range(40))
    assert swift.args["dataset_shuffle"] is False and swift.args["train_dataloader_shuffle"] is False
    argv = swift.to_cli()
    assert argv[argv.index("--train_dataloader_shuffle") + 1] == "false"
    assert argv[argv.index("--dataset_shuffle") + 1] == "false"
    assert report["gpus"] == 4 and report["rows_per_step"] == 8 and report["rows"] == 80
    assert report["waiting_balanced"] < report["waiting_unbalanced"]


def test_off_or_absent_changes_nothing(staged):
    swift, files, lengths, cfg = staged
    before = copy.deepcopy(swift.args)
    for value in (False, None):
        cfg["batch"]["balance_rows_across_gpus"] = value
        assert T._arrange_rows(swift, StagedData(epoch_files=files), lengths, cfg) is None
    cfg["batch"].pop("balance_rows_across_gpus")
    assert T._arrange_rows(swift, StagedData(epoch_files=files), lengths, cfg) is None
    assert swift.args == before


def test_one_row_read_by_several_gpus_cannot_be_balanced(staged):
    swift, files, lengths, cfg = staged
    swift.args["sequence_parallel_size"] = 2
    with pytest.raises(T.TrainingError, match="sequence_parallel_size"):
        T._arrange_rows(swift, StagedData(epoch_files=files), lengths, cfg)


def test_a_wrong_value_is_refused_before_staging(monkeypatch):
    cfg = copy.deepcopy(T.training_config("unified"))
    cfg["batch"]["balance_rows_across_gpus"] = "yes"
    monkeypatch.setattr(T, "training_config", lambda name=None: cfg)
    with pytest.raises(T.TrainingError, match="balance_rows_across_gpus"):
        T.build_training_config(corpus_paths=[f"e{i}" for i in range(4)], output_dir="/o", train_rows=100)


def test_a_run_does_not_resume_with_the_other_order(monkeypatch):
    import common.config

    cfg = copy.deepcopy(T.training_config("unified"))
    monkeypatch.setattr(common.config, "training_config", lambda name=None: cfg)
    cfg["batch"]["balance_rows_across_gpus"] = False
    off = T._settings_hash()
    cfg["batch"]["balance_rows_across_gpus"] = True
    assert off and T._settings_hash() != off
