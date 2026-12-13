"""Checkpoint selection keeps every candidate's sample answers (user, 2026-12-13).

Before, only the two finalists' whole-document answers were saved; the sample
pass that ranks every candidate was scored and thrown away, so a selection could
not be looked at again without the GPU. Now each candidate's sample answers and
error tallies go under ``<save_dir>/sample``. Calibration still fits from the
selected finalist's pass only: a sample pass is never noted in ``saved``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from artifact_registry.blob_client import BlobClient, InMemoryBackend
from evaluation import checkpoint_eval as C
from tests.test_review_selection_sharding import VAL, in_process_workers, model_for, rows


@pytest.fixture
def client():
    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="main")


@pytest.fixture
def small_calls(monkeypatch):
    """Two rows a call, as the sharding tests use."""
    from evaluation import validation_generation

    monkeypatch.setattr(validation_generation, "configured_batch_rows", lambda: 2)

CANDIDATES = ["/ck/checkpoint-10", "/ck/checkpoint-20"]


def _saved_rows(path: Path) -> tuple[dict, list[dict]]:
    from evaluation.validation_generation import read_generations

    return read_generations(path.read_text(encoding="utf-8"))


def test_the_sample_pass_saves_each_candidates_answers_apart_from_the_finalists(client, small_calls, tmp_path):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    scorer = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client), sample_rows=3,
                           full_modes=["ocr_plus_image", "image_only"], save_dir=tmp_path / "finalists")
    for checkpoint in CANDIDATES:
        scorer(checkpoint)

    for checkpoint in CANDIDATES:
        files = C.sample_pass_paths(tmp_path / "finalists", checkpoint)
        assert files["generations"].parent == tmp_path / "finalists" / "sample"
        header, records = _saved_rows(files["generations"])
        assert header["checkpoint"] == checkpoint and header["rows"] == len(records) == 3
        assert json.loads(files["tallies"].read_text(encoding="utf-8"))["checkpoint"] == checkpoint
        # Not a finalist pass: nothing for calibration to fit from.
        assert not C.saved_pass_paths(tmp_path / "finalists", checkpoint)["generations"].exists()
    assert scorer.saved == {}

    # The finalists' pass still saves where calibration reads it, and notes it.
    scorer.full(CANDIDATES[1])
    assert set(scorer.full.saved) == {CANDIDATES[1]}
    assert Path(scorer.full.saved[CANDIDATES[1]]["generations"]).parent == tmp_path / "finalists"


def test_no_save_dir_saves_nothing(client, small_calls, tmp_path):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    scorer = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client), sample_rows=3,
                           full_modes=["ocr_plus_image"])
    scorer(CANDIDATES[0])
    assert not any(tmp_path.rglob("*.jsonl"))


def test_a_save_that_fails_never_fails_the_score(client, small_calls, tmp_path, monkeypatch):
    from evaluation import validation_generation

    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    scorer = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client), sample_rows=3,
                           full_modes=["ocr_plus_image"], save_dir=tmp_path / "finalists")

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(validation_generation, "write_generations", broken)
    assert scorer(CANDIDATES[0])["field_normalized_match"] >= 0.0


def test_parallel_workers_save_the_sample_pass_too(client, small_calls, tmp_path, monkeypatch):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    started = in_process_workers(monkeypatch, client, model_for(client))
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=3, gpus=["0", "1"],
                                work_dir=tmp_path / "work", save_dir=tmp_path / "finalists", rows=rows(),
                                poll_seconds=0)
    got = parallel.score_many(CANDIDATES)   # two candidates on two GPUs: dealt, one each

    assert all("--save-dir" in command for command, _env in started)
    assert set(got) == set(CANDIDATES) and not any(isinstance(v, BaseException) for v in got.values())
    for checkpoint in CANDIDATES:
        assert C.sample_pass_paths(tmp_path / "finalists", checkpoint)["generations"].is_file()
    assert parallel.saved == {}             # a sample pass is never calibration's
