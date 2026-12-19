"""Selection and post-training generation cost (review #27, #28).

#27: the finalists' second reading covers only the gate's repeat mode
(image_only), and a pass with fewer candidates than GPUs is sharded across
every GPU - with exactly the calls, and so the scores, it makes unsharded
(a pass with fewer full calls than engines is cut into one smaller call an
engine instead, so none sits idle: smoke on 4x H200, 2026-12-19).

#28: calibration fits from the selected finalist's saved answers, generating
only the rows they do not cover, and only when they were made by the same
checkpoint with the same generation settings.

Synthetic rows and a deterministic backend: no GPU, no weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from artifact_registry import paths
from artifact_registry.blob_client import BlobClient, InMemoryBackend
from evaluation import checkpoint_eval as C
from inference_core.model_runner import EchoBackend, load_model

#: A self-contained line: its report scores the label as it is.
LINE = "cyber"
#: Each document's page text and the policy number it prints.
DOCUMENTS = {"d1": ("HO-1", "Declarations Policy HO-1 Effective 01/01/2026"),
             "d2": ("HO-2", "Declarations Policy HO-2 Effective 01/01/2026"),
             "d3": ("HO-3", "Declarations Policy HO-3 Effective 01/01/2026")}
MODES = ("ocr_plus_image", "noisy_ocr_image", "image_only")
VAL = "corpus/val.jsonl"


def env(value, page=1):
    return {"raw": str(value), "parsed": value, "page_ref": [page]}


def answer(number, effective="01/01/2026"):
    return {"policy": {"policy_number": env(number), "effective_date": env(effective)}}


def row(source, mode, *, synthetic=False, half="calibration"):
    marker = "<page 1 of 1>" if mode == "image_only" else f"<page 1 of 1>\n\n{DOCUMENTS[source][1]}"
    return {"source_id": source, "doc_type": "policy", "lob": [LINE], "modality_mode": mode,
            "sections": "decl", "window_pages": [1], "window_index": 0, "synthetic": synthetic,
            "val_half": half,
            "messages": [{"role": "user", "content": [{"type": "image", "image": f"{source}/page_1.png"},
                                                      {"type": "text", "text": marker}]},
                         {"role": "assistant", "content": json.dumps(answer(DOCUMENTS[source][0]))}]}


def rows(modes=MODES):
    return [row(source, mode, half="calibration" if i % 2 else "threshold")
            for i, source in enumerate(DOCUMENTS) for mode in modes]


def reads(source, mode, adapter):
    """What the stub model answers: right, except checkpoint-20 invents d2's
    number when it reads d2 from the image alone."""
    if adapter and adapter.endswith("checkpoint-20") and source == "d2" and mode == "image_only":
        return answer("ZZ-404-9")
    return answer(DOCUMENTS[source][0])


class RowBackend(EchoBackend):
    """Answers each row by its document, its mode and the adapter; records each call."""

    def __init__(self):
        super().__init__()
        self.batches: list[tuple] = []

    def generate(self, messages, config, adapter=None):
        parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
        source = next(p["image"] for p in parts if p.get("type") == "image").split("/")[0]
        texts = [p.get("text") or "" for p in parts if p.get("type") == "text"]
        mode = "ocr_plus_image" if any("\n\n" in t for t in texts) else "image_only"
        self.response = json.dumps(reads(source, mode, adapter), separators=(",", ":"))
        return super().generate(messages, config, adapter)

    def generate_batch(self, messages_list, configs, adapter=None):
        # Each call: its adapter and its prompts, in the order sent.
        self.batches.append((adapter, tuple(json.dumps(msgs, sort_keys=True) for msgs in messages_list)))
        return super().generate_batch(messages_list, configs, adapter)


@pytest.fixture
def client():
    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="main")


@pytest.fixture
def small_calls(monkeypatch):
    """Two rows a call, so a pass of a few rows makes several calls to shard."""
    from evaluation import validation_generation

    monkeypatch.setattr(validation_generation, "configured_batch_rows", lambda: 2)


def model_for(client, backend=None):
    return load_model("base", client, backend_impl=backend or RowBackend())


def in_process_workers(monkeypatch, client, model):
    """``_spawn`` runs the worker's own entry point here, on ``model``."""
    import inference_core.model_runner as model_runner
    from evaluation import checkpoint_score_worker as W

    monkeypatch.setenv("FIDEON_NO_DETACH", "1")
    monkeypatch.setattr("orchestration.detach.detach_module_if_needed", lambda *a, **k: False)
    monkeypatch.setattr("artifact_registry.blob_client.BlobClient", lambda: client)
    monkeypatch.setattr(model_runner, "load_model", lambda *a, **k: model)
    started = []

    def spawn(command, env, log_path):
        started.append((command, env))
        log_path.write_text("", encoding="utf-8")
        code = W.main(command[3:])
        return SimpleNamespace(poll=lambda: code, returncode=code)

    monkeypatch.setattr(C, "_spawn", spawn)
    return started


# --------------------------------------------------------------------------
# #27 - the repeat reads the gate's repeat mode only
# --------------------------------------------------------------------------

def test_the_second_reading_covers_only_the_repeat_mode(client, small_calls):
    model = model_for(client)
    scorer = C.generation_scorer(rows(), model, repeat=True, repeat_modes=["image_only"])
    metrics = scorer("/ck/checkpoint-10")
    first, = scorer.passes
    assert first["generated"] == 9 and first["repeat"]["generated"] == 3          # 3 image_only rows, not 9
    assert metrics["run_to_run_agreement"] == 1.0 and metrics["document_run_to_run_agreement"] == 1.0
    assert C.generation_cost(scorer)["rows"] == 12


def test_the_repeat_mode_follows_the_gate_and_falls_back_when_the_pass_does_not_read_it():
    from orchestration.pipeline_dag import _selection_settings

    fast = _selection_settings(SimpleNamespace())
    assert fast["selection_document_modes"] == ["ocr_plus_image", "image_only"]
    assert fast["selection_repeat_modes"] == ["image_only"]


@pytest.mark.format_profile("standard")
def test_a_pass_that_does_not_read_the_repeat_mode_reads_all_its_rows_twice():
    from orchestration.pipeline_dag import _selection_settings

    standard = _selection_settings(SimpleNamespace())
    assert standard["selection_document_modes"] == ["ocr_plus_image"]
    assert standard["selection_repeat_modes"] == []


# --------------------------------------------------------------------------
# #27 - the finalists' pass sharded across every GPU
# --------------------------------------------------------------------------

def test_fewer_candidates_than_gpus_are_sharded_and_an_even_count_is_dealt(tmp_path):
    scorer = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1", "2", "3"],
                              work_dir=tmp_path, rows=rows())
    assert scorer.sharded(["/ck/checkpoint-10", "/ck/checkpoint-20"])                  # 2 on 4
    assert scorer.sharded([f"/ck/checkpoint-{s}" for s in (10, 20, 30, 40, 50)])     # 5 on 4
    assert not scorer.sharded([f"/ck/checkpoint-{s}" for s in (10, 20, 30, 40)])     # 4 on 4: dealt
    assert not C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1", "2", "3"],
                                work_dir=tmp_path).sharded(["/ck/checkpoint-10"])    # no rows: dealt


def test_a_sharded_pass_makes_the_same_calls_and_scores_as_the_pass_unsharded(client, small_calls, tmp_path,
                                                                             monkeypatch):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    # Three candidates on two engines (they do not divide, so they are sharded, not dealt), and both passes have
    # at least a full call an engine (9 rows: 5 calls; the second reading's 3: 2), so none is cut smaller
    # (generate_validation(spread=); a smaller pass is the next tests').
    finalists = ["/ck/checkpoint-10", "/ck/checkpoint-20", "/ck/checkpoint-30"]

    alone = RowBackend()
    single = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client, alone), repeat=True,
                           repeat_modes=["image_only"], save_dir=tmp_path / "single")
    expected = {checkpoint: single(checkpoint) for checkpoint in finalists}

    sharded_backend = RowBackend()
    started = in_process_workers(monkeypatch, client, model_for(client, sharded_backend))
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1"],
                                work_dir=tmp_path / "work", repeat=True, repeat_modes=["image_only"],
                                finalists=True, save_dir=tmp_path / "sharded", rows=rows(), poll_seconds=0)
    got = parallel.score_many(finalists)

    assert len(started) == 2                                                   # every GPU, one worker each
    assert {env["CUDA_VISIBLE_DEVICES"] for _c, env in started} == {"0", "1"}
    assert all(command.count("--checkpoint") == 3 for command, _env in started)   # each holds every one
    assert got == expected                                                     # identical scores
    assert expected["/ck/checkpoint-20"]["gate_mirror_accuracy"] < 1.0         # the invention counted
    # Call for call: the same rows in the same calls, shared out between the GPUs.
    assert sorted(sharded_backend.batches) == sorted(alone.batches)
    # And the answers saved for calibration are the same.
    for checkpoint in finalists:
        a = C.saved_pass_paths(tmp_path / "single", checkpoint)["generations"].read_text().splitlines()[1:]
        b = Path(parallel.saved[checkpoint]["generations"]).read_text().splitlines()[1:]
        assert a == b
    # Pieces of a shared queue (user, 2026-11-16), not one fixed share per GPU: every row once, between them.
    shares = [p for p in parallel.passes if p["checkpoint"] == finalists[0]]
    assert len(shares) == 2 * C.PIECES_PER_GPU and sum(p["generated"] for p in shares) == 9
    assert sum(p.get("repeat", {}).get("generated", 0) for p in shares) == 3


def test_a_shard_that_died_fails_its_candidates_with_its_log(client, small_calls, tmp_path, monkeypatch):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    in_process_workers(monkeypatch, client, model_for(client))
    real = C._spawn

    def spawn(command, env, log_path):
        if env["CUDA_VISIBLE_DEVICES"] == "1":
            log_path.write_text("Traceback\nCUDA out of memory\n", encoding="utf-8")
            return SimpleNamespace(poll=lambda: 1, returncode=1)
        return real(command, env, log_path)

    monkeypatch.setattr(C, "_spawn", spawn)
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1", "2"],
                                work_dir=tmp_path, rows=rows(), poll_seconds=0)
    outcomes = parallel.score_many(["/ck/checkpoint-10"])
    failed = outcomes["/ck/checkpoint-10"]
    assert isinstance(failed, C.CheckpointEvalError) and "CUDA out of memory" in str(failed)


def test_generate_validation_shards_partition_the_calls(client, small_calls):
    from evaluation.validation_generation import generate_validation, reading_key

    model = model_for(client)
    whole = generate_validation(rows(), model)
    parts = [generate_validation(rows(), model, shard=(k, 3)) for k in range(3)]
    keys = [reading_key(g.row) for part in parts for g in part]
    assert sorted(keys) == sorted(reading_key(g.row) for g in whole) and len(keys) == len(set(keys))
    with pytest.raises(ValueError, match="shard"):
        generate_validation(rows(), model, shard=(3, 3))


def test_a_pass_too_small_for_the_engines_is_cut_into_one_call_an_engine():
    """Smoke on 4x H200, 2026-12-19: 367 rows in calls of 96 were 4 calls for 12 engines - 8 read nothing."""
    from evaluation.validation_generation import call_size

    assert call_size(367, 96) == 96                    # one engine: as configured
    assert call_size(367, 96, 1) == 96
    assert call_size(367, 96, 12) == 31                # 12 calls: 11 of 31 and one of 26
    assert -(-367 // call_size(367, 96, 12)) == 12
    assert call_size(400, 96, 12) == 34                # the selection sample: 12 calls, not 5
    assert call_size(400, 96, 4) == 50                 # 8 calls, 2 an engine - not 5, one engine making 2
    assert call_size(384, 96, 4) == 96                 # 4 full calls on 4 engines: as configured
    assert call_size(5000, 96, 12) == 84               # 60 calls, 5 an engine - not 53 (4 engines a 5th)
    assert -(-5000 // 84) == 60
    assert call_size(5, 96, 12) == 1                   # fewer rows than engines: one row a call
    assert call_size(0, 96, 12) == 96 and call_size(10, 0, 12) == 1
    for rows, batch, engines in [(367, 96, 12), (400, 96, 4), (1, 96, 12), (97, 96, 2), (2311, 96, 12)]:
        size = call_size(rows, batch, engines)
        assert 1 <= size <= batch
        calls = -(-rows // size)
        assert calls >= min(rows, engines)             # no engine without a call while rows remain


def test_spread_calls_give_every_engine_rows_and_together_are_the_pass(client):
    """9 rows, calls of up to 96, 3 engines sharing 18 queue pieces: before, one piece held the one call and
    two engines had nothing; spread, each of 3 pieces holds a call of 3, and the pieces are the pass, once each."""
    from evaluation.validation_generation import generate_validation, reading_key

    model = model_for(client)
    whole = {reading_key(g.row): g.extraction for g in generate_validation(rows(), model)}
    pieces = 3 * C.PIECES_PER_GPU

    def made(spread):
        backend = RowBackend()
        model = model_for(client, backend)
        parts = [generate_validation(rows(), model, shard=(k, pieces), spread=spread) for k in range(pieces)]
        return parts, [len(batch[1]) for batch in backend.batches]

    before, calls = made(None)
    assert calls == [9] and sum(1 for part in before if part) == 1
    parts, calls = made(3)
    assert calls == [3, 3, 3] and sum(1 for part in parts if part) == 3
    keys = [reading_key(g.row) for part in parts for g in part]
    assert len(keys) == len(set(keys)) == 9                                    # every row once
    assert {reading_key(g.row): g.extraction for part in parts for g in part} == whole
    # The second reading (reversed) is cut the same way, from its own rows.
    backend = RowBackend()
    model = model_for(client, backend)
    again = [generate_validation(rows(), model, shard=(k, pieces), spread=3, order="reversed")
             for k in range(pieces)]
    assert [len(batch[1]) for batch in backend.batches] == [3, 3, 3]
    assert sorted(reading_key(g.row) for part in again for g in part) == sorted(whole)


def test_selection_tells_each_worker_how_many_engines_share_the_pass(client, tmp_path, monkeypatch):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    finalists = ["/ck/checkpoint-10", "/ck/checkpoint-20"]
    alone = RowBackend()
    single = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client, alone))
    expected = {checkpoint: single(checkpoint) for checkpoint in finalists}

    sharded_backend = RowBackend()
    started = in_process_workers(monkeypatch, client, model_for(client, sharded_backend))
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1", "2"],
                                work_dir=tmp_path / "work", finalists=True, save_dir=tmp_path / "sharded",
                                rows=rows(), poll_seconds=0)
    got = parallel.score_many(finalists)
    assert all(command[command.index("--engines") + 1] == "3" for command, _env in started)
    # Each checkpoint's 9 rows in 3 calls of 3 (one an engine), where one engine alone makes one call of 9.
    assert [len(batch[1]) for batch in alone.batches] == [9, 9]
    assert sorted(len(batch[1]) for batch in sharded_backend.batches) == [3] * 6
    assert got == expected                                     # the stub answers alike, so the scores agree
    shares = [p for p in parallel.passes if p["checkpoint"] == finalists[0]]
    assert sum(p["generated"] for p in shares) == 9 and sum(1 for p in shares if p["generated"]) == 3


def test_a_free_worker_takes_another_checkpoints_piece_and_the_passes_still_assemble(client, tmp_path, monkeypatch):
    """Smoke on 4x H200, 2026-12-19: a worker kept its rows for every checkpoint, so engines finished from 06:20 to
    06:57 IST. One queue item is now one piece of ONE checkpoint: here the first worker finds every piece of the
    first checkpoint taken and makes the other two checkpoints'; the second makes the first's. The passes put
    together score as the pass made in one process."""
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    finalists = ["/ck/checkpoint-10", "/ck/checkpoint-20", "/ck/checkpoint-30"]
    single = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client), repeat=True,
                           repeat_modes=["image_only"])
    expected = {checkpoint: single(checkpoint) for checkpoint in finalists}

    sharded_backend = RowBackend()
    started = in_process_workers(monkeypatch, client, model_for(client, sharded_backend))
    real = C._spawn
    held: list[Path] = []

    def spawn(command, env, log_path):
        queue, pieces = Path(command[command.index("--queue") + 1]), int(command[command.index("--shards") + 1])
        if not held:              # the first worker: the first checkpoint's pieces are already taken
            held.extend(queue / f"piece-{item}.claim" for item in range(pieces))
            for claim in held:
                claim.write_text("another worker", encoding="utf-8")
        else:                     # the second: they are free again
            for claim in held:
                claim.unlink()
        return real(command, env, log_path)

    monkeypatch.setattr(C, "_spawn", spawn)
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1"],
                                work_dir=tmp_path / "work", repeat=True, repeat_modes=["image_only"],
                                finalists=True, rows=rows(), poll_seconds=0)
    got = parallel.score_many(finalists)

    assert len(started) == 2 and got == expected
    by_worker = {}
    for command, _env in started:
        out = Path(command[command.index("--out") + 1])
        made = json.loads(out.read_text(encoding="utf-8"))
        by_worker[_env["CUDA_VISIBLE_DEVICES"]] = {c: sum(1 for p in made[c]["pieces"] if p.get("stats", {}).get(
            "generated")) for c in finalists}
    assert by_worker["0"]["/ck/checkpoint-10"] == 0 and by_worker["0"]["/ck/checkpoint-20"] > 0
    assert by_worker["0"]["/ck/checkpoint-30"] > 0
    assert by_worker["1"]["/ck/checkpoint-10"] > 0 and by_worker["1"]["/ck/checkpoint-20"] == 0
    # Every row of every checkpoint once, between the two workers.
    for checkpoint in finalists:
        shares = [p for p in parallel.passes if p["checkpoint"] == checkpoint]
        assert sum(p["generated"] for p in shares) == 9


def test_a_checkpoint_read_whole_is_scored_while_the_others_are_still_read(client, tmp_path, monkeypatch):
    """Smoke on 4x H200, 2026-12-19: the four checkpoints were scored one after another once every GPU had finished
    reading (2 min 52 s, the GPUs idle). Now a checkpoint whose every piece is read is scored while the workers read
    the others; the scores are the ones the pass made in one process gives, and come back in checkpoint order."""
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    finalists = ["/ck/checkpoint-10", "/ck/checkpoint-20", "/ck/checkpoint-30"]
    single = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client), repeat=True,
                           repeat_modes=["image_only"])
    expected = {checkpoint: single(checkpoint) for checkpoint in finalists}

    in_process_workers(monkeypatch, client, model_for(client))
    from evaluation import checkpoint_score_worker as W

    events: list[tuple[str, ...]] = []
    real_score = C.score_pass
    monkeypatch.setattr(C, "score_pass", lambda generations, **kw: events.append(("scored", kw["checkpoint"]))
                        or real_score(generations, **kw))
    held: list[Path] = []

    def spawn(command, env, log_path):
        log_path.write_text("", encoding="utf-8")
        queue, pieces = Path(command[command.index("--queue") + 1]), int(command[command.index("--shards") + 1])
        if not held:
            # The first worker reads the first checkpoint whole now and is still running after: the other two
            # checkpoints' pieces are taken by the second worker, which has read nothing yet.
            held.extend(queue / f"piece-{item}.claim" for item in range(pieces, 3 * pieces))
            for claim in held:
                claim.write_text("another worker", encoding="utf-8")
            code = W.main(command[3:])
            polls = iter([None])
            return SimpleNamespace(poll=lambda: next(polls, code), returncode=code)
        state: dict[str, int] = {}

        def poll():
            if not state:                       # still starting: nothing read
                state["polls"] = 1
                return None
            if "code" not in state:
                for claim in held:
                    claim.unlink()
                events.append(("second worker reads",))
                state["code"] = W.main(command[3:])
            return state["code"]

        return SimpleNamespace(poll=poll, returncode=0)

    monkeypatch.setattr(C, "_spawn", spawn)
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1"],
                                work_dir=tmp_path / "work", repeat=True, repeat_modes=["image_only"],
                                finalists=True, rows=rows(), poll_seconds=0)
    got = parallel.score_many(finalists)

    assert got == expected and list(got) == finalists
    assert events == [("scored", "/ck/checkpoint-10"), ("second worker reads",),
                      ("scored", "/ck/checkpoint-20"), ("scored", "/ck/checkpoint-30")]
    assert [p["checkpoint"] for p in parallel.passes] == sorted(p["checkpoint"] for p in parallel.passes)
    for checkpoint in finalists:
        assert sum(p["generated"] for p in parallel.passes if p["checkpoint"] == checkpoint) == 9
    assert not list((tmp_path / "work").glob("*.part"))                # every worker file written whole


def test_a_checkpoint_is_handed_over_early_only_when_every_piece_is_read_and_none_failed(tmp_path):
    log_path = tmp_path / "w.log"
    whole = {"0": ({"c": {"pieces": [{"piece": 0, "first": "a", "repeat": "b"}]}}, log_path, None),
             "1": ({"c": {"pieces": [{"piece": 1, "first": "a", "repeat": "b"}]}}, log_path, None),
             "2": ({}, log_path, None)}                                  # read nothing of it yet: left out
    assert set(C._read_whole("c", whole, 2, True)) == {"0", "1"}
    assert C._read_whole("c", whole, 3, True) is None                   # piece 2 not read yet
    no_repeat = {**whole, "1": ({"c": {"pieces": [{"piece": 1, "first": "a"}]}}, log_path, None)}
    assert C._read_whole("c", no_repeat, 2, True) is None               # its second reading is not in yet
    assert set(C._read_whole("c", no_repeat, 2, False)) == {"0", "1"}
    failed = {**whole, "1": ({"c": {"pieces": [{"piece": 1, "error": "OSError: disk"}]}}, log_path, None)}
    assert C._read_whole("c", failed, 2, True) is None                  # reported at the end, as before


def test_a_worker_s_file_is_replaced_whole(tmp_path):
    out = tmp_path / "shard-full-gpu0.json"
    out.write_text('{"old": 1}', encoding="utf-8")
    C._write_whole(out, '{"new": 2}')
    assert json.loads(out.read_text(encoding="utf-8")) == {"new": 2}
    assert [p.name for p in tmp_path.iterdir()] == [out.name]
    assert C._worker_results(tmp_path / "none.json") == {}
    (tmp_path / "half.json").write_text('{"c": {"pie', encoding="utf-8")
    assert C._worker_results(tmp_path / "half.json") == {}


def test_the_halves_of_a_window_are_two_readings_merged_in_page_order(client):
    """A window whose answer overran its reservation is built as serving's
    halves (review #38): both keep the window's index, ``window_half`` tells
    them apart - in every key that pairs, saves or shards a reading."""
    from evaluation.validation_generation import (
        ValidationGeneration,
        merged_windows,
        reading_key,
        restored_generation,
    )

    def half(name, pages, number):
        r = row("d1", "ocr_plus_image")
        r.update(window_half=name, window_pages=pages)
        r["messages"][-1]["content"] = json.dumps({"policy": {"policy_number": env(number, pages[0])}})
        return r

    halves = [half("1", [2], "HO-1"), half("0", [1], "HO-1")]
    assert reading_key(halves[0]) != reading_key(halves[1])
    assert reading_key(row("d1", "ocr_plus_image")) not in {reading_key(h) for h in halves}
    generations = [ValidationGeneration(row=h, golden=json.loads(h["messages"][-1]["content"]),
                                        extraction=json.loads(h["messages"][-1]["content"])) for h in halves]
    document, = merged_windows(generations)
    assert [g.row["window_half"] for g in document.members] == ["0", "1"]          # page order
    # Shardable and restorable: two readings, each answer back on its own half.
    scorer = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=["0", "1"],
                              work_dir=Path("."), rows=halves + [row("d2", "ocr_plus_image")])
    assert scorer.sharded(["/ck/checkpoint-10"])
    from evaluation.validation_generation import generation_record

    record = generation_record(generations[0])
    assert restored_generation(halves[0], record).row["window_half"] == "1"


# --------------------------------------------------------------------------
# #28 - calibration fits from the selected finalist's saved answers
# --------------------------------------------------------------------------

def _calibration_ctx(client, loader, selected="/ck/checkpoint-10"):
    from orchestration.pipeline_dag import StageContext

    client.write_text(paths.corpus_scope_eval_split("v1", "val", "policy"),
                      "".join(json.dumps(r) + "\n" for r in rows()))
    client.write_json(paths.checkpoint_selection("v1", scope="policy"), {"selected": selected})
    return StageContext(client=client, controller=None, out_version="v1",  # type: ignore[arg-type]
                        formats=["bf16"], serving_model_loader=loader)


def _save_finalist(client, tmp_path, checkpoint="/ck/checkpoint-10", modes=("ocr_plus_image", "image_only")):
    """The finalists' pass of ``checkpoint`` saved as selection saves it, and the
    selection record pointing at it."""
    scorer = C.generation_scorer(rows(modes), model_for(client), finalists=True, save_dir=tmp_path)
    scorer(checkpoint)
    key = paths.checkpoint_selection("v1", scope="policy")
    client.write_json(key, {**client.read_json(key), "finalist_pass": {
        "saved": True, "checkpoint": checkpoint, "local": scorer.saved[checkpoint]["generations"]}})
    return Path(scorer.saved[checkpoint]["generations"])


def _loader(generated):
    def loader(ctx, fmt):
        backend = RowBackend()
        model = load_model("base", ctx.client, backend_impl=backend)
        original = backend.generate

        def generate(messages, config, adapter=None):
            generated.append(messages)
            return original(messages, config, adapter)

        backend.generate = generate
        return model
    return loader


def _pairs(by_mode):
    """Each mode's halves (calibration.population.samples_by_mode), as comparable rows -
    the span details calibration learns from included."""
    return {(mode, half): sorted((f.field_path, str(f.value), f.r_written, f.top2_margin, ok) for f, ok in pairs)
            for mode, halves in by_mode.items() for half, pairs in halves.items()}


def test_calibration_reuses_the_finalists_answers_and_generates_only_the_other_modes(client, tmp_path):
    from orchestration.pipeline_dag import _collect_calibration_samples

    generated: list = []
    ctx = _calibration_ctx(client, _loader(generated))
    _save_finalist(client, tmp_path)
    samples, how = _collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "finalist_answers+generated"
    assert (how["bf16"]["reused_rows"], how["bf16"]["generated_rows"]) == (6, 3)
    assert len(generated) == 3                                         # the noisy_ocr_image rows only
    # The samples are those a fresh generation of the whole split gives.
    fresh: list = []
    client.write_json(paths.checkpoint_selection("v1", scope="policy"), {"selected": "/ck/checkpoint-10"})
    again, how_again = _collect_calibration_samples(_calibration_ctx(client, _loader(fresh)))
    assert how_again["bf16"]["source"] == "generated" and len(fresh) == 9
    assert _pairs(samples["bf16"]) == _pairs(again["bf16"])
    # By mode, and the saved spans' details survive: r_written is learned from them.
    assert set(samples["bf16"]) == {"ocr_plus_image", "noisy_ocr_image", "image_only"}
    reused = [f for f, _ok in samples["bf16"]["image_only"]["calibration"] + samples["bf16"]["image_only"]["threshold"]]
    assert reused and all(f.r_written is True for f in reused)


def test_answers_made_by_another_checkpoint_are_not_reused(client, tmp_path):
    from orchestration.pipeline_dag import _collect_calibration_samples

    generated: list = []
    ctx = _calibration_ctx(client, _loader(generated), selected="/ck/checkpoint-20")
    _save_finalist(client, tmp_path, checkpoint="/ck/checkpoint-10")
    _samples, how = _collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "generated" and len(generated) == 9
    assert "made by /ck/checkpoint-10" in how["bf16"]["why"]


def test_answers_made_with_other_generation_settings_are_not_reused(client, tmp_path):
    from orchestration.pipeline_dag import _collect_calibration_samples

    generated: list = []
    ctx = _calibration_ctx(client, _loader(generated))
    saved = _save_finalist(client, tmp_path)
    lines = saved.read_text().splitlines()
    header = json.loads(lines[0])
    header["header"]["settings"]["batch_rows"] = 7
    saved.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    _samples, how = _collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "generated" and "other settings" in how["bf16"]["why"]


def test_answers_to_another_split_are_not_reused(client, tmp_path):
    from orchestration.pipeline_dag import _collect_calibration_samples

    generated: list = []
    ctx = _calibration_ctx(client, _loader(generated))
    _save_finalist(client, tmp_path)
    changed = rows()
    changed[0]["messages"][-1]["content"] = json.dumps(answer("HO-1", effective="02/02/2026"))
    client.write_text(paths.corpus_scope_eval_split("v1", "val", "policy"),
                      "".join(json.dumps(r) + "\n" for r in changed))
    _samples, how = _collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "generated" and "another validation split" in how["bf16"]["why"]


def test_reuse_can_be_turned_off_and_nothing_saved_means_generating(client, tmp_path, monkeypatch):
    from orchestration import pipeline_dag

    generated: list = []
    ctx = _calibration_ctx(client, _loader(generated))
    _samples, how = pipeline_dag._collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "generated" and "no finalist answers" in how["bf16"]["why"]
    _save_finalist(client, tmp_path)
    settings = pipeline_dag._selection_settings(ctx)
    monkeypatch.setattr(pipeline_dag, "_selection_settings",
                        lambda c: {**settings, "calibration_reuses_selection": False})
    _samples, how = pipeline_dag._collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "generated" and "off" in how["bf16"]["why"]


def test_the_remaining_rows_are_sharded_across_gpus_on_a_multi_gpu_pod(client, small_calls, tmp_path,
                                                                     monkeypatch):
    """Off the test loader, several GPUs: the rows no saved answer covers are
    generated by the workers, the selected adapter on the base."""
    from orchestration import pipeline_dag

    checkpoint = tmp_path / "run" / "checkpoint-10"        # a checkpoint directory, as selection names it
    checkpoint.mkdir(parents=True)
    ctx = _calibration_ctx(client, None, selected=str(checkpoint))
    _save_finalist(client, tmp_path / "saved", checkpoint=str(checkpoint))
    monkeypatch.setattr(pipeline_dag, "_calibration_gpus", lambda: ["0", "1"])
    monkeypatch.setattr(paths, "staging_root", lambda: str(tmp_path / "staging"))
    import training.stage_data as stage_data

    monkeypatch.setattr(stage_data, "localize_rows", lambda rows_, client_, root: rows_)
    started = in_process_workers(monkeypatch, client, model_for(client))
    client.write_text(paths.corpus_scope_eval_split("v1", "val", "policy"),
                      "".join(json.dumps(r) + "\n" for r in rows()))
    samples, how = pipeline_dag._collect_calibration_samples(ctx)
    assert how["bf16"]["source"] == "finalist_answers+generated" and how["bf16"]["gpus"] == 2
    assert len(started) == 2 and all("--only-keys" in command for command, _env in started)
    assert any(rows for halves in samples["bf16"].values() for rows in halves.values())


def test_every_piece_is_taken_once_and_a_free_worker_takes_more(tmp_path):
    """A shared queue: a slow worker (a hot GPU) takes fewer pieces, and no piece is made twice."""
    import threading
    import time

    queue = tmp_path / "queue"
    queue.mkdir()
    taken: dict[str, list[int]] = {"fast": [], "slow": []}

    def work(name: str, seconds: float) -> None:
        for piece in C.claimed_pieces(queue, 12):
            taken[name].append(piece)
            time.sleep(seconds)

    workers = [threading.Thread(target=work, args=("fast", 0.01)), threading.Thread(target=work, args=("slow", 0.1))]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert sorted(taken["fast"] + taken["slow"]) == list(range(12))
    assert len(taken["fast"]) > len(taken["slow"])
