"""Several reading engines on one GPU for selection, calibration and the gate (inference_core.engine_slots,
time change 11). The engines and their answers here are stand-ins; the pod check reads 400 validation rows
with one engine a GPU and with three, and compares answers and time."""

from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path

import pytest

from evaluation import checkpoint_eval as C
from inference_core import engine_slots as E
from tests.test_review_selection_sharding import VAL, in_process_workers, model_for, rows

pytestmark = pytest.mark.shipped_engine_slots


@pytest.fixture
def client():
    from artifact_registry.blob_client import BlobClient, InMemoryBackend

    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="main")


@pytest.fixture
def small_calls(monkeypatch):
    """Two rows a call, so a pass of a few rows makes several calls to share (as in
    tests/test_review_selection_sharding.py)."""
    from evaluation import validation_generation

    monkeypatch.setattr(validation_generation, "configured_batch_rows", lambda: 2)


def _with(monkeypatch, **evaluation):
    """The training config with ``evaluation`` settings changed."""
    import common.config

    real = common.config._profiled_training_config

    def changed(name, profile):
        cfg = copy.deepcopy(real(name, profile))
        cfg.setdefault("evaluation", {}).update(evaluation)
        return cfg

    monkeypatch.setattr(common.config, "_profiled_training_config", changed)


def test_shipped_three_engines_a_gpu():
    # On since 2026-12-18 (user decision); the pod check must pass before the full run.
    assert E.engines_per_gpu() == 3


def test_unset_or_null_is_one_engine_a_gpu(monkeypatch):
    _with(monkeypatch, engines_per_gpu=None)
    assert E.engines_per_gpu() == 1
    assert E.slots(["0", "1"]) == ["0", "1"]


@pytest.mark.parametrize("bad", [0, -1, 9, 1.5, "3", True])
def test_a_setting_the_pipeline_cannot_run_with_is_refused(monkeypatch, bad):
    _with(monkeypatch, engines_per_gpu=bad)
    with pytest.raises(E.EngineSlotsError, match="engines_per_gpu"):
        E.engines_per_gpu()


def test_slots_give_every_card_its_first_engine_first():
    assert E.slots(["0", "1"], 3) == ["0", "1", "0#1", "1#1", "0#2", "1#2"]
    assert E.slots([], 3) == []
    assert [E.slot_gpu(s) for s in E.slots(["2"], 3)] == ["2", "2", "2"]
    assert [E.slot_engine(s) for s in E.slots(["2"], 3)] == [0, 1, 2]
    assert [E.slot_name(s) for s in E.slots(["2"], 3)] == ["2", "2-e1", "2-e2"]


def test_each_engine_takes_its_share_of_the_card_never_more():
    assert E.memory_share(3, 0.90) == 0.3
    assert E.memory_share(2, 0.90) == 0.45
    assert E.memory_share(1, 0.90) == 0.9
    assert E.memory_share(7, 0.90) * 7 <= 0.90


def test_an_engine_alone_on_its_card_starts_as_before(tmp_path):
    env = E.slot_env("1", ["0", "1", "0#1"], tmp_path)
    assert env == {"CUDA_VISIBLE_DEVICES": "1"}


def test_engines_sharing_a_card_get_its_share_and_one_turn(tmp_path):
    started = ["0", "1", "0#1", "1#1", "0#2", "1#2"]
    envs = [E.slot_env(slot, started, tmp_path / "turns") for slot in started]
    assert [env["CUDA_VISIBLE_DEVICES"] for env in envs] == ["0", "1", "0", "1", "0", "1"]
    assert {env[E.SHARE_ENV] for env in envs} == {"0.300"}
    assert {env[E.TURN_ENV] for env in envs if env["CUDA_VISIBLE_DEVICES"] == "0"} == {
        str(tmp_path / "turns" / "gpu0.turn")}
    assert envs[1][E.TURN_ENV] != envs[0][E.TURN_ENV]                  # each card its own turn
    assert (tmp_path / "turns").is_dir()


def test_the_engine_reads_its_share_from_its_environment(monkeypatch):
    monkeypatch.delenv(E.SHARE_ENV, raising=False)
    assert E.utilization(0.90) == 0.90
    monkeypatch.setenv(E.SHARE_ENV, "0.300")
    assert E.utilization(0.90) == 0.3


def test_no_turn_to_take_without_one(monkeypatch):
    monkeypatch.delenv(E.TURN_ENV, raising=False)
    with E.card_turn(sleep=lambda s: pytest.fail("waited")):
        pass


@pytest.mark.skipif(sys.platform == "win32", reason="the card's turn is a Linux file lock (the pod)")
def test_a_card_s_engines_start_one_at_a_time(monkeypatch, tmp_path):
    import fcntl

    turn = tmp_path / "gpu0.turn"
    monkeypatch.setenv(E.TURN_ENV, str(turn))
    with turn.open("a+") as other:
        fcntl.flock(other.fileno(), fcntl.LOCK_EX)                     # another engine is starting
        waited = []
        with E.card_turn(seconds=0, sleep=waited.append):            # gives up at once: starts anyway, said
            pass
        fcntl.flock(other.fileno(), fcntl.LOCK_UN)
    with (E.card_turn(sleep=lambda s: pytest.fail("waited for a free turn")), turn.open("a+") as again,
          pytest.raises(OSError)):
        fcntl.flock(again.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)       # held while this one starts
    with turn.open("a+") as after:
        fcntl.flock(after.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)       # and let go after


def test_the_engine_is_built_with_its_share_inside_the_card_s_turn(monkeypatch):
    from inference_core import model_runner
    from inference_core.runner_config import load_runner_config

    built, turns = [], []

    class LLM:
        def __init__(self, **kwargs):
            assert turns == ["in"]                                    # built while the turn is held
            built.append(kwargs)

    class Turn:
        def __enter__(self):
            turns.append("in")

        def __exit__(self, *exc):
            turns.append("out")

    vllm = types.ModuleType("vllm")
    vllm.LLM = LLM
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr("inference_core.vllm_patches.patch_qwen3_vl_lora", lambda: None)
    monkeypatch.setattr("inference_core.vllm_patches.patch_for_engine_process", lambda: None)
    monkeypatch.setattr("common.gpu.require_cuda", lambda what: None)
    monkeypatch.setattr(model_runner, "repeatable_engine_settings", lambda config: {})
    monkeypatch.setattr(model_runner, "structured_outputs_params", lambda: None)
    monkeypatch.setattr(E, "card_turn", Turn)
    monkeypatch.setenv(E.SHARE_ENV, "0.300")
    config = load_runner_config("vllm")
    monkeypatch.setattr(type(config), "assert_logprobs_are_the_models_own", lambda self: None)
    backend = model_runner.VLLMBackend.__new__(model_runner.VLLMBackend)
    backend.resolved, backend.config, backend._engine, backend._own_process = (
        {"tag": "base", "base_model": "/models/base"}, config, None, False)
    backend._load(config)
    assert turns == ["in", "out"]
    assert built[0]["gpu_memory_utilization"] == 0.3 and built[0]["model"] == "/models/base"


def _engine_with_core(core):
    from inference_core import model_runner
    from inference_core.runner_config import RunnerConfig

    backend = model_runner.VLLMBackend({"tag": "v3"}, RunnerConfig())
    backend._engine = types.SimpleNamespace(llm_engine=types.SimpleNamespace(engine_core=core))
    backend._own_process = True
    return backend


def test_an_engine_hands_its_memory_back_inside_the_card_s_turn(monkeypatch):
    # The smoke gate on 4x H200 (2026-12-19): an engine that finished its piece exited while the card's other
    # engine was starting; vLLM's start then failed ("Error in memory profiling") and the document's windows were
    # read again in halves. Stopping now takes the card's turn as starting does.
    events = []

    class Turn:
        def __init__(self, **kwargs):
            self.doing = kwargs.get("doing", "starting")

        def __enter__(self):
            events.append(f"turn for {self.doing}")

        def __exit__(self, *exc):
            events.append("turn let go")

    monkeypatch.setattr(E, "card_turn", Turn)
    backend = _engine_with_core(types.SimpleNamespace(shutdown=lambda: events.append("engine process ended")))
    backend.close()
    assert events == ["turn for stopping", "engine process ended", "turn let go"]
    assert backend._engine is None
    backend.close()                                                     # nothing left: no turn taken again
    assert events == ["turn for stopping", "engine process ended", "turn let go"]


@pytest.mark.skipif(sys.platform == "win32", reason="the card's turn is a Linux file lock (the pod)")
def test_an_engine_waits_to_stop_while_another_on_its_card_starts(monkeypatch, tmp_path):
    import fcntl
    import threading

    turn = tmp_path / "gpu0.turn"
    monkeypatch.setenv(E.TURN_ENV, str(turn))
    stopped = threading.Event()
    backend = _engine_with_core(types.SimpleNamespace(shutdown=stopped.set))
    with turn.open("a+") as starting:
        fcntl.flock(starting.fileno(), fcntl.LOCK_EX)                  # the card's other engine is starting
        closing = threading.Thread(target=backend.close)
        closing.start()
        assert not stopped.wait(3.0)                                    # its memory stays put meanwhile
        fcntl.flock(starting.fileno(), fcntl.LOCK_UN)                  # that engine is up
    closing.join(10.0)
    assert stopped.is_set() and not closing.is_alive()


def test_the_turn_is_held_until_the_engine_s_process_has_ended():
    # vLLM 0.11.0's shutdown waits 5 s, then sends SIGKILL and returns at once: a process still dying would free
    # its memory after the turn was let go.
    from inference_core import model_runner

    class Proc:
        pid = 4242

        def __init__(self):
            self.alive, self.joined = True, []

        def is_alive(self):
            return self.alive

        def join(self, timeout):
            self.joined.append(timeout)
            self.alive = False

    dying, gone = Proc(), Proc()
    gone.alive = False
    core = types.SimpleNamespace(resources=types.SimpleNamespace(
        engine_manager=types.SimpleNamespace(processes=[dying, gone])))
    model_runner._wait_for_engine_processes(core, seconds=30)
    assert len(dying.joined) == 1 and 0 < dying.joined[0] <= 30 and gone.joined == []
    model_runner._wait_for_engine_processes(types.SimpleNamespace(), seconds=30)   # nothing to wait for: fine


def test_the_readings_after_training_run_on_every_engine(monkeypatch):
    from orchestration import pipeline_dag

    monkeypatch.setattr(C, "scoring_gpus", lambda: ["0"])
    monkeypatch.setattr("training.train.training_gpus", lambda distributed: 1)
    assert pipeline_dag._calibration_gpus() == ["0", "0#1", "0#2"]    # one H200: three engines, in parallel
    monkeypatch.setattr(C, "scoring_gpus", lambda: ["0", "1", "2", "3"])
    monkeypatch.setattr("training.train.training_gpus", lambda distributed: 4)
    assert len(pipeline_dag._calibration_gpus()) == 12


def test_the_engines_setting_is_not_in_the_run_fingerprint(monkeypatch):
    from training import train as T

    shipped = T._settings_hash()
    _with(monkeypatch, engines_per_gpu=1)
    assert T._settings_hash() == shipped


def test_candidates_dealt_to_three_engines_on_one_card(tmp_path, monkeypatch):
    started = []

    class Worker:
        def __init__(self, command, env):
            self.command, self.env, self.returncode = command, env, 0
            out = Path(command[command.index("--out") + 1])
            share = [command[i + 1] for i, a in enumerate(command) if a == "--checkpoint"]
            out.write_text(json.dumps({c: {"metrics": {"field_normalized_match": 0.5}} for c in share}))

        def poll(self):
            return 0

    monkeypatch.setattr(C, "_spawn", lambda c, e, p: started.append((Worker(c, e), p)) or started[-1][0])
    checkpoints = [f"/out/checkpoint-{s}" for s in (10, 20, 30)]
    scorer = C.ParallelScorer(val_path="v", images_root=None, sample_rows=0, gpus=E.slots(["0"], 3),
                              work_dir=tmp_path, poll_seconds=0)
    outcomes = scorer.score_many(checkpoints)
    assert all(outcomes[c] == {"field_normalized_match": 0.5} for c in checkpoints)
    assert [w.env["CUDA_VISIBLE_DEVICES"] for w, _log in started] == ["0", "0", "0"]
    assert {w.env[E.SHARE_ENV] for w, _log in started} == {"0.300"}
    assert len({log for _w, log in started}) == 3                      # a log each, none overwritten
    assert len({w.command[w.command.index("--out") + 1] for w, _log in started}) == 3


def test_one_candidate_on_a_shared_card_takes_the_whole_card(tmp_path, monkeypatch):
    started = []

    class Worker:
        returncode = 0

        def __init__(self, command, env):
            self.env = env
            out = Path(command[command.index("--out") + 1])
            out.write_text(json.dumps({"/out/checkpoint-10": {"metrics": {"field_normalized_match": 0.5}}}))

        def poll(self):
            return 0

    monkeypatch.setattr(C, "_spawn", lambda c, e, p: started.append(Worker(c, e)) or started[-1])
    scorer = C.ParallelScorer(val_path="v", images_root=None, sample_rows=0, gpus=E.slots(["0"], 3),
                              work_dir=tmp_path, poll_seconds=0)
    scorer.score_many(["/out/checkpoint-10"])
    assert len(started) == 1 and E.SHARE_ENV not in started[0].env  # alone on its card: 0.90, as before


def test_a_pass_shared_by_three_engines_on_one_card_scores_as_one_engine_does(client, small_calls, tmp_path,
                                                                             monkeypatch):
    client.write_text(VAL, "\n".join(json.dumps(r) for r in rows()))
    finalists = ["/ck/checkpoint-10", "/ck/checkpoint-20"]
    single = C.vllm_scorer(client=client, val_path=VAL, model=model_for(client), repeat=True,
                           repeat_modes=["image_only"], save_dir=tmp_path / "single")
    expected = {checkpoint: single(checkpoint) for checkpoint in finalists}

    started = in_process_workers(monkeypatch, client, model_for(client))
    parallel = C.ParallelScorer(val_path=VAL, images_root=None, sample_rows=0, gpus=E.slots(["0"], 3),
                                work_dir=tmp_path / "work", repeat=True, repeat_modes=["image_only"],
                                finalists=True, save_dir=tmp_path / "sharded", rows=rows(), poll_seconds=0)
    got = parallel.score_many(finalists)
    assert got == expected
    assert [env["CUDA_VISIBLE_DEVICES"] for _c, env in started] == ["0", "0", "0"]
    assert {env[E.SHARE_ENV] for _c, env in started} == {"0.300"}
    assert len({command[command.index("--out") + 1] for command, _env in started}) == 3


def test_the_gate_s_readings_on_three_engines_of_one_card(monkeypatch, tmp_path):
    from evaluation import golden_eval
    from tests.test_gate_on_every_gpu import FakeProc, _docs

    docs = _docs({"a": 9, "b": 7, "c": 5, "d": 3, "e": 1})
    monkeypatch.setenv("FIDEON_GATE_CACHE", "1")
    monkeypatch.setattr(golden_eval, "_refuse_interrupted_freeze", lambda client, tenant: None)
    monkeypatch.setattr(golden_eval, "gate_documents", lambda client, tenant, lines: docs)
    monkeypatch.setattr(golden_eval, "gate_reading_key", lambda **kw: "k")
    monkeypatch.setattr("evaluation.reading_cache.default_root", lambda: tmp_path / "cache")
    started = []

    def spawn(command, env, log_path):
        started.append((env, log_path))
        return FakeProc(Path(command[command.index("--out") + 1]), {"ok": True, "summary": "fine"}, 0)

    monkeypatch.setattr("evaluation.checkpoint_eval._spawn", spawn)
    done = golden_eval.read_on_every_gpu(
        object(), version="v1", corpus_version="v1", tenant_id="default", calibrators=None, thresholds=None,
        lines=None, adapter_checkpoint="checkpoint-857", adapter="/ckpt", label="policy-v1:bf16",
        gpus=E.slots(["0"], 3), work_dir=tmp_path / "work", poll_seconds=0, sleep=lambda s: None)
    assert [env["CUDA_VISIBLE_DEVICES"] for env, _log in started] == ["0", "0", "0"]
    assert {env[E.SHARE_ENV] for env, _log in started} == {"0.300"}
    assert len({log for _env, log in started}) == 3
    assert set(done["workers"]) == {"0", "0#1", "0#2"}

