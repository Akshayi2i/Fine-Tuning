"""The manual command's parent run (2026-12-21): ``training.train --parent-run-id``.

Continued by hand with ``--continue-from`` alone, a run named no parent run:
rehearsal switched itself off and the weak-field/section repeats read the
promoted release's errors - or none, with nothing promoted - so the levers asked
for trained nothing. ``--parent-run-id`` names the run, ``check_parent_run``
proves it is the one the weights came from, and ``train`` refuses the levers on a
run continued by hand without it. Synthetic data only.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import registry_utils.query_registry as query_registry
import training.corpus_view as corpus_view
import training.train as T
from artifact_registry import paths
from artifact_registry.blob_client import BlobClient, InMemoryBackend
from common.config import base_model_config

WEIGHTS = b"the parent's selected checkpoint"
ERRORS = {"version": 1, "by_field": {}, "by_line": {"auto": {"values": 100, "wrong": 5, "missed": 3, "invented": 1}}}


def _base() -> str:
    base = base_model_config()["model"]
    return f"{base['model_id']}@{base['revision']}"


@pytest.fixture
def client() -> BlobClient:
    c = BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")
    c.write_bytes(f"{paths.scoped_adapter_dir('policy', 'v5')}/adapter_model.safetensors", WEIGHTS)
    return c


@pytest.fixture
def adapter(tmp_path: Path) -> Path:
    """--continue-from: a local copy of the parent's packaged adapter."""
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(WEIGHTS)
    return tmp_path


@pytest.fixture
def parent(monkeypatch):
    """policy-v5 exists, on this base model, and its chain trained t1 and t2."""
    state = {"base": _base(), "trained": {"t1", "t2"}, "unread": None, "missing": False}

    def get(run_id, _client):
        if state["missing"]:
            raise FileNotFoundError(run_id)
        return SimpleNamespace(dependencies=SimpleNamespace(base_model=state["base"]))

    monkeypatch.setattr(query_registry, "get", get)
    monkeypatch.setattr(corpus_view, "chain_trained_documents",
                        lambda _c, _run, _t=None: (set(state["trained"]), state["unread"]))
    return state


CORPUS = {"source_ids_by_split": {"train": ["t1", "t2"], "val": ["v1"], "test": ["x1"]}}


def check(client, continue_from, *, run="policy-v5", corpus=CORPUS, **kw):
    kw.setdefault("out_version", "v6")
    return T.check_parent_run(run, None if continue_from is None else str(continue_from), client, corpus, **kw)


# --------------------------------------------------------------------------
# check_parent_run
# --------------------------------------------------------------------------


def test_the_parent_s_own_adapter_passes_and_the_id_comes_back_normalised(client, adapter, parent):
    assert check(client, adapter, run=" Policy-V5 ") == "policy-v5"


def test_a_parent_needs_weights_to_continue(client, parent):
    with pytest.raises(T.TrainingError, match="needs --continue-from"):
        check(client, None)


@pytest.mark.parametrize("given", ["v5", "adapters/scope/policy/v5", "extractor-v5", ""])
def test_only_a_run_id_of_this_adapter_is_a_parent(client, adapter, parent, given):
    with pytest.raises(T.TrainingError, match="run id of the policy adapter"):
        check(client, adapter, run=given)


def test_a_run_is_not_its_own_parent(client, adapter, parent):
    with pytest.raises(T.TrainingError, match="this run itself"):
        check(client, adapter, run="policy-v6", out_version="v6")


def test_an_unreadable_manifest_is_refused(client, adapter, parent):
    parent["missing"] = True
    with pytest.raises(T.TrainingError, match="run manifest of policy-v5 cannot be read"):
        check(client, adapter)


def test_a_parent_on_another_base_model_is_refused(client, adapter, parent):
    parent["base"] = "someone/else@abc"
    with pytest.raises(T.TrainingError, match="trained on base someone/else@abc"):
        check(client, adapter)


def test_an_unreadable_chain_is_refused_rather_than_assumed_clean(client, adapter, parent):
    parent["unread"] = "a manifest is gone"
    with pytest.raises(T.TrainingError, match="a manifest is gone"):
        check(client, adapter)


def test_a_corpus_that_does_not_list_its_splits_is_refused(client, adapter, parent):
    with pytest.raises(T.TrainingError, match="source_ids_by_split"):
        check(client, adapter, corpus={})


@pytest.mark.parametrize("split", ["val", "test"])
def test_a_document_the_parent_trained_on_in_validation_or_test_is_refused(client, adapter, parent, split):
    corpus = {"source_ids_by_split": {"train": ["t1"], "val": ["v1"], "test": ["x1"]}}
    corpus["source_ids_by_split"][split].append("t2")
    with pytest.raises(T.TrainingError, match=f"{split}: 1 \\(t2\\)"):
        check(client, adapter, corpus=corpus)


def test_a_lever_that_steers_needs_the_parent_s_validation_errors(client, adapter, parent):
    with pytest.raises(T.TrainingError, match="no validation errors to steer by"):
        check(client, adapter, needs_errors=True)
    client.write_json(paths.validation_errors_key("policy-v5"), ERRORS)
    assert check(client, adapter, needs_errors=True) == "policy-v5"


def test_other_weights_than_the_parent_s_packaged_adapter_are_refused(client, adapter, parent):
    (adapter / "adapter_model.safetensors").write_bytes(b"another checkpoint")
    with pytest.raises(T.TrainingError, match="other weights than policy-v5's packaged adapter"):
        check(client, adapter)


def test_weights_are_compared_by_content_when_the_store_records_no_md5(client, adapter, parent, monkeypatch):
    monkeypatch.setattr(client, "md5", lambda _key: None)
    assert check(client, adapter) == "policy-v5"
    (adapter / "adapter_model.safetensors").write_bytes(b"another checkpoint")
    with pytest.raises(T.TrainingError, match="other weights"):
        check(client, adapter)


def test_a_parent_with_no_packaged_adapter_is_refused(adapter, parent):
    bare = BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")
    with pytest.raises(T.TrainingError, match="no packaged adapter"):
        check(bare, adapter)


def test_a_dry_run_checks_everything_but_the_weights_it_cannot_see(client, parent, tmp_path):
    assert check(client, tmp_path / "on-the-pod", dry_run=True) == "policy-v5"
    with pytest.raises(T.TrainingError, match="holds no adapter_model.safetensors"):
        check(client, tmp_path / "on-the-pod")


# --------------------------------------------------------------------------
# train(): the levers on a run continued by hand need the parent
# --------------------------------------------------------------------------


LEVERS = [{"retrain_weak_fields": 3}, {"retrain_weak_sections": ["coverages"]},
          {"rehearsal_old_share": 0.4}, {"rehearsal_old_share": 0.4, "rehearsal_weight_by_line_errors": True}]


@pytest.mark.parametrize("lever", LEVERS)
def test_train_refuses_the_levers_on_a_run_continued_by_hand_without_a_parent(lever):
    with pytest.raises(T.TrainingError, match="needs --parent-run-id"):
        T.train(corpus_version="v5", out_version="v6", client=object(), corpus_manifest={},
                data_stats=object(), continue_from="/adapters/v5", **lever)


@pytest.mark.parametrize("lever", LEVERS)
def test_with_the_parent_the_levers_reach_the_view_with_it(monkeypatch, lever):
    seen = {}

    class Reached(Exception):
        pass

    def view(*_a, **kw):
        seen.update(kw)
        raise Reached

    monkeypatch.setattr(T, "validate_all", lambda **_k: None)
    import training.data_mix as data_mix
    monkeypatch.setattr(data_mix, "assert_corpus_mix", lambda _m: None)
    monkeypatch.setattr(T, "materialize", view)
    with pytest.raises(Reached):
        T.train(corpus_version="v5", out_version="v6", client=object(), corpus_manifest={},
                data_stats=object(), continue_from="/adapters/v5", parent_run_id="policy-v5",
                dry_run=True, **lever)
    assert seen["parent_run_id"] == "policy-v5"


def test_a_fresh_run_is_not_asked_for_a_parent():
    """Unchanged: without --continue-from there is no parent to name, and the guard does not apply."""
    with pytest.raises(Exception) as caught:
        T.train(corpus_version="v5", out_version="v6", client=object(), corpus_manifest={},
                data_stats=object(), retrain_weak_fields=3)
    assert "--parent-run-id" not in str(caught.value)


# --------------------------------------------------------------------------
# The CLI
# --------------------------------------------------------------------------


def _cli(monkeypatch, argv):
    calls = {}

    class _Client:
        def read_json(self, _key):
            return {"example_counts": {}, "source_ids_by_split": CORPUS["source_ids_by_split"]}

    import orchestration.detach as detach
    monkeypatch.setattr(detach, "detach_module_if_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(T, "BlobClient", lambda: _Client())
    monkeypatch.setattr(T, "count_examples", lambda *_a, **_k: 0)
    monkeypatch.setattr(T, "train", lambda **kw: calls.setdefault("train", kw))
    monkeypatch.setattr(T, "benchmark", lambda **kw: calls.setdefault("benchmark", kw))

    def checked(run, continue_from, _client, corpus, **kw):
        calls["check"] = {"run": run, "continue_from": continue_from, "corpus": corpus, **kw}
        return run.strip().lower()

    monkeypatch.setattr(T, "check_parent_run", checked)
    assert T.main(argv) == 0
    return calls


def test_the_cli_checks_the_parent_and_hands_it_to_the_run(monkeypatch):
    calls = _cli(monkeypatch, ["--corpus", "v5", "--out-version", "v6", "--continue-from", "/adapters/v5",
                               "--parent-run-id", "Policy-v5", "--rehearsal-weight-by-line-errors",
                               "--rehearsal-old-share", "0.45"])
    assert calls["check"]["run"] == "Policy-v5" and calls["check"]["continue_from"] == "/adapters/v5"
    assert calls["check"]["needs_errors"] is True and calls["check"]["out_version"] == "v6"
    assert calls["train"]["parent_run_id"] == "policy-v5"
    assert calls["train"]["rehearsal_old_share"] == 0.45


def test_the_cli_without_a_parent_checks_nothing_and_passes_none(monkeypatch):
    calls = _cli(monkeypatch, ["--corpus", "v5", "--out-version", "v6"])
    assert "check" not in calls and calls["train"]["parent_run_id"] is None


def test_a_parent_with_no_steering_lever_does_not_need_errors(monkeypatch):
    calls = _cli(monkeypatch, ["--corpus", "v5", "--out-version", "v6", "--continue-from", "/a",
                               "--parent-run-id", "policy-v5"])
    assert calls["check"]["needs_errors"] is False


def test_the_benchmark_gets_the_parent_too(monkeypatch):
    calls = _cli(monkeypatch, ["--corpus", "v5", "--out-version", "v6", "--continue-from", "/a",
                               "--parent-run-id", "policy-v5", "--benchmark-steps", "30"])
    assert calls["benchmark"]["parent_run_id"] == "policy-v5" and "train" not in calls


def test_the_errors_record_shape_the_tests_use_is_one_the_view_reads(client):
    """ERRORS above is a record load_validation_errors accepts, so the needs_errors test proves the real reader."""
    client.write_text(paths.validation_errors_key("policy-v5"), json.dumps(ERRORS))
    errors, why = corpus_view.load_validation_errors(client, "policy-v5")
    assert errors == ERRORS and why is None
