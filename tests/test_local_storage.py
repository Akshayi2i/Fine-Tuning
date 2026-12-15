"""The local store: a run's stages keep their data on the machine's own disk.

Decision 2026-12-13 (user): Azure only for the first pull of source data and the
final save of the adapter; between stages, nothing goes through Azure. Every stage
still uses BlobClient, so the local backend must behave as the Azure one does -
same keys, same listing, a whole blob or none - and the run must not ask for an
Azure login it no longer uses.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from artifact_registry import paths
from artifact_registry.blob_client import (
    AccessDeniedError,
    BlobClient,
    BlobError,
    InMemoryBackend,
    LocalBackend,
    local_store_root,
    storage_from_environment,
    uses_local_storage,
)
from orchestration.pipeline_dag import assert_storage_ready
from orchestration.runpod_controller import LocalBackend as LocalPods
from orchestration.runpod_controller import RunPodController
from scripts.save_to_azure import save_dir, save_prefixes
from tests.test_orchestration import make_context

KEYS = ("corpus/t/v1/train/epoch_1.jsonl", "corpus/t/v1/val/val.jsonl", "corpus/t/v10/train/epoch_1.jsonl",
        "labels/a.json", "top.json")


@pytest.fixture(autouse=True)
def clean_storage_environment(monkeypatch):
    for name in ("FIDEON_STORAGE", "FIDEON_LOCAL_STORE", "AZURE_STORAGE_SAS_TOKEN", "AZURE_RAW_SAS_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def local(tmp_path) -> LocalBackend:
    return LocalBackend(tmp_path / "store")


# --------------------------------------------------------------------------
# The backend behaves as the others do
# --------------------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["", "corpus", "corpus/", "corpus/t/v1", "corpus/t/v1/", "corpus/t/v1/tr",
                                    "labels/a", "nothing/", "top"])
def test_a_listing_is_the_same_as_the_in_memory_store_gives(local, prefix):
    memory = InMemoryBackend()
    for key in KEYS:
        local.write("main", key, key.encode())
        memory.write("main", key, key.encode())

    assert list(local.list("main", prefix)) == list(memory.list("main", prefix))


def test_what_is_written_is_read_back_and_survives_a_new_backend(tmp_path):
    LocalBackend(tmp_path).write("main", "a/b/c.json", b'{"x": 1}')

    again = LocalBackend(tmp_path)
    assert again.read("main", "a/b/c.json") == b'{"x": 1}'
    assert again.exists("main", "a/b/c.json") and not again.exists("main", "a/b")
    assert (tmp_path / "main" / "a" / "b" / "c.json").is_file()


def test_a_write_replaces_the_whole_blob_and_leaves_no_partial_file(local):
    local.write("main", "k.txt", b"a long first version")
    local.write("main", "k.txt", b"short")

    assert local.read("main", "k.txt") == b"short"
    assert [p.name for p in (local.root / "main").iterdir()] == ["k.txt"]


def test_a_file_still_being_written_is_never_listed(local):
    local.write("main", "d/done.json", b"{}")
    (local.root / "main" / "d" / ".partial-1-2-next.json").write_bytes(b"{")

    assert list(local.list("main", "d/")) == ["d/done.json"]


def test_a_missing_blob_is_a_blob_error_and_deleting_one_is_not(local):
    with pytest.raises(BlobError, match="blob not found"):
        local.read("main", "nope.json")
    local.delete("main", "nope.json")
    local.write("main", "yes.json", b"1")
    local.delete("main", "yes.json")
    assert not local.exists("main", "yes.json")


@pytest.mark.parametrize("key", ["../outside.json", "a/../../b", "a//b", "/", ""])
def test_a_key_cannot_reach_outside_the_store(local, key):
    with pytest.raises(BlobError):
        local.write("main", key, b"x")


def test_the_recorded_md5_is_the_files_own(local):
    local.write("main", "m.bin", b"bytes")
    assert local.md5("main", "m.bin") == hashlib.md5(b"bytes").digest()
    assert local.md5("main", "missing.bin") is None


def test_the_client_keeps_its_rules_on_the_local_store(local):
    client = BlobClient(backend=local, container="main", raw_container="raw")
    with pytest.raises(AccessDeniedError):
        client.read_bytes(paths.raw_pdf("policy", "policy_0001"))
    client.write_json("registry/x.json", {"ok": True})
    assert client.read_json("registry/x.json") == {"ok": True}


# --------------------------------------------------------------------------
# Which store a run uses
# --------------------------------------------------------------------------


def test_the_local_store_is_chosen_by_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("FIDEON_STORAGE", "local")
    monkeypatch.setenv("FIDEON_LOCAL_STORE", str(tmp_path / "s"))

    client = BlobClient()
    assert isinstance(client._backend, LocalBackend) and client._backend.root == tmp_path / "s"
    assert client.retry_backoff_s == 0.1          # no network to wait for
    client.write_text("a.txt", "x")
    assert (tmp_path / "s" / client.container / "a.txt").read_text() == "x"


def test_the_store_defaults_to_the_workspace_volume():
    assert local_store_root({"FIDEON_WORKSPACE": "/vol"}).as_posix() == "/vol/store"
    assert local_store_root({}).as_posix() == "/workspace/store"
    assert local_store_root({"FIDEON_LOCAL_STORE": "/data/s", "FIDEON_WORKSPACE": "/vol"}).as_posix() == "/data/s"


def test_azure_stays_the_default_and_an_unknown_mode_is_refused(monkeypatch):
    assert not uses_local_storage({}) and not uses_local_storage({"FIDEON_STORAGE": "azure"})
    assert uses_local_storage({"FIDEON_STORAGE": " Local "})
    with pytest.raises(BlobError, match="azure or local"):
        uses_local_storage({"FIDEON_STORAGE": "disk"})

    sentinel = object()
    monkeypatch.setattr("artifact_registry.blob_client.azure_from_environment", lambda raw=None: sentinel)
    assert storage_from_environment() is sentinel


def test_a_local_run_does_not_ask_for_an_azure_login(tmp_path, monkeypatch):
    """An expired SAS token stops an Azure run before any work; a local run never logs in to Azure."""
    expired = (datetime.now(UTC) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", f"sv=2022-11-02&sp=rwl&se={expired}&sig=SECRETSIG")
    monkeypatch.setenv("FIDEON_STORAGE", "local")
    client = BlobClient(backend=LocalBackend(tmp_path), container="main")
    controller = RunPodController(backend=LocalPods(), volume_id="vol-test", git_commit="abc1234")

    assert_storage_ready(make_context(client, controller, dry_run=False))
    assert not [k for k in client.list("") if k.endswith("_preflight.json")]


# --------------------------------------------------------------------------
# The final save to Azure
# --------------------------------------------------------------------------


def test_the_save_copies_the_named_keys_and_only_those(local):
    store = BlobClient(backend=local, container="main")
    azure = BlobClient(backend=InMemoryBackend(), container="main")
    store.write_json("eval-reports/v4/summary.json", {"f1": 0.9})
    store.write_bytes("adapters/scope/policy/v4/adapter.safetensors", b"weights")
    store.write_json("corpus/t/v4/train/epoch_1.jsonl", {"row": 1})

    sent, same = save_prefixes(store, azure, ["eval-reports/v4/", "adapters/scope/policy/v4/"])

    assert (sent, same) == (2, 0)
    assert azure.read_json("eval-reports/v4/summary.json") == {"f1": 0.9}
    assert not azure.exists("corpus/t/v4/train/epoch_1.jsonl")
    assert save_prefixes(store, azure, ["eval-reports/v4/", "adapters/scope/policy/v4/"]) == (0, 2)


def test_a_dry_run_sends_nothing_and_an_empty_prefix_is_refused(local):
    store = BlobClient(backend=local, container="main")
    azure = BlobClient(backend=InMemoryBackend(), container="main")
    store.write_json("eval-reports/v4/summary.json", {})

    assert save_prefixes(store, azure, ["eval-reports/v4/"], dry_run=True) == (1, 0)
    assert not azure.list("")
    with pytest.raises(BlobError, match="holds nothing"):
        save_prefixes(store, azure, ["adapters/none/"])


def test_a_checkpoint_folder_is_saved_once(tmp_path):
    checkpoint = tmp_path / "checkpoint-300"
    (checkpoint / "sub").mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"w")
    (checkpoint / "sub" / "config.json").write_text("{}")
    azure = BlobClient(backend=InMemoryBackend(), container="main")

    assert save_dir(azure, checkpoint, "adapters/scope/policy/v4/checkpoint-300") == 2
    assert azure.read_bytes("adapters/scope/policy/v4/checkpoint-300/adapter_model.safetensors") == b"w"
    assert save_dir(azure, checkpoint, "adapters/scope/policy/v4/checkpoint-300") == 0


# --------------------------------------------------------------------------
# A whole version, saved before the machine stops (decision 2026-12-15)
# --------------------------------------------------------------------------

NOW = datetime(2026, 12, 20, tzinfo=UTC)


def _trained(local) -> BlobClient:
    from common.adapter import ADAPTER

    store = BlobClient(backend=local)
    run = ADAPTER.run_id("v5")
    for key in ("adapters/scope/policy/v5/adapter_config.json", "adapters/scope/policy/v5/adapter_model.safetensors",
                "eval-reports/v5/scope/policy/summary.json", paths.eval_answers_key(run),
                paths.run_manifest(run, "unified"), f"{paths.release_dir('v5')}/bundle.json",
                # another version's, the corpus and the eval set: not this model's
                "eval-reports/v50/scope/policy/summary.json", paths.corpus_manifest("v5"),
                f"{paths.golden_eval_set_dir()}/manifest.json"):
        store.write_bytes(key, key.encode())
    return store


def _sas(hours: float) -> dict[str, str]:
    return {"AZURE_STORAGE_SAS_TOKEN": f"sp=rwl&se={NOW + timedelta(hours=hours):%Y-%m-%dT%H:%M:%SZ}&sig=x"}


def test_a_version_is_saved_whole_and_nothing_else(local):
    from scripts.save_to_azure import version_prefixes

    store, azure = _trained(local), BlobClient(backend=InMemoryBackend())
    assert save_prefixes(store, azure, version_prefixes(store, "v5")) == (6, 0)
    saved = azure.list("")
    assert "adapters/scope/policy/v5/adapter_model.safetensors" in saved and len(saved) == 6
    assert not [k for k in saved if k.startswith(("corpus", "golden-eval-set", "eval-reports/v50"))]
    assert save_prefixes(store, azure, version_prefixes(store, "v5")) == (0, 6)      # the last save sends what is new


def test_records_without_the_model_are_refused(local):
    from scripts.save_to_azure import version_prefixes

    store = _trained(local)
    store.delete("adapters/scope/policy/v5/adapter_model.safetensors")
    with pytest.raises(BlobError, match="adapter_model.safetensors. Nothing was sent"):
        version_prefixes(store, "v5")


def test_what_would_stop_the_save_is_said_before_the_run(local):
    from scripts.save_to_azure import another_model_there, version_problems

    store, azure = _trained(local), BlobClient(backend=InMemoryBackend())
    assert version_problems(store, azure, "v5", _sas(200), needs_hours=120, now=NOW) == []
    assert "less than the 120 hours" in version_problems(store, azure, "v5", _sas(50), needs_hours=120, now=NOW)[0]
    assert "expired" in version_problems(store, azure, "v5", _sas(-1), now=NOW)[0]
    weights = "adapters/scope/policy/v5/adapter_model.safetensors"
    azure.write_bytes(weights, store.read_bytes(weights))
    assert another_model_there(store, azure, "v5") is None                           # this run's own, saved earlier
    azure.write_bytes(weights, b"an earlier cycle's model")
    assert "already holds another model as v5" in version_problems(store, azure, "v5", _sas(200), now=NOW)[0]


def test_a_login_that_cannot_write_is_found_before_the_run(local, monkeypatch):
    from scripts.save_to_azure import version_problems

    azure = BlobClient(backend=InMemoryBackend())

    def refused(*_a, **_k):
        raise AccessDeniedError("no write")

    monkeypatch.setattr(azure, "write_bytes", refused)
    assert "cannot be written to" in version_problems(_trained(local), azure, "v5", _sas(200), now=NOW)[0]
