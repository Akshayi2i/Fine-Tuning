"""Review items #25, #31, #34 and #37: rehearsal of a continued run, twin
rotation, error-driven repeats and line balance in the adapter's view of the
corpus (training.corpus_view, training.data_mix). Synthetic rows only."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from artifact_registry import paths
from artifact_registry.blob_client import BlobClient, InMemoryBackend
from training import corpus_view, data_mix
from training.corpus_view import (
    error_rate,
    field_key,
    hard_fields,
    holds_any,
    line_repeats,
    materialize,
    plan_rehearsal,
    target_fields,
)
from training.data_mix import DataMixError, MixSettings, parse_settings, plan_twin_rotation, plan_twins_once

MODES = {1: "ocr_plus_image", 2: "image_only", 3: "noisy_ocr_image", 4: "image_only"}


@pytest.fixture
def client() -> BlobClient:
    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")


def _answer(vin: str | None = None) -> str:
    """A compact (fast profile) window answer: a vehicle table and a policy number."""
    vehicles = [{"vin": {"v": vin, "p": [2]}}] if vin else []
    return json.dumps({"policy_info": {"policy_number": {"v": "P-1", "p": [1]}}, "vehicles": vehicles})


def _row(source_id: str, line: str, *, family: str | None = None, synthetic: bool = False,
         twin: int | None = None, carrier: str = "Acme", render: str | None = None,
         answer: str | None = None) -> dict:
    return {"source_id": source_id, "group_id": family or source_id, "doc_type": "policy", "lob": line,
            "synthetic": synthetic, "twin_index": twin, "carrier": carrier,
            "is_scanned": render == "scanned", "render_mode": render, "sections": "decl",
            "messages": [{"role": "user", "content": "read"},
                         {"role": "assistant", "content": answer or _answer()}]}


def _seed(line: str, seed: str, twins: int, *, renders: tuple[str, ...] = ("digital",)) -> list[dict]:
    family = f"{line}/{seed}"
    rows = [_row(f"{line}__{seed}", line, family=family)]
    for t in range(1, twins + 1):
        for render in renders:
            suffix = "" if render == "digital" else "__scan"
            rows.append(_row(f"{line}__{seed}__twin_{t:03d}{suffix}", line, family=family, synthetic=True,
                             twin=t, render=render))
    return rows


def _write_corpus(client: BlobClient, train: list[dict], val: list[dict] | None = None) -> None:
    for epoch in (1, 2, 3, 4):
        body = "".join(json.dumps({**r, "epoch": epoch, "modality_mode": MODES[epoch]}) + "\n" for r in train)
        client.write_text(paths.corpus_epoch_file("v1", epoch), body)
    val = val or [_row("val-1", "homeowners")]
    client.write_text(paths.corpus_eval_split("v1", "val"), "".join(json.dumps(r) + "\n" for r in val))


def _epoch_rows(client: BlobClient, view) -> list[list[dict]]:
    return [[json.loads(line) for line in client.read_text(f).splitlines() if line.strip()]
            for f in view.epoch_files]


@pytest.fixture
def plain(monkeypatch):
    """Today's defaults, set explicitly, whatever the config says."""
    monkeypatch.setattr(corpus_view, "_rotation_enabled", lambda: False)
    monkeypatch.setattr(corpus_view, "_balance_settings", lambda: {"min_documents": 0, "max_repeat": 1})
    monkeypatch.setattr(corpus_view, "_balance_options", lambda: {"count": "documents", "distinct_repeats": False})
    monkeypatch.setattr(corpus_view, "_rehearsal_settings", lambda **_: (None, False))
    monkeypatch.setattr(corpus_view, "_hard_settings", lambda **_: None)
    monkeypatch.setattr(data_mix, "mix_settings", lambda: MixSettings())


@pytest.fixture
def plain_real_overrides(monkeypatch):
    """Like `plain`, but leaves `_rehearsal_settings`/`_hard_settings` REAL (reading the
    shipped config, which has both off) - so a test can prove materialize()'s override
    parameters actually reach them, which a blanket monkeypatch of those two would hide."""
    monkeypatch.setattr(corpus_view, "_rotation_enabled", lambda: False)
    monkeypatch.setattr(corpus_view, "_balance_settings", lambda: {"min_documents": 0, "max_repeat": 1})
    monkeypatch.setattr(corpus_view, "_balance_options", lambda: {"count": "documents", "distinct_repeats": False})
    monkeypatch.setattr(data_mix, "mix_settings", lambda: MixSettings())


# --------------------------------------------------------------------------
# Defaults: everything new is off
# --------------------------------------------------------------------------


def test_the_shipped_config_is_the_lean_plan_and_leaves_the_rest_off():
    from common.config import continued_training_problem, training_config

    cfg = training_config("unified")
    assert cfg["continued_training"]["rehearsal_old_share"] is None
    assert cfg["continued_training"]["rehearsal_weight_by_line_errors"] is False
    assert cfg["continued_training"]["num_train_epochs"] is None
    assert cfg["continued_training"]["learning_rate"] is None
    assert cfg["hard_examples"] == {"top_fields": None, "sections": None, "max_repeat": 2, "min_values": 30}
    assert corpus_view._balance_options() == {"count": "documents", "distinct_repeats": False}
    assert corpus_view._rehearsal_settings() == (None, False)
    assert corpus_view._hard_settings() is None
    # User decision 2026-12-18 (after the review of the 16 time changes): time changes 2 and 3 are
    # left out of the release run, so every blank-answer row and every twin trains in every epoch.
    mix = data_mix.mix_settings()
    assert (mix.twins_per_seed_per_epoch, mix.twins_every_n_epochs, mix.blank_rows_every_n_epochs) == (None, None, None)
    assert not mix.steers
    assert cfg["optimization"]["num_train_epochs"] == 3
    assert continued_training_problem(cfg) is None


def test_the_rehearsal_keys_are_data_not_optimizer_values():
    from common.config import continued_training_problem
    from training.train import optimization_for

    cfg = {"optimization": {"num_train_epochs": 3, "learning_rate": 1e-4},
           "continued_training": {"num_train_epochs": 1, "rehearsal_old_share": 0.4,
                                  "rehearsal_weight_by_line_errors": True}}
    assert continued_training_problem(cfg) is None
    assert optimization_for(cfg, continuing=True) == {"num_train_epochs": 1, "learning_rate": 1e-4}
    bad = {**cfg, "continued_training": {"rehearsal_old_share": 1.5}}
    assert "rehearsal_old_share" in continued_training_problem(bad)


# --------------------------------------------------------------------------
# #25 Rehearsal
# --------------------------------------------------------------------------


def _rehearsal_rows() -> tuple[list[dict], set[str]]:
    rows, old = [], set()
    for line, n_old, n_new in (("homeowners", 30, 4), ("personal_auto", 10, 2)):
        for i in range(n_old):
            rows.append(_row(f"{line}-old-{i}", line, carrier=f"C{i % 3}"))
            old.add(f"{line}-old-{i}")
        rows += [_row(f"{line}-new-{i}", line) for i in range(n_new)]
    return rows, old


def test_each_epoch_trains_every_new_document_and_a_stratified_rotated_share_of_the_old():
    rows, old = _rehearsal_rows()
    plan = plan_rehearsal(rows, old, 0.4, seed=42)
    every = {r["source_id"] for r in rows}
    new = every - old
    seen: set[str] = set()
    for epoch in (1, 2, 3, 4):
        trained = every - plan.rested[epoch]
        assert new <= trained                                           # every new document, every epoch
        olds = trained & old
        by_line = Counter(s.split("-")[0] for s in olds)
        assert by_line == {"homeowners": 12, "personal_auto": 4}       # 0.4 of 30 and of 10
        carriers = Counter(next(r["carrier"] for r in rows if r["source_id"] == s)
                           for s in olds if s.startswith("homeowners"))
        assert set(carriers.values()) <= {3, 4, 5}                      # 12 over 3 carriers of 10
        seen |= olds
        if epoch == 3:
            assert seen == old                                          # ceil(1 / 0.4) epochs see them all
    assert plan.rested[1] != plan.rested[2]
    assert plan.record["new"] == sorted(new)
    assert plan.record["rehearsed_by_epoch"][1] == sorted((every - plan.rested[1]) & old)
    assert plan.record["lines"]["homeowners"]["old_per_epoch"] == 12
    assert plan_rehearsal(rows, old, 0.4, seed=42).rested == plan.rested           # reproducible
    assert plan_rehearsal(rows, old, 0.4, seed=7).rested[1] != plan.rested[1]      # and follows the seed


def test_line_errors_weight_the_rehearsal_toward_the_lines_the_parent_got_wrong():
    rows, old = _rehearsal_rows()
    plan = plan_rehearsal(rows, old, 0.4, seed=42,
                          line_rates={"homeowners": 0.05, "personal_auto": 0.30})
    lines = plan.record["lines"]
    assert lines["personal_auto"]["share"] == 1.0                       # capped at every old document
    assert lines["personal_auto"]["old_per_epoch"] == 10
    assert lines["homeowners"]["share"] < 0.4
    assert plan.record["weighted_by_line_errors"] is True


def test_a_continued_run_rehearses_and_a_fresh_one_trains_everything(client, plain, monkeypatch):
    rows, old = _rehearsal_rows()
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_rehearsal_settings", lambda **_: (0.4, False))
    monkeypatch.setattr(corpus_view, "chain_trained_documents", lambda c, run, t=None: (old, None))

    fresh = materialize("v1", client)
    assert fresh.rehearsal["enabled"] is False and fresh.rows_by_epoch[1] == len(rows)

    view = materialize("v1", client, parent_run_id="policy-v1", out_version="v2")
    assert view.rehearsal["enabled"] and view.rehearsal["parent_run_id"] == "policy-v1"
    assert view.rehearsal["new_documents"] == 6 and view.rehearsal["old_documents"] == 40
    for epoch, written in enumerate(_epoch_rows(client, view), start=1):
        ids = {r["source_id"] for r in written}
        assert {r["source_id"] for r in rows} - old <= ids
        assert len(ids & old) == 16
        assert sorted(ids & old) == view.rehearsal["rehearsed_by_epoch"][epoch]


def test_an_unreadable_chain_turns_rehearsal_off_rather_than_guess(client, plain, monkeypatch):
    rows, old = _rehearsal_rows()
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_rehearsal_settings", lambda **_: (0.4, False))
    monkeypatch.setattr(corpus_view, "chain_trained_documents", lambda c, run, t=None: (old, "a manifest is gone"))
    view = materialize("v1", client, parent_run_id="policy-v1")
    assert view.rehearsal["enabled"] is False and "a manifest is gone" in view.rehearsal["reason"]
    assert view.rows_by_epoch[1] == len(rows)


# --------------------------------------------------------------------------
# #31 Twin rotation
# --------------------------------------------------------------------------


def test_twin_rotation_takes_k_twins_a_seed_each_epoch_and_every_twin_over_the_epochs():
    rows = _seed("homeowners", "a", 6, renders=("digital", "scanned")) + _seed("homeowners", "b", 5)
    plan = plan_twin_rotation(rows, 2, seed=42, epochs=4, line_of=corpus_view._line_of)
    every = {r["source_id"] for r in rows}
    seen: set[int] = set()
    for epoch in (1, 2, 3, 4):
        trained = every - plan.rested[epoch]
        assert {"homeowners__a", "homeowners__b"} <= trained            # the seeds always
        twins_a = {s.split("twin_")[1][:3] for s in trained if s.startswith("homeowners__a__twin")}
        assert len(twins_a) == 2                                        # 2 twins, both renders of each
        assert sum(s.startswith("homeowners__b__twin") for s in trained) == 2
        seen |= {int(t) for t in twins_a}
        if epoch == 3:
            assert seen == set(range(1, 7))
    assert plan.lines["homeowners"]["twins"] == 11
    assert plan.lines["homeowners"]["twins_seen_by_epoch"][3] == 11
    again = plan_twin_rotation(rows, 2, seed=42, epochs=4, line_of=corpus_view._line_of)
    assert again.rested == plan.rested


def _two_policies_of_one_template(twins: int) -> list[dict]:
    """Cycle 3's delivery: two real policies of one family, each with its own twins
    numbered from 1, every one of render mode ``native``."""
    return [row for policy in ("p1", "p2") for row in (
        _row(f"gl__{policy}", "gl", family="gl/t"),
        *(_row(f"gl__{policy}__twin_{t:03d}", "gl", family="gl/t", synthetic=True, twin=t, render="native")
          for t in range(1, twins + 1)))]


def test_twins_of_two_policies_that_share_a_number_are_not_one_twin():
    rows = _two_policies_of_one_template(6)
    every = {r["source_id"] for r in rows}
    plan = plan_twin_rotation(rows, 5, seed=42, epochs=3, line_of=corpus_view._line_of)
    trained = [every - plan.rested[e] for e in (1, 2, 3)]
    assert [len(ids) for ids in trained] == [2 + 5] * 3                 # 5 documents, not 5 numbers (up to 10)
    assert len(set().union(*trained)) == 2 + 12                         # 12 twins, all seen in 3 epochs
    assert plan.lines["gl"]["twins"] == 12


def test_a_template_of_several_lines_trains_k_twins_in_all_dealt_from_each_line():
    rows = [_row(f"{line}__{t}", line, family="layout", synthetic=True, twin=t, render="native")
            for line, n in (("commercial_package", 17), ("flood", 3)) for t in range(1, n + 1)]
    plan = plan_twin_rotation(rows, 5, seed=42, epochs=3, line_of=corpus_view._line_of)
    every = {r["source_id"] for r in rows}
    trained = [every - plan.rested[e] for e in (1, 2, 3)]
    assert [len(ids) for ids in trained] == [5, 5, 5]                    # of the template, not of each line
    assert len(set().union(*trained)) == 15
    assert plan.lines["flood"]["twins_seen_by_epoch"][3] == 3            # the small line's are all seen
    assert plan.lines["flood"]["twins_by_epoch"] == {1: 3, 2: 0, 3: 0}  # flood, package, flood, ...
    assert plan.lines["commercial_package"]["twins_by_epoch"] == {1: 2, 2: 5, 3: 5}


def test_render_rotation_does_not_take_two_policies_twins_for_two_renders():
    """Found 2026-12-15: 1,366 of cycle 3's 1,859 training twins share a number with
    a twin of another policy, and all but one of each number rested every epoch."""
    rows = _two_policies_of_one_template(6)
    plan = corpus_view.plan_render_rotation(rows, seed=42)
    assert not any(plan.rested.values())
    assert plan.lines["gl"]["documents_per_epoch"] == 14 and plan.lines["gl"]["twins_rotated"] == 0
    for row in rows:
        row["render_mode"] = None                                        # nothing says it is a render
    assert not any(corpus_view.plan_render_rotation(rows, seed=42).rested.values())


# --------------------------------------------------------------------------
# Rows whose answer states nothing (decision 2026-12-15)
# --------------------------------------------------------------------------

BLANK = json.dumps({"forms_and_endorsements": []})


def _windows(source_id: str, blank: int, stated: int) -> list[dict]:
    return [{**_row(source_id, "gl", answer=BLANK if w < blank else None), "window_pages": [w + 1]}
            for w in range(blank + stated)]


def test_a_blank_row_trains_once_in_three_epochs_and_a_stated_one_in_each():
    rows = [("text", r) for s in ("a", "b", "c") for r in _windows(s, 7, 4)]
    kept = [data_mix.rest_blank_rows(rows, 3, epoch=e, seed=42) for e in (1, 2, 3)]

    def windows(chosen, *, blank):
        return [(r["source_id"], r["window_pages"][0]) for _, r in chosen if (r["window_pages"][0] <= 7) is blank]

    assert all(len(windows(k, blank=False)) == 12 for k in kept)
    trained = [w for k in kept for w in windows(k, blank=True)]
    assert len(trained) == len(set(trained)) == 21                       # every blank window once, none twice
    for k in kept:                                                       # and an even share of every document's
        assert all(2 <= sum(s == d for s, _ in windows(k, blank=True)) <= 3 for d in "abc")
    assert data_mix.rest_blank_rows(rows, 3, epoch=1, seed=42) == kept[0]
    assert data_mix.rest_blank_rows(rows, 1, epoch=1, seed=42) == rows


def test_a_row_whose_answer_cannot_be_read_trains_every_epoch():
    unread = [("text", {**_row(f"d{i}", "gl"), "messages": [{"role": "assistant", "content": "{not json"}]})
              for i in range(6)]
    assert data_mix.rest_blank_rows(unread, 3, epoch=1, seed=42) == unread


def test_the_view_rests_blank_rows_records_them_and_leaves_validation_whole(client, plain, monkeypatch):
    monkeypatch.setattr(data_mix, "mix_settings", lambda: MixSettings(blank_rows_every_n_epochs=3))
    _write_corpus(client, [r for s in ("a", "b") for r in _windows(s, 6, 2)], val=_windows("v", 6, 2))
    view = materialize("v1", client)
    written = _epoch_rows(client, view)
    assert [len(rows) for rows in written] == [4 + 4] * 4                # 4 stated and 12 blank, a third of them
    seen = [(r["source_id"], r["window_pages"][0]) for rows in written[:3] for r in rows if r["window_pages"][0] <= 6]
    assert len(seen) == len(set(seen)) == 12
    assert view.blank_rows == {"enabled": True, "every_n_epochs": 3, "rested_by_epoch": {1: 8, 2: 8, 3: 8, 4: 8}}
    assert view.examples_by_line["train"]["gl"]["rows"] == 8 and view.val_rows == 8
    assert view.mix_settings["blank_rows_every_n_epochs"] == 3


def test_blank_rows_every_n_epochs_is_a_whole_number_or_null():
    assert parse_settings({"blank_rows_every_n_epochs": 3}).blank_rows_every_n_epochs == 3
    assert parse_settings({}).blank_rows_every_n_epochs is None
    for bad in (0, 1.5, True, "3"):
        with pytest.raises(DataMixError, match="blank_rows_every_n_epochs"):
            parse_settings({"blank_rows_every_n_epochs": bad})


def test_the_model_card_says_how_twins_and_blank_rows_rotated():
    from types import SimpleNamespace

    from registry_utils.model_card import _mix

    card = "\n".join(_mix(SimpleNamespace(data_mix={
        "settings": {}, "lines": {}, "twin_rotation": {"enabled": True, "twins_per_seed_per_epoch": 5},
        "blank_rows": {"enabled": True, "every_n_epochs": 3, "rested_by_epoch": {1: 8}}})))
    assert "Twins of a seed trained per epoch: 5" in card and "each trains in 1 epoch of 3" in card
    off = "\n".join(_mix(SimpleNamespace(data_mix={"settings": {}, "lines": {}})))
    assert "per epoch: every one" in off and "trained in every epoch" in off


def test_twins_per_seed_per_epoch_is_a_whole_number_or_null():
    assert parse_settings({"twins_per_seed_per_epoch": 3}).twins_per_seed_per_epoch == 3
    assert parse_settings({}).twins_per_seed_per_epoch is None
    assert not parse_settings({"twins_per_seed_per_epoch": 3}).steers       # not a share
    for bad in (0, 1.5, True, "2"):
        with pytest.raises(DataMixError, match="twins_per_seed_per_epoch"):
            parse_settings({"twins_per_seed_per_epoch": bad})


def test_the_view_rotates_twins_and_render_rotation_still_picks_the_render(client, plain, monkeypatch):
    monkeypatch.setattr(corpus_view, "_rotation_enabled", lambda: True)
    monkeypatch.setattr(data_mix, "mix_settings", lambda: MixSettings(twins_per_seed_per_epoch=2))
    rows = _seed("homeowners", "a", 6, renders=("digital", "scanned"))
    _write_corpus(client, rows)
    view = materialize("v1", client)
    for written in _epoch_rows(client, view):
        ids = [r["source_id"] for r in written]
        assert "homeowners__a" in ids and len(ids) == 3                 # the seed + 2 twins, one render each
    assert view.twin_rotation["enabled"] and view.twin_rotation["twins_per_seed_per_epoch"] == 2
    assert view.mix_settings["twins_per_seed_per_epoch"] == 2


def _insured(policies: dict[tuple[str, str], int], family: str = "f1") -> list[dict]:
    """One insured's real policies, {(line, name): twins}, each policy's twins numbered from 1."""
    rows = []
    for (line, name), twins in policies.items():
        rows.append(_row(f"{line}__hybrid__{name}", line, family=family))
        rows += [_row(f"{line}__twin__{name}_twin_{t:03d}", line, family=family, synthetic=True, twin=t,
                      render="native") for t in range(1, twins + 1)]
    return rows


POLICIES = {("gl", "north_country_1"): 10, ("gl", "north_country_10"): 4, ("gl", "acme_dec"): 1,
            ("motorcycle", "reliable_3"): 10, ("personal_auto", "main_street"): 5}


def test_every_twin_trains_once_and_each_policy_s_are_spread_over_the_epochs():
    rows = _insured(POLICIES) + _insured({("gl", "other"): 8}, family="f2")
    plan = plan_twins_once(rows, 3, seed=42, epochs=4, line_of=lambda r: r["lob"])
    twins = {r["source_id"] for r in rows if r["synthetic"]}
    trained = [twins - plan.rested[e] for e in (1, 2, 3)]
    assert sorted(s for ids in trained for s in ids) == sorted(twins)                 # all, once each
    assert plan.rested[4] == plan.rested[1]                                           # and round again
    for (line, name), count in [*POLICIES.items(), (("gl", "other"), 8)]:
        own = [sum(s.startswith(f"{line}__twin__{name}_twin_") for s in ids) for ids in trained]
        assert sum(own) == count and max(own) - min(own) <= 1, (name, own)
    assert max(map(len, trained)) - min(map(len, trained)) <= 1
    assert not any(r["source_id"] in ids for r in rows if not r["synthetic"] for ids in plan.rested.values())
    assert plan.lines["gl"]["seeds"] == 2 and plan.lines["gl"]["twins"] == 23
    assert plan.lines["gl"]["twins_seen_by_epoch"][3] == 23 == sum(plan.lines["gl"]["twins_by_epoch"][e]
                                                                  for e in (1, 2, 3))
    assert plan_twins_once(rows[::-1], 3, seed=42, epochs=4, line_of=lambda r: r["lob"]).rested == plan.rested


def test_the_view_trains_each_twin_in_one_epoch_with_one_of_its_renders(client, plain, monkeypatch):
    monkeypatch.setattr(corpus_view, "_rotation_enabled", lambda: True)
    monkeypatch.setattr(data_mix, "mix_settings", lambda: MixSettings(twins_every_n_epochs=3))
    _write_corpus(client, _seed("homeowners", "a", 6, renders=("digital", "scanned")))
    view = materialize("v1", client)
    epochs = [[r["source_id"] for r in rows] for rows in _epoch_rows(client, view)][:3]
    assert all("homeowners__a" in ids and len(ids) == 3 for ids in epochs)            # the policy + 2 twins
    twins = [s.removesuffix("__scan") for ids in epochs for s in ids if "__twin_" in s]
    assert len(twins) == len(set(twins)) == 6
    assert view.twin_rotation["enabled"] and view.twin_rotation["twins_every_n_epochs"] == 3
    assert view.mix_settings["twins_every_n_epochs"] == 3


def test_twins_every_n_epochs_is_a_whole_number_or_null_and_not_set_with_the_other_rotation():
    assert parse_settings({"twins_every_n_epochs": 3}).twins_every_n_epochs == 3
    assert parse_settings({}).twins_every_n_epochs is None
    for bad in (0, 1.5, True, "2"):
        with pytest.raises(DataMixError, match="twins_every_n_epochs"):
            parse_settings({"twins_every_n_epochs": bad})
    with pytest.raises(DataMixError, match="two ways to rotate"):
        parse_settings({"twins_every_n_epochs": 3, "twins_per_seed_per_epoch": 5})


def test_the_model_card_says_each_twin_trains_once():
    from types import SimpleNamespace

    from registry_utils.model_card import _mix

    card = "\n".join(_mix(SimpleNamespace(data_mix={"settings": {}, "lines": {}, "twin_rotation": {
        "enabled": True, "twins_every_n_epochs": 3, "lines": {"gl": {"twins_by_epoch": {1: 2, 2: 2, 3: 1}}}}})))
    assert "Twins: each trains in 1 epoch of 3" in card and "{'gl': {1: 2, 2: 2, 3: 1}}" in card


# --------------------------------------------------------------------------
# #34 Hard examples
# --------------------------------------------------------------------------


ERRORS = {
    "version": 1, "run_id": "policy-v1", "checkpoint": "checkpoint-700",
    "by_field": {
        "vehicles[].vin": {"values": 120, "wrong": 30, "missed": 10, "invented": 2},
        "policy_info.policy_number": {"values": 400, "wrong": 4, "missed": 0, "invented": 0},
        "drivers[].license": {"values": 12, "wrong": 9, "missed": 0, "invented": 0},     # too few values
        "vehicles[].year": {"values": 120, "wrong": 0, "missed": 0, "invented": 0},     # no error
    },
    "by_line": {"homeowners": {"values": 100, "wrong": 5, "missed": 0, "invented": 0}},
    "by_group": {}, "by_mode": {},
}


def test_hard_fields_rank_by_error_rate_over_enough_values():
    assert error_rate(ERRORS["by_field"]["vehicles[].vin"]) == (0.35, 120)
    assert [f["field"] for f in hard_fields(ERRORS, 5)] == ["vehicles[].vin", "policy_info.policy_number"]
    assert [f["field"] for f in hard_fields(ERRORS, 1)] == ["vehicles[].vin"]
    assert hard_fields(ERRORS, 5, min_values=500) == []
    assert field_key("vehicles[3].coverages[0].limit") == "vehicles[].coverages[].limit"


def test_a_target_holds_the_fields_it_states_a_value_for():
    row = _row("d", "personal_auto", answer=_answer(vin="1HGCM"))
    assert target_fields(row) == {"policy_info.policy_number", "vehicles[].vin"}
    assert "vehicles[].vin" not in target_fields(_row("e", "personal_auto"))
    assert target_fields({"messages": []}) == set()
    assert holds_any({"vehicles[].vin"}, {"vehicles[].vin"})
    assert holds_any({"vehicles[].vin"}, {"personal_auto.vehicles[].vin"})     # rooted differently
    assert not holds_any({"vehicles[].year"}, {"vehicles[].vin"})


def test_hard_windows_are_repeated_from_other_epoch_files(client, plain, monkeypatch):
    rows = [_row(f"pa-{i}", "personal_auto", answer=_answer(vin=f"V{i}" if i < 2 else None)) for i in range(5)]
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_hard_settings",
                        lambda **_: {"top_fields": 1, "max_repeat": 3, "min_values": 30})
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    client.write_text("registry/policy-v1/validation_errors.json", json.dumps(ERRORS))
    view = materialize("v1", client, parent_run_id="policy-v1", out_version="v2")
    assert view.hard_examples["enabled"] and view.hard_examples["errors_run"] == "policy-v1"
    assert [f["field"] for f in view.hard_examples["fields"]] == ["vehicles[].vin"]
    first = _epoch_rows(client, view)[0]
    copies = [r for r in first if r["source_id"] == "pa-0"]
    assert [r["modality_mode"] for r in copies] == [MODES[1], MODES[2], MODES[3]]   # each its own draw
    assert sum(r["source_id"] == "pa-4" for r in first) == 1                        # no hard field
    assert view.hard_examples["rows_repeated_by_epoch"] == {1: 4, 2: 4, 3: 4, 4: 4}
    assert view.rows_by_epoch[1] == 5 + 4


def test_without_a_record_nothing_is_repeated_and_the_view_says_why(client, plain, monkeypatch):
    rows = [_row(f"pa-{i}", "personal_auto", answer=_answer(vin="V")) for i in range(3)]
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_hard_settings",
                        lambda **_: {"top_fields": 1, "max_repeat": 2, "min_values": 30})
    monkeypatch.delattr(paths, "validation_errors_key", raising=False)
    view = materialize("v1", client, parent_run_id="policy-v1")
    assert view.hard_examples["enabled"] is False and "validation_errors_key" in view.hard_examples["reason"]
    assert view.rows_by_epoch[1] == 3

    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    monkeypatch.setattr(corpus_view, "promoted_run", lambda c, t, v: None)
    fresh = materialize("v1", client, out_version="v2")
    assert fresh.hard_examples["enabled"] is False and fresh.hard_examples["errors_run"] is None
    assert fresh.rows_by_epoch[1] == 3


def test_a_fresh_run_reads_the_promoted_release_s_errors(client, plain, monkeypatch):
    rows = [_row(f"pa-{i}", "personal_auto", answer=_answer(vin="V")) for i in range(3)]
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_hard_settings",
                        lambda **_: {"top_fields": 1, "max_repeat": 2, "min_values": 30})
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    monkeypatch.setattr(corpus_view, "promoted_run", lambda c, t, v: "policy-v4")
    client.write_text("registry/policy-v4/validation_errors.json", json.dumps(ERRORS))
    view = materialize("v1", client, out_version="v5")
    assert view.hard_examples["errors_run"] == "policy-v4" and view.rows_by_epoch[1] == 6


# --------------------------------------------------------------------------
# Section-level hard examples (2026-12-10): a weakness that is not one field
# or one LOB but a whole kind of information, e.g. "coverages", "premium".
# --------------------------------------------------------------------------


def test_in_section_matches_the_section_itself_and_its_dotted_or_indexed_children():
    assert corpus_view.in_section("coverages", "coverages")
    assert corpus_view.in_section("coverages.limit", "coverages")
    assert corpus_view.in_section("coverages[].limit", "coverages")
    assert not corpus_view.in_section("coverages_summary", "coverages")      # bare-prefix false match
    assert not corpus_view.in_section("vehicles[].vin", "coverages")


def test_holds_section_matches_any_field_under_any_wanted_section():
    assert corpus_view.holds_section({"coverages[].limit"}, {"coverages", "premium"})
    assert corpus_view.holds_section({"premium.total"}, {"coverages", "premium"})
    assert not corpus_view.holds_section({"vehicles[].vin"}, {"coverages", "premium"})
    assert not corpus_view.holds_section({"vehicles[].vin"}, set())


SECTION_ERRORS = {
    "version": 1, "run_id": "policy-v1", "checkpoint": "checkpoint-700",
    "by_field": {
        "coverages[].limit": {"values": 100, "wrong": 40, "missed": 0, "invented": 0},
        "coverages[].deductible": {"values": 50, "wrong": 5, "missed": 0, "invented": 0},
        "premium.total": {"values": 30, "wrong": 0, "missed": 0, "invented": 0},     # no error
        "drivers[].license": {"values": 12, "wrong": 9, "missed": 0, "invented": 0},  # too few values
        "vehicles[].vin": {"values": 120, "wrong": 6, "missed": 0, "invented": 0},
    },
    "by_line": {}, "by_group": {}, "by_mode": {},
}


def test_section_fields_aggregates_every_matched_field_into_one_rate():
    out = corpus_view.section_fields(SECTION_ERRORS, ["coverages", "premium", "vehicles"])
    by_section = {entry["section"]: entry for entry in out}
    assert by_section["coverages"]["values"] == 150                           # 100 + 50
    assert by_section["coverages"]["error_rate"] == round(45 / 150, 4)        # 40 + 5 wrong
    assert by_section["coverages"]["fields_matched"] == 2
    assert "premium" not in by_section                                        # matched, but zero error
    assert by_section["vehicles"]["error_rate"] == round(6 / 120, 4)
    # Ranked by error rate, highest first.
    assert [entry["section"] for entry in out] == ["coverages", "vehicles"]


def test_section_fields_skips_a_section_under_the_min_values_floor():
    assert corpus_view.section_fields(SECTION_ERRORS, ["drivers"], min_values=30) == []
    out = corpus_view.section_fields(SECTION_ERRORS, ["drivers"], min_values=10)
    assert out[0]["section"] == "drivers"


def test_section_fields_returns_nothing_for_a_name_that_matches_no_field():
    assert corpus_view.section_fields(SECTION_ERRORS, ["nonexistent_section"]) == []


# --------------------------------------------------------------------------
# The manual retrain command (2026-12-10): training.train --retrain-weak-fields /
# --rehearsal-weight-by-line-errors / --rehearsal-old-share. Run by hand after an
# unsatisfactory result; nothing here triggers on its own, and the config file on
# disk is never touched - these are per-call overrides read by materialize().
# --------------------------------------------------------------------------


def test_hard_settings_override_takes_the_call_s_values_over_the_config():
    from common.config import training_config

    cfg = training_config("unified")
    assert cfg["hard_examples"]["top_fields"] is None            # shipped off

    assert corpus_view._hard_settings() is None                  # untouched: still off
    assert corpus_view._hard_settings(top_fields=5) == {
        "top_fields": 5, "sections": None, "max_repeat": 2, "min_values": 30}
    assert corpus_view._hard_settings(top_fields=5, max_repeat=4, min_values=10) == {
        "top_fields": 5, "sections": None, "max_repeat": 4, "min_values": 10,
    }
    with pytest.raises(corpus_view.CorpusViewError, match="max_repeat"):
        corpus_view._hard_settings(top_fields=5, max_repeat=0)

    # Section-only (no top_fields) also turns it on, and strips/validates the names.
    assert corpus_view._hard_settings(section_names=["coverages", " premium "]) == {
        "top_fields": None, "sections": ["coverages", "premium"], "max_repeat": 2, "min_values": 30}
    with pytest.raises(corpus_view.CorpusViewError, match="sections"):
        corpus_view._hard_settings(section_names=["coverages", ""])
    with pytest.raises(corpus_view.CorpusViewError, match="sections"):
        corpus_view._hard_settings(section_names="coverages")


def test_rehearsal_settings_override_takes_the_call_s_values_over_the_config():
    from common.config import training_config

    cfg = training_config("unified")
    assert cfg["continued_training"]["rehearsal_old_share"] is None
    assert cfg["continued_training"]["rehearsal_weight_by_line_errors"] is False

    assert corpus_view._rehearsal_settings() == (None, False)                   # untouched: still off
    assert corpus_view._rehearsal_settings(old_share=0.3) == (0.3, False)
    assert corpus_view._rehearsal_settings(weight_by_line_errors=True) == (None, True)
    assert corpus_view._rehearsal_settings(old_share=0.3, weight_by_line_errors=True) == (0.3, True)
    with pytest.raises(corpus_view.CorpusViewError, match="rehearsal_old_share"):
        corpus_view._rehearsal_settings(old_share=1.5)


def test_materialize_applies_the_manual_hard_examples_override(client, plain_real_overrides, monkeypatch):
    rows = [_row(f"pa-{i}", "personal_auto", answer=_answer(vin=f"V{i}" if i < 2 else None)) for i in range(5)]
    _write_corpus(client, rows)
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    client.write_text("registry/policy-v1/validation_errors.json", json.dumps(ERRORS))

    # The shipped config has hard_examples off (test_the_shipped_config_leaves_every_new_option_off);
    # with no override, nothing is repeated.
    off = materialize("v1", client, parent_run_id="policy-v1", out_version="v2")
    assert off.hard_examples == {}

    # The manual override turns it on for this call only - the config file is untouched.
    on = materialize("v1", client, parent_run_id="policy-v1", out_version="v2",
                     hard_top_fields=1, hard_max_repeat=3, hard_min_values=30)
    assert on.hard_examples["enabled"] and on.hard_examples["errors_run"] == "policy-v1"
    assert [f["field"] for f in on.hard_examples["fields"]] == ["vehicles[].vin"]
    from common.config import training_config
    assert training_config("unified")["hard_examples"]["top_fields"] is None   # still off on disk


def test_materialize_applies_the_manual_hard_examples_section_override(client, plain_real_overrides, monkeypatch):
    rows = [_row(f"pa-{i}", "personal_auto", answer=_answer(vin=f"V{i}" if i < 2 else None)) for i in range(5)]
    _write_corpus(client, rows)
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    client.write_text("registry/policy-v1/validation_errors.json", json.dumps(ERRORS))

    # A section name, not a field count, turns it on for a weakness that is a
    # whole kind of information rather than one standout field.
    on = materialize("v1", client, parent_run_id="policy-v1", out_version="v2",
                     hard_section_names=["vehicles"], hard_max_repeat=3, hard_min_values=30)
    assert on.hard_examples["enabled"]
    assert on.hard_examples["fields"] == []
    assert [e["section"] for e in on.hard_examples["section_fields"]] == ["vehicles"]
    first = _epoch_rows(client, on)[0]
    assert sum(r["source_id"] == "pa-0" for r in first) == 3    # vin set: holds the weak section
    assert sum(r["source_id"] == "pa-4" for r in first) == 1    # vin unset: doesn't


def test_materialize_combines_field_and_section_overrides_with_one_shared_budget(client, plain_real_overrides,
                                                                                 monkeypatch):
    def mixed_answer(vin: str | None, limit: str | None) -> str:
        vehicles = [{"vin": {"v": vin, "p": [2]}}] if vin else []
        coverages = [{"limit": {"v": limit, "p": [3]}}] if limit else []
        return json.dumps({"policy_info": {"policy_number": {"v": "P-1", "p": [1]}},
                           "vehicles": vehicles, "coverages": coverages})

    rows = [
        _row("pa-field", "personal_auto", answer=mixed_answer(vin="V1", limit=None)),      # holds the weak field
        _row("pa-section", "personal_auto", answer=mixed_answer(vin=None, limit="L1")),    # holds the weak section
        _row("pa-neither", "personal_auto", answer=mixed_answer(vin=None, limit=None)),
    ]
    _write_corpus(client, rows)
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    errors = {
        "version": 1, "run_id": "policy-v1", "checkpoint": "checkpoint-1",
        "by_field": {
            "vehicles[].vin": {"values": 120, "wrong": 60, "missed": 0, "invented": 0},    # rate 0.5
            "coverages[].limit": {"values": 50, "wrong": 20, "missed": 0, "invented": 0},  # rate 0.4
        },
        "by_line": {}, "by_group": {}, "by_mode": {},
    }
    client.write_text("registry/policy-v1/validation_errors.json", json.dumps(errors))

    view = materialize("v1", client, parent_run_id="policy-v1", out_version="v2",
                       hard_top_fields=1, hard_section_names=["coverages"],
                       hard_max_repeat=3, hard_min_values=30)
    assert [f["field"] for f in view.hard_examples["fields"]] == ["vehicles[].vin"]
    assert [e["section"] for e in view.hard_examples["section_fields"]] == ["coverages"]
    first = _epoch_rows(client, view)[0]
    assert sum(r["source_id"] == "pa-field" for r in first) == 3      # the weak field repeats
    assert sum(r["source_id"] == "pa-section" for r in first) == 3    # the weak section repeats too
    assert sum(r["source_id"] == "pa-neither" for r in first) == 1    # holds neither - no extra


def test_materialize_records_a_section_name_that_matches_no_field_as_unmatched(client, plain_real_overrides,
                                                                               monkeypatch):
    rows = [_row(f"pa-{i}", "personal_auto", answer=_answer(vin=f"V{i}" if i < 2 else None)) for i in range(3)]
    _write_corpus(client, rows)
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    client.write_text("registry/policy-v1/validation_errors.json", json.dumps(ERRORS))

    view = materialize("v1", client, parent_run_id="policy-v1", out_version="v2",
                       hard_section_names=["vehicles", "nonexistent_section"], hard_min_values=30)
    assert view.hard_examples["sections_unmatched"] == ["nonexistent_section"]
    assert [e["section"] for e in view.hard_examples["section_fields"]] == ["vehicles"]


def test_materialize_applies_the_manual_rehearsal_override(client, plain_real_overrides, monkeypatch):
    rows, old = _rehearsal_rows()
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "chain_trained_documents", lambda c, run, t=None: (old, None))
    monkeypatch.setattr(paths, "validation_errors_key",
                        lambda run_id, tenant_id=None: f"registry/{run_id}/validation_errors.json", raising=False)
    client.write_text("registry/policy-v1/validation_errors.json", json.dumps(ERRORS))

    # The shipped config has rehearsal off (rehearsal_old_share null); with no
    # override a continued run still trains every document, every epoch.
    off = materialize("v1", client, parent_run_id="policy-v1", out_version="v2")
    assert off.rehearsal == {}

    # The manual override turns rehearsal on, weighted by line errors, for this
    # call only.
    on = materialize("v1", client, parent_run_id="policy-v1", out_version="v2",
                     rehearsal_old_share=0.4, rehearsal_weight_by_line_errors=True)
    assert on.rehearsal["enabled"] is True
    assert on.rehearsal["weighted_by_line_errors"] is True
    from common.config import training_config
    assert training_config("unified")["continued_training"]["rehearsal_old_share"] is None   # still off on disk


def test_train_refuses_rehearsal_overrides_without_continue_from():
    from training.train import TrainingError, train

    with pytest.raises(TrainingError, match="--continue-from"):
        train(corpus_version="v1", out_version="v2", client=object(), corpus_manifest={},
             data_stats=object(), rehearsal_weight_by_line_errors=True)
    with pytest.raises(TrainingError, match="--continue-from"):
        train(corpus_version="v1", out_version="v2", client=object(), corpus_manifest={},
             data_stats=object(), rehearsal_old_share=0.4)


def test_train_refuses_weighting_with_no_share_anywhere_rather_than_silently_no_op():
    """Code review finding (2026-12-10): --rehearsal-weight-by-line-errors alone, with
    the shipped config's rehearsal_old_share still null, used to pass every guard, run
    the whole training job, and leave view.rehearsal == {} with no error and no log
    line - the flag silently did nothing on a paid GPU run. Now refused up front."""
    from training.train import TrainingError, train

    # The shipped config has continued_training.rehearsal_old_share: null - confirmed
    # in test_the_shipped_config_leaves_every_new_option_off. So the flag alone, with
    # no --rehearsal-old-share, has no share to apply anywhere.
    with pytest.raises(TrainingError, match="needs a rehearsal share"):
        train(corpus_version="v1", out_version="v2", client=object(), corpus_manifest={},
             data_stats=object(), continue_from="/adapters/v1", rehearsal_weight_by_line_errors=True)

    # Passing --rehearsal-old-share resolves it - no longer refused on this ground
    # (it still proceeds to validate_all() and beyond, which is not this test's concern;
    # reaching a LATER failure proves THIS check passed).
    with pytest.raises(Exception) as exc_info:
        train(corpus_version="v1", out_version="v2", client=object(), corpus_manifest={},
             data_stats=object(), continue_from="/adapters/v1",
             rehearsal_weight_by_line_errors=True, rehearsal_old_share=0.4)
    assert "needs a rehearsal share" not in str(exc_info.value)


def test_the_cli_exposes_the_manual_retrain_flags():

    from training.train import main

    captured = {}
    import training.train as train_mod

    def fake_train(**kwargs):
        captured.update(kwargs)

    import pytest as _pytest

    monkeypatch = _pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(train_mod, "train", fake_train)
        monkeypatch.setattr(train_mod, "BlobClient", lambda: object())
        monkeypatch.setattr(train_mod, "count_examples", lambda *_a, **_k: 0)

        class _Client:
            def read_json(self, _key):
                return {"example_counts": {}}

        monkeypatch.setattr(train_mod, "BlobClient", lambda: _Client())
        monkeypatch.setattr(train_mod, "detach_module_if_needed", lambda *_a, **_k: False, raising=False)
        from orchestration import detach
        monkeypatch.setattr(detach, "detach_module_if_needed", lambda *_a, **_k: False)

        main(["--corpus", "v1", "--out-version", "v2", "--continue-from", "/adapters/v1",
             "--retrain-weak-fields", "3", "--retrain-weak-max-repeat", "4",
             "--retrain-weak-sections", "coverages, premium",
             "--rehearsal-weight-by-line-errors", "--rehearsal-old-share", "0.25"])
    finally:
        monkeypatch.undo()

    assert captured["retrain_weak_fields"] == 3
    assert captured["retrain_weak_max_repeat"] == 4
    assert captured["retrain_weak_min_values"] is None
    assert captured["retrain_weak_sections"] == ["coverages", "premium"]
    assert captured["rehearsal_weight_by_line_errors"] is True
    assert captured["rehearsal_old_share"] == 0.25


def test_the_cli_rejects_a_blank_section_name():
    from training.train import main

    with pytest.raises(SystemExit):
        main(["--corpus", "v1", "--out-version", "v2", "--retrain-weak-sections", "coverages,"])


# --------------------------------------------------------------------------
# #37 Line balance: count families, fill repeats from other epoch files
# --------------------------------------------------------------------------


def test_a_line_of_few_seeds_and_many_twins_is_small_counted_in_families():
    rows = [r for s in "abcde" for r in _seed("motorcycle", s, 20)]                  # 105 documents, 5 families
    rows += [_row(f"h{i}", "homeowners") for i in range(100)]
    assert line_repeats(rows, min_documents=100, max_repeat=3) == {"motorcycle": 1, "homeowners": 1}
    assert line_repeats(rows, min_documents=100, max_repeat=3, count="families") == {
        "motorcycle": 3, "homeowners": 1}
    assert line_repeats(rows, min_documents=100, max_repeat=3, count="real") == {
        "motorcycle": 3, "homeowners": 1}
    only_twins = [r for r in rows if r.get("synthetic")] + rows[-100:]
    assert line_repeats(only_twins, min_documents=100, max_repeat=3, count="real")["motorcycle"] == 3
    with pytest.raises(corpus_view.CorpusViewError):
        line_repeats(rows, min_documents=100, max_repeat=3, count="pages")


def test_distinct_repeats_come_from_the_other_epoch_files(client, plain, monkeypatch):
    rows = [_row(f"h{i}", "homeowners") for i in range(9)] + [_row("m0", "motorcycle")]
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_balance_settings", lambda: {"min_documents": 9, "max_repeat": 3})
    same = materialize("v1", client)
    copies = [r for r in _epoch_rows(client, same)[0] if r["source_id"] == "m0"]
    assert len(copies) == 3 and len({json.dumps(r, sort_keys=True) for r in copies}) == 1   # today: identical

    monkeypatch.setattr(corpus_view, "_balance_options", lambda: {"count": "documents", "distinct_repeats": True})
    view = materialize("v1", client)
    for epoch, written in enumerate(_epoch_rows(client, view), start=1):
        copies = [r for r in written if r["source_id"] == "m0"]
        expected = [(epoch - 1 + k) % 4 + 1 for k in range(3)]
        assert [r["epoch"] for r in copies] == expected                # its own, then the next two files
        assert sum(r["source_id"].startswith("h") for r in written) == 9
    assert view.rows_by_epoch == same.rows_by_epoch == {1: 12, 2: 12, 3: 12, 4: 12}
    assert view.line_balance["distinct_repeats"] is True


def test_with_every_option_off_the_view_writes_what_it_always_wrote(client, plain, monkeypatch):
    """The default path is the old one, byte for byte: each kept row, repeated in place."""
    rows = [_row(f"h{i}", "homeowners") for i in range(9)] + [_row("m0", "motorcycle")]
    _write_corpus(client, rows)
    monkeypatch.setattr(corpus_view, "_balance_settings", lambda: {"min_documents": 9, "max_repeat": 3})
    view = materialize("v1", client)
    source = client.read_text(paths.corpus_epoch_file("v1", 2)).splitlines()
    expected = [line for line in source for _ in range(3 if '"m0"' in line else 1)]
    assert client.read_text(view.epoch_files[1]).splitlines() == expected
    assert view.rehearsal == view.twin_rotation == view.hard_examples == {}
