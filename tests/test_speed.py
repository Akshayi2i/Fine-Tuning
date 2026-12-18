"""The training speed settings (training.speed, time changes 7-10): read, checked, handed to the trainer.

What each does in the model: tests/test_speed_model.py.
"""

from __future__ import annotations

import copy
import json

import pytest

from training import speed
from training import train as T

ON = {"lora_inputs_16bit": True, "recompute_only_what_memory_needs": True, "memory_limit_share": 0.85,
      "liger_kernel": True, "cache_vision_positions": True}


def config(**speed_section):
    cfg = copy.deepcopy(T.training_config("unified"))
    cfg["speed"] = speed_section
    return cfg


def test_shipped_on_as_decided():
    # All four on since 2026-12-18 (user decision); each pod check must still pass before the full run.
    assert speed.settings(T.training_config("unified")) == ON


def test_absent_or_null_is_off_and_adds_nothing():
    args, env = {}, {}
    assert speed.apply(args, env, config()) == {key: False for key in speed.SWITCHES}
    assert args == {} and env == {}
    cfg = config(**{key: None for key in speed.SWITCHES})
    assert not any(speed.settings(cfg).values())


def test_what_is_on_reaches_the_plugin():
    args, env = {"external_plugins": ["/x/fideon_shared_pages.py"]}, {}
    speed.apply(args, env, config(lora_inputs_16bit=True, cache_vision_positions=True))
    assert args["external_plugins"] == ["/x/fideon_shared_pages.py", str(speed.PLUGIN)] and speed.PLUGIN.is_file()
    assert json.loads(env[speed.SETTINGS_ENV]) == {"lora_inputs_16bit": True, "cache_vision_positions": True,
                                                   "recompute_only_what_memory_needs": False, "liger_kernel": False}


def test_the_plugin_reads_the_variable_the_launcher_sets():
    assert f'SETTINGS_ENV = "{speed.SETTINGS_ENV}"' in speed.PLUGIN.read_text(encoding="utf-8")


@pytest.mark.parametrize(("section", "message"), [
    ({"lora_inputs_16bit": "yes"}, "true or false"),
    ({"liger": True}, "names"),
    ({"recompute_only_what_memory_needs": True}, "memory_limit_share"),
    ({"recompute_only_what_memory_needs": True, "memory_limit_share": 0.99}, "memory_limit_share"),
    ({"recompute_only_what_memory_needs": True, "memory_limit_share": True}, "memory_limit_share"),
])
def test_settings_it_cannot_run_with_are_refused(section, message):
    with pytest.raises(speed.SpeedSettingsError, match=message):
        speed.settings(config(**section))


def test_sparing_layers_needs_gradient_checkpointing():
    cfg = config(recompute_only_what_memory_needs=True, memory_limit_share=0.85)
    cfg["batch"]["gradient_checkpointing"] = False
    with pytest.raises(speed.SpeedSettingsError, match="gradient_checkpointing"):
        speed.settings(cfg)


def test_the_training_command_carries_the_plugin(monkeypatch):
    cfg = config(**ON)
    monkeypatch.setattr(T, "training_config", lambda name=None: cfg)
    swift, _recorded = T.build_training_config(corpus_paths=[f"e{i}" for i in range(4)], output_dir="/o",
                                               train_rows=100)
    assert str(speed.PLUGIN) in swift.args["external_plugins"]
    assert json.loads(swift.env[speed.SETTINGS_ENV]) == ON
    assert f"--external_plugins {speed.PLUGIN}" in " ".join(swift.to_cli())


def test_a_wrong_setting_stops_the_launch(monkeypatch):
    cfg = config(lora_inputs_16bit="on")
    monkeypatch.setattr(T, "training_config", lambda name=None: cfg)
    with pytest.raises(T.TrainingError, match="lora_inputs_16bit"):
        T.build_training_config(corpus_paths=[f"e{i}" for i in range(4)], output_dir="/o", train_rows=100)


def test_the_settings_are_not_in_the_run_fingerprint(monkeypatch):
    import common.config

    hashes = []
    for switched in (True, False):
        cfg = config(**{**ON, "liger_kernel": switched})
        monkeypatch.setattr(common.config, "training_config", lambda name, _c=cfg: _c)
        hashes.append(T._settings_hash())
    assert hashes[0] is not None and hashes[0] == hashes[1]
    cfg = config(**ON)
    cfg["seed"] = 7          # a setting that does shape the run still moves it
    monkeypatch.setattr(common.config, "training_config", lambda name: cfg)
    assert T._settings_hash() != hashes[0]
