"""The training speed settings (``speed`` in configs/training/unified.yaml): time changes 7-10.

Read and checked here, before anything is staged; carried out in the trainer by
``training/swift_plugins/fideon_speed.py``, whose docstring says what each does. None changes
the rows, the prompts or the answers; 7 and 9 change 16-bit rounding only, 8 and 10 nothing.
So, like the batch's throughput levers, they are left out of the run fingerprint: a run can
resume with one switched off after its pod check fails.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The environment variable the plugin reads its settings from, as JSON.
SETTINGS_ENV = "FIDEON_SPEED"

PLUGIN = Path(__file__).resolve().parent / "swift_plugins" / "fideon_speed.py"

#: The on/off settings, by time change.
SWITCHES = {
    "lora_inputs_16bit": 7,
    "recompute_only_what_memory_needs": 8,
    "liger_kernel": 9,
    "cache_vision_positions": 10,
}


class SpeedSettingsError(ValueError):
    """A ``speed`` setting the trainer cannot run with."""


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """The ``speed`` section, checked: each switch true or false (absent or null = off), and
    ``memory_limit_share`` a share of the card when change 8 is on. Change 8 needs gradient
    checkpointing (``batch.gradient_checkpointing``): it chooses which layers it spares."""
    section = cfg.get("speed") or {}
    if not isinstance(section, dict):
        raise SpeedSettingsError(f"speed is {section!r}; it must be a mapping")
    unknown = sorted(set(section) - set(SWITCHES) - {"memory_limit_share"})
    if unknown:
        raise SpeedSettingsError(f"speed names {unknown}; it knows {sorted(SWITCHES)} and memory_limit_share")
    out: dict[str, Any] = {}
    for key in SWITCHES:
        value = section.get(key)
        if value is not None and not isinstance(value, bool):
            raise SpeedSettingsError(f"speed.{key} is {value!r}; it must be true or false")
        out[key] = bool(value)
    if out["recompute_only_what_memory_needs"]:
        share = section.get("memory_limit_share")
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.5 <= float(share) <= 0.95:
            raise SpeedSettingsError(f"speed.memory_limit_share is {share!r}; with recompute_only_what_memory_needs "
                                     "it must be a share of the card between 0.5 and 0.95")
        if not (cfg.get("batch") or {}).get("gradient_checkpointing"):
            raise SpeedSettingsError("speed.recompute_only_what_memory_needs chooses which layers gradient "
                                     "checkpointing spares; batch.gradient_checkpointing is off")
        out["memory_limit_share"] = float(share)
    return out


def apply(args: dict[str, Any], env: dict[str, str], cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the plugin with the switches that are on: added to ``args["external_plugins"]`` (beside
    any other plugin) and ``env[SETTINGS_ENV]``. Returns the checked settings; nothing is added when
    every switch is off."""
    chosen = settings(cfg)
    if any(chosen[key] for key in SWITCHES):
        plugins = [p for p in args.get("external_plugins") or [] if p != str(PLUGIN)]
        args["external_plugins"] = [*plugins, str(PLUGIN)]
        env[SETTINGS_ENV] = json.dumps(chosen, sort_keys=True)
    return chosen
