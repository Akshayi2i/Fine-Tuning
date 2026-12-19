"""Several vLLM engines on one GPU, for selection, calibration and the gate (time change 11).

Why: vLLM 0.11.0 prepares a request's page images in its frontend process, one request after
another (about 2 s each, ``model_runner.watched_chat``), and the GPU waits through it - most of
a reading's 2.0-3.5 s (night review 2026-12-16, 04). Each engine has a frontend of its own, so
``evaluation.engines_per_gpu`` engines on a card prepare that many requests at once. The images,
prompts, adapter and settings are the ones one engine reads with; answers differ only as two runs
already do (near ties). Adopted 2026-12-17, shipped on 2026-12-18 (user decision); its pod check:
400 validation rows read both ways (Documentation/POD_SESSION_CYCLE3_COMMANDS.md).

A **slot** is one engine: the GPU's own id for its first engine (``"0"``), ``"0#1"``, ``"0#2"``
for the others, so the workers' bookkeeping, keyed by slot, keeps them apart. :func:`slot_env`
gives a slot's worker its card, its share of the card's memory (``gpu_memory_utilization``
divided between the card's engines) and the card's turn (:func:`card_turn`): engines of one card
start one at a time, and none hands its memory back while another starts, because vLLM sizes its
cache from the memory it finds free while it starts.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SEPARATOR = "#"
#: This engine's share of its card (``gpu_memory_utilization``), set when the card has several.
SHARE_ENV = "FIDEON_ENGINE_MEMORY_SHARE"
#: The card's lock file: held by an engine while it starts.
TURN_ENV = "FIDEON_ENGINE_TURN"
#: How long an engine waits for the card's turn: well past a cold start (123-153 s measured) and a
#: slow weight load. Past it, it starts anyway and says so.
WAIT_SECONDS = 900
#: The most engines a card is given.
MOST_PER_GPU = 8


class EngineSlotsError(ValueError):
    """``evaluation.engines_per_gpu`` the pipeline cannot run with."""


def engines_per_gpu() -> int:
    """``evaluation.engines_per_gpu`` in the adapter's training config; 1 (one engine a card, as
    before 2026-12-18) when unset."""
    from common.adapter import ADAPTER
    from common.config import training_config

    value = (training_config(ADAPTER.training_config).get("evaluation") or {}).get("engines_per_gpu")
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MOST_PER_GPU:
        raise EngineSlotsError(f"evaluation.engines_per_gpu is {value!r}; it must be a whole number from 1 to "
                               f"{MOST_PER_GPU}, or null for one engine a card")
    return value


def slots(gpus: list[str], per_gpu: int | None = None) -> list[str]:
    """Every engine of ``gpus``, the cards' first engines first: ``["0", "1", "0#1", "1#1"]``."""
    count = engines_per_gpu() if per_gpu is None else int(per_gpu)
    return [gpu if engine == 0 else f"{gpu}{SEPARATOR}{engine}" for engine in range(count) for gpu in gpus]


def slot_gpu(slot: str) -> str:
    """The card a slot's engine runs on."""
    return str(slot).split(SEPARATOR, 1)[0]


def slot_engine(slot: str) -> int:
    """The slot's place among its card's engines (0 for the first)."""
    _gpu, _sep, engine = str(slot).partition(SEPARATOR)
    return int(engine) if engine else 0


def memory_share(engines: int, utilization: float) -> float:
    """Each of ``engines`` engines' share of a card that one engine would take ``utilization`` of."""
    return math.floor(float(utilization) / max(1, int(engines)) * 1000 + 1e-9) / 1000   # down: never past it


def slot_name(slot: str) -> str:
    """A slot as file names carry it: ``"0"``, ``"0-e1"``."""
    return str(slot).replace(SEPARATOR, "-e")


def slot_env(slot: str, started: list[str], turns_dir: Path | str) -> dict[str, str]:
    """The environment a slot's worker starts with: its card, and with others of ``started`` on the
    card, its memory share and the card's turn (a lock file under ``turns_dir``)."""
    gpu = slot_gpu(slot)
    on_card = sum(1 for other in started if slot_gpu(other) == gpu)
    env = {"CUDA_VISIBLE_DEVICES": gpu}
    if on_card > 1:
        from inference_core.runner_config import load_runner_config

        Path(turns_dir).mkdir(parents=True, exist_ok=True)
        env[SHARE_ENV] = f"{memory_share(on_card, load_runner_config().gpu_memory_utilization):.3f}"
        env[TURN_ENV] = str(Path(turns_dir) / f"gpu{gpu}.turn")
    return env


@contextmanager
def card_turn(*, seconds: float = WAIT_SECONDS, sleep: Any = time.sleep, doing: str = "starting") -> Iterator[None]:
    """Held while this engine starts, and while it stops (``doing="stopping"``): the card's other
    engines start before or after it, never with it, and none hands its memory back while one
    starts. vLLM measures the memory it finds free while it starts and assumes no other process
    on the card changes its use meanwhile (vLLM 0.11.0 ``gpu_worker.determine_available_memory``):
    memory another engine takes is counted as its own, and memory another engine frees fails
    the start outright ("Error in memory profiling", the smoke gate on 4x H200, 2026-12-19: an
    engine on card 1 that finished its piece exited while the card's other engine started, so
    that engine failed and the document's windows were read again in halves). Every start
    takes it, a worker's later ones too. One engine a card: nothing to take."""
    turn = os.environ.get(TURN_ENV)
    try:
        import fcntl
    except ImportError:                                   # not on Linux: no pod, no turns
        fcntl = None
    if not turn or fcntl is None:
        yield
        return
    with open(turn, "a+", encoding="utf-8") as handle:
        began = time.monotonic()
        held = False
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except OSError:
                if time.monotonic() - began > seconds:
                    log.warning("engine slots: the card's turn (%s) was not free in %d s; %s anyway", turn,
                                seconds, doing)
                    break
                sleep(2.0)
        if held:
            log.info("engine slots: the card's turn after %.0f s; %s", time.monotonic() - began, doing)
        try:
            yield
        finally:
            if held:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def utilization(configured: float) -> float:
    """``gpu_memory_utilization`` for this engine: its share when the card has several."""
    share = os.environ.get(SHARE_ENV)
    return float(share) if share else float(configured)
