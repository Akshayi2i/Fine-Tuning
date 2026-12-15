"""The order a run reads its rows in, with each step's work shared evenly between the GPUs.

On several GPUs an optimizer step ends when the slowest GPU has finished its rows,
and the others wait for it. Rows differ a lot in length (1,000 to 32,000 tokens), so
dealt at random the GPU with the longest rows sets the pace: on the cycle-3 lean
plan's rows, 4 GPUs with 2 rows each, steps come out 17% longer than evenly shared
ones would (2026-12-15, calculated from the rows' lengths).

:func:`run_order` shuffles the run's rows as the trainer would, cuts the shuffled
list into steps, and only then decides which GPU reads which rows OF THAT STEP:
long ones are put with short ones. The rows of a step are the ones the shuffle put
there, so the model learns from the same random steps; the loss is averaged over
the answer tokens of the whole step, on every GPU (transformers'
``average_tokens_across_devices``, on by default), so which GPU read a row does not
weigh in either.

The order reaches ms-swift as a file: :func:`write_ordered` writes the rows in it,
and the run reads that file unshuffled. ms-swift 3 (``BatchSamplerShard``, read in
3.12.6) then deals row ``i`` to GPU ``i % gpus``. :func:`assert_dealing` checks that
of the installed version before a run starts.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

#: ``(rows, rows per device, gpus) -> each GPU's row numbers, in reading order``.
Dealer = Callable[[int, int, int], list[list[int]]]


class RowOrderError(RuntimeError):
    """The rows cannot be ordered, or the trainer would not read them in order."""


def share_rows(lengths: Sequence[int], gpus: int) -> list[list[int]]:
    """The positions of ``lengths`` split over ``gpus`` equal-sized shares whose
    totals are close: longest first, each to the share with the least work so far
    that still has room. With two rows a GPU that pairs the longest with the shortest.
    """
    if gpus < 1 or len(lengths) % gpus:
        raise RowOrderError(f"{len(lengths)} row(s) cannot be split evenly over {gpus} GPU(s)")
    room = len(lengths) // gpus
    shares: list[list[int]] = [[] for _ in range(gpus)]
    work = [0] * gpus
    for position in sorted(range(len(lengths)), key=lambda p: (-lengths[p], p)):
        gpu = min((g for g in range(gpus) if len(shares[g]) < room), key=lambda g: (work[g], g))
        shares[gpu].append(position)
        work[gpu] += lengths[position]
    return shares


def run_order(lengths: Sequence[int], *, rows_per_step: int, gpus: int, seed: int) -> list[int]:
    """Every row number once, in the order the run's file holds them.

    The shuffle depends on ``seed`` and the number of rows alone, and the GPUs only
    order the rows inside a step, so a run resumed on another number of GPUs finds
    the same rows in every step and skips exactly those it has trained on. The rows
    left over after the last full step keep their shuffled order.
    """
    if rows_per_step < 1 or rows_per_step % gpus:
        raise RowOrderError(f"a step of {rows_per_step} row(s) cannot be split over {gpus} GPU(s)")
    shuffled = list(range(len(lengths)))
    random.Random(seed).shuffle(shuffled)
    full = len(shuffled) - len(shuffled) % rows_per_step
    order: list[int] = []
    for start in range(0, full, rows_per_step):
        step = shuffled[start:start + rows_per_step]
        shares = share_rows([lengths[row] for row in step], gpus)
        # Dealt one row at a time, GPU by GPU.
        order.extend(step[share[turn]] for turn in range(rows_per_step // gpus) for share in shares)
    return order + shuffled[full:]


def waiting(lengths: Sequence[int], order: Sequence[int], *, rows_per_step: int, gpus: int) -> float:
    """How much longer the run's steps are than evenly shared ones: 1.0 = no GPU
    waits, 1.17 = 17% longer. Counts a row's time by its tokens, full steps only."""
    slowest = even = 0.0
    for start in range(0, len(order) - len(order) % rows_per_step, rows_per_step):
        step = [lengths[row] for row in order[start:start + rows_per_step]]
        work = [sum(step[gpu::gpus]) for gpu in range(gpus)]
        slowest += max(work)
        even += sum(work) / gpus
    return slowest / even if even else 1.0


def balance_report(lengths: Sequence[int], order: Sequence[int], *,
                   rows_per_step: int, gpus: int, seed: int) -> dict[str, object]:
    """What the sharing saves by the rows' lengths, for the manifest and benchmark.json."""
    plain = list(range(len(lengths)))
    random.Random(seed).shuffle(plain)
    sizes = {"rows_per_step": rows_per_step, "gpus": gpus}
    return {"rows": len(order), **sizes,
            "waiting_unbalanced": round(waiting(lengths, plain, **sizes), 4),
            "waiting_balanced": round(waiting(lengths, order, **sizes), 4)}


def write_ordered(files: Sequence[str | Path], order: Sequence[int], target: str | Path) -> Path:
    """Write the rows of ``files`` (numbered through them, in sequence) to ``target`` in ``order``.

    Copied as bytes, one row at a time: a run's files together are gigabytes.
    """
    places: list[tuple[int, int, int]] = []
    with ExitStack() as opened:
        handles = [opened.enter_context(Path(f).open("rb")) for f in files]
        for index, handle in enumerate(handles):
            at = 0
            for line in handle:
                if line.strip():
                    places.append((index, at, len(line)))
                at += len(line)
        if sorted(order) != list(range(len(places))):
            raise RowOrderError(
                f"the order names {len(order)} row(s) and the staged files hold {len(places)}: "
                "every row has to be read exactly once"
            )
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with part.open("wb") as out:
            for row in order:
                index, at, size = places[row]
                handles[index].seek(at)
                out.write(handles[index].read(size).rstrip(b"\r\n") + b"\n")
    part.replace(path)
    return path


def swift_dealing(rows: int, per_device: int, gpus: int) -> list[list[int]]:  # pragma: no cover - needs ms-swift
    """What the installed ms-swift gives each GPU from an unshuffled file."""
    from swift.llm import BatchSamplerShard

    dealt = []
    for rank in range(gpus):
        sampler = type("Dealt", (BatchSamplerShard,), {"rank": rank, "world_size": gpus})
        batches = sampler(rows, batch_size=per_device, shuffle=False, drop_last=False, data_seed=None)
        dealt.append([row for batch in batches for row in batch])
    return dealt


def assert_dealing(*, per_device: int, rows_per_step: int, gpus: int, dealer: Dealer | None = None) -> None:
    """Refuse a trainer that does not deal row ``i`` to GPU ``i % gpus``: the run
    would train correctly and lose the balance, with nothing to say so."""
    rows = rows_per_step * 3
    dealt = [list(share) for share in (dealer or swift_dealing)(rows, per_device, gpus)]
    if dealt != [list(range(gpu, rows, gpus)) for gpu in range(gpus)]:
        raise RowOrderError(
            "the installed ms-swift does not hand rows to the GPUs in turn "
            f"(first rows of each GPU: {[share[:4] for share in dealt]}), so the balanced order would be "
            "lost. Set batch.balance_rows_across_gpus to false in the training config, or install "
            "the ms-swift version it was checked with (3.12.6)."
        )
