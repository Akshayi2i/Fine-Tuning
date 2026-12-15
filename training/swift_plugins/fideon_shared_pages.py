"""ms-swift plugin: read the questions about one window as one sequence, the pages once.

Loaded with ``--external_plugins`` when ``batch.share_page_reading`` is on. The
training file holds one row per question, a window's rows next to each other; the
file :data:`WINDOWS_ENV` names says how many rows each window has.

**The sequence.** ``[pages][question 1 + answer][question 2 + answer]...``. The
pages are what every row of the window starts with, token for token. Each question
keeps the positions it has when read alone: they continue from the pages, not from
the question before it.

**The attention.** Flash attention already takes sequences packed side by side with
their own lengths (``cu_seq_lens``), and lets the attended side be longer than the
asking one: the causal mask is then aligned to the end, so a token sees everything
before it in its own sequence. So the pages go in as one sequence, and question i as
one whose asking side is question i and whose attended side is ``pages + question i``.
No question attends to another. The kernel, and the arithmetic, are the ones a
row read alone goes through; only the pages' keys and values are used again instead of
computed again. The lengths travel with the inputs as the arguments the model already
passes to every layer, with one more, :data:`ATTENDED`: where each attended side lies.

Everything is checked as it is built, and a window that cannot be shared faithfully
stops the run (:class:`SharedPagesError`) rather than train on something else.

Self-contained: ms-swift imports this file by path.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch

WINDOWS_ENV = "FIDEON_SHARED_WINDOWS"          # training.shared_pages.WINDOWS_ENV
#: Marks a row as one of a window's; eval rows do not have it and are read as always.
IN_WINDOW = "_fideon_window"
#: The model argument: which positions each attended side is made of.
ATTENDED = "fideon_attended"
IGNORED = -100


class SharedPagesError(RuntimeError):
    """The rows of a window cannot be read as one sequence faithfully."""


def shared_tokens(rows: Sequence[dict[str, Any]], image_token: int) -> int:
    """How many tokens every row starts with alike, short of any supervised one.

    Refused unless that covers every page image: the images go in once, with the pages.
    """
    ids = [list(row["input_ids"]) for row in rows]
    # A question keeps at least the token before its answer: that token predicts the first supervised one.
    limit = min(next((i for i, label in enumerate(row["labels"]) if label != IGNORED), len(row["labels"]))
                for row in rows) - 1
    first = ids[0]
    shared = 0
    while shared < limit and all(other[shared] == first[shared] for other in ids[1:]):
        shared += 1
    images = {sum(token == image_token for token in row) for row in ids}
    if len(images) != 1 or sum(token == image_token for token in first[:max(shared, 0)]) != images.pop():
        raise SharedPagesError(f"the {len(rows)} rows of a window do not start with the same pages "
                               f"({shared} tokens alike): the training file and {WINDOWS_ENV} do not match")
    return shared


def merge_rows(rows: Sequence[dict[str, Any]], positions: Sequence[torch.Tensor], image_token: int) -> dict[str, Any]:
    """The window's rows (as ms-swift encodes them) as one, plus its layout.

    ``positions`` are each row's own position ids, last dimension the tokens: the
    pages take the first row's, every question its own row's.
    """
    shared = shared_tokens(rows, image_token)
    first = rows[0]
    for row, places in zip(rows[1:], positions[1:], strict=True):
        if not torch.equal(places[..., :shared], positions[0][..., :shared]):
            raise SharedPagesError("the shared pages have different positions in two rows of a window")
        for name in ("image_grid_thw", "pixel_values"):
            mine, theirs = first.get(name), row.get(name)
            if (mine is None) != (theirs is None) or (mine is not None and not torch.equal(mine, theirs)):
                raise SharedPagesError(f"two rows of a window have different images ({name})")
    merged = {key: value for key, value in first.items() if key not in ("labels", "input_ids", "loss_scale", "length")}
    for name in ("input_ids", "labels", "loss_scale"):
        if first.get(name) is not None:
            merged[name] = list(first[name][:shared]) + [t for row in rows for t in row[name][shared:]]
    merged["position_ids"] = torch.cat(
        [positions[0][..., :shared], *(places[..., shared:] for places in positions)], dim=-1)
    merged["length"] = len(merged["input_ids"])
    merged["_layout"] = (shared, [len(row["input_ids"]) - shared for row in rows])
    return merged


def attention_arguments(shared: int, questions: Sequence[int]) -> dict[str, torch.Tensor]:
    """The lengths flash attention reads the sequence with, and :data:`ATTENDED`."""
    asking = torch.tensor([shared, *questions], dtype=torch.int32)
    attended = torch.tensor([shared, *(shared + q for q in questions)], dtype=torch.int32)
    zero = torch.zeros(1, dtype=torch.int32)
    pages, places, at = torch.arange(shared), [torch.arange(shared)], shared
    for question in questions:
        places += [pages, torch.arange(at, at + question)]
        at += question
    return {"cu_seq_lens_q": torch.cat([zero, asking.cumsum(0, dtype=torch.int32)]),
            "cu_seq_lens_k": torch.cat([zero, attended.cumsum(0, dtype=torch.int32)]),
            "max_length_q": asking.max(), "max_length_k": attended.max(), ATTENDED: torch.cat(places)}


def attending(attention: Callable[..., Any]) -> Callable[..., Any]:
    """``attention`` (transformers' flash attention), given each question's attended side."""

    def forward(module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                attention_mask: Any, *args: Any, **kwargs: Any) -> Any:
        places = kwargs.pop(ATTENDED, None)
        if places is not None:
            if attention_mask is not None:
                raise SharedPagesError("shared pages were given an attention mask")
            key, value = key.index_select(2, places), value.index_select(2, places)      # [1, heads, tokens, size]
        return attention(module, query, key, value, attention_mask, *args, **kwargs)

    forward.shares_pages = True          # type: ignore[attr-defined]
    return forward


class WindowDataset(torch.utils.data.Dataset):
    """One item per window: the list of its encoded rows."""

    def __init__(self, rows: Any, sizes: Sequence[int]) -> None:
        if sum(sizes) != len(rows) or min(sizes, default=1) < 1:
            raise SharedPagesError(f"{WINDOWS_ENV} describes {sum(sizes)} rows and the training file has {len(rows)}")
        self.rows, self.sizes, self.starts = rows, list(sizes), [0]
        for size in self.sizes:
            self.starts.append(self.starts[-1] + size)

    def __len__(self) -> int:
        return len(self.sizes)

    def __getitem__(self, window: int) -> list[dict[str, Any]]:
        start, end = self.starts[window], self.starts[window + 1]
        return [{**self.rows[row], IN_WINDOW: True} for row in range(start, end)]


def patch_template(template_class: Any) -> None:
    """Teach the model's ms-swift template to join a window's rows."""
    pack, collate = template_class.packing_row, template_class._data_collator

    def packing_row(self: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not any(row.get(IN_WINDOW) for row in rows):
            return pack(self, rows)
        from swift.llm import Template

        positions = [self._get_position_ids({**row, "input_ids": torch.tensor(row["input_ids"])[None]}) for row in rows]
        merged = merge_rows(rows, positions, self.image_token_id)
        self._fideon_layout = merged["_layout"]
        # The base class's: the model's own would number the joined sequence as one text.
        return Template.packing_row(self, [merged])

    def _data_collator(self: Any, batch: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        window = any(row.get(IN_WINDOW) for row in batch)
        if window and (not self.padding_free or kwargs.get("padding_to")):
            raise SharedPagesError("shared pages need padding_free and no padding")
        inputs = collate(self, batch, **kwargs)
        if window:
            inputs.update(attention_arguments(*self._fideon_layout))
            if int(inputs["cu_seq_lens_q"][-1]) != inputs["input_ids"].shape[-1]:
                raise SharedPagesError("the joined sequence and its layout have different lengths")
        return inputs

    template_class.packing_row, template_class._data_collator = packing_row, _data_collator


def patch_attention() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    current = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    if not getattr(current, "shares_pages", False):
        ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = attending(current)


def patch_dataset(trainer_class: Any, sizes: Sequence[int]) -> None:
    """Hand the trainer windows instead of rows. The validation rows stay as they are."""
    prepare = trainer_class._post_process_datasets

    def _post_process_datasets(self: Any, datasets: list[Any]) -> list[Any]:
        datasets = prepare(self, datasets)
        datasets[0] = WindowDataset(datasets[0], sizes)
        self.template.packing = True          # the collator then joins an item's list of rows
        return datasets

    trainer_class._post_process_datasets = _post_process_datasets


def install(sizes: Sequence[int]) -> None:
    from swift.llm.template.template.qwen import Qwen3VLTemplate
    from swift.llm.train.sft import SwiftSft

    patch_attention()
    patch_template(Qwen3VLTemplate)
    patch_dataset(SwiftSft, sizes)


if os.environ.get(WINDOWS_ENV):
    with open(os.environ[WINDOWS_ENV], encoding="utf-8") as _file:
        install(json.load(_file))
