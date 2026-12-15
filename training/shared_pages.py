"""Which questions a run reads together, so their pages are read once.

A window's field groups (decl, arrays, forms) are separate training rows with the
same start: the system prompt and the window's pages, then each group's own request
and answer. Read apart, the model reads those pages once per group. With
``batch.share_page_reading`` the run reads them once and every question after them,
each question hidden from the others, so each is answered exactly as if read alone.
Prompts, answers and the corpus do not change, so serving does not either.

Here, before launch and without a GPU: :func:`group_windows` finds the rows that
share a window and how long each group is, :func:`row_sequence` puts them in the
run's order. In the trainer, ``training/swift_plugins/fideon_shared_pages.py`` reads
each group as one sequence; its docstring says how.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from common.token_math import TOKENS_PER_MESSAGE
from training.length_check import TokenCounter

IMAGE_TAG = "<image>"

#: The environment variable naming the file the plugin reads: the number of rows of
#: each window, in the order the training file holds them, as a JSON list.
WINDOWS_ENV = "FIDEON_SHARED_WINDOWS"

PLUGIN = Path(__file__).resolve().parent / "swift_plugins" / "fideon_shared_pages.py"


@dataclass(frozen=True)
class Window:
    """Rows read as one sequence (their numbers through the run's files), and its tokens."""

    rows: tuple[int, ...]
    tokens: int


def _text(row: dict) -> str:
    return "\0".join(f"{m['role']}\1{m['content']}" for m in row["messages"])


def shared_start(rows: Sequence[dict]) -> int | None:
    """How many characters every row's text starts with alike; None when the rows do
    not share ALL their pages (then there is nothing worth reading together)."""
    images = rows[0]["images"]
    if any(row["images"] != images for row in rows[1:]):
        return None
    start = os.path.commonprefix([_text(row) for row in rows])
    return len(start) if start.count(IMAGE_TAG) == len(images) else None


def group_windows(
    files: Sequence[str | Path], keys: dict[str, list[str]], lengths: dict[str, list[int]], *,
    max_length: int, count_tokens: TokenCounter,
) -> list[Window]:
    """The rows of ``files`` grouped by window, every row in exactly one group.

    ``keys`` (staging's, per file, in row order) name each row's window: the same
    document, pages and reading mode. Only rows of one file are grouped - another
    epoch's draw is another reading. A group past ``max_length`` tokens is split,
    its pages then read once more. A group's tokens are the first row's, measured,
    plus each other row's own part.
    """
    windows: list[Window] = []
    base = 0
    for path in files:
        name = str(Path(path).resolve())
        rows = [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line.strip()]
        if not len(rows) == len(keys[name]) == len(lengths[name]):
            raise ValueError(f"{path}: {len(rows)} rows, {len(keys[name])} window keys, {len(lengths[name])} lengths")
        by_key: dict[str, list[int]] = {}
        for number, key in enumerate(keys[name]):
            by_key.setdefault(key, []).append(number)
        # Each row's own part, counted in one pass over the file.
        own_text: dict[int, str] = {}
        together: list[list[int]] = []
        for numbers in by_key.values():
            start = shared_start([rows[n] for n in numbers]) if len(numbers) > 1 else None
            if start is None:
                together.extend([n] for n in numbers)
                continue
            own_text.update({n: _text(rows[n])[start:] for n in numbers})
            together.append(numbers)
        counted = list(own_text)
        # A cut can fall inside a token, so one more; and the turns' markers.
        own = {n: tokens + 1 + 2 * TOKENS_PER_MESSAGE for n, tokens in
               zip(counted, count_tokens([own_text[n] for n in counted]) if counted else [], strict=True)}
        for numbers in together:
            group: list[int] = []
            tokens = 0
            for n in numbers:
                if group and tokens + own[n] > max_length:
                    windows.append(Window(tuple(base + g for g in group), tokens))
                    group = []
                tokens = tokens + own[n] if group else lengths[name][n]
                group.append(n)
            windows.append(Window(tuple(base + g for g in group), tokens))
        base += len(rows)
    return windows


def row_sequence(windows: Sequence[Window], order: Sequence[int]) -> tuple[list[int], list[int]]:
    """The rows in the windows' ``order``, and each window's number of rows in that order."""
    return [row for w in order for row in windows[w].rows], [len(windows[w].rows) for w in order]
