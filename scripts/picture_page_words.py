"""How many words the pages MinerU left partly as a picture hold - to set the picture rule's limit.

The picture rule (``common.grounding.PICTURE_PAGE_MAX_WORDS``, decision 2026-12-04): a value no page's text prints
is kept (flagged ``unverified_image_region``) only when a page it cites is mostly picture - its text at most that
many words. A printed page with a logo holds a full page of words; a scanned schedule left as a picture holds a
header. This counts, over every stored page text (``page_N.md``), the pages holding a picture and how many words
each holds, so the limit is set from the gap between the two kinds, not guessed.

Reads only. Either the stored pages (``processed/`` in Blob, with the read-only storage login) or a local folder of
the same layout (a pod's copy)::

    python -m scripts.picture_page_words --blob
    python -m scripts.picture_page_words --dir /workspace/processed
    python -m scripts.picture_page_words --dir /workspace/processed --list 40   # the 40 pages nearest each limit
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from pathlib import Path

#: The word counts reported as "at most N words" rows.
LIMITS = (10, 25, 50, 75, 100, 150, 200, 300, 500)
_PAGE = re.compile(r"(?:^|/)page_(\d+)\.md$")


def _local_pages(root: Path) -> Iterator[tuple[str, int, str]]:
    for path in sorted(root.rglob("page_*.md")):
        match = _PAGE.search(path.as_posix())
        if match:
            yield path.parent.as_posix(), int(match.group(1)), path.read_text(encoding="utf-8", errors="replace")


def _blob_pages(prefix: str) -> Iterator[tuple[str, int, str]]:
    from artifact_registry.blob_client import BlobClient

    client = BlobClient()
    for key in sorted(client.list(prefix)):
        match = _PAGE.search(key)
        if match:
            yield key.rsplit("/", 1)[0], int(match.group(1)), client.read_text(key)


def page_counts(pages: Iterator[tuple[str, int, str]]) -> tuple[int, list[tuple[int, str, int]]]:
    """``(pages read, [(words, document, page)] of the pages holding a picture)``."""
    from common.grounding import TolerantPage

    total, pictured = 0, []
    for document, number, text in pages:
        total += 1
        page = TolerantPage(text)
        if page.has_image:
            pictured.append((len(page.sequence), document, number))
    return total, sorted(pictured)


def report(total: int, pictured: list[tuple[int, str, int]], listed: int = 0) -> str:
    lines = [f"pages read: {total}", f"pages holding a picture: {len(pictured)}"]
    if not pictured:
        return "\n".join(lines)
    words = [count for count, _doc, _page in pictured]
    for limit in LIMITS:
        lines.append(f"  at most {limit:>4} words: {sum(1 for count in words if count <= limit):>6}")
    for share in (0.1, 0.25, 0.5, 0.75, 0.9):
        lines.append(f"  {int(share * 100):>3}% of them hold at most {words[min(len(words) - 1, int(share * len(words)))]} words")
    if listed:
        lines.append(f"\nthe {listed} picture pages with the fewest words (look at each: logo or picture of a schedule?)")
        lines += [f"  {count:>5} words  {doc}  page {page}" for count, doc, page in pictured[:listed]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--blob", action="store_true", help="read the stored pages in Blob (processed/)")
    where.add_argument("--dir", type=Path, help="read a local folder of page_N.md files")
    parser.add_argument("--prefix", default="processed/", help="the Blob prefix to read (--blob)")
    parser.add_argument("--list", type=int, default=0, help="also list this many picture pages, fewest words first")
    args = parser.parse_args(argv)
    pages = _blob_pages(args.prefix) if args.blob else _local_pages(args.dir)
    total, pictured = page_counts(pages)
    print(report(total, pictured, args.list))
    return 0


if __name__ == "__main__":
    sys.exit(main())
