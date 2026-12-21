"""Before training: did every labelled document reach the corpus, and is its page text sound?

Cycle 1 trained without 8 of its 84 policies (5 train, 2 val, 1 test) and nothing stopped it: one
blank "Hazardous Materials listing" form, OCR'd with 14 pictures inside its table, gave a page of
156,140 characters, a few rows went over their token budget, the build set each document aside
whole with one warning line, and 8 of 84 was under the 25% guard. Found on 2026-11-07, by hand.

This report is made by the dataset build (stage 4) before anything is written, and by
``python -m data_pipeline.data_health`` on its own. It holds:

* **documents that would not reach the corpus**, with why: labelled but not loaded (no OCR, render
  only, no pages) and set aside by the build (over the token budget, empty label, expansion failed).
  Each one STOPS the build until it is fixed or the person agrees to train without it
  (``--accept-set-aside``). This is the only check that stops anything.
* documents left out by design: the frozen eval set and its families, twins over the per-seed cap;
* pages whose stored OCR text held pictures, taken out when read (``common.ocr_text``);
* pages with no text at all, per document;
* the largest pages by characters, to see one that is out of line;
* rows over their token budget (the build's cap report);
* with ``--images`` (standalone only: one storage call per page), the same page image read into
  different OCR text - the same picture should give the same text; and, for each page with no text, how much
  of its image is print (:func:`blank_page_ink`), to tell a blank page from one the OCR could not read.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: How many of the largest pages the report lists.
LARGEST_PAGES = 10
#: How many entries of a long list the printed report shows (the JSON keeps them all).
SHOWN = 20
#: Storage calls made at once by the image check.
IMAGE_WORKERS = 16


#: What ``build_jsonl`` notes about a gold value no window teaches where it is printed, and whether it is lost.
#: ``away from home``: a row taught on the pages printing its name or figures, left out of a caption-only page.
#: ``orphaned`` counts row pieces, the rest values. An orphaned piece is lost only where no other window teaches its
#: values (``orphan taught nowhere``, policy_windows.orphans_taught_nowhere): until 2026-11-09 every piece was
#: counted as lost, and the build's warning called them unreadable.
UNTAUGHT_KINDS: dict[str, tuple[str, bool]] = {
    "unread": ("printed on a page no window of its group reads", True),
    "unplaced": ("no page recorded for it", True),
    "orphan taught nowhere": ("in a row piece no window ties to its row, and taught by no other window", True),
    "orphaned": ("row pieces left out of a window that cannot tie them to their row; their values are checked "
                 "against the other windows", False),
    "away from home": ("taught on the pages that print it, not on a caption-only page", False),
}
_NOTE = re.compile(r"^window [^:]+: (unread|unplaced|orphan taught nowhere|orphaned|away from home) (.+)$")


def untaught_values(window_notes: dict[str, Sequence[str]] | None) -> dict[str, dict[str, int]]:
    """Per document, how many distinct gold values each kind of window note names (modes counted once)."""
    out: dict[str, dict[str, int]] = {}
    for source_id, notes in (window_notes or {}).items():
        seen: dict[str, set[str]] = defaultdict(set)
        for note in notes:
            if match := _NOTE.match(str(note)):
                seen[match.group(1)].add(match.group(2))
        if seen:
            out[source_id] = {kind: len(paths) for kind, paths in sorted(seen.items())}
    return out


def lost_values(window_notes: dict[str, Sequence[str]] | None) -> dict[str, list[dict[str, str]]]:
    """Per document, each gold value no training row teaches, by path and why (the lost kinds of
    :data:`UNTAUGHT_KINDS`, modes counted once): the values to fix, not only their number (2026-11-10)."""
    out: dict[str, list[dict[str, str]]] = {}
    for source_id, notes in (window_notes or {}).items():
        seen: dict[str, str] = {}
        for note in notes:
            match = _NOTE.match(str(note))
            if match and UNTAUGHT_KINDS[match.group(1)][1]:
                seen.setdefault(match.group(2), match.group(1))
        if seen:
            out[source_id] = [{"path": path, "why": why} for path, why in sorted(seen.items())]
    return out


def _lost(counts: dict[str, int]) -> int:
    return sum(n for kind, n in counts.items() if UNTAUGHT_KINDS.get(kind, ("", True))[1])


@dataclass
class DataHealth:
    """What the corpus would hold, and what it would not, before it is written."""

    documents_loaded: int
    documents_kept: int
    not_loaded: list[tuple[str, str]] = field(default_factory=list)
    set_aside: list[tuple[str, str]] = field(default_factory=list)
    excluded_eval: list[str] = field(default_factory=list)
    twins_left_out: list[str] = field(default_factory=list)
    #: Left out by the person's list (configs/corpus_leave_out.yaml): source ids.
    left_out_by_list: list[str] = field(default_factory=list)
    picture_pages: list[dict[str, Any]] = field(default_factory=list)
    blank_pages: dict[str, list[int]] = field(default_factory=dict)
    largest_pages: list[dict[str, Any]] = field(default_factory=list)
    cap_report: dict[str, Any] = field(default_factory=dict)
    #: Per document, gold values by why no training row teaches them (``build_jsonl`` window notes, one value
    #: counted once across reading modes): see :data:`UNTAUGHT_KINDS`.
    untaught: dict[str, dict[str, int]] = field(default_factory=dict)
    #: Per document, the gold values no training row teaches, by path and why (:func:`lost_values`).
    lost: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    #: None when the image check was not run.
    same_image_different_text: list[dict[str, Any]] | None = None
    #: Page image keys the image check could not read (left out of it, not fatal).
    images_not_read: list[str] = field(default_factory=list)
    #: With ``--images``: each page with no text and the share of its image that is print (:func:`blank_page_ink`).
    blank_page_ink: list[dict[str, Any]] | None = None
    accepted: list[str] = field(default_factory=list)

    @property
    def missing(self) -> list[tuple[str, str]]:
        """Every labelled document that would not reach the corpus, with why."""
        return list(self.not_loaded) + list(self.set_aside)

    def unaccepted(self, accepted: Iterable[str] = ()) -> list[tuple[str, str]]:
        agreed = set(accepted)
        return [(source_id, why) for source_id, why in self.missing if source_id not in agreed]

    def accepted_but_not_missing(self, accepted: Iterable[str]) -> list[str]:
        """Ids agreed to with ``--accept-set-aside`` that are not missing: a typo, or fixed since."""
        missing = {source_id for source_id, _why in self.missing}
        return sorted(set(accepted) - missing)

    def as_dict(self) -> dict[str, Any]:
        body = asdict(self)
        body["not_loaded"] = [{"source_id": s, "reason": r} for s, r in self.not_loaded]
        body["set_aside"] = [{"source_id": s, "reason": r} for s, r in self.set_aside]
        body["summary"] = {
            "documents_missing": len(self.missing),
            "documents_missing_not_accepted": len(self.unaccepted(self.accepted)),
            "pages_with_pictures": len(self.picture_pages),
            "pictures_removed": sum(p["pictures"] for p in self.picture_pages),
            "characters_removed": sum(p["characters_removed"] for p in self.picture_pages),
            "documents_with_blank_pages": len(self.blank_pages),
            "blank_pages": sum(len(pages) for pages in self.blank_pages.values()),
            "gold_values_never_taught": sum(_lost(c) for c in self.untaught.values()),
            "documents_with_values_never_taught": sum(1 for c in self.untaught.values() if _lost(c)),
            "gold_values_taught_elsewhere": sum(c.get("away from home", 0) for c in self.untaught.values()),
            "orphaned_row_pieces": sum(c.get("orphaned", 0) for c in self.untaught.values()),
            "same_image_different_text_groups": (None if self.same_image_different_text is None
                                                 else len(self.same_image_different_text)),
            "page_images_not_read": len(self.images_not_read),
            "pages_with_no_text_but_print": (None if self.blank_page_ink is None else
                                             sum(1 for p in self.blank_page_ink if p.get("has_print"))),
        }
        return body

    def render(self) -> str:
        """The report as a person reads it."""
        summary = self.as_dict()["summary"]
        out = ["DATA HEALTH",
               f"  documents loaded: {self.documents_loaded}; reaching the corpus: {self.documents_kept}"]
        if self.missing:
            out.append(f"  NOT reaching the corpus: {len(self.missing)}")
            for source_id, why in self.missing[:SHOWN]:
                mark = " (accepted)" if source_id in set(self.accepted) else ""
                out.append(f"    {source_id}{mark}: {_short(why)}")
            if len(self.missing) > SHOWN:
                out.append(f"    ... and {len(self.missing) - SHOWN} more (data_health.json)")
        else:
            out.append("  every loaded document reaches the corpus")
        if self.excluded_eval:
            out.append(f"  left out by design, frozen eval set and its families: {len(self.excluded_eval)}")
        if self.twins_left_out:
            out.append(f"  left out by design, twins over the train, val or test cap: {len(self.twins_left_out)}")
        if self.left_out_by_list:
            out.append(f"  left out by design, the leave-out list (configs/corpus_leave_out.yaml): "
                       f"{len(self.left_out_by_list)}")
        out.append(f"  pages whose OCR text held pictures (taken out): {summary['pages_with_pictures']} "
                   f"({summary['pictures_removed']} pictures, {summary['characters_removed']:,} characters)")
        for page in self.picture_pages[:SHOWN]:
            out.append(f"    {page['source_id']} page {page['page']}: {page['pictures']} picture(s), "
                       f"{page['characters_removed']:,} characters")
        out.append(f"  pages with no text: {summary['blank_pages']} in {summary['documents_with_blank_pages']} "
                   "document(s)")
        for source_id, pages in sorted(self.blank_pages.items(), key=lambda kv: -len(kv[1]))[:SHOWN]:
            out.append(f"    {source_id}: {len(pages)} page(s): {_pages(pages)}")
        if self.blank_page_ink is not None:
            printed = [p for p in self.blank_page_ink if p.get("has_print")]
            out.append(f"  of those, image with print on it (>= {PRINT_INK_PERCENT}% dark pixels): {len(printed)} - "
                       "the OCR read no text from a page that has some")
            for page in sorted(printed, key=lambda p: -p["ink_percent"])[:SHOWN]:
                out.append(f"    {page['source_id']} page {page['page']}: {page['ink_percent']}% dark")
        if self.largest_pages:
            out.append("  largest pages (characters, after pictures are taken out):")
            for page in self.largest_pages:
                out.append(f"    {page['source_id']} page {page['page']}: {page['characters']:,}")
        lost = summary["gold_values_never_taught"]
        out.append(f"  gold values no training row teaches: {lost} in "
                   f"{summary['documents_with_values_never_taught']} document(s) "
                   f"(not lost: {summary['gold_values_taught_elsewhere']} taught on their home pages; "
                   f"{summary['orphaned_row_pieces']} orphaned row pieces, their values checked against the other "
                   f"windows)")
        for kind, (meaning, is_lost) in UNTAUGHT_KINDS.items():
            if is_lost and (n := sum(c.get(kind, 0) for c in self.untaught.values())):
                out.append(f"    {kind}: {n} - {meaning}")
        for source_id, counts in sorted(self.untaught.items(), key=lambda kv: -_lost(kv[1]))[:SHOWN]:
            if _lost(counts):
                out.append(f"    {source_id}: {_lost(counts)} ({', '.join(f'{k} {n}' for k, n in counts.items())})")
                for value in self.lost.get(source_id, [])[:SHOWN]:
                    out.append(f"      {value['path']}  ({value['why']})")
        rejected = self.cap_report.get("documents_rejected") if isinstance(self.cap_report, dict) else None
        if rejected:
            out.append(f"  documents with a row over its token budget: {rejected} (largest rows by task: "
                       f"{self.cap_report.get('max_tokens_seen_by_task')})")
        if self.same_image_different_text is None:
            out.append("  same image, different text: not checked (python -m data_pipeline.data_health --images)")
        else:
            groups = self.same_image_different_text
            pages = sum(len(g["pages"]) for g in groups)
            out.append(f"  same page image read into different text: {len(groups)} image(s), {pages} page(s)")
            if self.images_not_read:
                out.append(f"    {len(self.images_not_read)} page image(s) could not be read and are not in this "
                           f"check (first: {self.images_not_read[0]})")
            for group in groups[:SHOWN]:
                shown = ", ".join(f"{p['source_id']} p{p['page']}" for p in group["pages"][:6])
                out.append(f"    {group['distinct_texts']} different texts: {shown}")
        return "\n".join(out)


def _short(text: str, limit: int = 300) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _pages(pages: Sequence[int], limit: int = 15) -> str:
    shown = ", ".join(map(str, pages[:limit]))
    return shown + (f", ... ({len(pages)} in all)" if len(pages) > limit else "")


def assess(
    documents: Sequence[Any],
    built: Any,
    *,
    not_loaded: Sequence[tuple[str, str]] = (),
    picture_pages: Sequence[dict[str, Any]] = (),
    excluded_eval: Sequence[str] = (),
    twins_left_out: Sequence[str] = (),
    left_out_by_list: Sequence[str] = (),
    accepted: Iterable[str] = (),
    largest: int = LARGEST_PAGES,
) -> DataHealth:
    """The report for ``documents`` (each with ``source_id`` and ``ocr_pages``) as ``built`` would write them."""
    kept = {row["source_id"] for row in built.all_rows}
    blank: dict[str, list[int]] = {}
    sizes: list[tuple[int, str, int]] = []
    for document in documents:
        source_id = getattr(document, "source_id", None)
        pages = list(getattr(document, "ocr_pages", None) or [])
        empty = [number for number, text in enumerate(pages, start=1) if not str(text or "").strip()]
        if empty and source_id:
            blank[source_id] = empty
        sizes += [(len(text or ""), source_id, number) for number, text in enumerate(pages, start=1) if source_id]
    sizes.sort(key=lambda item: (-item[0], item[1], item[2]))
    cap = built.cap_report.as_dict() if hasattr(built.cap_report, "as_dict") else dict(built.cap_report or {})
    set_aside = [(str(s), str(r)) for s, r in built.skipped]
    # A loaded document in no row that the build never named: lost all the same, so named here.
    named = {source_id for source_id, _reason in set_aside}
    ids = [getattr(document, "source_id", None) for document in documents]
    set_aside += [(source_id, "in no row of the built corpus, and the build recorded no reason")
                  for source_id in ids if source_id and source_id not in kept and source_id not in named]
    return DataHealth(
        documents_loaded=len(documents) + len(excluded_eval) + len(twins_left_out) + len(left_out_by_list),
        documents_kept=len(kept),
        not_loaded=[(str(s), str(r)) for s, r in not_loaded],
        set_aside=set_aside,
        excluded_eval=sorted(map(str, excluded_eval)),
        twins_left_out=sorted(map(str, twins_left_out)),
        left_out_by_list=sorted(map(str, left_out_by_list)),
        picture_pages=sorted((dict(p) for p in picture_pages),
                             key=lambda p: (-p["characters_removed"], p["source_id"], p["page"])),
        blank_pages=blank,
        largest_pages=[{"source_id": s, "page": p, "characters": n} for n, s, p in sizes[:largest]],
        cap_report=cap,
        untaught=untaught_values(getattr(built, "window_notes", None)),
        lost=lost_values(getattr(built, "window_notes", None)),
        accepted=sorted(set(accepted)),
    )


def assess_plan(ctx: Any, plan: Any) -> DataHealth:
    """:func:`assess` for a planned corpus (``pipeline_dag.plan_corpus``) and the context that loaded it."""
    return assess(
        plan.documents, plan.built,
        not_loaded=getattr(ctx, "documents_not_loaded", ()),
        picture_pages=getattr(ctx, "ocr_pictures", ()),
        excluded_eval=getattr(plan, "excluded_eval", ()),
        twins_left_out=getattr(plan, "twins_left_out", ()),
        left_out_by_list=list(getattr(plan, "left_out", None) or ()),
        accepted=getattr(ctx, "accept_set_aside", ()),
    )


def stop_message(health: DataHealth, accepted: Iterable[str] = ()) -> str | None:
    """Why the build must stop, or None: a labelled document that would not reach the corpus and that the
    person has not agreed to leave out."""
    left = health.unaccepted(accepted)
    if not left:
        return None
    lines = [f"{len(left)} labelled document(s) would not reach the corpus, and training would run without "
             "them. The corpus was not built."]
    lines += [f"  {source_id}: {_short(why)}" for source_id, why in left[:SHOWN]]
    if len(left) > SHOWN:
        lines.append(f"  ... and {len(left) - SHOWN} more (data_health.json beside the corpus)")
    lines.append("Fix each (the reason says how), or, to train without them knowingly, run the same command "
                 "again with --accept-set-aside " + ",".join(source_id for source_id, _why in left))
    return "\n".join(lines)


def _normalized(text: str) -> str:
    """As ``evaluation.metrics.near_copy`` compares pages: no spacing, no case."""
    return re.sub(r"\s+", "", str(text or "")).casefold()


def same_image_different_text(client: Any, documents: Sequence[Any],
                              workers: int = IMAGE_WORKERS) -> tuple[list[dict[str, Any]], list[str]]:
    """Page images that are byte-identical but whose OCR text differs, across ``documents``
    (each with ``source_id``, ``image_paths`` and ``ocr_pages``), and the image keys that could not be read.

    Hashed as near-copy pairing hashes them (``near_copy.page_image_digests``: the MD5 stored with each image,
    one properties call a page, or the image's own bytes when none is stored). A page that cannot be read is
    left out and named, rather than stopping the whole report.
    """
    from evaluation.metrics.near_copy import page_image_digests

    pages = [(document.source_id, number, key, text)
             for document in documents
             for number, (key, text) in enumerate(zip(document.image_paths, document.ocr_pages, strict=False),
                                                  start=1)]
    digests = page_image_digests(client, [key for _s, _n, key, _t in pages], workers=workers)
    by_image: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    unread: list[str] = []
    for (source_id, number, key, text), image in zip(pages, digests, strict=True):
        if image is None:
            unread.append(key)
            continue
        by_image[image].append((source_id, number, _normalized(text)))
    groups = []
    for image, members in by_image.items():
        texts = {text for _s, _n, text in members}
        if len(members) > 1 and len(texts) > 1:
            groups.append({"image_md5": image, "distinct_texts": len(texts),
                           "pages": [{"source_id": s, "page": n} for s, n, _t in members]})
    groups.sort(key=lambda g: (-len(g["pages"]), g["image_md5"]))
    return groups, unread


#: The share of dark pixels from which a page image with no OCR text counts as having print on it. An assumption,
#: not measured: a scanned blank page carries some speckle, so the measured share is reported beside it.
PRINT_INK_PERCENT = 1.0


def ink_percent(image_bytes: bytes) -> float:
    """The share of a page image's pixels that are dark (below mid-gray), in percent, to two decimals."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as image:
        gray = image.convert("L")
        histogram = gray.histogram()
    total = sum(histogram) or 1
    return round(100.0 * sum(histogram[:128]) / total, 2)


def blank_page_ink(client: Any, documents: Sequence[Any], blank_pages: dict[str, list[int]],
                   workers: int = IMAGE_WORKERS) -> tuple[list[dict[str, Any]], list[str]]:
    """For each page with no OCR text, the share of its image that is print, and the image keys that could not be
    read: a blank page has next to none; a page the OCR could not read has some (2026-11-09: 40 pages in 10
    documents had no text, and nothing said which were blank)."""
    from concurrent.futures import ThreadPoolExecutor

    keys = {document.source_id: list(document.image_paths) for document in documents}
    pages = [(source_id, page, keys[source_id][page - 1])
             for source_id, numbers in blank_pages.items() if source_id in keys
             for page in numbers if 0 < page <= len(keys[source_id])]

    def measure(key: str) -> float | None:
        try:
            return ink_percent(client.read_bytes(key))
        except Exception:  # noqa: BLE001 - an unreadable page is named, not fatal
            return None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        shares = list(pool.map(measure, [key for _s, _p, key in pages]))
    out, unread = [], []
    for (source_id, page, key), share in zip(pages, shares, strict=True):
        if share is None:
            unread.append(key)
            continue
        out.append({"source_id": source_id, "page": page, "ink_percent": share,
                    "has_print": share >= PRINT_INK_PERCENT})
    return out, unread


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI over plan_corpus and assess
    parser = argparse.ArgumentParser(
        prog="python -m data_pipeline.data_health",
        description="Report, before training, which labelled documents would not reach the corpus and why, "
                    "and what their page text looks like. Writes nothing to storage.")
    parser.add_argument("--tenant", default=None)
    parser.add_argument("--images", action="store_true",
                        help="also find page images that are identical but read into different text "
                             "(one storage call per page)")
    parser.add_argument("--accept-set-aside", dest="accept_set_aside", default="",
                        help="comma-separated ids agreed to stay out of the corpus")
    parser.add_argument("--as-unfrozen", dest="as_unfrozen", action="store_true",
                        help="plan the delivered split as if the eval set were not frozen, so a document delivered "
                             "as test that missed the freeze is checked too (read-only: nothing is written)")
    parser.add_argument("--out", default=None, help="write the full report here as JSON")
    args = parser.parse_args(argv)
    # It reads every page of every labelled document, and with --images asks storage about each page image:
    # minutes on a full corpus, so on the pod it runs in tmux like every long job (orchestration.detach).
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("data_pipeline.data_health", argv):
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")

    from orchestration.pipeline_dag import plan_corpus
    from orchestration.run import accepted_set_aside, build_context

    ctx = build_context(argparse.Namespace(tenant=args.tenant, dry_run=False),
                        accept_set_aside=accepted_set_aside(args.accept_set_aside), plan_unfrozen=args.as_unfrozen)
    plan = plan_corpus(ctx)
    health = assess_plan(ctx, plan)
    if args.images:
        health.same_image_different_text, health.images_not_read = same_image_different_text(
            ctx.client, plan.documents)
        health.blank_page_ink, unread = blank_page_ink(ctx.client, plan.documents, health.blank_pages)
        health.images_not_read += unread
    print(health.render())
    if typo := health.accepted_but_not_missing(ctx.accept_set_aside):
        print(f"\n--accept-set-aside names document(s) that are not missing: {typo}")
    if args.out:
        Path(args.out).write_text(json.dumps(health.as_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nReport written to {args.out}")
    message = stop_message(health, ctx.accept_set_aside)
    if message:
        print("\n" + message)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
