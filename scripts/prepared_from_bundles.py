"""Join prepared bundles with the OCR delivered with the data, as the folders ``import_prepared`` reads.

From cycle 3 the OCR comes with the data (decision 2026-11-30): per document, the page images and the per-page
MinerU markdown, in a folder named after the PDF. ``prepare_bundles`` corrects each gold, draws the split and
writes the review record; ``import_prepared`` reads one folder per document with ``page_N.png``, ``page_N.md``,
``golden.json`` and ``metadata.json``. Nothing joined the two: this does.

    python -m scripts.prepared_from_bundles --bundles data/c3_prep/bundles --ocr "data/source data/OCR" \\
        --out data/c3_prep/import
    python -m data_pipeline.ingestion.import_prepared --input data/c3_prep/import --doc-type policy --check-only

``--ocr`` is searched for a folder named after each bundle's source PDF (:func:`source_name`) or after the bundle
itself (:func:`ocr_names`: the December 2026 re-read names each practice copy's folder so) holding ``IMG/``
and ``MD/``, or for ``IMG/<name>/`` and ``MD/<name>/`` (:func:`ocr_folders`) - at any depth, so the delivery's line and carrier folders need no mapping. A bundle is left out,
with the reason, when its OCR folder is missing or found twice, or when its PDF, its page images and its page
texts do not count the same pages: a page image paired with another page's text teaches the model to read one
page while looking at another. Files are hard-linked (no second copy on the same drive), copied where a link is
impossible. The bundles and the OCR are never changed. Writes nothing with ``--dry-run``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

#: What a bundle carries over as it is: its gold, its metadata, and a package's page map and part golds.
BUNDLE_FILES = ("golden.json", "metadata.json", "parts.json")
PART_GOLDS = "golden.part.*.json"
_PAGE = re.compile(r"page[_-]?(\d+)", re.I)


@dataclass
class JoinReport:
    written: list[str] = field(default_factory=list)
    left_out: list[tuple[str, str]] = field(default_factory=list)

    def describe(self) -> str:
        lines = [f"joined {len(self.written)} bundle(s) with their OCR"]
        lines += [f"  left out {name}: {why}" for name, why in self.left_out]
        return "\n".join(lines)


def source_name(bundle: str) -> str:
    """The source PDF's name a bundle was made from: ``<line>__<kind>__<name>`` (real documents of several lines),
    ``<line>__<carrier>__<seed>__original`` (a seed beside its twins), or the twin's own name."""
    parts = bundle.split("__")
    if bundle.endswith("__original") and len(parts) >= 4:
        return parts[2]
    if len(parts) >= 3:
        return "__".join(parts[2:])
    return bundle


def ocr_names(bundle: str) -> list[str]:
    """The names a bundle's OCR folder may carry, as :func:`ocr_folders` keys them: its source PDF's name
    (:func:`source_name`), or the bundle's own whole name, which the December 2026 re-read of the cycle 3 data gives
    each practice copy's folder (``auto__twin__auto_guard_autob_policy_twin_001``). A bundle found under both names
    in two different folders is left out, as any doubled folder is: which reading is its own is not known."""
    from data_pipeline.ingestion.prepare_bundles import _slug

    return list(dict.fromkeys((source_name(bundle), _slug(bundle))))


def ocr_folders(root: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Every document's OCR under ``root`` as ``(page images folder, page texts folder)``, by its name as a bundle's
    name holds it: put through ``prepare_bundles``' own naming (``_slug``), which writes "company_of__flood_doc_1" as
    "company_of_flood_doc_1". Two layouts: ``<name>/IMG/`` with ``<name>/MD/``, and a carrier's shared folders
    ``IMG/<name>/`` with ``MD/<name>/`` (the cycle 3 twins of package and RV policies)."""
    from data_pipeline.ingestion.prepare_bundles import _slug

    found: dict[str, list[tuple[Path, Path]]] = {}
    for md in root.rglob("MD"):
        if not md.is_dir():
            continue
        nested = [p for p in md.iterdir() if p.is_dir()]
        if nested:
            for texts in nested:
                found.setdefault(_slug(texts.name), []).append((md.parent / "IMG" / texts.name, texts))
        else:
            found.setdefault(_slug(md.parent.name), []).append((md.parent / "IMG", md))
    return found


def _pages(folder: Path, suffix: str) -> list[tuple[int, Path]]:
    pages = []
    for path in folder.glob(f"*{suffix}"):
        match = _PAGE.search(path.stem)
        if match:
            pages.append((int(match.group(1)), path))
    return sorted(pages)


def _pdf_pages(pdf: Path) -> int | None:
    try:
        import pymupdf
    except ImportError:  # pragma: no cover - a declared dependency
        return None
    with pymupdf.open(pdf) as doc:
        return doc.page_count


#: Tries per file: a USB drive can fail one read and serve the same file on the next.
READ_TRIES = 3


def _place(source: Path, target: Path, *, keep_same_size: bool = False) -> None:
    """Link ``source`` at ``target``, else copy it. With ``keep_same_size`` a file already there at the same size
    is kept, so a run stopped part way resumes; a copy that fails is tried again (:data:`READ_TRIES`)."""
    if target.exists():
        if keep_same_size and target.stat().st_size == source.stat().st_size:
            return
        target.unlink()
    for attempt in range(1, READ_TRIES + 1):
        try:
            os.link(source, target)
            return
        except OSError:
            pass
        try:
            shutil.copy2(source, target)
            return
        except OSError:
            if attempt == READ_TRIES:
                raise
            time.sleep(2)


def join(bundles: Path, ocr: Path, out: Path, *, dry_run: bool = False) -> JoinReport:
    """One import folder per bundle under ``out`` (see the module's description)."""
    report = JoinReport()
    folders = ocr_folders(ocr)
    for bundle in sorted(p for p in bundles.iterdir() if p.is_dir() and (p / "golden.json").is_file()):
        names = ocr_names(bundle.name)
        found = list(dict.fromkeys(folder for name in names for folder in folders.get(name, [])))
        if len(found) != 1:
            named = " or ".join(repr(name) for name in names)
            report.left_out.append((bundle.name, f"{len(found)} OCR folders named {named} under {ocr}"))
            continue
        images, texts = _pages(found[0][0], ".png"), _pages(found[0][1], ".md")
        numbers = [n for n, _ in images]
        expected = list(range(1, len(images) + 1))
        pdf_pages = _pdf_pages(bundle / "document.pdf") if (bundle / "document.pdf").is_file() else None
        if not images or numbers != expected:
            report.left_out.append((bundle.name, f"page images numbered {numbers[:5]}..., not 1..{len(images)}"))
            continue
        if [n for n, _ in texts] != numbers:
            report.left_out.append((bundle.name, f"{len(images)} page images and {len(texts)} page texts"))
            continue
        if pdf_pages is not None and pdf_pages != len(images):
            report.left_out.append((bundle.name, f"the PDF has {pdf_pages} pages and the OCR {len(images)}"))
            continue
        report.written.append(bundle.name)
        if dry_run:
            continue
        target = out / bundle.name
        target.mkdir(parents=True, exist_ok=True)
        # Page files a stopped run already placed are kept; the bundle's own files are always placed afresh, since
        # a re-bundled gold can keep its size.
        for number, path in images:
            _place(path, target / f"page_{number}.png", keep_same_size=True)
        for number, path in texts:
            _place(path, target / f"page_{number}.md", keep_same_size=True)
        bundle_files = [*(bundle / f for f in BUNDLE_FILES), *bundle.glob(PART_GOLDS)]
        for file in bundle_files:
            if file.is_file():
                _place(file, target / file.name)
        wanted = ({f"page_{n}.png" for n, _ in images} | {f"page_{n}.md" for n, _ in texts}
                  | {f.name for f in bundle_files if f.is_file()})
        for stale in target.iterdir():
            if stale.name not in wanted:
                shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bundles", required=True, type=Path, help="prepare_bundles' output")
    parser.add_argument("--ocr", required=True, type=Path, help="the delivered OCR: <name>/IMG and <name>/MD")
    parser.add_argument("--out", required=True, type=Path, help="the folders import_prepared reads")
    parser.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = parser.parse_args(argv)
    # On the pod, run detached in tmux: a closed laptop must not stop this job.
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("scripts.prepared_from_bundles", argv):
        return 0
    report = join(args.bundles, args.ocr, args.out, dry_run=args.dry_run)
    print(report.describe())
    return 1 if report.left_out else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
