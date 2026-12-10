"""Join prepared bundles with the OCR delivered with the data, as the folders ``import_prepared`` reads.

From cycle 3 the OCR comes with the data (decision 2026-11-30): per document, the page images and the per-page
MinerU markdown, in a folder named after the PDF. ``prepare_bundles`` corrects each gold, draws the split and
writes the review record; ``import_prepared`` reads one folder per document with ``page_N.png``, ``page_N.md``,
``golden.json`` and ``metadata.json``. Nothing joined the two: this does.

    python -m scripts.prepared_from_bundles --bundles data/c3_prep/bundles --ocr "data/source data/OCR" \\
        --out data/c3_prep/import
    python -m data_pipeline.ingestion.import_prepared --input data/c3_prep/import --doc-type policy --check-only

``--ocr`` is searched for a folder named after each bundle's source PDF (:func:`source_name`) holding ``IMG/``
and ``MD/`` - at any depth, so the delivery's line and carrier folders need no mapping. A bundle is left out,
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


def ocr_folders(root: Path) -> dict[str, list[Path]]:
    """Every OCR folder under ``root`` (one holding ``MD/``), by its name as a bundle's name holds it: put through
    ``prepare_bundles``' own naming (``_slug``), which writes "company_of__flood_doc_1" as "company_of_flood_doc_1"."""
    from data_pipeline.ingestion.prepare_bundles import _slug

    found: dict[str, list[Path]] = {}
    for md in root.rglob("MD"):
        if md.is_dir():
            found.setdefault(_slug(md.parent.name), []).append(md.parent)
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


def _place(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def join(bundles: Path, ocr: Path, out: Path, *, dry_run: bool = False) -> JoinReport:
    """One import folder per bundle under ``out`` (see the module's description)."""
    report = JoinReport()
    folders = ocr_folders(ocr)
    for bundle in sorted(p for p in bundles.iterdir() if p.is_dir() and (p / "golden.json").is_file()):
        name = source_name(bundle.name)
        found = folders.get(name, [])
        if len(found) != 1:
            report.left_out.append((bundle.name, f"{len(found)} OCR folders named {name!r} under {ocr}"))
            continue
        images, texts = _pages(found[0] / "IMG", ".png"), _pages(found[0] / "MD", ".md")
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
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for number, path in images:
            _place(path, target / f"page_{number}.png")
        for number, path in texts:
            _place(path, target / f"page_{number}.md")
        for file in [*(bundle / f for f in BUNDLE_FILES), *bundle.glob(PART_GOLDS)]:
            if file.is_file():
                _place(file, target / file.name)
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
