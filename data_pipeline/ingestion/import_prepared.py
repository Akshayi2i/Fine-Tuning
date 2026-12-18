"""Import documents that arrive already prepared (IMPL-03, IMPL-04, arch §8a).

The normal intake is a PDF: ingestion stores it, OCR renders pages and produces
MinerU markdown, and labeling writes the golden JSON. This importer is for the
case where all three already exist — page images, per-page markdown and a golden
JSON written against the canonical schema — and only need to be placed where the
pipeline reads them.

**It writes into the existing layout rather than a parallel one.** After an
import, ``_is_preprocessed`` reports those documents complete, ``stage_labeling``
counts them and the dataset build picks them up with no other change. A second
layout would mean a second set of readers, and one of them would eventually be
missed.

Two guards, both load-bearing:

* **The MinerU version is required.** The model learns how MinerU formats its
  output, so a version bump is distribution shift (arch §8a). The serving
  endpoint refuses to start when its OCR version does not match the corpus pin —
  and an import that left the pin blank would make that check unverifiable
  rather than satisfied.
* **The golden JSON is validated before it is written.** A malformed label that
  reaches ``golden-labels/`` is a training target nobody checked, and the first
  symptom is a model that learned the wrong shape.

Nothing is written to ``raw-documents/``: there is no PDF, so the importer never
touches the unredacted-PII layer at all.

**A package policy** (spec Documentation/LOB_DETECTION_AND_PACKAGE_READ.md §5,
decision D1) arrives with its gold per part: ``golden.json`` is the common gold
(against ``_fallback.json``), ``golden.part.<line>.json`` one gold per line part
(against that line's schema; a line with no schema against ``_fallback.json``),
and ``parts.json`` the page map ``{"declarations_page", "common_pages", "parts":
[{"line", "pages"}]}``. Every page must be placed exactly once and every gold
must satisfy its schema, or the bundle is refused. Stored for the corpus build
(``package_rows.load_package``): the common gold as the document's
``golden.json``, each part's as ``golden.part.<line>.json`` beside it
(``package_rows.part_gold_key``), and the map in the label metadata under
``package``, with ``lob`` ``commercial_package`` and ``package_lines``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from artifact_registry import paths
from artifact_registry.blob_client import BlobClient
from common.constants import ACTIVE_DOC_TYPES
from common.ids import next_source_id
from common.ocr_text import clean_page_text
from common.schemas import SchemaError, iter_validation_errors
from data_pipeline.ingestion.import_labeled_pdfs import import_history, twin_index

log = logging.getLogger(__name__)

_PAGE_RE = re.compile(r"page[_-]?(\d+)", re.I)

#: Image formats an import may supply. Everything is stored as PNG whatever
#: arrives: `processed/.../page_N.png` is what every reader asks for by name
#: (`input_builder.page_images_for`, the dataset build, pre-annotation), so a
#: stored .jpg would leave a document that looks complete and whose pages
#: nothing can find.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
STORED_SUFFIX = "png"

#: A package bundle's page map, and its part golds (``golden.part.<line>.json``).
PARTS_FILE = "parts.json"
PART_GOLD_GLOB = "golden.part.*.json"


class ImportError_(RuntimeError):
    """Raised when a prepared bundle cannot be imported safely."""


@dataclass
class PreparedDocument:
    """One directory of prepared inputs."""

    directory: Path
    images: list[Path] = field(default_factory=list)
    markdown: list[Path] = field(default_factory=list)
    golden: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    #: A package's page map (``parts.json``) and its part golds by the line their
    #: file names (``golden.part.<line>.json``); None and empty for any other document.
    parts: dict[str, Any] | None = None
    part_golds: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.images)


@dataclass
class ImportReport:
    """What an import run did, per document."""

    imported: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def describe(self) -> str:
        lines = [f"imported {len(self.imported)} document(s)"]
        lines += [f"  skipped {name}: {why}" for name, why in self.skipped]
        return "\n".join(lines)


def _page_number(path: Path) -> int:
    match = _PAGE_RE.search(path.stem)
    if not match:
        raise ImportError_(
            f"{path.name} does not name its page. Files must be page_1.png / page_1.md: "
            "page order is what pairs an image with the text on it, and a wrong pairing "
            "teaches the model to read one page while looking at another."
        )
    return int(match.group(1))


def read_prepared(directory: Path) -> PreparedDocument:
    """Load one prepared directory, in page order."""
    doc = PreparedDocument(directory=directory)
    # One list sorted by PAGE NUMBER across every image extension. Sorting each
    # extension separately and concatenating put page_1.jpg after page_9.png, so
    # a mixed bundle paired images with another page's markdown — the exact
    # failure `_page_number` refuses an unnumbered file to prevent.
    doc.images = sorted(
        (path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=_page_number,
    )
    doc.markdown = sorted((p for p in directory.glob("*.md")), key=_page_number)

    golden_path = directory / "golden.json"
    if not golden_path.exists():
        raise ImportError_(f"{directory.name} has no golden.json")
    doc.golden = json.loads(golden_path.read_text(encoding="utf-8"))

    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        doc.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # A package's per-part gold: its page map and one gold per part.
    for path in sorted(directory.glob(PART_GOLD_GLOB)):
        line = path.name[len("golden.part."):-len(".json")]
        doc.part_golds[line] = json.loads(path.read_text(encoding="utf-8"))
    parts_path = directory / PARTS_FILE
    if parts_path.exists():
        doc.parts = json.loads(parts_path.read_text(encoding="utf-8"))
    elif doc.part_golds:
        raise ImportError_(
            f"{directory.name} has part golds ({', '.join(sorted(doc.part_golds))}) and no {PARTS_FILE}: a "
            "package's parts are trained over their own pages, which only its page map names."
        )

    if not doc.images:
        raise ImportError_(f"{directory.name} has no page images")
    # Pages are stored by position (import_document enumerates from 1), so the
    # page numbers must be 1..N with no gap - a gap would file a page under a
    # stored number that the golden's page_ref (the delivery's own numbering) no
    # longer points to, the exact mis-read `_page_number` exists to prevent.
    image_pages = [_page_number(path) for path in doc.images]
    if image_pages != list(range(1, len(image_pages) + 1)):
        raise ImportError_(
            f"{directory.name} has page images numbered {image_pages}, not 1..{len(image_pages)} "
            "with no gap. Pages are stored by position, so a gap files a page under the wrong "
            "stored number and a cited page_ref then points to a different page."
        )
    if doc.markdown:
        markdown_pages = [_page_number(path) for path in doc.markdown]
        if markdown_pages != image_pages:
            raise ImportError_(
                f"{directory.name} has images for pages {image_pages} and markdown for pages "
                f"{markdown_pages}. They are paired per page, so a mismatch means some page's "
                "text belongs to a different page's image."
            )
    return doc


def _as_png(image: Path) -> bytes:
    """The page as PNG bytes, converting only when it is not one already.

    Converted here rather than stored as-is because the whole pipeline addresses
    pages as ``page_N.png``. Lossless, and it happens once at import rather than
    on every read.
    """
    if image.suffix.lower() == ".png":
        return image.read_bytes()
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - Pillow is a declared dependency
        raise ImportError_(
            f"{image.name} is not a PNG and Pillow is not installed to convert it. Pages are "
            "stored as page_N.png because that is what every reader asks for by name."
        ) from exc

    import io

    with Image.open(image) as opened:
        buffer = io.BytesIO()
        opened.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _checksum(doc: PreparedDocument) -> str:
    """SHA-256 over the page files, in order — there is no PDF to hash.

    Deduplication and the OCR-skip check both key on this, so it has to be
    stable: same pages in the same order, same digest.
    """
    digest = hashlib.sha256()
    for path in doc.images + doc.markdown:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_document(doc: PreparedDocument, doc_type: str) -> tuple[Any, Any]:
    """Every check an import makes before it writes: the line, a package's page map and part golds, the gold
    against its schema, the form-edition rule and the review record. Returns ``(lob, package)`` - the package
    ``None`` for any other document - or raises :class:`ImportError_` naming the first problem.

    :func:`import_document` runs it first; ``--check-only`` runs it alone, so a delivery is checked before any
    storage is touched, by the same code the import uses."""
    acord_form = doc.metadata.get("acord_form")
    from common.lob import merge_line

    # Classic auto is read as personal auto (common.lob.MERGED_LINES).
    lob = merge_line(doc.metadata.get("lob") or doc.golden.get("line_of_business"))
    package = _checked_package(doc, doc_type, lob) if doc.parts is not None else None
    if package is not None:
        from data_pipeline.dataset_builder.package_rows import PACKAGE_LINE

        # The common gold is read against _fallback.json, as commercial_package is.
        lob = PACKAGE_LINE
    try:
        errors = list(iter_validation_errors(doc.golden, doc_type, acord_form, lob))
    except SchemaError as exc:
        raise ImportError_(f"{doc.directory.name}: no schema to validate against — {exc}") from exc
    if errors:
        from common.schemas import old_shape_hint

        hint = old_shape_hint(doc.golden, doc_type, acord_form, lob)
        raise ImportError_(
            f"{doc.directory.name}: golden.json does not satisfy the {doc_type} schema — "
            f"{hint or errors[0]}. A label that reaches golden-labels/ is a training target nobody "
            "checked, and the first symptom is a model that learned the wrong shape."
        )
    # The form-edition convention, where the label rules hold (label_rules_apply),
    # as the labelled-PDF import checks it: a gold whose number still carries the
    # edition would train one convention while the gate scores the other.
    from data_pipeline.ingestion.label_rules import edition_problems

    edition_errors, edition_warnings = edition_problems(doc.golden, doc_type, lob)
    if edition_errors:
        raise ImportError_(f"{doc.directory.name}: {edition_errors[0]}")
    for warning in edition_warnings:
        log.warning("%s: %s", doc.directory.name, warning)

    # Every gold needs a review record to train or score (decision 2026-10-22).
    from data_pipeline.labeling.export_golden_labels import review_problem

    problem = review_problem(doc.golden, doc.metadata)
    if problem:
        raise ImportError_(f"{doc.directory.name}: {problem}")
    return lob, package


def import_document(
    doc: PreparedDocument,
    doc_type: str,
    client: BlobClient,
    *,
    mineru_version: str,
    tenant_id: str | None = None,
    source_id: str | None = None,
    ocr_device: str = "unknown",
    read_every_page_by_ocr: bool | None = None,
) -> str:
    """Place one prepared document where the pipeline reads it. Returns its id.

    ``read_every_page_by_ocr``: whether the delivered markdown is MinerU's reading
    of every page's IMAGE (scans and hybrids alike), never a PDF's text layer -
    stated by whoever produced it, and recorded in the OCR meta as a reading by
    the pipeline records it. The corpus build holds every document to
    configs/shared/ocr.yaml's setting (``run_mineru.read_as_configured``), so an
    import that records nothing is refused there while the setting is on. None
    records nothing, as before.
    """
    if doc_type not in ACTIVE_DOC_TYPES:
        raise ImportError_(f"unknown doc_type {doc_type!r}; active: {list(ACTIVE_DOC_TYPES)}")
    if not mineru_version:
        raise ImportError_(
            "an import must record the MinerU version that produced its markdown. The model "
            "learns how MinerU formats its output (arch §8a), and serving refuses to start when "
            "its OCR version does not match the corpus pin — a blank pin makes that check "
            "unverifiable rather than satisfied."
        )

    from data_pipeline.labeling.export_golden_labels import review_record

    acord_form = doc.metadata.get("acord_form")
    lob, package = check_document(doc, doc_type)

    # The next id unused ANYWHERE - raw PDFs, processed pages, labels - so an
    # imported document cannot take the id of one that was ingested as a PDF
    # (or the reverse) and overwrite its pages and label.
    from data_pipeline.ingestion.pull_raw_pdfs import taken_source_ids

    existing = taken_source_ids(client, doc_type, tenant_id)
    source_id = source_id or next_source_id(existing, doc_type)

    for page, image in enumerate(doc.images, start=1):
        client.write_bytes(
            paths.processed_page(doc_type, source_id, page, STORED_SUFFIX, tenant_id),
            _as_png(image),
        )
    for page, markdown in enumerate(doc.markdown, start=1):
        client.write_text(
            paths.processed_page(doc_type, source_id, page, "md", tenant_id),
            clean_page_text(markdown.read_text(encoding="utf-8")),
        )

    client.write_json(paths.ocr_meta(doc_type, source_id, tenant_id), {
        "source_id": source_id,
        "doc_type": doc_type,
        "tenant_id": paths._tenant(tenant_id),
        "page_count": doc.page_count,
        "mineru_version": mineru_version,
        "ocr_device": ocr_device,
        "preprocessing_date": datetime.now(UTC).isoformat(),
        "resolution_cap_px": doc.metadata.get("resolution_cap_px"),
        "source_checksum": _checksum(doc),
        # Imported markdown carries no per-page table counts, so the IMPL-09
        # row-completeness cross-check has nothing to compare against for these
        # documents. Empty rather than zero: zero would read as "no rows found".
        "table_row_counts": {},
        "failed_pages": [],
        "imported": True,
        # An import that supplies no markdown is image-only by construction.
        "render_only": not doc.markdown,
        # How the delivered text was read, as the person importing states it: the
        # same keys a pipeline reading writes (run_mineru), so the corpus build
        # and serving's OCR pin hold it to the same setting. Only for real text:
        # an image-only bundle was read by nothing.
        **({"read_every_page_by_ocr": read_every_page_by_ocr, "read_by_ocr": read_every_page_by_ocr}
           if read_every_page_by_ocr is not None and doc.markdown else {}),
    })

    client.write_json(paths.golden_label(doc_type, source_id, tenant_id), doc.golden)
    package_metadata: dict[str, Any] = {}
    if package is not None:
        from data_pipeline.dataset_builder.package_rows import (
            PACKAGE_KEY,
            PACKAGE_LINES_KEY,
            PACKAGE_UNPRINTED_KEY,
            part_gold_key,
        )

        for line, gold in package.part_golds.items():
            client.write_json(part_gold_key(doc_type, source_id, line, tenant_id), gold)
        package_metadata = {PACKAGE_KEY: package.map_dict(), PACKAGE_LINES_KEY: list(package.lines),
                            PACKAGE_UNPRINTED_KEY: package.part_unprinted}
    metadata_key = paths.label_metadata(doc_type, source_id, tenant_id)
    history = import_history(client, metadata_key, doc.directory.name)
    client.write_json(metadata_key, {
        "source_id": source_id,
        "doc_type": doc_type,
        "acord_form": acord_form,
        "lob": lob,
        # Which page each golden value came from. Without it the policy
        # decomposition has to apportion rows across windows instead of placing
        # them (§7b).
        "field_provenance": doc.metadata.get("field_provenance", {}),
        "document_kind": doc.metadata.get("document_kind"),
        "template_id": doc.metadata.get("template_id"),
        "carrier": doc.metadata.get("carrier"),
        "twin_index": twin_index(doc.metadata),
        "render_mode": doc.metadata.get("render_mode"),
        "synthetic": bool(doc.metadata.get("synthetic", False)),
        # Carried through exactly as import_labeled_pdfs writes them. Without these
        # three the corpus loader reads None/False/[] for every prepared document:
        # the delivered split is lost, so plan_corpus re-DRAWS the split (dropping
        # data/split_overrides.csv and skipping assert_no_insured_across_splits),
        # held-out carriers are not reported apart, and label values no page prints
        # are no longer left out of their windows.
        # Label values no page prints (prepare_bundles' label rules).
        "unprinted_values": list(doc.metadata.get("unprinted_values") or []),
        # A test document whose carrier no training document has: the frozen set
        # reports it apart (pipeline_dag.delivered_held_out_ids).
        "held_out_carrier": bool(doc.metadata.get("held_out_carrier", False)),
        # The delivery's own split (train/val/test): the corpus build then uses it
        # as given (split_groups.assign_delivered_splits) instead of re-drawing.
        "split": str(doc.metadata["split"]).lower() if doc.metadata.get("split") else None,
        # A copy of a validation or test policy delivered for training on purpose (18 Dec 2026): its own family in
        # the corpus build (pipeline_dag.use_delivered_families), recorded on the corpus manifest.
        "copy_of_eval_policy": bool(doc.metadata.get("copy_of_eval_policy", False)),
        # The review record, and for a twin the seed it was inherited from.
        **review_record(doc.metadata),
        "labeled_at": datetime.now(UTC).isoformat(),
        "imported_from": doc.directory.name,
        # Every folder it was imported from, this one last (pull_raw_pdfs.purge_plan).
        "imported_from_history": history,
        # A package: its page map, lines and per-part unprinted values (package_rows.load_package).
        **package_metadata,
    })

    if not doc.metadata.get("field_provenance"):
        log.warning(
            "%s has no field_provenance, so per-alias evaluation cannot score it until alias "
            "derivation backfills its surface labels.",
            source_id,
        )
    log.info("imported %s as %s (%d pages)", doc.directory.name, source_id, doc.page_count)
    return source_id


def _checked_package(doc: PreparedDocument, doc_type: str, lob: object) -> Any:
    """A package bundle's page map and part golds, checked before anything is written:
    every page 1..page_count placed exactly once, one gold per part, each part's gold
    against its line's schema (``_fallback.json`` for a line with none) and the
    form-edition rule, and the bundle's line either ``commercial_package`` or the
    parts' lines. Returns the ``package_rows.PackageGold``."""
    from common.lob import lob_lines
    from data_pipeline.dataset_builder.package_rows import (
        PACKAGE_LINE,
        PACKAGE_UNPRINTED_KEY,
        PackageError,
        parse_package_map,
        part_validation_errors,
        with_golds,
    )
    from data_pipeline.ingestion.label_rules import edition_problems

    name = doc.directory.name
    if doc_type != "policy":
        raise ImportError_(f"{name}: a {PARTS_FILE} makes it a package policy, and its doc_type is {doc_type!r}")
    try:
        package = parse_package_map(doc.parts, doc.page_count)
        package = with_golds(package, doc.part_golds, doc.metadata.get(PACKAGE_UNPRINTED_KEY))
    except PackageError as exc:
        raise ImportError_(f"{name}: {exc}") from exc
    named = lob_lines(lob.split(",") if isinstance(lob, str) else lob)
    if named not in (frozenset({PACKAGE_LINE}), frozenset(package.lines)):
        raise ImportError_(f"{name}: its line is {lob!r}, and a package is filed as {PACKAGE_LINE} or as its "
                           f"parts' lines ({', '.join(package.lines)})")
    _check_package_agreement(name, doc.golden, package)
    for line, gold in package.part_golds.items():
        errors = part_validation_errors(line, gold)
        if errors:
            raise ImportError_(
                f"{name}: golden.part.{line}.json does not satisfy the {line} schema - {errors[0]}. A part's "
                "gold is the target of that part's read; one nobody checked teaches the wrong shape."
            )
        edition_errors, edition_warnings = edition_problems(gold, doc_type, line)
        if edition_errors:
            raise ImportError_(f"{name}: golden.part.{line}.json: {edition_errors[0]}")
        for warning in edition_warnings:
            log.warning("%s (%s part): %s", name, line, warning)
    return package


def _lob_part_lines(gold: dict[str, Any]) -> list[str]:
    from common.lob import lob_lines

    out: list[str] = []
    for entry in gold.get("lob_parts") or []:
        lob = entry.get("lob") if isinstance(entry, dict) else None
        if isinstance(lob, dict):                       # an envelope: its value
            lob = lob.get("parsed") or lob.get("raw")
        out.extend(sorted(lob_lines(lob)) if lob else [])
    return out


def _cited_pages(node: Any) -> set[int]:
    if isinstance(node, dict):
        pages = {int(p) for p in node.get("page_ref") or [] if isinstance(p, int) and not isinstance(p, bool)}
        for value in node.values():
            pages |= _cited_pages(value)
        return pages
    if isinstance(node, list):
        return set().union(*(_cited_pages(v) for v in node)) if node else set()
    return set()


def _check_package_agreement(name: str, common: dict[str, Any], package: Any) -> None:
    """A package's golds agree with its page map, or it is refused (R2 M8): the common gold's ``lob_parts`` name
    exactly the map's lines; each part gold's ``lob_parts`` names its own line alone; and a part gold cites only
    the pages that part is read over (``PackageMap.part_pages``: its pages and the declarations page) - a value
    cited elsewhere is one its read is never shown."""
    package_map = package.package_map()
    named = set(_lob_part_lines(common))
    if named != set(package.lines):
        raise ImportError_(f"{name}: golden.json's lob_parts name {sorted(named)}, the page map's parts are "
                           f"{sorted(package.lines)}: they must agree")
    for line, gold in package.part_golds.items():
        own = set(_lob_part_lines(gold))
        if own and own != {line}:
            raise ImportError_(f"{name}: golden.part.{line}.json's lob_parts name {sorted(own)}, not its own line")
        outside = sorted(_cited_pages(gold) - set(package_map.part_pages(line)))
        if outside:
            raise ImportError_(f"{name}: golden.part.{line}.json cites page(s) {outside}, outside the {line} part's "
                               f"pages {list(package_map.part_pages(line))} (its read is never shown them)")


def import_batch(
    input_dir: Path,
    doc_type: str,
    client: BlobClient,
    *,
    mineru_version: str,
    tenant_id: str | None = None,
    read_every_page_by_ocr: bool | None = None,
) -> ImportReport:
    """Import every prepared directory under ``input_dir``.

    One bad bundle is reported and skipped rather than failing the batch: a
    hundred-document import should not be lost to one malformed label.
    """
    report = ImportReport()
    for directory in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        try:
            doc = read_prepared(directory)
            report.imported.append(
                import_document(
                    doc, doc_type, client,
                    mineru_version=mineru_version, tenant_id=tenant_id,
                    read_every_page_by_ocr=read_every_page_by_ocr,
                )
            )
        except (ImportError_, ValueError) as exc:
            report.skipped.append((directory.name, str(exc)))
            log.warning("skipping %s: %s", directory.name, exc)
    return report


def check_batch(input_dir: Path, doc_type: str) -> ImportReport:
    """What :func:`import_batch` would import from ``input_dir`` and why it would skip the rest, writing nothing:
    each directory read (:func:`read_prepared`: pages numbered 1..N, text pages matching image pages) and checked
    (:func:`check_document`). ``imported`` lists the directories that would import."""
    if doc_type not in ACTIVE_DOC_TYPES:
        raise ImportError_(f"unknown doc_type {doc_type!r}; active: {list(ACTIVE_DOC_TYPES)}")
    report = ImportReport()
    for directory in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        try:
            check_document(read_prepared(directory), doc_type)
            report.imported.append(directory.name)
        except (ImportError_, ValueError) as exc:
            report.skipped.append((directory.name, str(exc)))
    return report


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI
    parser = argparse.ArgumentParser(
        description="Import prepared documents (page images + markdown + golden JSON)"
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--doc-type", required=True, choices=list(ACTIVE_DOC_TYPES))
    parser.add_argument("--mineru-version", default=None,
                        help="the MinerU version that produced the markdown (arch §8a); required to import")
    parser.add_argument("--read-every-page-by-ocr", choices=("yes", "no"), default=None,
                        help="yes: MinerU read EVERY page from its image, hybrid PDFs too - never a text "
                             "layer. Recorded on each document; the corpus build refuses a reading that "
                             "does not match configs/shared/ocr.yaml. Required to import")
    parser.add_argument("--tenant", default=None)
    parser.add_argument("--check-only", action="store_true",
                        help="run every check the import makes and write nothing (no storage needed)")
    args = parser.parse_args(argv)
    if not args.check_only and not args.mineru_version:
        parser.error("--mineru-version is required to import (arch §8a)")
    if not args.check_only and args.read_every_page_by_ocr is None:
        # Not assumed: stating "yes" for text taken from a hybrid PDF's text layer would train
        # the model on other text than serving reads, and nothing downstream could tell.
        parser.error("--read-every-page-by-ocr yes|no is required to import: say whether MinerU "
                     "read every page from its image (configs/shared/ocr.yaml read_every_page_by_ocr)")
    # On the pod, run detached in tmux: a closed laptop must not stop this job.
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed('data_pipeline.ingestion.import_prepared', argv):
        return 0
    if args.check_only:
        report = check_batch(args.input, args.doc_type)
        print(report.describe().replace("imported", "would import", 1))
        return 1 if report.skipped else 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    report = import_batch(
        args.input, args.doc_type, BlobClient(),
        mineru_version=args.mineru_version, tenant_id=args.tenant,
        read_every_page_by_ocr=args.read_every_page_by_ocr == "yes",
    )
    print(report.describe())
    return 1 if report.skipped else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
