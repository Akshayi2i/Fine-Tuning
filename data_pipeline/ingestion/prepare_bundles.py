"""Turn a synthetic-data delivery into import bundles: one folder per document.

The generator (fideon_synth ``scripts/build_dataset.py``) delivers

    <input>/Train|Val|Test/pdfs/<name>.pdf
    <input>/Train|Val|Test/gold json/<name>.json
    <input>/manifest.csv      split, lob, carrier, source, sample, kind, pdf, gold, ok, ...

and the importer and the audit read one folder per document:

    <out>/<name>/document.pdf, golden.json, metadata.json

``metadata.json`` is written from the manifest row, nothing guessed:

    lob          the line, which selects the canonical schema
    synthetic    true for a generated twin, false for the source itself
    template_id  the source document it was made from - the family the delivery
                 was split by, so a source and its twins stay on one side
    split        the delivery's own train/val/test, which the corpus build then
                 uses as given (split_groups.assign_delivered_splits)
    reviewer_id, review_date, draft_backend
                 the review record: the row's own columns for a real document;
                 for a twin, its seed's (a twin is reviewed only when its seed
                 was), with ``review_inherited_from`` naming the seed. A seed with
                 no record leaves its twins none: the importer refuses every gold
                 without one (export_golden_labels.review_problem, decision
                 2026-10-22). A twin's own review columns are never read.

Rows outside the lines asked for (``--lines``; every line by default), rows the
generator flagged (``ok`` false) and rows whose files are missing are skipped
and counted.

Each gold is corrected as the other deliveries' are (:func:`corrected_gold`: code
re-coding, a premium written twice, the label rules and the cycle 3 rules, read
against the document's own PDF text); a gold outside its line's schema after
correction is left out, and every change is listed in ``<out>/corrections.csv``.
The delivery's own golds are never changed: a corrected gold is written new.

One insured's real documents share a split: documents printing the same insured
name, policy number or mailing address (``_insured_families``) in two splits are
refused before anything is written, naming them. The owner moves a source
document, with its copies, to another split in ``--split-overrides`` (default
``data/split_overrides.csv``: ``source,split,reason``, ``source`` being the
manifest's, as its copies name it); ``python -m scripts.split_leaks`` lists the
groups that cross and proposes the rows.

    python -m data_pipeline.ingestion.prepare_bundles --input "data/training data" --out data/bundles

Files are hard-linked by default: instant, and no second copy of 16 GB on the
same drive. Where a link is impossible (another drive) they are copied.

Documents the audit rejected are listed in an exclusion file (``--exclude``,
default ``data/bundle_exclusions.csv``: ``document,reason``), so a re-run keeps
them out - and removes their folders if an earlier run made them - instead of
the fix living only in a folder someone deleted by hand.

**A SPEC_21 delivery** (``split_manifest.csv``: split, lob, carrier, seed, twin,
digital, scanned, gold) delivers each twin twice - a digital PDF and a scanned
rendering of it - with one gold. A row's review columns (``reviewer_id``,
``review_date``, ``draft_backend``) record its SEED's review, which the seed's
document and every twin of it carry; every row of one seed must state the same
record. Each render becomes a document of its own
(``render_mode`` digital or scanned, ``sample`` the twin's number, the seed as
the family), both reading one gold - one document when the two are the same
file, as a scanned seed's twins are. The gold the bundles hold is corrected
where the delivered one cannot be trained on as it is (:func:`corrected_gold`),
each change listed in ``<out>/corrections.csv``; the delivery is never changed
(a corrected gold is written as a new file, never through a hard link to the
delivered one). A gold still outside its line's schema after that is left out,
with the reason. ``--dry-run`` reports all of it and writes nothing.

A re-run leaves ``<out>`` holding exactly what it bundles of the delivery: a
folder an earlier run made for a document this run leaves out (its gold, its
files, its line, ``--originals none``) is removed, and ``corrections.csv`` is
rewritten. Folders of other deliveries are not touched.

**The seeds themselves** - the real documents the twins were made from - are
delivered apart (``--originals``, default ``data/source data``: ``pdfs/`` and
``gold json/``, ``<line>/<carrier>/<seed>.pdf`` and ``<seed>.gold.json``). Each
becomes a real document (``synthetic`` false) in its twins' family and split,
read from the twins' manifest, so a seed and its twins are never on two sides;
its gold gets the same corrections.

**Real documents alone** - no twins, no manifest, no split - of one line
(``--lob``), laid out as ``<input>/PDFs/<carrier>/<name>.pdf`` with
``<input>/Gold JSON/<carrier>/<name>.gold.json`` (the CGL source data):

    python -m data_pipeline.ingestion.prepare_bundles --input "data/CGL source data" --lob gl \\
        --out data/cgl_bundles

Each pair becomes ``<line>__<carrier>__<name>``, its gold corrected as above. Its
review record comes from ``<input>/reviews.csv`` (``document,reviewer_id,
review_date,draft_backend``; ``document`` the gold's path under ``Gold JSON/``
without ``.gold.json``, or the folder name): none there, none in the bundle. A
family is one insured: a declarations page, the policy and its renewals stay on
one side. The split is drawn as the corpus build draws one
(:func:`~data_pipeline.dataset_builder.split_groups.assign_group_splits`) and
delivered in the metadata, so it is the same on every re-run and a smoke batch
can be drawn from it; ``<out>/split.csv`` lists it for review.

**Real documents of several lines** (the first commercial training set, 27
October 2026), laid out by line and by how each was made:

    <input>/pdf/<line>/<scanned|hybrid>/<name>.pdf
    <input>/gold/<line>/<scanned|hybrid>/<name>.gold.json

    python -m data_pipeline.ingestion.prepare_bundles --input "data/source data" --out data/bundles_c1

``<input>/exclusions.csv`` (``document,reason``, the bundle folder names) is read
on every run, beside ``--exclude``, and ``<input>/reviews.csv`` gives the review records.

Bundled as above, every line in one draw, balanced within each line and kind
(:func:`~data_pipeline.dataset_builder.split_groups.assign_cell_splits`: three or
more families of a line's scans, or of its hybrids, keep one in each of train,
val and test); each becomes ``<line>__<kind>__<name>`` with ``document_kind``
scanned or hybrid in its metadata. A folder's line is read
as :func:`delivery_line` reads one (``cgl`` is ``gl``), and ``bop`` as boppr
(:data:`LINE_FOLDERS`). Two more corrections, logged in ``corrections.csv`` like
the others (:func:`own_line_gold`): a package policy's parts collapse to the
one part of its folder's line, which carries every value its gold holds (the
line's schema holds one part, ``policy_windows.with_own_part``), and a gold
with no ``coverages`` gets an empty list - the schema requires the table, and
a document that prints no coverage has none. ``reviews.csv`` may name a
document by its path under ``gold/`` (``cgl/hybrid/name``), its folder name, its
file name, or ``*`` for every document one person reviewed.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from common.lob import within_lines

DEFAULT_OUT = Path("data") / "bundles"
#: Where a SPEC_21 delivery's seed documents are: pdfs/ and gold json/.
DEFAULT_ORIGINALS = Path("data") / "source data"
DEFAULT_EXCLUSIONS = Path("data") / "bundle_exclusions.csv"
#: ``source_prefix,lob,reason``: a line the generator's folder got wrong, e.g. a
#: carrier's classic-car policies filed under personal_auto.
DEFAULT_LOB_OVERRIDES = Path("data") / "bundle_lob_overrides.csv"
DEFAULT_SPLIT_OVERRIDES = Path("data") / "split_overrides.csv"
SPLITS = ("train", "val", "test")
REQUIRED_COLUMNS = ("split", "lob", "source", "kind", "pdf", "gold", "ok")

#: A SPEC_21 delivery's manifest: one row per twin, both renders and the gold.
TWIN_MANIFEST = "split_manifest.csv"
#: Real documents with no twins (:func:`prepare_original_bundles`).
ORIGINAL_PDFS = "PDFs"
ORIGINAL_GOLDS = "Gold JSON"
#: Real documents of several lines, one folder per line, then per kind.
LINE_PDFS = "pdf"
LINE_GOLDS = "gold"
#: How a document of that layout was made: a scan, or a PDF with a text layer.
DOCUMENT_KINDS = ("scanned", "hybrid")
#: A line folder that names no schema of its own, and the schema its documents
#: are read with (user, 27 October 2026: a businessowners policy is read with the
#: boppr schema, as its gold's own part says).
LINE_FOLDERS = {"bop": "boppr"}
TWIN_COLUMNS = ("split", "lob", "carrier", "seed", "twin", "digital", "scanned", "gold")

#: A manifest's review columns: who reviewed a gold, when, and what drafted it.
REVIEW_COLUMNS = ("reviewer_id", "review_date", "draft_backend")
#: Real documents alone: their review records, beside PDFs/ and Gold JSON/.
REVIEWS_FILE = "reviews.csv"
#: Real documents' own exclusions, beside their reviews (``document,reason``):
#: read on every run, so a re-run that leaves out ``--exclude`` cannot bring
#: back a document held out of the set (it did: the 17-page boppr held for
#: recheck went into train).
EXCLUSIONS_FILE = "exclusions.csv"

#: Line names a delivery misspells or abbreviates, in its folders and its
#: manifest's lob column: the cycle 3 folders name commercial package policies
#: ``cpkge`` (``policy_pdfs_cpkge``), mobile homeowners ``mhome`` and
#: comprehensive personal liability ``cpl`` (life and other name themselves).
DELIVERY_SPELLINGS = {
    "motorcyle": "motorcycle",
    "cpkge": "commercial_package", "policy_pdfs_cpkge": "commercial_package",
    "mhome": "mobile_homeowners", "cpl": "comprehensive_personal_liability",
    # The cycle-3 delivery's spec files name dwelling fire "D-FIRE" (common.lob reads "dfire").
    "d-fire": "dwelling_fire",
}
#: A package policy's per-part gold beside its common gold (spec
#: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md §5): ``<name>.part.<line>.gold.json``
#: per line part and ``<name>.parts.json``, the page map. A bundle holds them as
#: ``golden.part.<line>.json`` and ``parts.json`` (import_prepared reads them).
PART_GOLD_INFIX = ".part."
PARTS_SUFFIX = ".parts.json"

#: Coverage codes in no list of their line, and the listed code each one is
#: (the overlays' changelogs; see the file).
RECODES = Path(__file__).resolve().parents[2] / "configs" / "coverage_code_recodes.yaml"


class BundleError(RuntimeError):
    """Raised when a delivery cannot be read at all."""


@dataclass
class PrepareReport:
    out: Path
    written: Counter = field(default_factory=Counter)          # (split, kind) -> documents
    skipped: Counter = field(default_factory=Counter)          # reason -> rows
    skipped_lines: Counter = field(default_factory=Counter)    # lob -> rows outside --lines
    relined: Counter = field(default_factory=Counter)          # "old -> new" -> rows given another line
    moved: Counter = field(default_factory=Counter)            # "old -> new" -> rows moved by split_overrides
    linked: int = 0
    copied: int = 0
    #: Folders an earlier run made for documents this run leaves out.
    removed: int = 0
    #: Documents bundled with no review record: the importer refuses them.
    unreviewed: int = 0
    #: Gold corrections by kind, and one row per change: (document, kind, detail).
    corrections: Counter = field(default_factory=Counter)
    correction_rows: list = field(default_factory=list)
    dry_run: bool = False

    @property
    def documents(self) -> int:
        return sum(self.written.values())

    def describe(self) -> str:
        lines = [f"{self.documents} document folder(s) in {self.out}"]
        for split in ("train", "val", "test"):
            parts = {kind: n for (s, kind), n in self.written.items() if s == split}
            if parts:
                lines.append(f"  {split:5} " + ", ".join(f"{n} {kind}" for kind, n in sorted(parts.items())))
        for reason, n in sorted(self.skipped.items()):
            lines.append(f"  skipped {n}: {reason}")
        if self.skipped_lines:
            lines.append("  outside --lines: " + ", ".join(f"{k} {v}" for k, v in sorted(self.skipped_lines.items())))
        if self.relined:
            lines.append("  line overridden: " + ", ".join(f"{k} ({v})" for k, v in sorted(self.relined.items())))
        if self.moved:
            lines.append("  split overridden: " + ", ".join(f"{k} ({v})" for k, v in sorted(self.moved.items())))
        for kind, n in sorted(self.corrections.items()):
            lines.append(f"  gold corrected ({kind}): {n}")
        lines.append(f"  files linked {self.linked}, copied {self.copied}")
        if self.unreviewed:
            lines.append(f"  no review record: {self.unreviewed} document(s) - the importer refuses them "
                         "until reviewer_id and review_date are recorded (a twin's: its seed's)")
        if self.removed:
            verb = "would remove" if self.dry_run else "removed"
            lines.append(f"  {verb} {self.removed} folder(s) an earlier run made for documents now left out")
        if self.dry_run:
            lines.append("  dry run: nothing was written")
        return "\n".join(lines)


def _place(source: Path, dest: Path, mode: str, report: PrepareReport) -> None:
    """Put ``source`` at ``dest``: a hard link where possible, else a copy (or a move)."""
    if dest.exists():
        if dest.stat().st_size == source.stat().st_size:
            return
        dest.unlink()
    if mode == "move":
        shutil.move(str(source), str(dest))
        report.copied += 1
        return
    if mode == "link":
        try:
            os.link(source, dest)
            report.linked += 1
            return
        except OSError:
            pass                                    # another drive, or no link support
    shutil.copy2(source, dest)
    report.copied += 1


def _write_new(path: Path, text: str) -> None:
    """Write ``text`` as a NEW file at ``path``, never through the file there. An
    earlier run may have hard-linked the delivered gold there, and a batch drawn
    from the bundles (the smoke batch) is hard links to their files: writing in
    place overwrote the delivery's own gold, or changed a batch's metadata under
    its old gold."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_gold(path: Path, gold: dict) -> None:
    """Write a corrected gold as a new file at ``path`` (:func:`_write_new`)."""
    _write_new(path, json.dumps(gold, indent=2, ensure_ascii=False))


def prepare_bundles(
    delivery: Path,
    out: Path = DEFAULT_OUT,
    *,
    lines: frozenset[str] | None = None,
    mode: str = "link",
    exclusions: dict[str, str] | None = None,
    lob_overrides: list[tuple[str, str]] | None = None,
    split_overrides: dict[str, str] | None = None,
    dry_run: bool = False,
) -> PrepareReport:
    """Write ``out/<name>/{document.pdf, golden.json, metadata.json}`` for each usable row
    (with ``dry_run``, count them and write nothing). ``split_overrides`` (``{source: split}``) moves a source
    document and its copies; an insured's real documents left in two splits are refused before anything is
    written (:func:`assert_one_split_per_insured`)."""
    if (delivery / TWIN_MANIFEST).is_file():
        return prepare_twin_bundles(delivery, out, lines=lines, mode=mode, exclusions=exclusions,
                                    dry_run=dry_run)
    manifest = delivery / "manifest.csv"
    if not manifest.is_file():
        raise BundleError(f"no manifest.csv in {delivery}")
    with manifest.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing_columns = [c for c in REQUIRED_COLUMNS if rows and c not in rows[0]]
    if not rows or missing_columns:
        raise BundleError(f"{manifest} is empty or lacks columns {missing_columns}")
    if mode not in ("link", "copy", "move"):
        raise BundleError(f"mode {mode!r} is not link, copy or move")

    report = PrepareReport(out=out, dry_run=dry_run)
    seen: dict[str, str] = {}
    overrides = dict(split_overrides or {})
    unused = set(overrides)
    planned: list[tuple[str, Path, Path, dict]] = []
    corrected: dict[str, dict | None] = {}          # name -> the corrected gold, None where it is as delivered
    recodes = read_recodes()
    leftovers: list[str] = []
    # Each seed's review record, from its own row, for its twins to inherit.
    reviews = seed_review_records(rows)
    for row in rows:
        lob = row["lob"].strip()
        for prefix, new_lob in lob_overrides or ():
            if row["source"].strip().startswith(prefix):
                report.relined[f"{lob} -> {new_lob}"] += 1
                lob = new_lob
                break
        from common.lob import merge_line

        # Classic auto is read as personal auto (common.lob.MERGED_LINES).
        lob = str(merge_line(lob))
        if not within_lines(lob, lines):
            report.skipped_lines[lob] += 1
            continue
        if row["ok"].strip().lower() != "true":
            report.skipped["flagged by the generator (ok is false)"] += 1
            continue
        pdf, gold = delivery / row["pdf"], delivery / row["gold"]
        if not pdf.is_file() or not gold.is_file():
            report.skipped["files listed in the manifest are missing"] += 1
            continue
        name = Path(row["pdf"]).stem
        if exclusions and name in exclusions:
            report.skipped[f"excluded: {exclusions[name]}"] += 1
            if (out / name).is_dir():
                report.removed += 1
                leftovers.append(name)             # made by an earlier run: taken out once nothing is refused
            continue
        if name in seen:
            raise BundleError(f"two manifest rows name the document {name!r} ({seen[name]}, {row['pdf']})")
        seen[name] = row["pdf"]
        split = row["split"].strip().split("/")[-1].lower()
        if split not in SPLITS:
            raise BundleError(f"{name}: split {row['split']!r} is not Train, Val or Test")
        kind = row["kind"].strip().lower()
        template_id = template_of(row)
        if template_id in overrides:
            unused.discard(template_id)
            if overrides[template_id] != split:
                report.moved[f"{split} -> {overrides[template_id]}"] += 1
                split = overrides[template_id]
        try:
            delivered = json.loads(gold.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise BundleError(f"{name}: {row['gold']} is not JSON ({exc})") from exc
        fixed, notes, problem = corrected_gold(delivered, lob, carrier=row.get("carrier") or "", text_pdf=pdf,
                                               recodes=recodes)
        if problem:
            report.skipped[f"gold outside its line's schema after correction: {problem}"] += 1
            report.correction_rows.append((name, "left out", problem))
            continue
        for note_kind, detail in notes:
            report.corrections[note_kind] += 1
            report.correction_rows.append((name, note_kind, detail))
        corrected[name] = fixed if _gold_changed(notes) else None

        metadata = {
            "lob": lob,
            "synthetic": kind == "synthetic",
            "template_id": template_id,
            "split": split,
            "carrier": row.get("carrier") or None,
            "source_system": "fideon_synth",
            "sample": int(row["sample"]) if (row.get("sample") or "").strip().isdigit() else None,
            # The twin's render mode (SPEC_21 §7.8: native, scanned_from_digital,
            # ...): the per-seed twin cap counts each mode apart.
            "render_mode": render_mode(row, gold),
            # Values no page prints: the corpus build leaves out the windows holding them.
            "unprinted_values": _unprinted(notes),
            # A real document's review record is its own row's; a twin's, its seed's.
            **(inherited_review(reviews.get(template_id), template_id) if kind == "synthetic"
               else row_review(row)),
        }
        report.written[(split, "synthetic" if metadata["synthetic"] else "real")] += 1
        report.unreviewed += _unreviewed(metadata)
        planned.append((name, pdf, gold, metadata))
    if unused:
        raise BundleError(f"split overrides name source(s) no usable manifest row has: {sorted(unused)} - "
                          "check the spelling against the manifest's source column")
    assert_one_split_per_insured(planned)
    if dry_run:
        return report
    for name in leftovers:
        shutil.rmtree(out / name)
    for name, pdf, gold, metadata in planned:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        _place(pdf, folder / "document.pdf", mode, report)
        if corrected[name] is not None:
            _write_gold(folder / "golden.json", corrected[name])
        else:
            _place(gold, folder / "golden.json", "copy" if mode == "move" else mode, report)
        _write_new(folder / "metadata.json", json.dumps(metadata, indent=2))
    out.mkdir(parents=True, exist_ok=True)         # every row left out still leaves its corrections.csv
    _repair_split_coverage_names(out, report)
    with (out / "corrections.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["document", "correction", "detail"])
        writer.writerows(report.correction_rows)
    return report


def insured_split_groups(planned: list[tuple[str, Path, Path, dict]]) -> dict[str, dict[str, list[str]]]:
    """``{insured family: {split: [real documents]}}`` over the real documents of ``planned`` (name, pdf, gold,
    metadata): those printing one insured's name, policy number or mailing address, across lines
    (:func:`_insured_families`, the join the corpus build's ``assert_no_insured_across_splits`` makes). Copies print
    other values and follow their source document's split, so only real documents are read."""
    golds: dict[str, dict] = {}
    line_of: dict[str, str] = {}
    split_of: dict[str, str] = {}
    for name, _pdf, gold_path, metadata in planned:
        if metadata.get("synthetic"):
            continue
        try:
            gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue                                # an unreadable gold is the audit's to report
        if isinstance(gold, dict):
            golds[name], line_of[name], split_of[name] = gold, str(metadata.get("lob")), metadata["split"]
    groups: dict[str, dict[str, list[str]]] = {}
    for name, family in _insured_families(golds, line_of).items():
        groups.setdefault(family, {}).setdefault(split_of[name], []).append(name)
    return groups


def assert_one_split_per_insured(planned: list[tuple[str, Path, Path, dict]]) -> None:
    """Refuse, before anything is written, a delivery that puts one insured's real documents in two splits: a model
    scored on one after training on another is scored on a document it has as good as seen (cycle 2 put U.S.
    Underwriters' BOP property policies in test and train, sharing a policy number). Which split they share is the
    owner's call, made in the split overrides; this only names them."""
    crossing = [by_split for by_split in insured_split_groups(planned).values() if len(by_split) > 1]
    if crossing:
        listed = "; ".join(", ".join(f"{split}: {sorted(names)}" for split, names in sorted(by_split.items()))
                           for by_split in crossing)
        raise BundleError(
            f"{len(crossing)} insured(s) have real documents in more than one split ({listed}). Documents printing "
            "the same insured name, policy number or mailing address must share a split: move them, with their "
            f"copies, in {DEFAULT_SPLIT_OVERRIDES} (source,split,reason); python -m scripts.split_leaks proposes "
            "the rows."
        )


def read_split_overrides(path: Path) -> dict[str, str]:
    """``{source: split}`` from a ``source,split,reason`` CSV; empty when there is none. ``source`` is the
    manifest's source column without its suffix (``template_of``), so a document's copies move with it."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and not {"source", "split"} <= set(rows[0]):
        raise BundleError(f"{path} needs the columns source,split,reason")
    out: dict[str, str] = {}
    for r in rows:
        raw = (r["source"] or "").strip()
        if not raw:
            continue
        source, split = str(PurePosixPath(raw).with_suffix("")), (r["split"] or "").strip().lower()
        if split not in SPLITS:
            raise BundleError(f"{path}: {source}: split {r['split']!r} is not train, val or test")
        if out.get(source, split) != split:
            raise BundleError(f"{path}: {source} is moved to both {out[source]} and {split}")
        out[source] = split
    return out


def delivery_line(lob: str) -> str:
    """A delivery's line name as this repository reads it: its misspellings put
    right, classic auto read as personal auto (common.lob.MERGED_LINES), and an
    enum or L1 spelling read as the schema's name (``cgl`` is ``gl``)."""
    from common.lob import merge_line
    from common.schemas import LOB_SCHEMA_ALIASES

    name = lob.strip().lower()
    line = str(merge_line(DELIVERY_SPELLINGS.get(name, name)))
    return LOB_SCHEMA_ALIASES.get(line, line)


def prepare_twin_bundles(
    delivery: Path,
    out: Path = DEFAULT_OUT,
    *,
    lines: frozenset[str] | None = None,
    mode: str = "link",
    exclusions: dict[str, str] | None = None,
    dry_run: bool = False,
    originals: Path | None = None,
) -> PrepareReport:
    """Bundles from a SPEC_21 delivery: two documents per twin, one corrected gold,
    and with ``originals`` each seed as a real document of its twins' family."""
    import re

    manifest = delivery / TWIN_MANIFEST
    with manifest.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing_columns = [c for c in TWIN_COLUMNS if rows and c not in rows[0]]
    if not rows or missing_columns:
        raise BundleError(f"{manifest} is empty or lacks columns {missing_columns}")
    if mode not in ("link", "copy", "move"):
        raise BundleError(f"mode {mode!r} is not link, copy or move")

    recodes = read_recodes()
    report = PrepareReport(out=out, dry_run=dry_run)
    seen: dict[str, str] = {}
    # Each seed's review record, from its twins' rows (twin_seed_reviews).
    reviews = twin_seed_reviews(rows)
    for row in rows:
        lob = delivery_line(row["lob"])
        if not within_lines(lob, lines):
            report.skipped_lines[lob] += 2
            continue
        gold_path = delivery / row["gold"]
        renders = (("digital", delivery / row["digital"]), ("scanned", delivery / row["scanned"]))
        if not gold_path.is_file() or not all(pdf.is_file() for _, pdf in renders):
            report.skipped["files listed in the manifest are missing"] += 2
            continue
        split = row["split"].strip().lower()
        if split not in ("train", "val", "test"):
            raise BundleError(f"{row['twin']}: split {row['split']!r} is not train, val or test")

        gold, notes, problem = corrected_gold(
            json.loads(gold_path.read_text(encoding="utf-8")), lob,
            carrier=row["carrier"], text_pdf=delivery / row["digital"], recodes=recodes)
        if problem:
            report.skipped[f"gold outside its line's schema after correction: {problem}"] += 2
            report.correction_rows.append((row["twin"], "left out", problem))
            continue
        if _same_file(renders[0][1], renders[1][1]):
            # A scanned seed's twin is a scan in both folders, byte for byte: one
            # document, a scan, not the same PDF twice under two render modes.
            notes.append(("renders identical", f"{renders[0][1].name} is the scan; one document"))
            renders = renders[1:]
        changed = _gold_changed(notes)
        for kind, detail in notes:
            report.corrections[kind] += 1
            report.correction_rows.append((row["twin"], kind, detail))

        number = re.search(r"(\d+)$", row["twin"].strip())
        for index, (render, pdf) in enumerate(renders):
            name = pdf.stem
            if exclusions and name in exclusions:
                report.skipped[f"excluded: {exclusions[name]}"] += 1
                continue
            if name in seen:
                raise BundleError(f"two manifest rows name the document {name!r} ({seen[name]}, {pdf})")
            seen[name] = str(pdf)
            metadata = {
                "lob": lob,
                "synthetic": True,
                # The seed: every twin of it, in both renders, is one family.
                "template_id": f"{lob}/{row['seed'].strip()}",
                "split": split,
                "carrier": row["carrier"].strip() or None,
                "source_system": "fideon_synth",
                "sample": int(number.group(1)) if number else None,
                "render_mode": render,
                # Values (fields or extra fields) no page prints: the corpus build
                # leaves out the windows holding them (label_rules.PRINTED_NOWHERE).
                "unprinted_values": _unprinted(notes),
                # The seed's review record: a twin is reviewed only when its seed was.
                **inherited_review(reviews.get(row["seed"].strip()), f"{lob}/{row['seed'].strip()}"),
            }
            report.written[(split, "synthetic")] += 1
            report.unreviewed += _unreviewed(metadata)
            if dry_run:
                continue
            folder = out / name
            folder.mkdir(parents=True, exist_ok=True)
            _place(pdf, folder / "document.pdf", mode, report)
            if changed:
                _write_gold(folder / "golden.json", gold)
            else:
                # The two renders share one delivered gold: moved with the last,
                # copied for the one before (moving it first left nothing to place).
                last = index == len(renders) - 1
                _place(gold_path, folder / "golden.json", "copy" if mode == "move" and not last else mode,
                       report)
            _write_new(folder / "metadata.json", json.dumps(metadata, indent=2))

    if originals is not None:
        _bundle_originals(originals, rows, out, lines=lines, mode=mode, exclusions=exclusions,
                          dry_run=dry_run, recodes=recodes, report=report, seen=seen, reviews=reviews)

    # What an earlier run bundled of this delivery and this one leaves out.
    for name in sorted(_delivery_names(rows) - set(seen)):
        if (out / name).is_dir():
            report.removed += 1
            if not dry_run:
                shutil.rmtree(out / name)

    if not dry_run:
        # Rewritten every run, if only with its header: an earlier run's list
        # would describe golds this run did not write.
        out.mkdir(parents=True, exist_ok=True)
        _repair_split_coverage_names(out, report)
        with (out / "corrections.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["twin", "correction", "detail"])
            writer.writerows(report.correction_rows)
    return report


def _repair_split_coverage_names(out: Path, report: PrepareReport) -> None:
    """Repair coverage names OCR broke inside their words, over every gold written to ``out``, once all are there: a
    name is repaired from the same name printed whole in another document (``label_rules.split_name_repairs``)."""
    from common.canonical import is_field_value
    from data_pipeline.ingestion.label_rules import split_name_repairs

    folders = sorted(p for p in out.iterdir() if p.is_dir() and (p / "golden.json").is_file())
    golds = {folder: json.loads((folder / "golden.json").read_text(encoding="utf-8")) for folder in folders}

    def cells(gold: dict) -> list[dict]:
        return [row["coverage_name"] for row in gold.get("coverages") or []
                if isinstance(row, dict) and is_field_value(row.get("coverage_name"))]

    repairs = split_name_repairs(str(cell.get("raw")) for gold in golds.values() for cell in cells(gold))
    for folder, gold in golds.items():
        changed = False
        for cell in cells(gold):
            raw = " ".join(str(cell.get("raw")).split())
            if raw in repairs:
                report.corrections["coverage name repaired"] += 1
                report.correction_rows.append((folder.name, "coverage name repaired", f"{raw!r} -> {repairs[raw]!r}"))
                cell["raw"] = repairs[raw]
                if isinstance(cell.get("parsed"), str):
                    cell["parsed"] = repairs[raw]
                changed = True
        if changed:
            _write_gold(folder / "golden.json", gold)


def _gold_changed(notes: list[tuple[str, str]]) -> bool:
    """Whether the corrections changed the gold itself: a note that the renders
    are one file, or that a value is printed nowhere, leaves it as delivered."""
    from data_pipeline.ingestion.label_rules import PRINTED_NOWHERE

    return any(kind not in ("renders identical", PRINTED_NOWHERE) for kind, _ in notes)


def _common_notes(notes: list[tuple[str, str]], package: dict[str, Any] | None) -> list[tuple[str, str]]:
    """A package's notes on its common gold alone: those :func:`corrected_package` wrote for a part start with
    ``"<line> part: "``."""
    if not package:
        return notes
    prefixes = tuple(f"{line} part: " for line in package["golds"])
    return [(kind, detail) for kind, detail in notes if not detail.startswith(prefixes)]


def _unprinted(notes: list[tuple[str, str]]) -> list[str]:
    from data_pipeline.ingestion.label_rules import PRINTED_NOWHERE

    return [detail for kind, detail in notes if kind == PRINTED_NOWHERE]


def _original_name(lob: str, carrier: str, seed: str) -> str:
    """The folder of a seed's own document."""
    return f"{lob}__{carrier.strip()}__{seed.strip()}__original"


def _delivery_names(rows: list[dict[str, str]]) -> set[str]:
    """Every folder a SPEC_21 delivery's bundles can have: both renders of each
    twin, and each seed's original."""
    names: set[str] = set()
    for row in rows:
        names.update((Path(row["digital"]).stem, Path(row["scanned"]).stem,
                      _original_name(delivery_line(row["lob"]), row["carrier"], row["seed"])))
    return names


def _same_file(a: Path, b: Path) -> bool:
    """Whether two files hold the same bytes (size first, then a hash)."""
    import hashlib

    if a.stat().st_size != b.stat().st_size:
        return False
    return hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest()


def _bundle_originals(
    originals: Path, rows: list[dict[str, str]], out: Path, *, lines: frozenset[str] | None, mode: str,
    exclusions: dict[str, str] | None, dry_run: bool, recodes: dict[str, dict[str, str]],
    report: PrepareReport, seen: dict[str, str], reviews: dict[str, dict[str, str | None]] | None = None,
) -> None:
    """Each seed of the twins' manifest as a real document, in its twins' family and split,
    with the review record its twins' rows state (``reviews``, :func:`twin_seed_reviews`)."""
    pdfs = {p.stem: p for p in (originals / "pdfs").rglob("*.pdf")}
    golds = {p.name[: -len(".gold.json")]: p for p in (originals / "gold json").rglob("*.gold.json")}
    seeds: dict[str, dict[str, str]] = {}
    for row in rows:
        seed = row["seed"].strip()
        known = seeds.setdefault(seed, row)
        if known["split"].strip().lower() != row["split"].strip().lower():
            raise BundleError(f"seed {seed!r} has twins in {known['split']!r} and {row['split']!r}")
    for seed, row in sorted(seeds.items()):
        lob = delivery_line(row["lob"])
        if not within_lines(lob, lines):
            report.skipped_lines[lob] += 1
            continue
        pdf, gold_path = pdfs.get(seed), golds.get(seed)
        if pdf is None or gold_path is None:
            report.skipped["seed document or its gold not in the originals"] += 1
            continue
        name = _original_name(lob, row["carrier"], seed)
        gold, notes, problem = corrected_gold(json.loads(gold_path.read_text(encoding="utf-8")), lob,
                                              carrier=row["carrier"], text_pdf=pdf, recodes=recodes)
        if problem:
            report.skipped[f"gold outside its line's schema after correction: {problem}"] += 1
            report.correction_rows.append((name, "left out", problem))
            continue
        if exclusions and name in exclusions:
            report.skipped[f"excluded: {exclusions[name]}"] += 1
            continue
        if name in seen:
            raise BundleError(f"two documents are named {name!r}")
        seen[name] = str(pdf)
        for kind, detail in notes:
            report.corrections[kind] += 1
            report.correction_rows.append((name, kind, detail))
        split = row["split"].strip().lower()
        metadata = {
            "lob": lob,
            "synthetic": False,
            "template_id": f"{lob}/{seed}",
            "split": split,
            "carrier": row["carrier"].strip() or None,
            "source_system": "spec21_seed",
            "sample": None,
            "render_mode": None,
            "unprinted_values": _unprinted(notes),
            **((reviews or {}).get(seed) or row_review({})),
        }
        report.written[(split, "real")] += 1
        report.unreviewed += _unreviewed(metadata)
        if dry_run:
            continue
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        _place(pdf, folder / "document.pdf", mode, report)
        if _gold_changed(notes):
            _write_gold(folder / "golden.json", gold)
        else:
            _place(gold_path, folder / "golden.json", mode, report)
        _write_new(folder / "metadata.json", json.dumps(metadata, indent=2))


def _slug(text: str) -> str:
    """``Johnson & Johnson`` -> ``johnson_johnson``: a folder name with no spaces
    or symbols, for a blob path and a source id's provenance."""
    import re

    return "_".join(re.findall(r"[a-z0-9]+", text.lower()))


#: Words an insured's name is printed with or without: ``Rivera Fabrication, LLC``
#: and ``RIVERA FABRICATION`` are one insured.
_NAME_NOISE = frozenset({"the", "and", "llc", "l", "c", "inc", "incorporated", "corp", "corporation", "co",
                         "company", "ltd", "limited", "lp", "llp", "pllc", "pc", "dba"})


def _insured_key(name: str) -> str:
    """An insured's name with case, punctuation and legal-form words left out."""
    return "_".join(word for word in _slug(name).split("_") if word not in _NAME_NOISE)


def _printed(node: Any) -> str:
    """A gold value as printed: its ``raw``, else ``parsed``, else the value itself."""
    if isinstance(node, dict):
        node = node.get("raw") or node.get("parsed")
    return str(node) if node not in (None, "") else ""


def gold_policy_number(gold: dict) -> str | None:
    """The policy number a gold prints: a canonical gold's ``policy.policy_number``,
    a flat label's ``policy_number``."""
    number = _printed((gold.get("policy") or {}).get("policy_number")) or _printed(gold.get("policy_number"))
    return number or None


def _identity_keys(gold: dict) -> list[str]:
    """What says two golds are one insured's: the name (without case,
    punctuation or legal-form words), the policy number, the mailing address
    (street and ZIP). Any one shared joins them."""
    import re

    insured = gold.get("named_insured") or {}
    keys = []
    if name := _insured_key(_printed(insured.get("primary_name"))):
        keys.append(f"name:{name}")
    number = re.sub(r"[^A-Z0-9]", "", (gold_policy_number(gold) or "").upper())
    if len(number) >= 6:                       # shorter is a form or line number, not a policy's
        keys.append(f"policy:{number}")
    address = insured.get("mailing_address") or {}
    street = _slug(_printed(address.get("street")))
    postal = re.sub(r"\D", "", _printed(address.get("postal_code")))[:5]
    if street and len(postal) == 5:
        keys.append(f"address:{street}:{postal}")
    return keys


def _insured_families(golds: dict[str, dict], line_of: dict[str, str]) -> dict[str, str]:
    """``{document: family}``: one insured's documents, of every line, as one family.

    The declarations, the policy and its renewals print the same insured, and a
    model scored on one of them after training on another is scored on a
    document it has as good as seen. Keyed on the name alone, the first
    commercial set put 13 pairs sharing a policy number or address on both
    sides of the split (a renewal printing the name another way), two of them in
    test; so documents sharing the name, the policy number or the mailing address
    are one family, joined transitively, across lines too. ``<line>/<hash>``,
    the line of its first document: hashed so the id does not spell the name out.
    """
    import hashlib

    parent = {name: name for name in golds}

    def root(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    first_with: dict[str, str] = {}
    keys_of = {name: _identity_keys(gold) for name, gold in sorted(golds.items())}
    for name, keys in keys_of.items():
        for key in keys:
            if key in first_with:
                parent[root(name)] = root(first_with[key])
            else:
                first_with[key] = name
    members: dict[str, list[str]] = {}
    for name in sorted(golds):
        members.setdefault(root(name), []).append(name)
    family: dict[str, str] = {}
    for docs in members.values():
        # The smallest name key the family prints, else its first document: the
        # id stays put while documents of the same insured are added, and is the
        # id the name alone gave before (a family nothing joins keeps its split).
        names = sorted(k.removeprefix("name:") for doc in docs for k in keys_of[doc] if k.startswith("name:"))
        digest = hashlib.sha256((names[0] if names else docs[0]).encode()).hexdigest()[:10]
        family.update(dict.fromkeys(docs, f"{line_of[docs[0]]}/{digest}"))
    return family


def _printed_carrier_key(gold: dict) -> str | None:
    """The carrier the gold names, read and keyed as the corpus build reads and
    keys it (``pipeline_dag._declared_carrier``: its value, else as printed;
    :func:`common.normalize.normalize_carrier`): "Travelers Indemnity Company"
    and "TRAVELERS" are one carrier, so the draw counts carriers, holds one out
    and finds the unseen ones as the build does, and the freeze records the key
    a later build is warned by. From the gold, never the folder: a folder is
    not always one carrier (a broker's holds several)."""
    from common.canonical import values_view
    from common.normalize import normalize_carrier

    carrier = values_view(gold.get("carrier") or {})
    name = (carrier.get("company_name") or carrier.get("name")) if isinstance(carrier, dict) else None
    return normalize_carrier(name) if isinstance(name, str) and name.strip() else None


def prepare_original_bundles(
    source: Path,
    out: Path = DEFAULT_OUT,
    *,
    lob: str | None = None,
    lines: frozenset[str] | None = None,
    mode: str = "link",
    exclusions: dict[str, str] | None = None,
    dry_run: bool = False,
    seed: int = 42,
    frozen: bool = False,
) -> PrepareReport:
    """Bundles from real documents with no twins and no split.

    With ``lob``, one line: ``<source>/PDFs/<carrier>/<name>.pdf`` with
    ``<source>/Gold JSON/<carrier>/<name>.gold.json``. Without, several:
    ``<source>/pdf/<line>/<kind>/<name>.pdf`` with ``<source>/gold/<line>/<kind>/
    <name>.gold.json`` (:func:`line_layout`), each gold first held to its folder's
    line (:func:`own_line_gold`). Each gold is corrected as a seed's is
    (:func:`corrected_gold`); one outside the line's schema, or a package policy,
    is left out with the reason - unless it is delivered per part (several lines:
    ``<name>.parts.json`` and ``<name>.part.<line>.gold.json`` beside its gold,
    :func:`corrected_package`), when it is bundled whole as ``commercial_package``
    with ``golden.part.<line>.json`` and ``parts.json``. The split is drawn by insured family, every line
    in one draw - several lines balanced within each line and kind
    (``assign_cell_splits``) - and written into each document's metadata, so the
    corpus build uses it as delivered.

    A test document whose carrier no training document has is marked
    ``held_out_carrier``: the gate reports those documents apart, as the model's
    reading of carriers it never saw. ``frozen`` once the tenant's eval set is
    frozen: the frozen set is the test set and takes no new document, so every
    document is drawn into train or val.

    Never ``move``: a re-run leaves out a document whose PDF is gone, and removes
    its folder - the only copy of a moved PDF.
    """
    from data_pipeline.dataset_builder.split_groups import (
        GroupRecord,
        assign_cell_splits,
        assign_group_splits,
    )

    if mode not in ("link", "copy"):
        raise BundleError(f"mode {mode!r}: real documents are bundled by link or copy, never moved - "
                          "a re-run would remove the folder holding the only copy of a moved PDF")
    by_line = lob is None
    if by_line:
        pdfs, golds, line_of, kind_of = line_layout(source, lines)
    else:
        one = delivery_line(lob)
        if not within_lines(one, lines):
            raise BundleError(f"{one} is outside --lines {sorted(lines)}; add it, or leave --lines out")
        pdf_root, gold_root = source / ORIGINAL_PDFS, source / ORIGINAL_GOLDS
        pdfs = {p.relative_to(pdf_root).with_suffix(""): p for p in pdf_root.rglob("*.pdf")}
        golds = {p.relative_to(gold_root).with_name(p.name[: -len(".gold.json")]): p
                 for p in gold_root.rglob("*.gold.json")}
        line_of = dict.fromkeys(pdfs.keys() | golds.keys(), one)
        kind_of = {}
    if not pdfs:
        raise BundleError(f"no PDFs under {source}")

    recodes = read_recodes()
    report = PrepareReport(out=out, dry_run=dry_run)
    reviews = read_reviews(source / REVIEWS_FILE)
    exclusions = {**read_exclusions(source / EXCLUSIONS_FILE), **(exclusions or {})}
    names = {key: (f"{line_of[key]}__{kind_of[key]}__{_slug(key.name)}" if by_line
                   else f"{line_of[key]}__{_slug(str(key.parent))}__{_slug(key.name)}")
             for key in pdfs.keys() | golds.keys()}
    clashes = Counter(names.values())
    if duplicate := sorted(n for n, count in clashes.items() if count > 1):
        raise BundleError(f"two documents would share the folder name(s) {duplicate}")

    kept: dict[str, tuple[Path, dict, list[tuple[str, str]], Path]] = {}
    #: A package bundle's page map, part golds and per-part unprinted values (corrected_package).
    packages: dict[str, dict[str, Any]] = {}
    for key in sorted(pdfs.keys() | golds.keys()):
        name = names[key]
        if key not in golds or key not in pdfs:
            report.skipped["a PDF without its gold" if key in pdfs else "a gold without its PDF"] += 1
            continue
        if exclusions and name in exclusions:
            report.skipped[f"excluded: {exclusions[name]}"] += 1
            continue
        gold = json.loads(golds[key].read_text(encoding="utf-8"))
        files = package_files(golds[key]) if by_line else None
        if files is not None:
            # A package delivered per part: its common gold, part golds and page map, corrected together.
            gold, notes, problem, package = corrected_package(gold, files, text_pdf=pdfs[key], recodes=recodes)
            if problem:
                report.skipped[f"package left out: {problem.split(':', 1)[0]}"] += 1
                report.correction_rows.append((name, "left out", problem))
                continue
            packages[name] = package
            kept[name] = (pdfs[key], gold, notes, golds[key])
            continue
        held: list[tuple[str, str]] = []
        if by_line:
            gold, held = own_line_gold(gold, line_of[key])
        # No carrier from the folder: a folder is not always one carrier (a
        # broker's holds several), and a gold missing its carrier would be
        # filled with the broker's name.
        gold, notes, problem = corrected_gold(gold, line_of[key], carrier="", text_pdf=pdfs[key], recodes=recodes)
        notes = held + notes
        if problem:
            report.skipped[f"gold left out: {problem.split(':', 1)[0]}"] += 1
            report.correction_rows.append((name, "left out", problem))
            continue
        kept[name] = (pdfs[key], gold, notes, golds[key])

    # One family per insured, split as the corpus build splits a tenant with no
    # delivered split - so the documents are where the build would have put them.
    key_of = {name: key for key, name in names.items()}
    family = _insured_families({name: gold for name, (_, gold, _, _) in kept.items()},
                               {name: line_of[key_of[name]] for name in kept})
    members: dict[str, list[str]] = {}
    for name, group in sorted(family.items()):
        members.setdefault(group, []).append(name)
    records = [GroupRecord(group_id=group, doc_type="policy", source_ids=docs, line=line_of[key_of[docs[0]]],
                           carrier=_printed_carrier_key(kept[docs[0]][1]))
               for group, docs in sorted(members.items())]
    if by_line:
        # Balanced within each line AND kind: hashed by line alone, a line's few
        # hybrid PDFs can all land in val and test and the model never train on
        # one. A family of both kinds is drawn as its most common kind.
        cell_of = {group: f"{line_of[key_of[docs[0]]]}/"
                          f"{Counter(kind_of[key_of[doc]] for doc in docs).most_common(1)[0][0]}"
                   for group, docs in members.items()}
        assignment = assign_cell_splits(records, cell_of, seed=seed, with_test=not frozen,
                                        hold_out_carriers=not frozen).assignment
    else:
        assignment = assign_group_splits({"policy": records}, seed=seed, with_test=not frozen,
                                         hold_out_carriers=not frozen).assignment
    # Carriers the model trains on, by the key the draw counted them by; a test
    # document of any other is its reading of a carrier it never saw.
    # A placeholder carrier ("N/A", "Unknown", none at all) is no carrier, so
    # never an unseen one (split_groups.is_placeholder_carrier).
    from data_pipeline.dataset_builder.split_groups import is_placeholder_carrier

    carrier_of = {name: _printed_carrier_key(gold) for name, (_, gold, _, _) in kept.items()}
    trained = {carrier_of[name] for name in kept if assignment[family[name]] == "train"}
    unseen = {name for name in kept
              if assignment[family[name]] == "test" and carrier_of[name] not in trained
              and not is_placeholder_carrier(carrier_of[name])}

    for name, (pdf, gold, notes, gold_path) in sorted(kept.items()):
        split = assignment[family[name]]
        for kind, detail in notes:
            report.corrections[kind] += 1
            report.correction_rows.append((name, kind, detail))
        key = key_of[name]
        package = packages.get(name)
        metadata = {
            "lob": "commercial_package" if package else line_of[key],
            # A package's lines, in its page map's order (import_prepared stores the map itself).
            **({"package_lines": [part["line"] for part in package["map"]["parts"]],
                "package_unprinted_values": package["unprinted"]} if package else {}),
            "synthetic": False,
            "template_id": family[name],
            "split": split,
            # Left to the gold's own carrier: a folder is not always one carrier.
            "carrier": None,
            "source_system": "original",
            "sample": None,
            "render_mode": None,
            # The common gold's own: a part's unprinted values (noted "<line> part: ...") are stored per part in
            # package_unprinted_values, never mixed into the common read's (R2 M8).
            "unprinted_values": _unprinted(_common_notes(notes, package)),
            "held_out_carrier": name in unseen,
            # A scan, or a PDF with a text layer (the several-lines layout's own folders).
            **({"document_kind": kind_of[key]} if key in kind_of else {}),
            # From reviews.csv: the gold's path under its gold folder, the folder
            # name, (several lines) the file name, or * for every document.
            **(reviews.get(key.as_posix()) or reviews.get(name)
               or (reviews.get(key.name) if by_line else None) or reviews.get("*") or row_review({})),
        }
        report.written[(split, "real")] += 1
        report.unreviewed += _unreviewed(metadata)
        if dry_run:
            continue
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        _place(pdf, folder / "document.pdf", mode, report)
        if _gold_changed(notes) or package:
            _write_gold(folder / "golden.json", gold)
        else:
            _place(gold_path, folder / "golden.json", mode, report)
        if package:
            for line, part_gold in package["golds"].items():
                _write_gold(folder / f"golden.part.{line}.json", part_gold)
            _write_new(folder / "parts.json", json.dumps(package["map"], indent=2))
        _write_new(folder / "metadata.json", json.dumps(metadata, indent=2))

    # What an earlier run bundled of this source and this one leaves out.
    for name in sorted(set(names.values()) - set(kept)):
        if (out / name).is_dir():
            report.removed += 1
            if not dry_run:
                shutil.rmtree(out / name)

    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        _repair_split_coverage_names(out, report)
        with (out / "corrections.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["document", "correction", "detail"])
            writer.writerows(report.correction_rows)
        with (out / "split.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["document", "family", "split", "held_out_carrier"])
            writer.writerows((name, family[name], assignment[family[name]], name in unseen)
                             for name in sorted(kept))
    return report


def line_layout(source: Path, lines: frozenset[str] | None = None) -> tuple[
        dict[PurePosixPath, Path], dict[PurePosixPath, Path], dict[PurePosixPath, str], dict[PurePosixPath, str]]:
    """``(pdfs, golds, line_of, kind_of)`` of ``<source>/pdf/<line>/<kind>/`` and
    ``<source>/gold/<line>/<kind>/``, keyed by ``<folder>/<kind>/<name>``.

    A folder's line is read as a delivery's is (:func:`delivery_line`; ``cgl`` is
    ``gl``), or by :data:`LINE_FOLDERS` (``bop`` is boppr); one naming no schema,
    or a kind other than :data:`DOCUMENT_KINDS`, is refused - a typo would
    otherwise bundle documents nobody can read. Lines outside ``lines`` are left out.
    """
    from common.lob import adapter_lines

    pdfs: dict[PurePosixPath, Path] = {}
    golds: dict[PurePosixPath, Path] = {}
    line_of: dict[PurePosixPath, str] = {}
    kind_of: dict[PurePosixPath, str] = {}
    for root, suffix, found in ((source / LINE_PDFS, ".pdf", pdfs), (source / LINE_GOLDS, ".gold.json", golds)):
        for path in sorted(root.rglob(f"*{suffix}")):
            parts = path.relative_to(root).parts
            if len(parts) != 3:
                raise BundleError(f"{path}: expected {root.name}/<line>/<kind>/<name>{suffix}")
            folder, kind, file = parts
            if suffix == ".gold.json" and PART_GOLD_INFIX in file:
                # A package part's gold: bundled with its package (package_files), no document of its own.
                continue
            line = LINE_FOLDERS.get(folder.lower()) or delivery_line(folder)
            if line not in adapter_lines():
                raise BundleError(f"{root.name}/{folder}: no canonical policy schema for {line!r}")
            if kind not in DOCUMENT_KINDS:
                raise BundleError(f"{root.name}/{folder}/{kind}: a kind is one of {list(DOCUMENT_KINDS)}")
            if not within_lines(line, lines):
                continue
            key = PurePosixPath(folder, kind, file[: -len(suffix)])
            found[key], line_of[key], kind_of[key] = path, line, kind
    return pdfs, golds, line_of, kind_of


def package_files(gold_path: Path) -> tuple[Path, dict[str, Path]] | None:
    """``(page map, {part line as named: part gold})`` beside a package's common gold
    (``<name>.parts.json``, ``<name>.part.<line>.gold.json``), or None for a document
    delivered as one gold. Part golds without the page map are refused: the parts are
    read over their own pages, which only the map names."""
    stem = gold_path.name[: -len(".gold.json")]
    parts_path = gold_path.with_name(stem + PARTS_SUFFIX)
    part_golds = {path.name[len(stem) + len(PART_GOLD_INFIX): -len(".gold.json")]: path
                  for path in sorted(gold_path.parent.glob(f"{stem}{PART_GOLD_INFIX}*.gold.json"))}
    if not parts_path.is_file():
        if part_golds:
            raise BundleError(f"{gold_path}: part golds {sorted(part_golds)} and no {parts_path.name}")
        return None
    return parts_path, part_golds


def corrected_package(
    gold: dict, files: tuple[Path, dict[str, Path]], *, text_pdf: Path, recodes: dict[str, dict[str, str]],
) -> tuple[dict, list[tuple[str, str]], str | None, dict[str, Any] | None]:
    """``(common gold, notes, problem, package)`` for a package delivered per part
    (decision D1). The page map is checked (``package_rows.parse_package_map``: two
    or more parts of lines the adapter trains, every page placed once - against the
    PDF's page count where its text layer can be read, else against the pages it
    names; import_prepared checks the count again on the page images); the common
    gold is corrected against ``_fallback.json`` as commercial_package's is, keeping
    every part in its ``lob_parts``; each part's gold is held to its line
    (:func:`own_line_gold`) and corrected against that line's schema
    (:func:`corrected_gold`). ``package`` is ``{"map", "golds", "unprinted"}``;
    a problem anywhere leaves the whole package out."""
    from data_pipeline.dataset_builder.package_rows import PackageError, package_line, parse_package_map
    from data_pipeline.ingestion.label_rules import page_texts

    parts_path, part_paths = files
    try:
        data = json.loads(parts_path.read_text(encoding="utf-8"))
        named = [part.get("pages") or [] for part in data.get("parts") or [] if isinstance(part, dict)]
        placed = [page for pages in [data.get("common_pages") or [], *named] for page in pages
                  if isinstance(page, int)]
        page_count = len(page_texts(text_pdf)) or max(placed, default=0)
        package_map = parse_package_map(data, page_count)
        paths = {package_line(name): path for name, path in part_paths.items()}
    except (PackageError, ValueError, AttributeError) as exc:
        return gold, [], f"package map: {exc}", None
    if set(paths) != set(package_map.lines):
        return gold, [], (f"package parts: golds for {sorted(paths)}, page map parts {sorted(package_map.lines)}"), None
    notes: list[tuple[str, str]] = []
    if "coverages" not in gold:
        # The fallback schema may ask for the table; the common gold holds none - each part's read has them.
        gold = {**gold, "coverages": []}
        notes.append(("coverages missing", "coverages = [] (the common read: each part holds its own)"))
    gold, common_notes, problem = corrected_gold(gold, "commercial_package", carrier="", text_pdf=text_pdf,
                                                 recodes=recodes)
    notes += common_notes
    if problem:
        return gold, notes, f"common gold: {problem}", None
    golds: dict[str, dict] = {}
    unprinted: dict[str, list[str]] = {}
    for line in package_map.lines:
        part_gold, held = own_line_gold(json.loads(paths[line].read_text(encoding="utf-8")), line)
        part_gold, part_notes, problem = corrected_gold(part_gold, line, carrier="", text_pdf=text_pdf,
                                                        recodes=recodes)
        if problem:
            return gold, notes, f"{line} part gold: {problem}", None
        notes += [(kind, f"{line} part: {detail}") for kind, detail in held + part_notes]
        golds[line] = part_gold
        unprinted[line] = _unprinted(part_notes)
    return gold, notes, None, {"map": package_map.map_dict(), "golds": golds, "unprinted": unprinted}


def template_of(row: dict[str, str]) -> str:
    """A manifest.csv row's family: the source document it was made from, without its suffix."""
    return str(PurePosixPath(row["source"].strip()).with_suffix(""))


def row_review(row: dict[str, str]) -> dict[str, str | None]:
    """The review record a row states (:data:`REVIEW_COLUMNS`), a blank cell as none."""
    return {key: (row.get(key) or "").strip() or None for key in REVIEW_COLUMNS}


def inherited_review(seed_record: dict[str, str | None] | None, seed: str) -> dict[str, str | None]:
    """A twin's review record: its seed's, naming the seed it came from
    (``review_inherited_from``) - or none at all when the seed has no real one,
    so the importer refuses the twin with its seed (decision 2026-10-22)."""
    from data_pipeline.labeling.export_golden_labels import has_review_record

    if seed_record and has_review_record(seed_record):
        return {**seed_record, "review_inherited_from": seed}
    return {**row_review({}), "draft_backend": (seed_record or {}).get("draft_backend"),
            "review_inherited_from": None}


def seed_review_records(rows: list[dict[str, str]]) -> dict[str, dict[str, str | None]]:
    """``{family: review record}`` from a manifest.csv delivery: each seed's own
    row (``kind`` not synthetic), the record its twins inherit."""
    records: dict[str, dict[str, str | None]] = {}
    for row in rows:
        if (row.get("kind") or "").strip().lower() != "synthetic":
            records.setdefault(template_of(row), row_review(row))
    return records


def twin_seed_reviews(rows: list[dict[str, str]]) -> dict[str, dict[str, str | None]]:
    """``{seed: review record}`` from a SPEC_21 manifest. A row is a twin and
    names its seed, and its review columns record the seed's review - a twin is
    reviewed only through its seed - so every row of one seed states one record."""
    records: dict[str, dict[str, str | None]] = {}
    for row in rows:
        seed, record = row["seed"].strip(), row_review(row)
        known = records.setdefault(seed, record)
        if known != record:
            raise BundleError(f"seed {seed!r}: its twins' rows state two review records ({known} and {record})")
    return records


def read_reviews(path: Path) -> dict[str, dict[str, str | None]]:
    """``{document: review record}`` from a ``document,reviewer_id,review_date,draft_backend``
    CSV (real documents alone, :data:`REVIEWS_FILE`); empty when there is none."""
    if not path.is_file():
        return {}
    # utf-8-sig: Excel's "CSV UTF-8" starts the file with a byte-order mark,
    # which read as utf-8 makes the first column "\ufeffdocument".
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            columns = [str(name).strip() for name in reader.fieldnames or ()]
    except UnicodeDecodeError as exc:
        raise BundleError(
            f"{path} is not UTF-8 text ({exc.reason} at byte {exc.start}). Save it as CSV UTF-8 "
            "(in Excel: Save As, CSV UTF-8), so every reviewer's name keeps its letters.") from exc
    if columns and not {"document", "reviewer_id", "review_date"} <= set(columns):
        raise BundleError(f"{path} needs the columns document,reviewer_id,review_date[,draft_backend]; "
                          f"its header has {columns}")
    rows = [{str(key).strip(): value for key, value in row.items()} for row in rows]
    return {r["document"].strip().replace("\\", "/"): row_review(r) for r in rows if (r["document"] or "").strip()}


def _unreviewed(metadata: dict) -> int:
    """1 when a bundle's metadata holds no real review record: the importer refuses it."""
    from data_pipeline.labeling.export_golden_labels import has_review_record

    return int(not has_review_record(metadata))


def read_recodes(path: Path = RECODES) -> dict[str, dict[str, str]]:
    """``{line: {code in no list: listed code}}``.

    Two sources: the codes a line's own coverage-code file says a listed code
    replaces (``replaces_codes`` in ``<line>.coverage_codes.yaml`` - gl 3.0.0
    moved GL_ADDITIONAL_INSURED to the shared X_ADDITIONAL_INSURED), and this
    repository's table at ``path``, which wins where both name a code.
    """
    import yaml

    from common.schemas import CANONICAL_DIR

    out: dict[str, dict[str, str]] = {}
    for codes_file in sorted(CANONICAL_DIR.glob("*.coverage_codes.yaml")):
        data = yaml.safe_load(codes_file.read_text(encoding="utf-8")) or {}
        line = str(data.get("lob") or codes_file.name.split(".", 1)[0])
        for entry in data.get("codes") or []:
            for old in (entry.get("replaces_codes") or []) if isinstance(entry, dict) else []:
                out.setdefault(line, {})[str(old)] = str(entry["code"])
    if path.is_file():
        for line, codes in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items():
            out.setdefault(str(line), {}).update({str(k): str(v) for k, v in (codes or {}).items()})
    return out


def _amount(value: object) -> float | None:
    parsed = value.get("parsed") if isinstance(value, dict) else value
    try:
        return round(float(parsed), 2) if parsed is not None else None
    except (TypeError, ValueError):
        return None


def own_line_gold(gold: dict, line: str) -> tuple[dict, list[tuple[str, str]]]:
    """``(gold, [(kind, detail)])``: a real document's gold as its line's schema
    holds it, before :func:`corrected_gold` (the several-lines layout).

    * **package parts**: a gold listing several parts (``property``, ``bopgl``,
      ``umbrella``), or a part of another line, keeps one part, of ``line`` - the
      part of that line where it has one, else the first. Every other value the
      gold holds is already in ``line``'s terms (its codes are ``line``'s), and a
      common-model line's schema holds one part of itself. The other parts'
      printed title, form and premium become extra fields (``additional_fields``,
      captioned by the part's title): dropped, the windows showing a part's
      premium were taught to leave a printed value out (57 values on the first
      commercial set);
    * **coverages missing**: an empty ``coverages`` table, which the schema
      requires; a document that prints no coverage has none.
    * **a coverage's insurer**: a coverage row's ``carrier_name`` - a coverage
      another insurer writes (Spinnakar's premises liability, written by Evanston)
      - has no home in a coverage row; it becomes an extra field captioned by the
      coverage's printed name, so the printed value is kept, not dropped.
    * **a building's update years**: ``electrical_year_updated`` and
      ``plumbing_year_updated`` (the building block holds only the heating one)
      become extra fields captioned as printed (:data:`_BUILDING_FIELD_CAPTIONS`).
    """
    import copy

    from common.schemas import MULTI_PART_LINES

    notes: list[tuple[str, str]] = []
    parts = gold.get("lob_parts")
    # A package's schema holds every part, each of its own line (MULTI_PART_LINES): none is dropped.
    if isinstance(parts, list) and parts and line not in MULTI_PART_LINES:
        named = [part.get("lob") if isinstance(part, dict) else None for part in parts]
        if len(parts) > 1 or delivery_line(str(named[0] or line)) != line:
            gold = copy.deepcopy(gold)
            own = next((part for part, name in zip(parts, named, strict=True)
                        if isinstance(part, dict) and name and delivery_line(str(name)) == line), None)
            kept = own if own is not None else (parts[0] if isinstance(parts[0], dict) else {})
            gold["lob_parts"] = [{**kept, "lob": line}]
            extras = _dropped_part_fields([part for part in parts if part is not kept and isinstance(part, dict)])
            if extras:
                gold["additional_fields"] = [*(gold.get("additional_fields") or []), *extras]
            notes.append(("package parts", f"lob_parts {'+'.join(map(str, named))} -> {line}"
                                           + (f"; {len(extras)} value(s) of the others kept as extra fields"
                                              if extras else "")))
    if "coverages" not in gold:
        gold = {**gold, "coverages": []}
        notes.append(("coverages missing", "coverages = [] (the document prints no coverage table)"))
    rows = gold.get("coverages")
    if isinstance(rows, list) and any(isinstance(row, dict) and "carrier_name" in row for row in rows):
        gold = copy.deepcopy(gold)
        moved = []
        for row in gold["coverages"]:
            insurer = row.pop("carrier_name", None) if isinstance(row, dict) else None
            if not isinstance(insurer, dict) or not _printed(insurer):
                continue
            caption = _printed(row.get("coverage_name")) or str(row.get("coverage_code") or "Coverage")
            entry = {"label": f"{caption} - Insurer", "value": insurer, "section_hint": "coverages"}
            if insurer.get("page_ref"):
                entry["page_ref"] = list(insurer["page_ref"])
            moved.append(entry)
        gold["additional_fields"] = [*(gold.get("additional_fields") or []), *moved]
        notes.append(("coverage insurer", f"{len(moved)} coverage insurer name(s) kept as extra fields"))
    buildings = gold.get("buildings")
    if isinstance(buildings, list) and any(isinstance(row, dict) and set(row) & set(_BUILDING_FIELD_CAPTIONS)
                                           for row in buildings):
        gold = copy.deepcopy(gold)
        moved = []
        for row in gold["buildings"]:
            for field, caption in _BUILDING_FIELD_CAPTIONS.items():
                value = row.pop(field, None) if isinstance(row, dict) else None
                if not isinstance(value, dict) or not _printed(value):
                    continue
                entry = {"label": caption, "value": value, "section_hint": "buildings"}
                if value.get("page_ref"):
                    entry["page_ref"] = list(value["page_ref"])
                moved.append(entry)
        gold["additional_fields"] = [*(gold.get("additional_fields") or []), *moved]
        notes.append(("building update years", f"{len(moved)} value(s) kept as extra fields"))
    return gold, notes


#: Building fields the common model's building block does not hold, kept as extra
#: fields under the caption the policy prints (Spinnakar dwelling fire, page 6:
#: "Electric Last Updated 1998 | Plumbing Last Updated 1996 | HVAC Last Updated
#: 2007" - the HVAC year is the block's own heating_year_updated).
_BUILDING_FIELD_CAPTIONS = {"electrical_year_updated": "Electric Last Updated",
                            "plumbing_year_updated": "Plumbing Last Updated"}


#: A dropped package part's printed values, and the caption each is kept under
#: after the part's title.
_PART_FIELDS = (("title", "Coverage Part"), ("coverage_part_form", "Form"), ("premium", "Premium"))


def _dropped_part_fields(parts: list[dict]) -> list[dict]:
    """Extra-field entries holding what other package parts print: each part's
    title, form and premium, captioned by the part's title."""
    entries = []
    for part in parts:
        title = _printed(part.get("title")) or str(part.get("lob") or "")
        for field_name, caption in _PART_FIELDS:
            value = part.get(field_name)
            if not isinstance(value, dict) or not _printed(value):
                continue
            label = caption if field_name == "title" else f"{title} {caption}"
            entries.append({"label": label, "value": copy.deepcopy(value),
                            "page_ref": list(value.get("page_ref") or []), "section_hint": "lob_parts"})
    return entries


def corrected_gold(
    gold: dict, lob: str, *, carrier: str, text_pdf: Path, recodes: dict[str, dict[str, str]],
) -> tuple[dict, list[tuple[str, str]], str | None]:
    """``(gold, [(kind, detail)], problem)``: the gold a bundle holds.

    For a SPEC_21 common-model line, three corrections, each only where the
    delivered gold cannot be trained on as it is, then the label rules
    (``data_pipeline.ingestion.label_rules``; a value printed nowhere is listed
    as a :data:`~data_pipeline.ingestion.label_rules.PRINTED_NOWHERE` note):

    * **coverage code** in no list of the line, re-coded to the listed code the
      line's code file says replaces it, or the overlays' changelogs give for it
      (:func:`read_recodes`):
      the decoder only writes listed codes, so a target with another one is an
      answer the served model can never produce;
    * **premium written twice**: a ``premium.items`` entry for a coverage whose
      own ``premium`` holds the same amount - or, for a code on several rows
      (one per vehicle), their sum - is dropped, so a coverage's premium has one
      home (``coverages[].premium``), the schema review's proposal. An item whose
      coverage row has no premium, or that names no coverage row, is the only
      place that premium is written, and stays;
    * **carrier missing**, where the delivery's carrier is printed in the
      document: ``carrier.name`` is filled with it as printed, citing the pages
      that print it (All State's policies print only the brand, "Allstate").

    ``problem`` is the first schema error left after them - or, on a
    common-model line, a package policy (two parts, or a part of another line)
    - and such a gold is not bundled.
    """
    import copy

    from common.schemas import is_common_model, iter_validation_errors, load_schema
    from data_pipeline.ingestion.label_rules import label_rules_apply

    notes: list[tuple[str, str]] = []
    # Where the label rules hold (label_rules_apply): the importers, the corpus
    # build and the gate read a gold under them on exactly these lines.
    if label_rules_apply("policy", lob):
        gold = copy.deepcopy(gold)
        listed = set(load_schema("policy", None, lob).get("fideon:coverage_codes") or [])
        table = recodes.get(lob, {})
        premium = gold.get("premium") if isinstance(gold.get("premium"), dict) else {}
        for where, rows in (("coverages", gold.get("coverages") or []),
                            ("premium.items", premium.get("items") or [])):
            for index, row in enumerate(rows):
                code = row.get("coverage_code") if isinstance(row, dict) else None
                if isinstance(code, str) and code not in listed and code in table:
                    row["coverage_code"] = table[code]
                    notes.append(("coverage code", f"{where}[{index}] {code} -> {table[code]}"))

        if not gold.get("carrier") and carrier.strip():
            printed = printed_carrier(text_pdf, carrier)
            if printed:
                raw, pages = printed
                gold["carrier"] = {"name": {"raw": raw, "parsed": raw,
                                            "confidence": {"score": 1.0, "source": "deterministic"},
                                            "page_ref": pages, "flagged": False}}
                notes.append(("carrier missing", f"carrier.name = {raw!r} as printed on page(s) {pages}"))

        # The agreed conventions (data_pipeline.ingestion.label_rules): each value
        # once, citing every page that prints it; extra fields only for values
        # with no field of their own; numbers only where printed as numbers.
        from data_pipeline.ingestion.label_rules import (
            apply_cycle3_rules,
            apply_label_rules,
            merge_coverage_limits,
            page_texts,
            scanned_pages,
        )

        texts = page_texts(text_pdf)
        scanned = scanned_pages(text_pdf)
        notes.extend(apply_label_rules(gold, texts, scanned=scanned))
        notes.extend(merge_coverage_limits(gold))
        # The cycle 3 rules (2026-11-19) that need no person; labels only, like the limits above.
        notes.extend(apply_cycle3_rules(gold, texts, scanned=scanned,
                                        # One line's schema to move extra fields into; a package's several, none.
                                        lob=lob if isinstance(lob, str) else None))

        # Last, once every item has the unit type the rules above give it (a "coverage" item is
        # found by it, so run earlier it missed those the labels called something else):
        # each coverage row's premium, and per code the sum of its rows' premiums;
        # an item holding either is the same money written a second time.
        premium = gold.get("premium") if isinstance(gold.get("premium"), dict) else {}
        by_code: dict[object, list[float]] = {}
        for c in gold.get("coverages") or []:
            if isinstance(c, dict) and _amount(c.get("premium")) is not None:
                by_code.setdefault(c.get("coverage_code"), []).append(_amount(c.get("premium")))
        own = {(code, amount) for code, amounts in by_code.items() for amount in amounts}
        own |= {(code, round(sum(amounts), 2)) for code, amounts in by_code.items() if len(amounts) > 1}
        if premium.get("items"):
            kept = []
            for item in premium["items"]:
                if (isinstance(item, dict) and item.get("unit_type") == "coverage"
                        and (item.get("coverage_code"), _amount(item.get("amount"))) in own):
                    notes.append(("premium written twice",
                                  f"dropped premium.items {item.get('coverage_code')} {_amount(item.get('amount'))}"))
                    continue
                kept.append(item)
            premium["items"] = kept

    errors = list(iter_validation_errors(gold, "policy", None, lob))
    if not errors and is_common_model("policy", None, lob):
        # A package policy (a general liability part and an inland marine part)
        # lists every line and is read against the fallback: filed under one
        # common-model line it is a target the corpus build refuses, and one
        # refused target stops the whole build.
        from common.canonical import CanonicalLabelError
        from data_pipeline.dataset_builder.policy_windows import with_own_part

        try:
            with_own_part(gold, lob)
        except CanonicalLabelError as exc:
            errors = [f"package policy: {str(exc).split(', but', 1)[0]}"]
    return gold, notes, (errors[0][:200] if errors else None)


def printed_carrier(pdf: Path, carrier: str) -> tuple[str, list[int]] | None:
    """The delivery's carrier as the document prints it, and the pages it is on.

    ``carrier`` is the manifest's name for it (``all_state``); it matches
    "Allstate" or "All State" in the visible text. None when no page prints it.
    """
    import re

    from data_pipeline.ingestion.label_rules import _pdf_library

    tokens = [t for t in re.split(r"[\s_]+", carrier.strip()) if t]
    if not tokens:
        return None
    pymupdf = _pdf_library()                # a missing library stops the step; an unreadable PDF prints nothing
    pattern = re.compile(r"\b" + r"[\s-]*".join(map(re.escape, tokens)) + r"\b", re.IGNORECASE)
    raw, pages = None, []
    try:
        with pymupdf.open(pdf) as doc:
            for number, page in enumerate(doc, start=1):
                found = pattern.search(page.get_text())
                if found:
                    raw = raw or found.group(0)
                    pages.append(number)
    except Exception:  # noqa: BLE001 - unreadable: no page prints the carrier (page_texts reads it as no text too)
        return None
    return (raw, pages) if raw else None


def render_mode(row: dict[str, str], gold: Path) -> str | None:
    """A twin's render mode: the manifest's ``mode`` column (SPEC_21 manifest.csv),
    else its gold's ``fideon:provenance.mode``; None when neither says."""
    value = (row.get("mode") or row.get("render_mode") or "").strip()
    if value:
        return value.lower()
    try:
        provenance = json.loads(gold.read_text(encoding="utf-8")).get("fideon:provenance") or {}
    except (OSError, ValueError, AttributeError):
        return None
    mode = provenance.get("mode") if isinstance(provenance, dict) else None
    return str(mode).strip().lower() if isinstance(mode, str) and mode.strip() else None


def read_exclusions(path: Path) -> dict[str, str]:
    """``{document: reason}`` from a ``document,reason`` CSV; empty when there is none."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and not {"document", "reason"} <= set(rows[0]):
        raise BundleError(f"{path} needs the columns document,reason")
    return {r["document"].strip(): (r["reason"] or "").strip() for r in rows if r["document"].strip()}


def read_lob_overrides(path: Path) -> list[tuple[str, str]]:
    """``[(source_prefix, lob)]`` from a ``source_prefix,lob,reason`` CSV; empty when there is none."""
    from common.lob import adapter_lines

    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and not {"source_prefix", "lob"} <= set(rows[0]):
        raise BundleError(f"{path} needs the columns source_prefix,lob,reason")
    out = []
    from common.lob import merge_line

    for r in rows:
        # Classic auto is read as personal auto (common.lob.MERGED_LINES): an
        # override file written before the merge still names it.
        lob = str(merge_line(r["lob"].strip()))
        if lob not in adapter_lines():
            raise BundleError(f"{path}: {lob!r} is not a line with a canonical schema")
        out.append((r["source_prefix"].strip(), lob))
    return out


def main(argv: list[str] | None = None) -> int:
    from common.lob import LobError, parse_lines

    parser = argparse.ArgumentParser(description="Turn a synthetic-data delivery into import bundles")
    parser.add_argument("--input", required=True, type=Path, help="the delivery: Train/Val/Test + manifest.csv")
    parser.add_argument("--out", type=Path, default=None,
                        help=f"where the bundles go (default {DEFAULT_OUT}; required for real documents alone)")
    parser.add_argument("--lines", default=None,
                        help="comma-separated lines to keep; every line by default")
    parser.add_argument("--mode", choices=("link", "copy", "move"), default="link",
                        help="link (default: instant, no second copy on the same drive), copy, or move")
    parser.add_argument("--exclude", type=Path, default=DEFAULT_EXCLUSIONS,
                        help="document,reason CSV of documents to leave out")
    parser.add_argument("--lob-overrides", type=Path, default=DEFAULT_LOB_OVERRIDES,
                        help="source_prefix,lob,reason CSV of lines to correct")
    parser.add_argument("--split-overrides", type=Path, default=DEFAULT_SPLIT_OVERRIDES,
                        help="source,split,reason CSV moving a source document and its copies to another split "
                             "(python -m scripts.split_leaks proposes the rows)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the bundles (and a SPEC_21 delivery's gold corrections), write nothing")
    parser.add_argument("--originals", type=Path, default=DEFAULT_ORIGINALS,
                        help="SPEC_21 delivery: the seed documents (pdfs/, gold json/); 'none' leaves them out")
    parser.add_argument("--lob", help="real documents alone (PDFs/ + Gold JSON/): the line every one is of")
    parser.add_argument("--frozen", action="store_true",
                        help="real documents alone: the tenant's eval set is frozen - draw train and val only")
    # Real documents of several lines (pdf/<line>/<kind>/ + gold/<line>/<kind>/) need no --lob.
    args = parser.parse_args(argv)
    # On the pod, run detached in tmux: a closed laptop must not stop this job.
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("data_pipeline.ingestion.prepare_bundles", argv):
        return 0

    try:
        lines = parse_lines(args.lines)
        if (args.input / LINE_PDFS).is_dir() and (args.input / LINE_GOLDS).is_dir() and not args.lob:
            if args.out is None:
                print(f"pass --out for real documents of several lines (e.g. data/bundles_c1): the "
                      f"default, {DEFAULT_OUT}, holds another delivery's bundles", file=sys.stderr)
                return 1
            report = prepare_original_bundles(args.input, args.out, lines=lines, mode=args.mode,
                                              exclusions=read_exclusions(args.exclude),
                                              dry_run=args.dry_run, frozen=args.frozen)
        elif (args.input / ORIGINAL_PDFS).is_dir() and (args.input / ORIGINAL_GOLDS).is_dir():
            if not args.lob:
                print(f"{args.input} holds real documents alone ({ORIGINAL_PDFS}/, {ORIGINAL_GOLDS}/): "
                      "pass --lob, the line they are all of", file=sys.stderr)
                return 1
            if args.out is None:
                # The default is the personal-lines bundles: mixed in, these would
                # be uploaded and trained with them, and its corrections.csv lost.
                print(f"pass --out for real documents alone (e.g. data/cgl_bundles): the default, "
                      f"{DEFAULT_OUT}, holds another delivery's bundles", file=sys.stderr)
                return 1
            report = prepare_original_bundles(args.input, args.out, lob=args.lob, lines=lines,
                                              mode=args.mode, exclusions=read_exclusions(args.exclude),
                                              dry_run=args.dry_run, frozen=args.frozen)
        elif (args.input / TWIN_MANIFEST).is_file():
            args.out = args.out or DEFAULT_OUT
            originals = None if str(args.originals).lower() == "none" else args.originals
            if originals is not None and not (originals / "pdfs").is_dir():
                print(f"no seed documents at {originals} (pdfs/); pass --originals none to bundle the "
                      "twins alone", file=sys.stderr)
                return 1
            report = prepare_twin_bundles(args.input, args.out, lines=lines, mode=args.mode,
                                          exclusions=read_exclusions(args.exclude), dry_run=args.dry_run,
                                          originals=originals)
        else:
            args.out = args.out or DEFAULT_OUT
            report = prepare_bundles(args.input, args.out, lines=lines, mode=args.mode,
                                     exclusions=read_exclusions(args.exclude),
                                     lob_overrides=read_lob_overrides(args.lob_overrides),
                                     split_overrides=read_split_overrides(args.split_overrides), dry_run=args.dry_run)
    except (BundleError, LobError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(report.describe())
    only = f" --lines {','.join(sorted(lines))}" if lines else ""
    print(f"\nNext: python -m data_pipeline.audit --input \"{args.out}\"{only}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
