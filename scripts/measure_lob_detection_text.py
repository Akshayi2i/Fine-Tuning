"""Measure the TEXT line detector on the laptop: golds + per-page OCR markdown, no GPU, no model.

    python scripts/measure_lob_detection_text.py --input data/bundles_c3 [--labels labels.csv]
        [--held-out-carriers "Carrier A,Carrier B"] [--caller-check] [--out reports/lob_detection_text.json]

Reads a folder of documents, one folder each, in the prepared-bundle layout (import_prepared):

    <input>/<doc>/metadata.json      lob, package_lines, carrier, synthetic, held_out_carrier, render_mode ...
    <input>/<doc>/page_1.md ...      MinerU markdown per page (page_001.md is read too)
    <input>/<doc>/parts.json         a package's page map (optional)

or the simple layout - ``<doc>/page_001.md ...`` with the expected lines in ``--labels`` (a CSV
``source_id,lob[,package_lines]``; optional columns ``carrier``, ``synthetic``, ``scanned``,
``held_out_carrier``; ``package_lines`` separated by ``;`` or ``+``). A label row outranks the folder's
metadata.json.

Per document it runs what serving runs with no caller line and no base model: the text detector
(``detect_from_text``, stopping when sure, as ``decide_lob`` reads it), the same detector over every page
(the chain's own straight-through confirmation, H1) and ``decide_lob`` with the model detector disabled;
``build_package_map`` for a document that is, or is decided, a package. ``--caller-check`` also sends each
single-line document's true line as the caller's and counts the cross-check's false alarms.

**An indication, not the switch-on verdict.** Alone, the text is always held (G5: only text and model
agreeing go straight through), so "sure" here is the text detector's own sure, confirmed on every page.
The D4 bar is measured on the whole chain by ``scripts/measure_lob_detection.py`` on the GPU.

**Real policy text stays on the laptop.** The report (``--out`` JSON + a ``.md`` beside it) holds ids,
lines, scores, flags and page numbers only. ``--show-quotes`` prints each decision's evidence quotes to
the console, never to a file. A missing or empty page is a no-text page (counted per document); a
document with no text at all is undetected, never skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_PAGE_RE = re.compile(r"page[_-]?(\d+)", re.I)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
SCOPE = ("text detector alone, confirmed on every page (laptop, no model). An indication: the switch-on "
         "bar (D4) is measured on the whole chain with scripts/measure_lob_detection.py")


class InputError(ValueError):
    """The input folder or labels cannot be read as given."""


@dataclass
class TextDocument:
    """One document as the text measurement reads it."""

    source_id: str
    page_texts: dict[int, str]
    page_count: int
    no_text_pages: tuple[int, ...]
    expected_lob: Any = None
    package_expected: bool = False
    parts: dict[str, Any] | None = None
    scanned: bool | None = None
    carrier: str | None = None
    held_out_carrier: bool | None = None
    synthetic: bool = False
    synthetic_known: bool = False
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Reading the folder
# --------------------------------------------------------------------------


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return None


def scanned_from_metadata(metadata: dict[str, Any]) -> bool | None:
    """Whether a bundle is a scan, from what its metadata records (None when nothing says):
    ``is_scanned`` / ``scanned``, ``document_kind`` (scanned, or hybrid = a text layer), ``render_mode``
    (scanned..., digital / native) or ``modality`` (ocr / txt)."""
    for key in ("is_scanned", "scanned"):
        if isinstance(metadata.get(key), bool):
            return metadata[key]
    kind = str(metadata.get("document_kind") or "").strip().lower()
    if kind:
        return kind == "scanned"
    mode = str(metadata.get("render_mode") or "").strip().lower()
    if mode:
        if "scan" in mode:
            return True
        if mode in {"digital", "native", "hybrid"}:
            return False
    modality = str(metadata.get("modality") or "").strip().lower()
    if modality in {"ocr", "scanned", "image", "image_only"}:
        return True
    if modality in {"txt", "text", "digital"}:
        return False
    return None


def read_labels(path: Path) -> dict[str, dict[str, str]]:
    """``{source_id: row}`` from the labels CSV; refused without ``source_id`` and ``lob`` columns."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = set(reader.fieldnames or ())
        rows = list(reader)
    if not {"source_id", "lob"} <= columns:
        raise InputError(f"{path} needs the columns source_id,lob (optional: package_lines, carrier, synthetic, "
                         "scanned, held_out_carrier)")
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        source = (row.get("source_id") or "").strip()
        if not source:
            continue
        if source in out:
            raise InputError(f"{path}: {source} is labelled twice")
        out[source] = {k: (v or "").strip() for k, v in row.items() if k}
    return out


def read_document(folder: Path, label: dict[str, str] | None = None) -> TextDocument:
    """One document folder: its pages' text (cleaned as import_prepared stores it), what it is, and its
    no-text pages. A page with no markdown file, or an empty one, is a no-text page."""
    from common.ocr_text import clean_page_text

    metadata: dict[str, Any] = {}
    if (folder / "metadata.json").is_file():
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    parts = None
    if (folder / "parts.json").is_file():
        parts = json.loads((folder / "parts.json").read_text(encoding="utf-8"))

    texts: dict[int, str] = {}
    for path in folder.glob("*.md"):
        match = _PAGE_RE.search(path.stem)
        if not match:
            raise InputError(f"{folder.name}/{path.name} does not name its page (page_1.md / page_001.md)")
        page = int(match.group(1))
        if page < 1 or page in texts:
            raise InputError(f"{folder.name}: page {page} is numbered twice or below 1 ({path.name})")
        texts[page] = clean_page_text(path.read_text(encoding="utf-8"))
    images = [int(m.group(1)) for p in folder.iterdir()
              if p.suffix.lower() in IMAGE_SUFFIXES and (m := _PAGE_RE.search(p.stem))]
    placed = [int(p) for p in (parts or {}).get("common_pages") or []]
    placed += [int(p) for part in (parts or {}).get("parts") or [] for p in part.get("pages") or []]
    recorded = metadata.get("page_count") if isinstance(metadata.get("page_count"), int) else 0
    page_count = max([0, recorded, *texts, *images, *placed])
    page_texts = {page: texts.get(page, "") for page in range(1, page_count + 1)}
    no_text = tuple(page for page, text in page_texts.items() if not text.strip())

    doc = TextDocument(source_id=folder.name, page_texts=page_texts, page_count=page_count,
                       no_text_pages=no_text, parts=parts)
    lob: Any = metadata.get("lob")
    package_lines = metadata.get("package_lines")
    doc.carrier = metadata.get("carrier") or None
    doc.held_out_carrier = metadata.get("held_out_carrier") if isinstance(metadata.get("held_out_carrier"),
                                                                          bool) else None
    doc.scanned = scanned_from_metadata(metadata)
    if isinstance(metadata.get("synthetic"), bool):
        doc.synthetic, doc.synthetic_known = metadata["synthetic"], True
    if label is not None:
        lob = label.get("lob") or lob
        package_lines = label.get("package_lines") or package_lines
        doc.carrier = label.get("carrier") or doc.carrier
        for key, attr in (("synthetic", "synthetic"), ("scanned", "scanned"),
                          ("held_out_carrier", "held_out_carrier")):
            value = _bool(label.get(key))
            if value is not None:
                setattr(doc, attr, value)
                if key == "synthetic":
                    doc.synthetic_known = True
    if package_lines:
        lines = package_lines if isinstance(package_lines, list) else str(package_lines)
        doc.expected_lob, doc.package_expected = lines, True
    else:
        doc.expected_lob = lob
    doc.package_expected = doc.package_expected or bool(parts)
    if not page_count:
        doc.notes.append("no page at all (no markdown, no image, no page count)")
    if doc.scanned is None and page_count and len(no_text) == page_count:
        # Nothing printed on any page: what the OCR of a scan with no text layer and no reading leaves.
        doc.scanned = True
        doc.notes.append("scanned: inferred (no page has text)")
    return doc


def read_input(input_dir: Path, labels: dict[str, dict[str, str]] | None = None
               ) -> tuple[list[TextDocument], list[str]]:
    """Every document folder under ``input_dir`` (sorted), and what was left out and why. With labels,
    a folder with neither a label row nor a metadata.json is left out (named), and a label naming no
    folder is named too."""
    if not input_dir.is_dir():
        raise InputError(f"{input_dir} is not a folder")
    documents: list[TextDocument] = []
    skipped: list[str] = []
    folders = sorted(p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    for folder in folders:
        label = (labels or {}).get(folder.name)
        if label is None and not (folder / "metadata.json").is_file():
            skipped.append(f"{folder.name}: no metadata.json and no label row")
            continue
        documents.append(read_document(folder, label))
    names = {f.name for f in folders}
    skipped += [f"{source}: labelled, but no folder" for source in sorted(set(labels or {}) - names)]
    return documents, skipped


# --------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------


def measure_document(doc: TextDocument, settings: Any, *, caller_check: bool = False,
                     show_quotes: bool = False) -> Any:
    """``doc`` read as serving reads it with no caller line and no base model: a DetectionRecord."""
    from evaluation.lob_detection_measure import DetectionRecord, canonical_lines, expected_of
    from serving.lob_detection.decide import decide_lob
    from serving.lob_detection.text_detector import detect_from_text
    from serving.package.package_map import build_package_map

    record = DetectionRecord(
        source_id=doc.source_id, expected_lob=doc.expected_lob, package_expected=doc.package_expected,
        parts_expected=doc.parts, scanned=doc.scanned, carrier=doc.carrier, held_out_carrier=doc.held_out_carrier,
        synthetic=doc.synthetic, page_count=doc.page_count or None, no_text_pages=doc.no_text_pages,
        sure_bar=settings.text_sure)
    try:
        decision = decide_lob(None, page_texts=doc.page_texts, image_paths=[], model=None, settings=settings)
        text = decision.text
        full = (detect_from_text(doc.page_texts, stop_when_sure=False)
                if text is not None and set(text.pages_read) != set(doc.page_texts) else text)
    except Exception as exc:  # noqa: BLE001 - one document failing is counted, the rest measured
        record.error = type(exc).__name__
        return record
    record.decision = text
    record.confirm = full
    # What decide_lob itself chose with the text alone (always held: G5) - flags and line, no text.
    record.extra["chain"] = {"lob": decision.lob, "source": decision.source, "package": decision.package,
                             "flags": list(decision.flags), "needs_review": decision.needs_review}
    if text is not None:
        record.extra["text_findings"] = [{"line": f.line, "score": round(float(f.score), 4), "pages": list(f.pages)}
                                         for f in text.findings[:8]]
    expected = expected_of(record)
    if (expected.package or decision.package) and doc.page_count:
        try:
            record.package_map = build_package_map(doc.page_texts, page_count=doc.page_count,
                                                   lines_hint=list(decision.package_lines))
        except Exception as exc:  # noqa: BLE001 - counted; a map that cannot be built fails the bar
            record.package_map_error = type(exc).__name__
    if caller_check and not expected.package and expected.line:
        checked = decide_lob(expected.line, page_texts=doc.page_texts, image_paths=[], model=None,
                             settings=replace(settings, caller_check=True))
        record.extra["caller_check_flags"] = list(checked.flags)
    if show_quotes:
        lines = canonical_lines([decision.lob] if isinstance(decision.lob, str) else decision.lob or [])
        print(f"--- {doc.source_id}: expected {expected.label}, decided {lines or 'nothing'} "
              f"({', '.join(decision.flags) or 'no flag'})")
        for evidence in decision.evidence[:20]:
            print(f"    {evidence.line} p{evidence.page} [{evidence.signal}]: {evidence.quote}")
    return record


def caller_check_section(records: list[Any]) -> list[str]:
    """The caller cross-check's false alarms: a document's own line sent as the caller's, flagged."""
    checked = [r for r in records if "caller_check_flags" in r.extra]
    out = []
    for name, pool in (("real", [r for r in checked if not r.synthetic]), ("all", checked)):
        alarms = [r for r in pool if {"lob:caller_disagrees", "lob:package"} & set(r.extra["caller_check_flags"])]
        out.append(f"{name}: {len(pool)} single-line document(s) sent with their own line; {len(alarms)} flagged "
                   f"(false alarms){': ' + ', '.join(r.source_id for r in alarms[:30]) if alarms else ''}")
    return out


def measure_folder(documents: list[TextDocument], *, settings: Any = None, caller_check: bool = False,
                   show_quotes: bool = False, held_out_carriers: list[str] | None = None, bar: Any = None,
                   skipped: list[str] | None = None) -> dict[str, Any]:
    """The report over ``documents`` (evaluation.lob_detection_measure.build_report)."""
    from evaluation.lob_detection_measure import build_report
    from serving.lob_detection.decide import detection_settings

    configured = settings or detection_settings()
    # Mode on: what the decision would do were detection switched on (shadow holds everything).
    on = replace(configured, mode="on")
    records = [measure_document(doc, on, caller_check=caller_check, show_quotes=show_quotes)
               for doc in documents]
    for doc, record in zip(documents, records, strict=True):
        if doc.notes:
            record.extra["notes"] = list(doc.notes)
    notes = list(skipped or [])
    unknown = [d.source_id for d in documents if not d.synthetic_known]
    if unknown:
        notes.append(f"{len(unknown)} document(s) do not say whether they are synthetic: counted as real "
                     f"({', '.join(unknown[:10])}{' ...' if len(unknown) > 10 else ''})")
    no_text = [d.source_id for d in documents if d.page_count and len(d.no_text_pages) == d.page_count]
    if no_text:
        notes.append(f"{len(no_text)} document(s) have no text on any page: {', '.join(no_text[:10])}")
    report = build_report(records, scope=SCOPE, bar=bar, held_out_carriers=held_out_carriers, notes=notes,
                          settings={"configured_mode": configured.mode, "measured_mode": "on",
                                    "text_sure": configured.text_sure, "max_pages": configured.max_pages,
                                    "model_detector": "disabled"})
    report["no_text_pages"] = sum(len(d.no_text_pages) for d in documents)
    if caller_check:
        report["sections"] = {"Caller cross-check (own line sent)": caller_check_section(records)}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path, help="one folder per document")
    parser.add_argument("--labels", type=Path, default=None,
                        help="CSV source_id,lob[,package_lines] (outranks each folder's metadata.json)")
    parser.add_argument("--held-out-carriers", default=None,
                        help="carriers held out of training, comma-separated (or @file, one per line)")
    parser.add_argument("--caller-check", action="store_true",
                        help="also send each single-line document's own line as the caller's and count false alarms")
    parser.add_argument("--show-quotes", action="store_true",
                        help="print each decision's evidence quotes to the console (never written to a file)")
    parser.add_argument("--line-min-docs", type=int, default=None,
                        help="the per-line floor applies to lines with at least this many real documents")
    parser.add_argument("--out", type=Path, default=Path("reports/lob_detection_text.json"))
    args = parser.parse_args(argv)

    # Run on a pod, a long folder is detached in tmux like every entry point - but never with --show-quotes:
    # a detached run's console is a log file, and quotes reach the console only.
    from orchestration.detach import detach_script_if_needed

    if not args.show_quotes and detach_script_if_needed(__file__, argv, "lob-detection-text"):
        return 0

    from evaluation.lob_detection_measure import Bar, carrier_list, write_report

    try:
        labels = read_labels(args.labels) if args.labels else None
        documents, skipped = read_input(args.input, labels)
    except (InputError, OSError, ValueError) as exc:
        print(f"cannot read the input: {exc}", file=sys.stderr)
        return 1
    if not documents:
        print(f"no document folder to measure under {args.input}", file=sys.stderr)
        return 1
    for line in skipped:
        print(f"left out: {line}", file=sys.stderr)
    bar = Bar() if args.line_min_docs is None else Bar(line_min_docs=args.line_min_docs)
    report = measure_folder(documents, caller_check=args.caller_check, show_quotes=args.show_quotes,
                            held_out_carriers=carrier_list(args.held_out_carriers), bar=bar, skipped=skipped)
    path, md = write_report(report, args.out)
    real = report["real"]
    print(f"{report['documents']} document(s), {real['documents']} real: coverage {real['coverage']}, "
          f"wrong rate among sure {real['wrong_rate']} ({real['sure_wrong']}/{real['sure']}); "
          f"text alone: {report['bar']['verdict']} (an indication; D4 is measured on the whole chain)")
    for reason in report["bar"]["reasons"]:
        print(f"  - {reason}")
    print(f"report: {path}\nsummary: {md}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
