"""Bundle a twins delivery against originals that are already bundled.

The cycle 3 twins arrive apart from their originals, as

    <twins>/PDF/<line>/<carrier>/<line>__<seed>__twin_NNN.pdf
    <twins>/GOLD_JSON/<line>/<carrier>/<line>__<seed>__twin_NNN.json   (+ .provenance.json)
    <twins>/OCR/<line>/<carrier>/<line>__<seed>__twin_NNN/{IMG,MD}

with no manifest, while the originals were bundled earlier (``prepare_bundles``, several-lines layout). Each twin
is bundled as ``<out>/<lob>__twin__<twin>/`` with its original's line, family (``template_id``), split, held-out
carrier mark and review record (inherited, naming the original), so a twin is never on another side of the split
from the document it was made from. Its original is found by the PDF fingerprint its provenance file names
(``seed_pdf_sha256``), else by the original's name inside its own; a twin matched by neither, or by both to two
different originals, is left out with the reason. Its gold gets the corrections its original's got
(``own_line_gold`` then ``corrected_gold``). A twin filed under two line folders is bundled once when both files
are the same bytes, and left out when they differ.

    python -m scripts.twin_bundles --twins "E:/@SLM-team data/Twins" --originals data/c3_prep3/bundles \\
        --out data/c3_twins/bundles --dry-run

The twins' OCR is joined afterwards by ``scripts.prepared_from_bundles``, which finds it by the twin's name.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from data_pipeline.ingestion.prepare_bundles import (
    REVIEW_COLUMNS,
    PrepareReport,
    _gold_changed,
    _place,
    _repair_split_coverage_names,
    _slug,
    _unprinted,
    _unreviewed,
    _write_gold,
    _write_new,
    corrected_gold,
    inherited_review,
    own_line_gold,
    read_recodes,
    render_mode,
)

TWIN_NAME = re.compile(r"^(?P<line>[^_]+(?:_[^_]+)*?)__(?P<seed>.+)__twin_(?P<number>\d+)$")
PROVENANCE = ".provenance.json"
GOLD_SUFFIX = ".gold"
MARK = "__twin__"


@dataclass
class TwinReport:
    report: PrepareReport
    left_out: list[tuple[str, str]] = field(default_factory=list)
    matched_by: Counter = field(default_factory=Counter)
    rows: list[tuple[str, str, str, str, str]] = field(default_factory=list)

    def describe(self) -> str:
        lines = [self.report.describe()]
        lines.append("  original found by: " + ", ".join(f"{k} {v}" for k, v in sorted(self.matched_by.items())))
        reasons = Counter(why.split(":", 1)[0] for _, why in self.left_out)
        for why, n in sorted(reasons.items()):
            lines.append(f"  left out {n}: {why}")
        return "\n".join(lines)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _by_stem(root: Path, suffix: str, skip: str | None = None) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for path in root.rglob(f"*{suffix}"):
        if skip and path.name.endswith(skip):
            continue
        found.setdefault(path.name[: -len(suffix)], []).append(path)
    return found


def _golds(root: Path) -> dict[str, list[Path]]:
    """``{stem: [gold files]}``; a gold named ``<twin>.gold.json`` is the twin's gold as much as ``<twin>.json``."""
    found: dict[str, list[Path]] = {}
    for stem, paths in _by_stem(root, ".json", skip=PROVENANCE).items():
        found.setdefault(stem[: -len(GOLD_SUFFIX)] if stem.endswith(GOLD_SUFFIX) else stem, []).extend(paths)
    return found


def numeric_years(gold: object, where: str = "") -> list[tuple[str, str]]:
    """Write a year held as digits in a string ("2017") as the number the schema asks for (2017), in place.

    Only a ``year`` value whose ``parsed`` is four digits in the schema's range (1900-2100) is changed; any other
    text is left for the schema check to refuse.
    """
    notes: list[tuple[str, str]] = []
    if isinstance(gold, dict):
        for key, value in gold.items():
            path = f"{where}.{key}" if where else key
            parsed = value.get("parsed") if key == "year" and isinstance(value, dict) else None
            if isinstance(parsed, str) and re.fullmatch(r"\d{4}", parsed.strip()) \
                    and 1900 <= int(parsed) <= 2100:
                value["parsed"] = int(parsed)
                notes.append(("year as number", f"{path}.parsed {parsed!r} -> {int(parsed)}"))
            else:
                notes.extend(numeric_years(value, path))
    elif isinstance(gold, list):
        for index, item in enumerate(gold):
            notes.extend(numeric_years(item, f"{where}[{index}]"))
    return notes


def provenance_keys(gold: dict, lob: str) -> list[tuple[str, str]]:
    """Drop from ``fideon:provenance`` the keys the line's schema does not allow, in place.

    The block only says how the twin was made and is never extracted; a generator that writes more keys (the
    9 Dec 2026 ``scan_twin`` writes ``created`` and ``varied``) would otherwise get the whole gold refused.
    """
    from common.schemas import load_schema

    block = gold.get("fideon:provenance")
    schema = load_schema("policy", None, lob)
    rule = (schema.get("properties") or {}).get("fideon:provenance") or {}
    if "$ref" in rule:
        rule = (schema.get("$defs") or {}).get(rule["$ref"].rsplit("/", 1)[-1]) or {}
    allowed = set(rule.get("properties") or {})
    if not isinstance(block, dict) or not allowed or rule.get("additionalProperties") is not False:
        return []
    extra = sorted(set(block) - allowed)
    for key in extra:
        del block[key]
    return [("provenance key dropped", f"fideon:provenance.{key}") for key in extra]


def _twin_page_texts(twins: Path, stem: str, pdf: Path) -> dict[int, str]:
    """The twin's page texts: its PDF's text layer, and its delivered OCR pages where the layer has none."""
    from data_pipeline.ingestion.label_rules import page_texts

    texts = dict(page_texts(pdf))
    ocr = twins / "OCR"
    for md in [*ocr.glob(f"*/*/{stem}/MD"), *ocr.glob(f"*/*/MD/{stem}")]:
        for page in sorted(md.glob("page_*.md")):
            number = int(re.sub(r"\D", "", page.stem) or 0)
            if number and not (texts.get(number) or "").strip():
                texts[number] = page.read_text(encoding="utf-8", errors="replace")
    return texts


def carrier_from_original(gold: dict, original_gold: dict, texts: dict[int, str],
                          same_pictures: set[int] = frozenset()) -> list[tuple[str, str]]:
    """Give a twin whose gold has no carrier its original's, in place - only where the twin prints it.

    Each name in the original's ``carrier`` block is kept when the twin's own pages print it (spaces and case
    aside), citing those pages - or, for a name printed only as a picture (a logo), when every page the original
    cites for it holds the very same pictures in the twin (``same_pictures``), citing the original's pages. A name
    shown neither way is dropped. Nothing is added when no name is shown, so the schema check still refuses the gold.
    """
    block = original_gold.get("carrier")
    if gold.get("carrier") or not isinstance(block, dict):
        return []
    import copy

    def squeeze(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().casefold()

    kept: dict = {}
    for key, value in block.items():
        raw = value.get("raw") if isinstance(value, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            continue
        pages = sorted(n for n, text in texts.items() if squeeze(raw) in squeeze(text or ""))
        cited = [n for n in (value.get("page_ref") or []) if isinstance(n, int)]
        if pages:
            kept[key] = {**copy.deepcopy(value), "page_ref": pages}
        elif cited and set(cited) <= set(same_pictures):
            kept[key] = {**copy.deepcopy(value), "page_ref": sorted(cited)}
    if not kept:
        return []
    gold["carrier"] = kept
    return [("carrier from original",
             "; ".join(f"carrier.{k} = {v['raw']!r} as shown on page(s) {v['page_ref']}" for k, v in kept.items()))]


def same_picture_pages(original_pdf: Path, twin_pdf: Path) -> set[int]:
    """The pages that hold pictures, and exactly the same pictures (by their bytes), in the twin as in its original."""
    import hashlib as _hashlib

    from data_pipeline.ingestion.label_rules import _pdf_library

    pymupdf = _pdf_library()

    def pictures(pdf: Path) -> dict[int, set[str]]:
        found: dict[int, set[str]] = {}
        try:
            with pymupdf.open(pdf) as doc:
                for number, page in enumerate(doc, start=1):
                    found[number] = set()
                    for image in page.get_images(full=True):
                        try:
                            found[number].add(_hashlib.sha256(doc.extract_image(image[0])["image"]).hexdigest())
                        except Exception:  # noqa: BLE001 - an unreadable picture matches nothing
                            found[number].add(f"unreadable {pdf} {image[0]}")
        except Exception:  # noqa: BLE001 - an unreadable PDF has no pages to match
            return {}
        return found

    original, twin = pictures(original_pdf), pictures(twin_pdf)
    return {n for n, seen in original.items() if seen and twin.get(n) == seen}


def _preferred(paths: list[Path], folder: str) -> Path | None:
    """The one copy filed under ``folder``; None when no copy, or more than one, is."""
    chosen = [p for p in paths if folder in p.parts]
    return chosen[0] if len(chosen) == 1 else None


def empty_blocks(gold: dict) -> list[tuple[str, str]]:
    """Remove the top-level blocks that hold nothing (``"countersignature": {}``), in place: an empty block is no
    value, and the schema refuses it."""
    empty = [key for key, value in gold.items() if value == {} and not key.startswith("fideon:")]
    for key in empty:
        del gold[key]
    return [("empty block removed", key) for key in empty]


def _one_file(paths: list[Path]) -> Path | None:
    """The file, when every copy of it is the same bytes; None when two differ."""
    first = paths[0]
    if len(paths) > 1 and len({_sha(p) for p in paths}) > 1:
        return None
    return first


@dataclass(frozen=True)
class Original:
    bundle: str
    metadata: dict


def read_originals(bundles: Path) -> tuple[dict[str, Original], dict[str, list[Original]]]:
    """``({pdf sha256: original}, {original's name as its bundle holds it: [originals]})``."""
    by_sha: dict[str, Original] = {}
    by_name: dict[str, list[Original]] = {}
    for folder in sorted(p for p in bundles.iterdir() if p.is_dir() and (p / "metadata.json").is_file()):
        if MARK in folder.name:
            continue
        original = Original(folder.name, json.loads((folder / "metadata.json").read_text(encoding="utf-8")))
        by_sha[_sha(folder / "document.pdf")] = original
        parts = folder.name.split("__")
        by_name.setdefault("__".join(parts[2:]) if len(parts) >= 3 else folder.name, []).append(original)
    return by_sha, by_name


def find_original(stem: str, provenance: Path | None, by_sha: dict[str, Original],
                  by_name: dict[str, list[Original]]) -> tuple[Original | None, str]:
    """``(original, how it was found)``; ``(None, why not)`` when it was not, or two disagree."""
    match = TWIN_NAME.match(stem)
    named = by_name.get(_slug(match["seed"]), []) if match else []
    seed_sha = ""
    if provenance is not None:
        seed_sha = json.loads(provenance.read_text(encoding="utf-8")).get("seed_pdf_sha256") or ""
    fingerprinted = by_sha.get(seed_sha) if seed_sha else None
    if fingerprinted is not None:
        if named and fingerprinted not in named:
            return None, (f"original disagrees: the fingerprint names {fingerprinted.bundle}, the name "
                          f"{', '.join(o.bundle for o in named)}")
        return fingerprinted, "fingerprint"
    if len(named) == 1:
        return named[0], "name"
    if len(named) > 1:
        return None, f"original ambiguous: the name matches {', '.join(o.bundle for o in named)}"
    if seed_sha:
        return None, "original not found: no bundled original has the fingerprint or the name"
    return None, "original not found: no provenance fingerprint, and no bundled original has the name"


def bundle_twins(twins: Path, originals: Path, out: Path, *, mode: str = "link",
                 dry_run: bool = False, only: set[str] | None = None,
                 prefer_folder: str | None = None) -> TwinReport:
    """Bundle the twins into ``out``. ``only`` limits the run to those twins (their delivered names, as
    ``left_out.csv`` lists them) and then removes no other folder from ``out``. A twin filed twice with different
    contents is left out, unless ``prefer_folder`` names a folder exactly one of its copies is filed under: then
    that copy is taken."""
    by_sha, by_name = read_originals(originals)
    pdfs = _by_stem(twins / "PDF", ".pdf")
    golds = _golds(twins / "GOLD_JSON")
    provenances = _by_stem(twins / "GOLD_JSON", PROVENANCE)
    recodes = read_recodes()
    result = TwinReport(PrepareReport(out=out, dry_run=dry_run))
    report = result.report
    planned: list[tuple[str, Path, Path, dict, dict | None]] = []
    names: set[str] = set()

    stems = sorted(pdfs.keys() | golds.keys())
    if only is not None:
        stems = [stem for stem in stems if stem in only]
    for done, stem in enumerate(stems):
        if done % 100 == 0:
            print(f"  {done}/{len(stems)} twins read", file=sys.stderr, flush=True)
        if stem not in pdfs or stem not in golds:
            result.left_out.append((stem, "a PDF without its gold" if stem in pdfs else "a gold without its PDF"))
            continue
        pdf, gold_path = _one_file(pdfs[stem]), _one_file(golds[stem])
        if prefer_folder:
            pdf = pdf or _preferred(pdfs[stem], prefer_folder)
            gold_path = gold_path or _preferred(golds[stem], prefer_folder)
        if pdf is None or gold_path is None:
            result.left_out.append((stem, "filed twice with different contents"))
            continue
        provenance = _one_file(provenances[stem]) if stem in provenances else None
        original, how = find_original(stem, provenance, by_sha, by_name)
        if original is None:
            result.left_out.append((stem, how))
            continue
        result.matched_by[how] += 1
        seed = original.metadata
        lob = seed["lob"]
        name = f"{lob}{MARK}{_slug(stem)}"
        if name in names:
            result.left_out.append((stem, f"two twins would share the folder {name}"))
            continue
        names.add(name)
        try:
            delivered = json.loads(gold_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            result.left_out.append((stem, f"gold is not JSON: {exc}"))
            continue
        gold, held = own_line_gold(delivered, lob)
        held = held + numeric_years(gold) + provenance_keys(gold, lob) + empty_blocks(gold)
        if not gold.get("carrier"):
            original_gold = json.loads((originals / original.bundle / "golden.json").read_text(encoding="utf-8"))
            held += carrier_from_original(gold, original_gold, _twin_page_texts(twins, stem, pdf),
                                          same_picture_pages(originals / original.bundle / "document.pdf", pdf))
        gold, notes, problem = corrected_gold(gold, lob, carrier="", text_pdf=pdf, recodes=recodes)
        notes = held + notes
        if problem:
            result.left_out.append((stem, f"gold left out: {problem}"))
            report.correction_rows.append((name, "left out", problem))
            continue
        for kind, detail in notes:
            report.corrections[kind] += 1
            report.correction_rows.append((name, kind, detail))
        match = TWIN_NAME.match(stem)
        metadata = {
            "lob": lob,
            "synthetic": True,
            "template_id": seed["template_id"],
            "split": seed["split"],
            "carrier": None,
            "source_system": "fideon_synth",
            "sample": int(match["number"]) if match else None,
            "render_mode": render_mode({}, gold_path),
            "unprinted_values": _unprinted(notes),
            "held_out_carrier": bool(seed.get("held_out_carrier")),
            **inherited_review({key: seed.get(key) for key in REVIEW_COLUMNS}, seed["template_id"]),
        }
        report.written[(seed["split"], "synthetic")] += 1
        report.unreviewed += _unreviewed(metadata)
        result.rows.append((name, stem, original.bundle, seed["split"], how))
        planned.append((name, pdf, gold_path, metadata, gold if _gold_changed(notes) else None))

    stale = sorted(p for p in out.iterdir() if p.is_dir() and MARK in p.name and p.name not in names) \
        if out.is_dir() and only is None else []
    report.removed = len(stale)
    if dry_run:
        return result
    for folder in stale:
        shutil.rmtree(folder)
    for name, pdf, gold_path, metadata, fixed in planned:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        _place(pdf, folder / "document.pdf", mode, report)
        if fixed is not None:
            _write_gold(folder / "golden.json", fixed)
        else:
            _place(gold_path, folder / "golden.json", mode, report)
        _write_new(folder / "metadata.json", json.dumps(metadata, indent=2))
    out.mkdir(parents=True, exist_ok=True)
    _repair_split_coverage_names(out, report)
    _write_csv(out / "corrections.csv", ["document", "correction", "detail"], report.correction_rows)
    _write_csv(out / "twins.csv", ["document", "twin", "original", "split", "matched_by"], result.rows)
    _write_csv(out / "left_out.csv", ["twin", "reason"], result.left_out)
    return result


def _write_csv(path: Path, header: list[str], rows: list) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--twins", type=Path, required=True, help="the delivery: PDF/, GOLD_JSON/ (and OCR/)")
    parser.add_argument("--originals", type=Path, required=True, help="the originals' bundles folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("link", "copy"), default="link")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", type=Path, help="a file of twin names, one per line: bundle only these")
    parser.add_argument("--prefer-folder", help="for a twin filed twice with different contents, take the copy "
                                                "filed under this folder (e.g. 'BOP Liability')")
    args = parser.parse_args(argv)
    # On the pod, run detached in tmux: a closed laptop must not stop this job.
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("scripts.twin_bundles", argv):
        return 0
    only = None
    if args.only:
        only = {line.strip() for line in args.only.read_text(encoding="utf-8").splitlines() if line.strip()}
    result = bundle_twins(args.twins, args.originals, args.out, mode=args.mode, dry_run=args.dry_run, only=only,
                          prefer_folder=args.prefer_folder)
    print(result.describe())
    for stem, why in result.left_out[:40]:
        print(f"    {stem}: {why}")
    if len(result.left_out) > 40:
        print(f"    ... {len(result.left_out) - 40} more (left_out.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
