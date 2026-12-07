"""Find amounts PRINTED on a page that the gold left out - the inverse of the "printed
nowhere" check, and a model-free way to catch incomplete golds before a paid run.

The audit can only ground values that ARE in the gold against their page; it has no way
to notice a limit, premium or deductible the page prints but the gold omits. That gap is
the v3 failure mode (about three quarters of the model's "invented" values were actually
printed - the gold was incomplete, not the model wrong). This sweep reads each prepared
bundle's gold and per-page OCR text and lists the monetary amounts a page prints that no
gold value accounts for, so a reviewer can fill the gold before it trains.

It runs no model and needs no GPU: amount extraction reuses common.grounding (the same
"$"/thousands/cents rule, code-label and leading-zero filtering the scorer uses). It is a
review aid, not a gate - a printed subtotal or a figure that is genuinely not a field will
show up too, so the output is for a person to triage, like scripts/check_golds.

    python -m scripts.check_gold_omissions --input <dir-of-prepared-bundles> --min-amount 100
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from contracts.rows import flatten_scalars


def gold_amounts(gold: dict[str, Any]) -> set[float]:
    """Every numeric value the gold holds, to the cent. A printed amount matching one of
    these is accounted for; the rest are candidate omissions."""
    from common.normalize import normalize_currency

    out: set[float] = set()
    for value in flatten_scalars(gold).values():
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out.add(round(float(value), 2))
            continue
        number = normalize_currency(value)
        if isinstance(number, float):
            out.add(round(number, 2))
    return out


def printed_amounts(text: str) -> set[float]:
    """The monetary amounts a page prints - figures written with a "$", a thousands
    separator or cents (common.grounding), not bare counts, codes or years."""
    from common.grounding import _figures

    amounts, _integers = _figures(text or "")
    return {round(a, 2) for a in amounts}


def document_omissions(
    gold: dict[str, Any], pages: dict[int, str], min_amount: float = 0.0,
) -> list[tuple[int, float]]:
    """``(page, amount)`` for each distinct monetary amount a page prints that no gold
    value accounts for and that is at least ``min_amount``. First page an amount appears
    on; each amount once."""
    covered = gold_amounts(gold)
    seen: set[float] = set()
    out: list[tuple[int, float]] = []
    for page in sorted(pages):
        for amount in sorted(printed_amounts(pages[page])):
            if amount < min_amount or amount in covered or amount in seen:
                continue
            seen.add(amount)
            out.append((page, amount))
    return out


def _bundle_pages(doc: Any) -> dict[int, str]:
    from data_pipeline.ingestion.import_prepared import _page_number

    return {_page_number(path): path.read_text(encoding="utf-8") for path in doc.markdown}


def sweep(input_dir: Path, min_amount: float) -> dict[str, Any]:
    """Each bundle under ``input_dir`` (a directory holding golden.json + page_*.md),
    its omissions and any read error."""
    from data_pipeline.ingestion.import_prepared import read_prepared

    results: dict[str, Any] = {}
    for directory in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        if not (directory / "golden.json").exists():
            continue
        try:
            doc = read_prepared(directory)
            pages = _bundle_pages(doc)
            if not pages:
                results[directory.name] = {"error": "no page text (image-only bundle); nothing to sweep"}
                continue
            results[directory.name] = {"omissions": document_omissions(doc.golden, pages, min_amount)}
        except Exception as exc:  # a malformed bundle is reported, not fatal to the sweep
            results[directory.name] = {"error": f"{type(exc).__name__}: {exc}"}
    return results


def render(results: dict[str, Any], min_amount: float) -> str:
    out = [f"Monetary amounts printed on a page but absent from the gold (>= {min_amount:g}). "
           "Each is a candidate the gold may have omitted - a reviewer confirms.", ""]
    total = 0
    for name, result in results.items():
        if result.get("error"):
            out.append(f"  {name}: {result['error']}")
            continue
        oms = result["omissions"]
        total += len(oms)
        if oms:
            shown = ", ".join(f"p{page}:{amount:,.2f}" for page, amount in oms[:12])
            more = "" if len(oms) <= 12 else f"  (+{len(oms) - 12} more)"
            out.append(f"  {name}: {len(oms)} candidate(s)  {shown}{more}")
    out.append("")
    out.append(f"  {total} candidate omission(s) across {len(results)} bundle(s). Raise --min-amount to cut "
               "small-figure noise; a printed subtotal or a non-field figure can appear here too.")
    return "\n".join(out)


def write_csv(results: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bundle", "page", "printed_amount", "error"])
        for name, result in results.items():
            if result.get("error"):
                writer.writerow([name, "", "", result["error"]])
                continue
            for page, amount in result["omissions"]:
                writer.writerow([name, page, f"{amount:.2f}", ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="a directory of prepared bundles (golden.json + page_*.md)")
    parser.add_argument("--min-amount", type=float, default=0.0,
                        help="ignore printed amounts below this (cuts page numbers, small fees)")
    parser.add_argument("--csv", help="also write the candidates to this CSV for batched gold review")
    args = parser.parse_args(argv)

    input_dir = Path(args.input)
    if not input_dir.is_dir():
        raise SystemExit(f"--input is not a directory: {input_dir}")
    results = sweep(input_dir, args.min_amount)
    if not results:
        print(f"No prepared bundles (folders with a golden.json) under {input_dir}.")
        return 0
    if args.csv:
        write_csv(results, Path(args.csv))
    print(render(results, args.min_amount))
    return 0


if __name__ == "__main__":
    sys.exit(main())
