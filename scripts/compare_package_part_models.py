"""Base model vs adapter on package part reads, as an Excel workbook (test only).

Under part model ``both`` (FIDEON_PACKAGE_PART_MODEL, the default) every package result keeps the base
model's merged JSON as its output and the adapter's answer per part in ``package.comparison``. This reads
saved package results - as the Azure worker or the test server write them - and, where reviewed golds exist,
scores both models' part reads the way the quality gate scores a read, then says per line whether the adapter
or the base reads the parts better, or that there are not yet enough reviewed values to tell.
How it compares, and what it cannot compare from a saved result: evaluation/package_part_compare.py.

    python scripts/compare_package_part_models.py --results runs/package_results --golds data/bundles_c3 \
        --out reports/package_part_models.xlsx

Writes the workbook and a JSON of the same numbers beside it (``<out>.json``). Sheets: Summary (per line),
Parts (per document part), Fields (per field per part), Notes (what could not be compared, and why).

The results and golds hold real policy data: the workbook and the JSON are written to the local path given
and nowhere else - nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.package_part_compare import (  # noqa: E402
    SCOPE_COMMON,
    DocumentComparison,
    LineSummary,
    Note,
    compare_package,
    compared_tables,
    load_golds,
    match_golds,
    minimum_values,
    package_output,
    report_dict,
    result_names,
    summarize,
)

#: Cell colours: a verdict (testing/comparison.py's), and a field the two models answer differently.
FILLS = {"right": "C6EFCE", "wrong": "FFC7CE", "missing": "FFEB9C", "invented": "E4D2F5"}
DIFFER_FILL = "FCE4D6"
RECOMMENDATION_FILLS = {"adapter better": "C6EFCE", "base better": "FFC7CE", "no clear difference": "FFEB9C"}
#: At most this many skipped files are named in one note.
_SKIPPED_NAMED = 20


def find_results(paths: list[Path]) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
    """Every saved package result under ``paths`` (files, or folders searched for ``*.json``), and the JSON
    files that are no package result."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"--results {path}: no such file or folder")
    found, skipped = [], []
    for file in dict.fromkeys(files):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            skipped.append(f"{file} ({type(exc).__name__})")
            continue
        if package_output(data) is None:
            skipped.append(str(file))
        else:
            found.append((file, data))
    return found, skipped


def run(results: list[Path], golds_dir: Path | None, out: Path
        ) -> tuple[list[DocumentComparison], list[LineSummary], list[Note]]:
    """Compare every package result, write the workbook and its JSON; returns what was written (the run's own
    notes last)."""
    found, skipped = find_results(results)
    if not found:
        raise SystemExit(f"no package result in {', '.join(map(str, results))} ({len(skipped)} other JSON file(s)): "
                         "a package result holds output.package (worker) or package (test server)")
    golds = load_golds(golds_dir) if golds_dir is not None else []
    documents: list[DocumentComparison] = []
    for path, data in found:
        names = result_names(data, path)
        document = names[0] if names else path.stem
        gold, how = match_golds(names, golds) if golds_dir is not None else (None, "no --golds given")
        documents.append(compare_package(data, gold, document=document, source=str(path), gold_note=how))
    run_notes: list[Note] = []
    if skipped:
        shown = "; ".join(skipped[:_SKIPPED_NAMED]) + (f"; and {len(skipped) - _SKIPPED_NAMED} more"
                                                       if len(skipped) > _SKIPPED_NAMED else "")
        run_notes.append(Note("(run)", "", "files skipped", f"{len(skipped)} JSON file(s) are no package result: "
                              f"{shown}"))
    if golds_dir is not None:
        matched = {d.golds for d in documents if d.golds}
        for gold in golds:
            if gold.where not in matched and gold.parts:
                run_notes.append(Note("(run)", "", "package gold without a result",
                                      f"{gold.where}: no package result matched it"))
    minimum = minimum_values()
    summary = summarize(documents, minimum=minimum)
    write_workbook(out, documents, summary, minimum=minimum, run_notes=run_notes)
    report = {**report_dict(documents, summary, minimum=minimum), "run_notes": [vars(n) for n in run_notes]}
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                        encoding="utf-8")
    return documents, summary, run_notes


# --------------------------------------------------------------------------
# The workbook
# --------------------------------------------------------------------------


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    if isinstance(value, (bool, int, float, str)):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _fill(cell: Any, colour: str) -> None:
    from openpyxl.styles import PatternFill

    cell.fill = PatternFill("solid", fgColor=colour)


def _style(sheet: Any, widths: list[int], percent_columns: tuple[int, ...] = (), wrap: tuple[int, ...] = ()) -> None:
    from openpyxl.styles import Alignment
    from openpyxl.utils import get_column_letter

    from testing.comparison import _style_header

    _style_header(sheet)
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    for cells in sheet.iter_rows(min_row=2):
        for cell in cells:
            if cell.column in percent_columns and isinstance(cell.value, float):
                cell.number_format = "0.0%"
            cell.alignment = Alignment(vertical="top", wrap_text=cell.column in wrap)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions


SUMMARY_HEADER = ["Line", "Documents", "Parts compared", "Parts agreement only", "Parts not compared",
                  "Reviewed values", "Base values scored", "Base right", "Base accuracy", "Adapter values scored",
                  "Adapter right", "Adapter accuracy", "Base invented", "Adapter invented",
                  "Fields compared for agreement", "Agree", "Agreement", "Only base right", "Only adapter right",
                  "Sign test p", "Adapter accuracy, whole part", "Winner (accuracy)", "Recommendation", "Why"]
PARTS_HEADER = ["Document", "Part", "Line", "Pages", "Schema", "Status", "Reviewed gold", "Base model",
                "Base error", "Adapter error", "Base flags", "Adapter flags", "Reviewed values", "Base accuracy",
                "Adapter accuracy", "Agreement", "Base invented", "Adapter invented", "Adapter accuracy, whole part",
                "Result file"]
FIELDS_HEADER = ["Document", "Part", "Line", "Scope", "Field", "Reviewed", "Base", "Base verdict", "Adapter",
                 "Adapter verdict", "Agreement"]
NOTES_HEADER = ["Document", "Part", "What", "Why"]


def write_workbook(path: Path, documents: list[DocumentComparison], summary: list[LineSummary], *,
                   minimum: int, run_notes: Sequence[Note] = ()) -> Path:
    """``path``: Summary, Parts, Fields and Notes sheets."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    book = Workbook()
    sheet = book.active
    sheet.title = "Summary"
    sheet.append(SUMMARY_HEADER)
    for s in summary:
        t = s.tally
        sheet.append([s.line, s.documents, s.parts_compared, s.parts_agreement_only, s.parts_not_compared,
                      t.reviewed_values, t.base_scored, t.base["right"], t.base_accuracy, t.adapter_scored,
                      t.adapter["right"], t.adapter_accuracy, t.base["invented"], t.adapter["invented"],
                      t.agreement_of, t.agree, t.agreement_rate, t.base_only_right, t.adapter_only_right,
                      s.p_value if s.p_value is not None else "", t.adapter_whole_accuracy, s.winner,
                      s.recommendation, s.why])
        if s.recommendation in RECOMMENDATION_FILLS:
            _fill(sheet.cell(sheet.max_row, SUMMARY_HEADER.index("Recommendation") + 1),
                  RECOMMENDATION_FILLS[s.recommendation])
        if s.line == "ALL PARTS":
            for cell in sheet[sheet.max_row]:
                cell.font = Font(bold=True)
    _style(sheet, [22, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 12, 8, 10, 10, 10, 10, 12, 12, 24, 80],
           percent_columns=(9, 12, 17, 21), wrap=(24,))
    sheet.auto_filter.ref = None
    sheet.append([])
    for text in (
        f"Compared: the line-item tables the merged JSON keeps per part ({', '.join(compared_tables())}); the "
        "base's own whole part answer is not saved in a result. Adapter accuracy, whole part: the adapter's "
        "whole part answer against the part gold (the gate's per-read number).",
        "Right / wrong / missing / invented as the quality gate classes a value; accuracy = right / values scored.",
        f"A line is judged only with {minimum} values scored per model or more (the gate's WORST_LINE_MIN_VALUES); "
        "then a two-sided sign test over the values only one model got right decides (clear when p < 0.05).",
        "Without reviewed golds only agreement is reported: whether the two models wrote the same value.",
        "This workbook holds real policy values: it stays on this machine.",
    ):
        sheet.append([text])
        sheet[sheet.max_row][0].font = Font(italic=True, color="595959")

    parts = book.create_sheet("Parts")
    parts.append(PARTS_HEADER)
    for doc in documents:
        for p in doc.parts:
            t = p.tally
            parts.append([doc.document, p.part_id, p.line, _cell(p.pages), p.schema_key, p.status,
                          "yes" if p.reviewed else "no", p.base_model, _cell(p.base_error), _cell(p.adapter_error),
                          _cell(p.base_flags), _cell(p.adapter_flags), t.reviewed_values,
                          _blank(t.base_accuracy), _blank(t.adapter_accuracy),
                          _blank(t.agreement_rate), t.base["invented"], t.adapter["invented"],
                          _blank(t.adapter_whole_accuracy), doc.source])
            for column in ("Base error", "Adapter error"):
                if parts.cell(parts.max_row, PARTS_HEADER.index(column) + 1).value:
                    _fill(parts.cell(parts.max_row, PARTS_HEADER.index(column) + 1), FILLS["wrong"])
    _style(parts, [28, 9, 16, 14, 16, 30, 9, 10, 36, 36, 36, 36, 10, 10, 10, 10, 9, 9, 12, 40],
           percent_columns=(14, 15, 16, 19), wrap=(9, 10, 11, 12))

    fields = book.create_sheet("Fields")
    fields.append(FIELDS_HEADER)
    verdict_columns = (FIELDS_HEADER.index("Base verdict") + 1, FIELDS_HEADER.index("Adapter verdict") + 1)
    agreement_column = FIELDS_HEADER.index("Agreement") + 1
    for doc in documents:
        for f in doc.fields:
            fields.append([f.document, f.part_id, f.line, f.scope, f.field, _cell(f.reviewed),
                           _cell(f.base) if f.scope != "adapter only" else "(not saved)", f.base_verdict,
                           _cell(f.adapter) if f.scope != SCOPE_COMMON else "(not read)", f.adapter_verdict,
                           f.agreement])
            row = fields.max_row
            for column in verdict_columns:
                if fields.cell(row, column).value in FILLS:
                    _fill(fields.cell(row, column), FILLS[fields.cell(row, column).value])
            if f.agreement == "differ":
                for column in (agreement_column, FIELDS_HEADER.index("Base") + 1, FIELDS_HEADER.index("Adapter") + 1):
                    _fill(fields.cell(row, column), DIFFER_FILL)
    _style(fields, [28, 9, 14, 20, 70, 28, 28, 11, 28, 11, 10], wrap=(5, 6, 7, 9))

    notes = book.create_sheet("Notes")
    notes.append(NOTES_HEADER)
    for n in [*(n for doc in documents for n in doc.notes), *run_notes]:
        notes.append([n.document, n.part, n.what, n.why])
    _style(notes, [28, 9, 30, 120], wrap=(4,))

    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def _blank(value: float | None) -> Any:
    return value if value is not None else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Base model vs adapter on package part reads (part model 'both'), as an Excel workbook, "
                    "against reviewed golds where they exist. The workbook and its JSON hold real policy data and "
                    "are written locally only - never uploaded.")
    parser.add_argument("--results", type=Path, nargs="+", required=True,
                        help="saved package result JSONs, as the Azure worker or the test server write them: "
                             "folders (searched for *.json) or files")
    parser.add_argument("--golds", type=Path,
                        help="reviewed golds (optional): bundle folders (golden.json, golden.part.<line>.json, "
                             "parts.json) or the delivery layout (<name>.gold.json, <name>.part.<line>.gold.json, "
                             "<name>.parts.json), matched to results by document name / source id")
    parser.add_argument("--out", type=Path, required=True,
                        help="the workbook to write (.xlsx), on this machine; a JSON of the same numbers is "
                             "written beside it")
    args = parser.parse_args(argv)
    if args.out.suffix.lower() != ".xlsx":
        parser.error(f"--out {args.out}: the workbook is an .xlsx file")
    if args.golds is not None and not args.golds.is_dir():
        parser.error(f"--golds {args.golds}: no such folder")
    # A laptop tool (real data stays local), but a long folder of results run on the pod survives a dropped
    # connection there like every other entry point; off the pod this does nothing.
    from orchestration.detach import detach_script_if_needed

    if detach_script_if_needed(__file__, argv, "package-part-models"):
        return 0
    documents, summary, _notes = run(args.results, args.golds, args.out)
    print(f"{len(documents)} package result(s) compared; written {args.out} and {args.out.with_suffix('.json')}")
    for s in summary:
        print(f"  {s.line}: {s.recommendation} - {s.why}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
