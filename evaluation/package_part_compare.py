"""Base model vs adapter on a package's part reads, field by field, against reviewed values where they exist.

Test only (Documentation/LOB_DETECTION_AND_PACKAGE_READ.md, A7 and section 11). Under part model ``both``
(``FIDEON_PACKAGE_PART_MODEL``, the default) a package result carries the base model's merged JSON as its
output and the adapter's answer per part in ``package.comparison``. This module lines the two up per part,
scores each against the part's reviewed gold the way the quality gate scores a read, and says per line which
model reads the parts better - or that the numbers cannot tell yet.

**What can be compared from a saved result.** The adapter's per-part answer is saved whole; the base's is not:
only the merged JSON is. The base's part read is recovered from it where the merge keeps it apart - the
line-item tables whose rows the merge tags with their part (:func:`compared_tables`: ``coverages``,
``locations``, ``buildings``, ``vehicles``, ``drivers``, ``watercraft``, ``scheduled_items``,
``rating_exposures``, ``participating_insurers``), each row with ``part`` equal to the part's ``part_id``. So:

* **compared** - those tables, all three sides (base, adapter, reviewed) restricted to them. Base vs adapter
  numbers and the recommendation come from these alone, the same fields on both sides.
* **adapter only** - the rest of the adapter's part answer (its copy of the common sections, the untagged
  tables, forms, premium items), scored against the part gold so the adapter's whole-part accuracy is the
  gate's per-read number; the base's value there is not saved separately (the merge mixes reads).
* **compared (whole part)** - a part of a line whose schema is not the common model is not merged: its base
  answer is delivered whole in ``package.unmerged_parts`` and compared whole.
* **common read (base only)** - the common read uses the base model under part model ``both`` (G20); its values
  are taken from the merged JSON without the part-tagged rows, so a value a part filled where the common read
  had none counts as the common read's (the merge notes, copied to the Notes, say which).

**Scoring is the gate's.** Each side goes through ``evaluation.run_eval._scored_view`` (system fields out,
narrowed to the line's schema, ids compared by what they name), forms written two ways aligned as the gate
aligns them, and ``score_fields(*core_for_scoring(...), skip_lists=False)``
(``evaluation.metrics.field_accuracy.score_as_gate``); a value that fails is classed as the gate's error
tally classes it (``training.vit_gate.classify_error``): ``missing`` (nothing written), ``invented`` (a value
where the reviewed gold has none and holds it nowhere else), else ``wrong``. Accuracy is right / values scored,
the gate's field match.

**Joining the two models' fields.** Each model's rows are paired with the reviewed rows by the gate's own
pairing; a field is then named by the reviewed row it paired with (its content), so the base's and the
adapter's value of one reviewed value meet on one line of the report. A row neither paired with a reviewed row
is named by its own content (``not reviewed``). Without a gold the base's rows are paired with the adapter's
directly and only agreement is reported.

**Recommendation per line.** Below :data:`evaluation.run_eval.WORST_LINE_MIN_VALUES` values scored for each
model on the line (the gate's own floor before it judges a line), "not enough reviewed values". At or above
it, a two-sided sign test over the fields on which exactly one model is right (a value one model invented where
the other rightly wrote nothing counts for the other): a difference that chance alone would give less than one
time in twenty (:data:`SIGNIFICANCE`) is "adapter better" / "base better", anything else "no clear difference".
The accuracy gap alone is the "winner" column, shown whether or not it is clear.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The part id the common read is reported under.
COMMON_READ = "common"
#: A sign-test p-value below this is a clear difference.
SIGNIFICANCE = 0.05

VERDICTS = ("right", "wrong", "missing", "invented")

SCOPE_COMPARED = "compared"
SCOPE_WHOLE = "compared (whole part)"
SCOPE_ADAPTER_ONLY = "adapter only"
SCOPE_COMMON = "common read (base only)"

REC_ADAPTER = "adapter better"
REC_BASE = "base better"
REC_NONE = "no clear difference"
REC_THIN = "not enough reviewed values"

#: Names too generic to match a result to a gold (every bundle's PDF is document.pdf).
_GENERIC_NAMES = frozenset({"", "document", "result", "golden", "gold", "output"})
_NAME_SUFFIXES = (".pdf", ".json")
#: A row's label in a field name, at most this long.
_LABEL_CHARS = 48


def minimum_values() -> int:
    """Values each model must have scored on a line before it is judged: the gate's own floor."""
    from evaluation.run_eval import WORST_LINE_MIN_VALUES

    return WORST_LINE_MIN_VALUES


# --------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------


@dataclass
class PackageGolds:
    """A package document's reviewed values: the common gold, one gold per part, the page map."""

    name: str
    common: dict[str, Any] | None
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)
    parts_map: dict[str, Any] | None = None
    where: str = ""
    keys: tuple[str, ...] = ()


@dataclass
class FieldRow:
    document: str
    part_id: str
    line: str
    scope: str
    field: str
    base: Any
    adapter: Any
    reviewed: Any
    base_verdict: str = ""
    adapter_verdict: str = ""
    agreement: str = ""


@dataclass
class Tally:
    """The counts behind a part's, a line's or the whole run's numbers."""

    base: Counter = field(default_factory=Counter)          # verdicts on the compared fields
    adapter: Counter = field(default_factory=Counter)
    adapter_whole: Counter = field(default_factory=Counter)  # the adapter's whole part answer (gate per read)
    reviewed_values: int = 0
    agree: int = 0
    agreement_of: int = 0
    base_only_right: int = 0
    adapter_only_right: int = 0

    def add(self, other: Tally) -> None:
        self.base.update(other.base)
        self.adapter.update(other.adapter)
        self.adapter_whole.update(other.adapter_whole)
        for name in ("reviewed_values", "agree", "agreement_of", "base_only_right", "adapter_only_right"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    @property
    def base_scored(self) -> int:
        return sum(self.base.values())

    @property
    def adapter_scored(self) -> int:
        return sum(self.adapter.values())

    @property
    def base_accuracy(self) -> float | None:
        return _ratio(self.base["right"], self.base_scored)

    @property
    def adapter_accuracy(self) -> float | None:
        return _ratio(self.adapter["right"], self.adapter_scored)

    @property
    def adapter_whole_accuracy(self) -> float | None:
        return _ratio(self.adapter_whole["right"], sum(self.adapter_whole.values()))

    @property
    def agreement_rate(self) -> float | None:
        return _ratio(self.agree, self.agreement_of)

    def as_dict(self) -> dict[str, Any]:
        return {"reviewed_values": self.reviewed_values,
                "base": {v: self.base[v] for v in VERDICTS}, "base_scored": self.base_scored,
                "base_accuracy": self.base_accuracy,
                "adapter": {v: self.adapter[v] for v in VERDICTS}, "adapter_scored": self.adapter_scored,
                "adapter_accuracy": self.adapter_accuracy,
                "adapter_whole_part": {v: self.adapter_whole[v] for v in VERDICTS},
                "adapter_whole_part_accuracy": self.adapter_whole_accuracy,
                "agree": self.agree, "agreement_of": self.agreement_of, "agreement_rate": self.agreement_rate,
                "base_only_right": self.base_only_right, "adapter_only_right": self.adapter_only_right}


@dataclass
class PartRow:
    """One read of a package document: the common read or one part."""

    document: str
    part_id: str
    line: str
    pages: list[int]
    schema_key: str
    status: str
    reviewed: bool = False
    base_model: str = ""
    base_error: str | None = None
    adapter_error: str | None = None
    base_flags: list[str] = field(default_factory=list)
    adapter_flags: list[str] = field(default_factory=list)
    tally: Tally = field(default_factory=Tally)

    @property
    def compared(self) -> bool:
        return self.status in (SCOPE_COMPARED, SCOPE_WHOLE, "agreement only")


@dataclass
class Note:
    document: str
    part: str
    what: str
    why: str


@dataclass
class DocumentComparison:
    document: str
    source: str
    golds: str | None
    parts: list[PartRow] = field(default_factory=list)
    fields: list[FieldRow] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)


@dataclass
class LineSummary:
    line: str
    documents: int
    parts_compared: int
    parts_agreement_only: int
    parts_not_compared: int
    tally: Tally
    winner: str
    recommendation: str
    why: str
    p_value: float | None

    def as_dict(self) -> dict[str, Any]:
        return {"line": self.line, "documents": self.documents, "parts_compared": self.parts_compared,
                "parts_agreement_only": self.parts_agreement_only, "parts_not_compared": self.parts_not_compared,
                **self.tally.as_dict(), "winner": self.winner, "recommendation": self.recommendation,
                "why": self.why, "p_value": self.p_value}


# --------------------------------------------------------------------------
# Reading a saved result
# --------------------------------------------------------------------------


def package_output(data: Any) -> dict[str, Any] | None:
    """The package output inside a saved result, or None for a result that is no package read: the test
    server writes it at the top level (``testing/extract_server.py``), the Azure worker under ``output``."""
    if not isinstance(data, dict):
        return None
    for candidate in (data, data.get("output")):
        if isinstance(candidate, dict) and isinstance(candidate.get("package"), dict) and isinstance(
                candidate.get("extraction"), dict):
            return candidate
    return None


def result_names(data: dict[str, Any], path: Path | None = None) -> list[str]:
    """The names a result can be matched to its gold by, best first: the document the test server names, the
    file name the extraction records, the job id, the result file (or its folder for ``result.json``)."""
    from common.canonical import values_view

    output = package_output(data) or {}
    document = (output.get("extraction") or {}).get("document") or {}
    names = [data.get("document"), values_view(document.get("source_file_name")) if isinstance(document, dict)
             else None, data.get("source_id"), data.get("job_id"), data.get("job")]
    if path is not None:
        names.append(path.parent.name if path.stem == "result" else path.stem)
    return _unique_names(names)


# --------------------------------------------------------------------------
# Reviewed golds
# --------------------------------------------------------------------------


def load_golds(root: Path) -> list[PackageGolds]:
    """Every gold under ``root``: bundle folders (``golden.json``, ``golden.part.<line>.json``, ``parts.json``,
    ``metadata.json`` - import_prepared's layout) and the delivery layout (``<name>.gold.json``,
    ``<name>.part.<line>.gold.json``, ``<name>.parts.json``; spec section 5)."""
    found: list[PackageGolds] = []
    folders = sorted({path.parent for path in root.rglob("golden.json")} | (
        {root} if (root / "golden.json").exists() else set()))
    for folder in folders:
        metadata = _read_json(folder / "metadata.json") if (folder / "metadata.json").exists() else {}
        common = _read_json(folder / "golden.json")
        parts = {_line(p.name[len("golden.part."):-len(".json")]): _read_json(p)
                 for p in sorted(folder.glob("golden.part.*.json"))}
        parts_map = _read_json(folder / "parts.json") if (folder / "parts.json").exists() else None
        metadata = metadata if isinstance(metadata, dict) else {}
        names = [folder.name, *(metadata.get(k) for k in ("source_id", "source_file_name", "name", "document"))]
        found.append(PackageGolds(name=folder.name, common=common, parts=parts, parts_map=parts_map,
                                  where=str(folder), keys=tuple(_unique_names([*names, _gold_file_name(common)]))))
    for path in sorted(root.rglob("*.gold.json")):
        if ".part." in path.name:
            continue
        name = path.name[:-len(".gold.json")]
        parts = {}
        for part in sorted(path.parent.glob(f"{_glob_escape(name)}.part.*.gold.json")):
            parts[_line(part.name[len(name) + len(".part."):-len(".gold.json")])] = _read_json(part)
        map_path = path.parent / f"{name}.parts.json"
        common = _read_json(path)
        found.append(PackageGolds(name=name, common=common, parts=parts,
                                  parts_map=_read_json(map_path) if map_path.exists() else None, where=str(path),
                                  keys=tuple(_unique_names([name, _gold_file_name(common)]))))
    return found


def match_golds(names: Sequence[str], golds: Sequence[PackageGolds]) -> tuple[PackageGolds | None, str]:
    """The one gold whose names meet the result's, and how it was found (or why none was)."""
    index: dict[str, list[PackageGolds]] = {}
    for gold in golds:
        for key in gold.keys:
            index.setdefault(key, []).append(gold)
    ambiguous: list[str] = []
    for name in _unique_names(names):
        hits = list({id(g): g for g in index.get(name, [])}.values())
        if len(hits) == 1:
            return hits[0], f"matched by name {name!r}"
        if len(hits) > 1:
            ambiguous.append(f"{name!r} names {len(hits)} golds ({', '.join(g.where for g in hits[:3])})")
    if ambiguous:
        return None, "no single gold: " + "; ".join(ambiguous)
    return None, f"no gold named {', '.join(repr(n) for n in _unique_names(names)) or '(the result names none)'}"


# --------------------------------------------------------------------------
# One document
# --------------------------------------------------------------------------


def compared_tables() -> tuple[str, ...]:
    """The tables the base's part read can be recovered from in the merged JSON: top-level tables whose rows
    the merge tags with their part, less the whole-policy tables a part only adds missing rows to."""
    from serving.package.package_merge import COMMON_TABLES, part_tables

    return tuple(sorted(t for t in part_tables() if "." not in t and t not in COMMON_TABLES))


def compare_package(data: dict[str, Any], golds: PackageGolds | None, *, document: str,
                    source: str = "", gold_note: str = "") -> DocumentComparison:
    """One saved package result (and its reviewed golds, when there are any) compared part by part."""
    from serving.package.package_reads import FLAG_NO_ADAPTER_TO_COMPARE

    output = package_output(data)
    if output is None:
        raise ValueError(f"{document}: not a package result (no package and extraction in it)")
    package = output["package"]
    merged = output["extraction"]
    out = DocumentComparison(document=document, source=source, golds=golds.where if golds else None)
    note = lambda part, what, why: out.notes.append(Note(document, part, what, why))  # noqa: E731

    comparison = {entry.get("line"): entry for entry in package.get("comparison") or [] if isinstance(entry, dict)}
    unmerged = {entry.get("line"): entry for entry in package.get("unmerged_parts") or []
                if isinstance(entry, dict)}
    flags = set(package.get("flags") or []) | set(output.get("review_flags") or [])
    if FLAG_NO_ADAPTER_TO_COMPARE in flags:
        note("", "no adapter answers", f"{FLAG_NO_ADAPTER_TO_COMPARE}: part model 'both' with no release adapter - "
             "the base read alone; nothing to compare")
    elif not comparison:
        note("", "no adapter answers", "package.comparison is empty: the read was not made under part model 'both' "
             "(FIDEON_PACKAGE_PART_MODEL base or adapter)")
    for text in package.get("notes") or []:
        if isinstance(text, str) and text.startswith("merge:"):
            note("", "merge note", text)
    if golds is None:
        note("", "no reviewed gold", (gold_note + ": " if gold_note else "") + "agreement only")
    elif not golds.parts:
        note("", "gold is no package", f"{golds.where} has no part golds (golden.part.<line>.json): the reviewer "
             "labelled one line, the read found a package - parts compared for agreement only")

    rows = [row for row in package.get("parts") or [] if isinstance(row, dict)]
    read_lines = [row.get("line") for row in rows if row.get("line")]
    if golds is not None:
        for line in sorted(set(golds.parts) - set(read_lines)):
            note(line, "reviewed part not read", f"the gold has a {line} part; the read found no such part")
    part_ids = {p.get("lob"): p.get("part_id") for p in merged.get("lob_parts") or [] if isinstance(p, dict)}
    for row in rows:
        line = row.get("line")
        if line is None:
            _common_read(out, row, merged, golds, set(part_ids.values()) - {None}, note)
        else:
            _part_read(out, row, merged, comparison.get(line), unmerged.get(line), golds,
                       row.get("part_id") or part_ids.get(line) or str(line), note)
    return out


def _part_read(out: DocumentComparison, row: dict[str, Any], merged: dict[str, Any], compare: dict[str, Any] | None,
               unmerged: dict[str, Any] | None, golds: PackageGolds | None, part_id: str, note: Any) -> None:
    from serving.package.types import FLAG_PART_FAILED

    line = str(row["line"])
    part = PartRow(document=out.document, part_id=part_id, line=line, pages=list(row.get("pages") or []),
                   schema_key=str(row.get("schema_key") or ""), status="", base_model=str(row.get("model") or ""),
                   base_error=row.get("error"), base_flags=list(row.get("flags") or []),
                   adapter_error=(compare or {}).get("error"), adapter_flags=list((compare or {}).get("flags") or []))
    out.parts.append(part)
    if row.get("error") or FLAG_PART_FAILED in part.base_flags:
        part.status = "not compared: base read failed"
        note(part_id, "base read failed", f"the {line} part's base read failed ({row.get('error')}): not compared")
        return
    if compare is None:
        part.status = "not compared: no adapter answer"
        note(part_id, "no adapter answer", f"the {line} part has no entry in package.comparison")
        return
    if compare.get("extraction") is None:
        part.status = "not compared: adapter read failed"
        note(part_id, "adapter read failed", f"the {line} part's adapter read failed ({compare.get('error')}): "
             "not compared")
        return
    adapter = compare["extraction"]
    if unmerged is not None:
        base, tables, scope = unmerged.get("extraction") or {}, None, SCOPE_WHOLE
        note(part_id, "unmerged part", f"the {line} schema is not the common model, so the merge did not merge "
             "this part; its base answer (package.unmerged_parts) is compared whole")
    else:
        tables, scope = compared_tables(), SCOPE_COMPARED
        base = _base_part_view(merged, part_id, tables)
    gold = golds.parts.get(line) if golds is not None else None
    if golds is not None and golds.parts and gold is None:
        note(part_id, "no reviewed part gold", f"the gold has no golden.part.{line}.json: agreement only")
    part.reviewed = gold is not None
    part.status = scope if gold is not None else "agreement only"
    fields, tally = compare_reads(base, adapter, gold, line, tables)
    for f in fields:
        out.fields.append(FieldRow(out.document, part_id, line, scope, **f))
    if gold is not None:
        if tables is None:
            tally.adapter_whole.update(tally.adapter)
        else:
            whole = _scored(*(_view(d, line) for d in (gold, adapter)), line, mark=True)
            for _join, display, result, verdict in whole:
                tally.adapter_whole[verdict] += 1
                if _top(result.field_path) not in tables:
                    out.fields.append(FieldRow(out.document, part_id, line, SCOPE_ADAPTER_ONLY, display, None,
                                               result.got, result.expected, "", verdict, ""))
    part.tally = tally


def _common_read(out: DocumentComparison, row: dict[str, Any], merged: dict[str, Any], golds: PackageGolds | None,
                 part_ids: set[str], note: Any) -> None:
    from data_pipeline.dataset_builder.package_rows import PACKAGE_LINE
    from serving.package.package_merge import part_tables

    part = PartRow(document=out.document, part_id=COMMON_READ, line="common read",
                   pages=list(row.get("pages") or []), schema_key=str(row.get("schema_key") or ""), status="",
                   base_model=str(row.get("model") or ""), base_error=row.get("error"),
                   base_flags=list(row.get("flags") or []))
    out.parts.append(part)
    if row.get("error"):
        part.status = "not compared: common read failed"
        note(COMMON_READ, "common read failed", f"the common read failed ({row.get('error')})")
        return
    if golds is None or golds.common is None:
        part.status = "base only: no reviewed common gold"
        return
    tagged = {t for t in part_tables() if "." not in t}
    view = {key: ([r for r in value if not (isinstance(r, dict) and r.get("part") in part_ids)]
                  if key in tagged and isinstance(value, list) else value) for key, value in merged.items()}
    part.reviewed = True
    part.status = SCOPE_COMMON
    for _join, display, result, verdict in _scored(_view(golds.common, PACKAGE_LINE), _view(view, PACKAGE_LINE),
                                                   PACKAGE_LINE, mark=True):
        part.tally.base[verdict] += 1
        part.tally.reviewed_values += not _empty(result.expected)
        out.fields.append(FieldRow(out.document, COMMON_READ, "common read", SCOPE_COMMON, display, result.got,
                                   None, result.expected, verdict, "", ""))
    note(COMMON_READ, "common read from the merged JSON", "its values are the merged JSON's without the part-tagged "
         "rows: a value a part filled where the common read had none, and untagged rows a part added, count as "
         "the common read's (merge notes above)")


def _base_part_view(merged: dict[str, Any], part_id: str, tables: Sequence[str]) -> dict[str, Any]:
    """The base's part read as the merged JSON keeps it: each compared table's rows tagged with the part."""
    from common.canonical import values_view

    return {table: [_without_part(r) for r in merged.get(table) or []
                    if isinstance(r, dict) and values_view(r.get("part")) == part_id] for table in tables}


# --------------------------------------------------------------------------
# Two reads of one part
# --------------------------------------------------------------------------


def compare_reads(base: dict[str, Any], adapter: dict[str, Any], gold: dict[str, Any] | None, line: str,
                  tables: Sequence[str] | None) -> tuple[list[dict[str, Any]], Tally]:
    """Field rows (as :class:`FieldRow` keywords, less document/part/scope) and the counts for one part:
    against ``gold`` when given, else base vs adapter only. ``tables``: the tables compared (None: whole)."""
    from evaluation.metrics.field_accuracy import values_agree

    if tables is not None:
        base, adapter = _scoped(base, tables), _scoped(adapter, tables)
        gold = _scoped(gold, tables) if gold is not None else None
    b_view, a_view = _view(base, line), _view(adapter, line)
    tally = Tally()
    rows: list[dict[str, Any]] = []
    if gold is None:
        for _join, display, result, _verdict in _scored(b_view, a_view, line, mark=False):
            if _empty(result.expected) and _empty(result.got):
                continue
            tally.agreement_of += 1
            tally.agree += result.correct
            rows.append({"field": display, "base": result.expected, "adapter": result.got, "reviewed": None,
                         "agreement": "agree" if result.correct else "differ"})
        return _unique_displays(rows), tally

    g_view = _view(gold, line)
    joined: dict[str, dict[str, Any]] = {}
    for side, view in (("base", b_view), ("adapter", a_view)):
        for join, display, result, verdict in _scored(g_view, view, line, mark=True):
            slot = joined.setdefault(join, {"display": display})
            while side in slot:   # never two values of one side on one line
                join += "'"
                slot = joined.setdefault(join, {"display": display})
            slot[side] = (result, verdict)
    for slot in joined.values():
        b, a = slot.get("base"), slot.get("adapter")
        result = (b or a)[0]
        reviewed = result.expected
        bv, av = (b[0].got if b else None), (a[0].got if a else None)
        if _empty(bv) and _empty(av):
            agreement = ""
        else:
            agreement = "agree" if not _empty(bv) and not _empty(av) and values_agree(
                bv, av, result.field_path) else "differ"
            tally.agreement_of += 1
            tally.agree += agreement == "agree"
        if b:
            tally.base[b[1]] += 1
        if a:
            tally.adapter[a[1]] += 1
        tally.reviewed_values += not _empty(reviewed)
        # A side with no result here wrote nothing where the gold holds nothing: not wrong.
        ok_b = b[1] == "right" if b else _empty(reviewed)
        ok_a = a[1] == "right" if a else _empty(reviewed)
        tally.base_only_right += ok_b and not ok_a
        tally.adapter_only_right += ok_a and not ok_b
        rows.append({"field": slot["display"], "base": bv, "adapter": av, "reviewed": reviewed,
                     "base_verdict": b[1] if b else "", "adapter_verdict": a[1] if a else "",
                     "agreement": agreement})
    return _unique_displays(rows), tally


def _view(doc: Any, line: str) -> Any:
    """``doc`` as the gate scores a read of ``line`` (``run_eval._scored_view``)."""
    from common.lob import schema_line
    from evaluation.run_eval import _scored_view

    common_model = _is_common_model(line)
    return _scored_view(doc or {}, ("policy", None, line), schema_line(line) if common_model else None, common_model)


def _scored(expected: Any, got: Any, line: str, *, mark: bool) -> list[tuple[str, str, Any, str]]:
    """``(join key, display name, FieldResult, verdict)`` per value the gate scores (``score_as_gate``: forms
    written two ways aligned, then ``score_fields`` over ``core_for_scoring`` for a common-model line, plain
    ``score_fields`` otherwise). ``mark``: name a row no expected row paired with ``not reviewed``."""
    from common.lob import schema_line

    common_model = _is_common_model(line)
    return scored_fields(expected, got, common_model=common_model, line=schema_line(line) if common_model else None,
                         mark=mark)


def scored_fields(expected: Any, got: Any, *, common_model: bool, line: Any,
                  mark: bool) -> list[tuple[str, str, Any, str]]:
    """:func:`_scored` for two scored views (``run_eval._scored_view``) of any document: each value's join key,
    display name, ``FieldResult`` and verdict, the results exactly the gate's (``score_as_gate``). Before, the
    edition alignment the gate makes was skipped here, so a form whose label held its edition in the number
    scored as a missed row and an invented one. Shared with ``testing.comparison``."""
    from evaluation.metrics.field_accuracy import score_as_gate

    all_expected, got_aligned, report = score_as_gate(expected, got, common_model=common_model, line=line)
    names = _row_names(all_expected, got_aligned, mark) if common_model else {}
    out = []
    for result in report.results:
        join, display = _translate(result.field_path, names)
        out.append((join, display, result, verdict(result, all_expected)))
    return out


def verdict(result: Any, all_expected: Any) -> str:
    """``right`` / ``wrong`` / ``missing`` / ``invented``, as the gate's error tally classes a value
    (``evaluation.validation_generation.error_tallies``)."""
    from training.vit_gate import classify_error

    if result.correct:
        return "right"
    kind = classify_error(result.expected, result.got, all_expected=all_expected)
    return {"omission": "missing", "invented": "invented"}.get(kind, "wrong")


def _row_names(expected: Any, got: Any, mark: bool) -> dict[str, tuple[str, str]]:
    """Each row's index path in the aligned pair -> ``(join key, display name)``. A row the expected side holds
    is named by that row's content, so two answers paired with one expected row meet on one name."""
    out: dict[str, tuple[str, str]] = {}

    def walk(left: Any, right: Any, index_path: str, join_path: str, display_path: str) -> None:
        if isinstance(left, dict) or isinstance(right, dict):
            left = left if isinstance(left, dict) else {}
            right = right if isinstance(right, dict) else {}
            for key in dict.fromkeys([*left, *right]):
                walk(left.get(key), right.get(key), _dot(index_path, key), _dot(join_path, key),
                     _dot(display_path, key))
            return
        if not (_is_rows(left) or _is_rows(right)):
            return
        lefts = left if isinstance(left, list) else []
        rights = right if isinstance(right, list) else []
        seen: Counter = Counter()
        for i in range(max(len(lefts), len(rights))):
            mine = lefts[i] if i < len(lefts) else None
            theirs = rights[i] if i < len(rights) else None
            expected_row = isinstance(mine, dict) and bool(mine)
            row = mine if expected_row else theirs
            identity = ("e" if expected_row else "g") + _content_hash(row)
            seen[identity] += 1
            label = _row_label(row) + ("" if expected_row or not mark else "; not reviewed")
            key = f"{identity}#{seen[identity]}" if seen[identity] > 1 else identity
            name_join, name_display = f"{join_path}[{key}]", f"{display_path}[{label}]"
            out[f"{index_path}[{i}]"] = (name_join, name_display)
            walk(mine, theirs, f"{index_path}[{i}]", name_join, name_display)

    walk(expected, got, "", "", "")
    return out


def _translate(path: str, names: Mapping[str, tuple[str, str]]) -> tuple[str, str]:
    """A score_fields path with its row indexes replaced by the rows' names (the longest named prefix)."""
    for end in sorted((m.end() for m in re.finditer(r"\]", path)), reverse=True):
        if path[:end] in names:
            join, display = names[path[:end]]
            return join + path[end:], display + path[end:]
    return path, path


def _row_label(row: Any) -> str:
    """What a row is called in a field name: its first identifier (``coverage_code=GL_EACH_OCC``), else its
    first value."""
    from contracts.rows import ROW_IDENTIFIERS

    if not isinstance(row, dict):
        return "row"
    scalars = [(k, v) for k, v in row.items() if not isinstance(v, (dict, list)) and not _empty(v)]
    chosen = next(((k, row[k]) for k in ROW_IDENTIFIERS if k in row and not isinstance(row[k], (dict, list))
                   and not _empty(row[k])), scalars[0] if scalars else None)
    if chosen is None:
        return "row without values"
    text = re.sub(r"[\[\]]", "", f"{chosen[0]}={chosen[1]}")
    return text if len(text) <= _LABEL_CHARS else text[:_LABEL_CHARS - 3] + "..."


def _content_hash(row: Any) -> str:
    """A row's content, order and alignment placeholders (empty rows) left out."""
    def canon(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: canon(v) for k, v in sorted(node.items())}
        if isinstance(node, list):
            items = [canon(x) for x in node if x != {}]
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, default=str))
        return node

    text = json.dumps(canon(row), sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def _unique_displays(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Two report lines with one name (two reviewed rows a label cannot tell apart) numbered ``(2)``..."""
    seen: Counter = Counter()
    for row in rows:
        seen[row["field"]] += 1
        if seen[row["field"]] > 1:
            row["field"] = f"{row['field']} ({seen[row['field']]})"
    return rows


# --------------------------------------------------------------------------
# Lines and the run
# --------------------------------------------------------------------------


def summarize(documents: Iterable[DocumentComparison], *, minimum: int | None = None) -> list[LineSummary]:
    """One summary per part line (alphabetical), then all parts together, then the common read."""
    minimum = minimum_values() if minimum is None else minimum
    by_line: dict[str, list[PartRow]] = {}
    common: list[PartRow] = []
    for doc in documents:
        for part in doc.parts:
            (common if part.part_id == COMMON_READ else by_line.setdefault(part.line, [])).append(part)
    out = [_line_summary(line, parts, minimum) for line, parts in sorted(by_line.items())]
    if by_line:
        out.append(_line_summary("ALL PARTS", [p for parts in by_line.values() for p in parts], minimum))
    if common:
        tally = Tally()
        for part in common:
            tally.add(part.tally)
        models = sorted({p.base_model for p in common if p.base_model})
        out.append(LineSummary(
            line="common read", documents=len({p.document for p in common}),
            parts_compared=sum(p.status == SCOPE_COMMON for p in common), parts_agreement_only=0,
            parts_not_compared=sum(p.status != SCOPE_COMMON for p in common), tally=tally, winner="",
            recommendation="n/a: read by one model",
            why=f"the common read is read once ({', '.join(models) or 'base'} model; G20), so there is nothing to "
                "compare - its accuracy is shown for reference", p_value=None))
    return out


def _line_summary(line: str, parts: Sequence[PartRow], minimum: int) -> LineSummary:
    tally = Tally()
    for part in parts:
        tally.add(part.tally)
    recommendation, why, p_value = recommend(tally, minimum)
    return LineSummary(
        line=line, documents=len({p.document for p in parts}),
        parts_compared=sum(p.compared and p.reviewed for p in parts),
        parts_agreement_only=sum(p.status == "agreement only" for p in parts),
        parts_not_compared=sum(not p.compared for p in parts), tally=tally, winner=winner(tally),
        recommendation=recommendation, why=why, p_value=p_value)


def winner(tally: Tally) -> str:
    """The model with the higher accuracy on the compared fields, whether or not the gap is clear."""
    a, b = tally.adapter_accuracy, tally.base_accuracy
    if a is None or b is None:
        return ""
    return "adapter" if a > b else "base" if b > a else "tie"


def recommend(tally: Tally, minimum: int) -> tuple[str, str, float | None]:
    """``(recommendation, why, sign-test p)`` for one line's counts (the module docstring says how)."""
    scored = min(tally.base_scored, tally.adapter_scored)
    if not scored:
        return REC_THIN, "no reviewed values: agreement only", None
    if scored < minimum:
        return REC_THIN, (f"{scored} value(s) scored per model; {minimum} needed before recommending (the gate's "
                          "WORST_LINE_MIN_VALUES)"), None
    base_wins, adapter_wins = tally.base_only_right, tally.adapter_only_right
    p_value = sign_test(base_wins, adapter_wins)
    counts = (f"where only one model was right (an invented value is wrong), the adapter was right on "
              f"{adapter_wins} and the base on {base_wins} (sign test p = {p_value:.3g}); accuracy adapter "
              f"{_pct(tally.adapter_accuracy)} vs base "
              f"{_pct(tally.base_accuracy)} over {tally.adapter_scored} / {tally.base_scored} values")
    if p_value < SIGNIFICANCE:
        return (REC_ADAPTER if adapter_wins > base_wins else REC_BASE), counts, p_value
    return REC_NONE, counts + f" - not a clear difference (p >= {SIGNIFICANCE})", p_value


def sign_test(first: int, second: int) -> float:
    """Two-sided exact sign test: how often chance alone splits ``first + second`` values this unevenly."""
    n = first + second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(first, second) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def report_dict(documents: Sequence[DocumentComparison], summary: Sequence[LineSummary], *,
                minimum: int) -> dict[str, Any]:
    """The comparison as JSON (written beside the workbook)."""
    return {
        "minimum_values": minimum, "significance": SIGNIFICANCE, "compared_tables": list(compared_tables()),
        "summary": [s.as_dict() for s in summary],
        "documents": [{
            "document": d.document, "result": d.source, "golds": d.golds,
            "parts": [{"part_id": p.part_id, "line": p.line, "pages": p.pages, "schema_key": p.schema_key,
                       "status": p.status, "reviewed": p.reviewed, "base_model": p.base_model,
                       "base_error": p.base_error, "adapter_error": p.adapter_error, "base_flags": p.base_flags,
                       "adapter_flags": p.adapter_flags, **p.tally.as_dict()} for p in d.parts],
            "fields": [vars(f) for f in d.fields],
            "notes": [vars(n) for n in d.notes],
        } for d in documents],
    }


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _is_common_model(line: str) -> bool:
    from common.schemas import SchemaError, is_common_model

    try:
        return is_common_model("policy", None, line)
    except SchemaError:
        return False


def _scoped(doc: dict[str, Any], tables: Sequence[str]) -> dict[str, Any]:
    """``doc``'s compared tables only, rows without their ``part`` (the merge's tag, compared by no side)."""
    return {t: [_without_part(r) if isinstance(r, dict) else r for r in doc[t]]
            for t in tables if isinstance(doc.get(t), list)}


def _without_part(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "part"}


def _top(path: str) -> str:
    match = re.match(r"[^.\[]+", path)
    return match.group(0) if match else path


def _dot(path: str, key: str) -> str:
    return f"{path}.{key}" if path else str(key)


def _is_rows(node: Any) -> bool:
    return isinstance(node, list) and any(isinstance(item, dict) for item in node)


def _empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def _pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "n/a"


def _line(name: str) -> str:
    """A part file's line as the repository names it (``cgl`` is ``gl``), as import_prepared reads it."""
    from data_pipeline.dataset_builder.package_rows import PackageError, package_line

    try:
        return package_line(name)
    except PackageError:
        return name.strip().lower()


def _norm_name(value: Any) -> str:
    text = Path(str(value).strip()).name.lower() if value not in (None, "") else ""
    for suffix in _NAME_SUFFIXES:
        if text.endswith(suffix):
            text = text[:-len(suffix)]
    return text


def _unique_names(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        if not isinstance(value, (str, int)):
            continue
        name = _norm_name(value)
        if name not in _GENERIC_NAMES and name not in out:
            out.append(name)
    return out


def _gold_file_name(gold: Any) -> Any:
    from common.canonical import values_view

    document = gold.get("document") if isinstance(gold, dict) else None
    return values_view(document.get("source_file_name")) if isinstance(document, dict) else None


def _glob_escape(text: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", text)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
