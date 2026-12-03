"""Step 5 of the hinted package read: the common read and the part reads made one canonical JSON
(Documentation/LOB_DETECTION_AND_PACKAGE_READ.md section 2).

What the merged JSON carries - a superset of ``_fallback.json``:

* **the common read's sections**, as it read them: ``document``, ``carrier``, ``producer``,
  ``named_insured``, ``policy``, ``premium``, ``billing``, ``forms_and_endorsements``,
  ``additional_fields`` (and ``coverages``, ``deductibles``, ``interested_parties``, ``text_sections``
  when it wrote them). A part's copy of a common section never overwrites it: where the common read
  has no value and a part printed one, the part's is taken and a note says so; where both have one and
  they differ, the common read's is kept and a note says so. Lists inside those sections
  (``premium.items``, ``named_insured.additional_named_insureds``...) and the two whole-policy tables
  ``forms_and_endorsements`` and ``additional_fields`` gain the rows a part read that the common read
  lacks (the same values are one row);
* **``lob_parts[]``**: one entry per line of the package map, in its order, ``part_id`` ``part_1``,
  ``part_2``... (``common.structural_ids``' numbering, prefix ``part``) and ``lob`` the line; a part's
  printed title, form, premium... from the common read's entry for that line, else from the part's own;
* **every part's line-item tables**, appended part after part in map order: ``coverages``,
  ``deductibles``, ``interested_parties``, ``locations``, ``buildings``, ``vehicles``, ``drivers``,
  ``watercraft``, ``scheduled_items``, ``rating_exposures``, ``rating_modifiers``,
  ``underlying_insurance``, ``insuring_agreements``, ``benefit_plans``, ``participating_insurers``
  (every list the part's answer holds but the two whole-policy tables and ``lob_parts``); a part's other
  sections (``claims_made_terms``, ``countersignature``, ``wc``, ``flood``...) by the common-section
  rule above;
* ``policy.is_package`` true, and every key of ``_fallback.json`` and of the schema of each common-model
  line of the map - a failed part's too (``common.canonical.with_all_keys``: null where nothing was read).

**Part tagging.** Every row of a table whose common-model row declares ``part``
(``Coverage``, ``Location``, ``Building``, ``Vehicle``, ``Driver``, ``Watercraft``, ``ScheduledItem``,
``RatingExposure``, ``Form``, ``PremiumItem``, ``ParticipatingInsurer``) carries the ``part_id`` of the
part that read it. Rows of a table with no ``part`` in the common model (``deductibles``,
``interested_parties``, ``rating_modifiers``, ``additional_fields``, ``underlying_insurance``... - change
request CR-PKG-03) cannot be tagged; they are appended untagged and counted per part in the notes. A
common-read row keeps a ``part`` it named, re-pointed to the merged part of the same line (dropped and
noted when the map has no such line); a common-read row naming none stays untagged - it is the whole
policy's, and a form every part's declarations page lists is not given to the first part that saw it.

**Ids.** Structural ids (``unit_id``, ``coverage_id``) are renumbered across the whole document in row
order - common read first, then each part - and every reference (``applies_to``, ``location_ref``,
``garaging_location_ref``, ``attached_to_ref``) rewritten within its own read, so ids are unique across
parts and a part's coverage still points at that part's location. A reference naming no row of its read
is dropped and noted.

Each part's own answer is checked against its line's schema (``package:part_invalid``, kept); a part of a
line whose schema is not the common model cannot be merged into this shape: it is kept in
``PackageRead.parts`` and flagged :data:`FLAG_PART_NOT_MERGED`. ``route:package_fallback`` always,
``needs_review`` always. A failed common read is flagged ``package:common_failed`` (G19; the parts are
kept), a line the map gives no page of its own ``package:line_without_pages`` (G15; noted: its part was read
over the declarations page only). The notes are added to ``PackageRead.package_map.notes``, each starting
``merge:``; :func:`package_summary` is the per-part summary a job record keeps.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from functools import cache
from typing import Any

from serving.package.types import (
    FLAG_COMMON_FAILED,
    FLAG_LINE_WITHOUT_PAGES,
    FLAG_PACKAGE_FALLBACK,
    FLAG_PART_FAILED,
    FLAG_PART_INVALID,
    PackageMap,
    PackageRead,
    PartResult,
)

#: A part whose line's schema is not the common model: read, kept in ``PackageRead.parts``, not merged.
FLAG_PART_NOT_MERGED = "package:part_not_merged"
#: Two parts read one section's value differently: the first kept, the other delivered beside it (R2 M4).
FLAG_PART_VALUE_CONFLICT = "package:part_value_conflict"
#: Rows of two reads that look like one printed row (same key fields), not dropped: a person checks (R2 M5).
FLAG_POSSIBLE_DUPLICATES = "package:possible_duplicate_rows"

#: What makes two rows of a table the same printed row, whichever read wrote them (R2 M5): their key fields.
ROW_KEYS = {
    "coverages": ("coverage_code", "coverage_name", "limits"),
    "locations": ("location_number", "address"),
    "buildings": ("building_number", "construction", "occupancy", "description"),
    "vehicles": ("vin",),
    "drivers": ("name", "date_of_birth", "license_number"),
    "watercraft": ("hin",),
    "scheduled_items": ("description", "value", "serial"),
}

#: The whole-policy tables: a part adds only the rows the common read lacks.
COMMON_TABLES = frozenset({"forms_and_endorsements", "additional_fields"})

#: Written by the merge, never taken from a read.
_SYSTEM_PATHS = frozenset({"document.source_file_name", "document.page_count", "document.doc_type",
                           "document.modality", "policy.is_package"})

#: Schema errors quoted per invalid part in the notes.
_ERRORS_NOTED = 3

_MISSING: Any = object()


def merge_package(common: PartResult | None, parts: Sequence[PartResult], package_map: PackageMap) -> PackageRead:
    """One canonical JSON from the common read (None under ``FIDEON_PACKAGE_READ=parts``) and the part reads
    (the module docstring says what it holds). A failed part (``extraction`` None) is flagged and left out;
    the rest is merged."""
    from common.schemas import is_common_model

    notes: list[str] = []
    checked: list[PartResult] = []
    mergeable: list[tuple[PartResult, str]] = []
    part_ids = {line: f"part_{i}" for i, line in enumerate(package_map.lines, 1)}
    for part in parts:
        flags = list(part.flags)
        if part.extraction is None:
            if FLAG_PART_FAILED not in flags:
                flags.append(FLAG_PART_FAILED)
            notes.append(f"merge: the {part.line} part was not read ({part.error}); left out")
        else:
            errors = _schema_errors(part.extraction, part.line)
            if errors:
                flags.append(FLAG_PART_INVALID)
                notes.append(f"merge: the {part.line} part fails its schema ({len(errors)} error(s)): "
                             + "; ".join(errors[:_ERRORS_NOTED]))
            if part.line not in part_ids:
                notes.append(f"merge: a {part.line} part was read, but the package map has no such line; "
                             "left out")
            elif not is_common_model("policy", None, part.line):
                flags.append(FLAG_PART_NOT_MERGED)
                notes.append(f"merge: the {part.line} schema is not the common model; its answer is not merged "
                             f"- it is delivered whole in the result's package.unmerged_parts ({part_ids[part.line]})")
            else:
                mergeable.append((part, part_ids[part.line]))
        checked.append(dc_replace(part, flags=_unique(flags)))
    if common is not None and common.extraction is None:
        # G19: the parts are kept; the package is held for review as every package is.
        common = dc_replace(common, flags=_unique((*common.flags, FLAG_PART_FAILED, FLAG_COMMON_FAILED)))
        notes.append(f"merge: the common read failed ({common.error}); the common sections come from the parts")
    # G15: a line no page is mapped to - its part read over the declarations page alone (or not at all).
    without_pages = [line for line in package_map.lines if not package_map.pages_by_line.get(line)]
    for line in without_pages:
        if package_map.declarations_page is not None:
            notes.append(f"merge: the {line} line has no page of its own in the package map; its part was read "
                         f"over the declarations page (page {package_map.declarations_page}) only")
        else:
            notes.append(f"merge: the {line} line has no page of its own in the package map and the package no "
                         "declarations page; its part could not be read")

    segments = [(copy.deepcopy(p.extraction), pid, p.line) for p, pid in mergeable]
    base = copy.deepcopy(common.extraction) if common is not None and common.extraction is not None else {}
    _drop_common_copies(base, [s for s, _, _ in segments], notes)

    counters: dict[str, int] = {}
    _renumber(base, counters, _common_part_map(base, part_ids, notes), None, "the common read", notes)
    for segment, part_id, line in segments:
        _renumber(segment, counters, {}, part_id, f"the {line} part", notes)

    merged = base
    merged["lob_parts"] = _lob_parts(package_map.lines, part_ids, common, mergeable, notes)
    origins = _Origins()
    for segment, part_id, line in segments:
        _add_part(merged, segment, line, notes, origins, part_id)
    duplicates = _dedupe_rows(merged, package_map.declarations_page, notes)
    merged["policy"] = {**(merged.get("policy") or {}), "is_package": True}
    # Every key of every common-model line of the map, a failed part's too: its line is still in lob_parts.
    merged = _with_every_key(merged, [ln for ln in package_map.lines if is_common_model("policy", None, ln)])

    reads = ([common] if common is not None else []) + checked
    flags = [FLAG_PACKAGE_FALLBACK, *package_map.flags]
    for read in reads:
        flags.extend(f for f in read.flags if f.startswith("package:"))
    if without_pages:
        flags.append(FLAG_LINE_WITHOUT_PAGES)
    if origins.conflicts:
        flags.append(FLAG_PART_VALUE_CONFLICT)
    if duplicates:
        flags.append(FLAG_POSSIBLE_DUPLICATES)
    return PackageRead(
        extraction=merged,
        package_map=dc_replace(package_map, notes=(*package_map.notes, *notes)),
        parts=tuple(reads),
        flags=_unique(flags),
        needs_review=True,
        conflicts=tuple(origins.conflicts),
    )


def package_summary(read: PackageRead) -> dict[str, Any]:
    """What a job record keeps about a package read (JSON-safe): its flags, the map, and per read its line,
    ``part_id``, pages, model, flags, error, the rows it holds per table, and whether a comparison answer
    is kept beside it."""
    part_ids = {p.get("lob"): p.get("part_id") for p in read.extraction.get("lob_parts") or []
                if isinstance(p, dict)}
    rows: list[dict[str, Any]] = []
    for part in read.parts:
        tables = {name: len(value) for name, value in (part.extraction or {}).items()
                  if isinstance(value, list) and value and name != "lob_parts"}
        rows.append({"line": part.line, "part_id": part_ids.get(part.line) if part.line else None,
                     "schema_key": part.schema_key, "pages": list(part.pages), "model": part.model,
                     "flags": list(part.flags), "error": part.error, "rows": tables,
                     "compare": part.compare is not None, "printed_checked": part.printed_checked})
    m = read.package_map
    return {
        "flags": list(read.flags), "needs_review": read.needs_review,
        "map": {"page_count": m.page_count, "lines": list(m.lines),
                "pages_by_line": {k: list(v) for k, v in m.pages_by_line.items()},
                "common_pages": list(m.common_pages), "declarations_page": m.declarations_page},
        "parts": rows, "notes": list(m.notes),
    }


# --------------------------------------------------------------------------
# Schema facts
# --------------------------------------------------------------------------


@cache
def part_tables() -> frozenset[str]:
    """The tables whose rows can name their part: each top-level section, and each list inside an object
    section (``premium.items``), whose common-model row declares ``part``. Read from the common model, so
    a ``part`` added to another row there is tagged with no change here."""
    from common.schemas import COMMON_MODEL

    defs = json.loads(COMMON_MODEL.read_text(encoding="utf-8")).get("$defs") or {}

    def row_has_part(items: Any) -> bool:
        ref = (items or {}).get("$ref", "") if isinstance(items, dict) else ""
        row = defs.get(ref.rsplit("/", 1)[-1]) if ref.startswith("#/$defs/") else items
        return isinstance(row, dict) and "part" in (row.get("properties") or {})

    found: set[str] = set()
    for name, section in defs.items():
        if not name[:1].islower() or not isinstance(section, dict):
            continue
        if "items" in section:
            if row_has_part(section["items"]):
                found.add(name)
            continue
        for prop, sub in (section.get("properties") or {}).items():
            if isinstance(sub, dict) and "items" in sub and row_has_part(sub["items"]):
                found.add(f"{name}.{prop}")
    return frozenset(found)


def _schema_errors(extraction: dict[str, Any], line: str | None) -> list[str]:
    from common.schemas import iter_validation_errors

    try:
        return list(iter_validation_errors(extraction, "policy", None, line))
    except Exception as exc:  # noqa: BLE001 - a check that cannot run is a failed check, said
        return [f"the schema check could not run ({type(exc).__name__}: {exc})"]


def _id_fields() -> frozenset[str]:
    from common.schema_sections import structural_ids

    return frozenset(spec["field"] for spec in structural_ids(None).values())


def _reference_fields() -> dict[str, tuple[str, ...]]:
    from common.schema_sections import references

    return references(None)


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------


def _empty(node: Any) -> bool:
    """Nothing read: absent, null, an envelope with no value, or a section/list of such."""
    from common.canonical import is_field_value

    if node is _MISSING or node is None or node == "":
        return True
    if is_field_value(node):
        return node.get("raw") is None and node.get("parsed") is None
    if isinstance(node, dict):
        return all(_empty(v) for v in node.values())
    if isinstance(node, list):
        return not node
    return False


def _identity(row: Any) -> str | None:
    """What makes two rows the same row, whoever read them: their values, without ids, references, the
    part, or keys with nothing in them. None for a row with no value (it matches nothing)."""
    from common.canonical import values_view

    drop = _id_fields() | set(_reference_fields())

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            out = {k: strip(v) for k, v in node.items() if k not in drop}
            return {k: v for k, v in out.items() if v not in (None, "", [], {})}
        if isinstance(node, list):
            return [v for v in (strip(x) for x in node) if v not in (None, "", [], {})]
        return node

    stripped = strip(values_view(row))
    return json.dumps(stripped, sort_keys=True, default=str) if stripped not in (None, "", [], {}) else None


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


# --------------------------------------------------------------------------
# The merge's steps
# --------------------------------------------------------------------------


def _drop_common_copies(base: dict[str, Any], segments: list[dict[str, Any]], notes: list[str]) -> None:
    """A line-item row the common read wrote that a part read too (the part reads the declarations page
    as well) is the part's: the common copy is dropped, so the row is not counted twice."""
    for name, rows in list(base.items()):
        if name in COMMON_TABLES or name == "lob_parts" or not isinstance(rows, list) or not rows:
            continue
        theirs = {_identity(r) for s in segments for r in (s.get(name) or []) if isinstance(r, dict)}
        theirs.discard(None)
        kept = [r for r in rows if not (isinstance(r, dict) and _identity(r) in theirs)]
        if len(kept) != len(rows):
            notes.append(f"merge: {len(rows) - len(kept)} {name} row(s) of the common read were read by a part "
                         "too; the part's kept")
            base[name] = kept


def _common_part_map(base: dict[str, Any], part_ids: dict[str, str], notes: list[str]) -> dict[str, str]:
    """The common read's own ``part_id`` -> the merged part of the same line."""
    from common.lob import lob_lines

    out: dict[str, str] = {}
    for entry in base.get("lob_parts") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("part_id"), str):
            continue
        found = lob_lines(entry.get("lob"))
        line = next((ln for ln in part_ids if lob_lines(ln) == found), None) if found else None
        if line is None:
            notes.append(f"merge: the common read names a part {entry.get('lob')!r} the package map does not "
                         "hold; not added")
        else:
            out[entry["part_id"]] = part_ids[line]
    return out


def _renumber(segment: dict[str, Any], counters: dict[str, int], part_map: dict[str, str],
              part_id: str | None, who: str, notes: list[str]) -> None:
    """``segment``'s ids numbered on from ``counters``, its references rewritten to them, and its rows
    tagged: with ``part_id`` (a part read), or through ``part_map`` (the common read's own parts)."""
    from common.schema_sections import structural_ids

    mapping: dict[str, dict[str, str]] = {}
    for table, spec in structural_ids(None).items():
        rows = segment.get(table)
        if table == "lob_parts" or not isinstance(rows, list):
            continue
        for row in rows:
            old = row.get(spec["field"]) if isinstance(row, dict) else None
            if not isinstance(old, str) or not old:
                continue
            counters[table] = counters.get(table, 0) + 1
            new = f"{spec['prefix']}_{counters[table]}"
            mapping.setdefault(table, {}).setdefault(old, new)
            row[spec["field"]] = new

    refs = _reference_fields()
    dangling: list[str] = []

    def resolve(value: Any, tables: tuple[str, ...]) -> str | None:
        for table in tables:
            if isinstance(value, str) and value in mapping.get(table, {}):
                return mapping[table][value]
        return None

    def walk(node: Any, path: str) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{path}[{i}]")
            return
        if not isinstance(node, dict):
            return
        for name in [n for n in node if n in refs]:
            value, where = node[name], _join(path, name)
            if name == "part":
                new = part_id if part_id is not None else part_map.get(value) if isinstance(value, str) else None
                if new is None and value is not None:
                    dangling.append(where)
                    del node[name]
                elif new is not None:
                    node[name] = new
            elif isinstance(value, list):
                kept = []
                for item in value:
                    new = resolve(item, refs[name])
                    if new is None:
                        dangling.append(where)
                    elif new not in kept:
                        kept.append(new)
                node[name] = kept          # an empty list stays: every key of the schema is kept
            elif value is not None:
                new = resolve(value, refs[name])
                if new is None:
                    dangling.append(where)
                    del node[name]
                else:
                    node[name] = new
        for key, value in node.items():
            if key not in refs and key != "lob_parts":
                walk(value, _join(path, key))

    walk({k: v for k, v in segment.items() if k != "lob_parts"}, "")
    if part_id is not None:
        for path in part_tables():
            for row in _rows_at(segment, path):
                row["part"] = part_id
    if dangling:
        notes.append(f"merge: {who} has {len(dangling)} reference(s) naming no row it read, dropped: "
                     + ", ".join(sorted(set(dangling))[:5]))


def _row_pages(node: Any) -> set[int]:
    """Every page a row's values cite."""
    if isinstance(node, dict):
        pages = {int(p) for p in node.get("page_ref") or [] if isinstance(p, int) and not isinstance(p, bool)}
        for value in node.values():
            pages |= _row_pages(value)
        return pages
    if isinstance(node, list):
        return set().union(*(_row_pages(v) for v in node)) if node else set()
    return set()


def _referenced_ids(doc: dict[str, Any]) -> set[str]:
    """Every structural id some reference names (``applies_to``, ``location_ref`` ...)."""
    refs = set(_reference_fields())
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in refs and key != "part":
                    found.update(v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str))
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(doc)
    return found


def _dedupe_rows(merged: dict[str, Any], declarations_page: int | None, notes: list[str]) -> bool:
    """Rows two reads wrote for one printed row (same :data:`ROW_KEYS` fields, different reads). Every part reads
    the declarations page, so a schedule printed there comes back once per part: when every copy cites only the
    declarations page and no reference names a copy, one is kept and the others dropped, said in a note.
    Any other look-alike is kept and flagged :data:`FLAG_POSSIBLE_DUPLICATES`. Returns whether any was flagged."""
    from common.canonical import values_view

    id_fields = _id_fields()
    referenced = _referenced_ids(merged)
    flagged = False
    for table, keys in ROW_KEYS.items():
        rows = merged.get(table)
        if not isinstance(rows, list):
            continue
        seen: dict[str, dict[str, Any]] = {}
        kept: list[Any] = []
        for row in rows:
            if not isinstance(row, dict):
                kept.append(row)
                continue
            key_values = {k: values_view(row.get(k)) for k in keys if not _empty(row.get(k, _MISSING))}
            key = json.dumps(key_values, sort_keys=True, default=str) if key_values else None
            first = seen.get(key) if key is not None else None
            if first is None or first.get("part") == row.get("part"):
                if key is not None:
                    seen.setdefault(key, row)
                kept.append(row)
                continue
            own_ids = {row.get(f) for f in id_fields if isinstance(row.get(f), str)}
            on_declarations = (declarations_page is not None and _row_pages(row) <= {declarations_page}
                               and _row_pages(first) <= {declarations_page})
            if on_declarations and not own_ids & referenced:
                notes.append(f"merge: a {table} row on the declarations page (page {declarations_page}) was read by "
                             f"{first.get('part') or 'the common read'} and {row.get('part') or 'the common read'}; "
                             "one kept")
                continue
            flagged = True
            notes.append(f"merge: {table} rows of {first.get('part') or 'the common read'} and "
                         f"{row.get('part') or 'the common read'} look like one printed row ({sorted(key_values)}); "
                         "both kept, a person checks")
            kept.append(row)
        merged[table] = kept
    return flagged


def _rows_at(doc: dict[str, Any], path: str) -> list[dict[str, Any]]:
    section, _, name = path.partition(".")
    node = doc.get(section)
    if name:
        node = node.get(name) if isinstance(node, dict) else None
    return [r for r in node if isinstance(r, dict)] if isinstance(node, list) else []


def _lob_parts(lines: Sequence[str], part_ids: dict[str, str], common: PartResult | None,
               mergeable: list[tuple[PartResult, str]], notes: list[str]) -> list[dict[str, Any]]:
    """One entry per line of the map: its id and line, its printed details from the common read, else from
    the part's own read."""
    from common.lob import lob_lines

    def entry_for(extraction: dict[str, Any] | None, line: str, only_one: bool) -> dict[str, Any] | None:
        entries = [e for e in (extraction or {}).get("lob_parts") or [] if isinstance(e, dict)]
        same = [e for e in entries if lob_lines(e.get("lob")) == lob_lines(line)]
        if same:
            return same[0]
        return entries[0] if only_one and len(entries) == 1 else None

    own = {p.line: p.extraction for p, _ in mergeable}
    out: list[dict[str, Any]] = []
    for line in lines:
        entry: dict[str, Any] = {"part_id": part_ids[line], "lob": line}
        for source, extraction, only_one in (("the common read", common.extraction if common else None, False),
                                              (f"the {line} part", own.get(line), True)):
            found = entry_for(extraction, line, only_one)
            if found is None:
                continue
            extra = {k: copy.deepcopy(v) for k, v in found.items() if k not in ("part_id", "lob")}
            entry = _fill(entry, extra, f"lob_parts[{line}]", source, notes, quiet=source == "the common read")
        out.append(entry)
    return out


def _add_part(merged: dict[str, Any], segment: dict[str, Any], line: str, notes: list[str],
              origins: _Origins | None = None, part_id: str | None = None) -> None:
    """One part's answer into the merged JSON: its line-item tables appended, its common sections and the
    whole-policy tables filling only what the merged JSON lacks."""
    tagged = part_tables()
    added: dict[str, int] = {}
    untagged: dict[str, int] = {}
    for name, value in segment.items():
        if name == "lob_parts":
            continue
        if isinstance(value, list) and name not in COMMON_TABLES:
            rows = merged.get(name)
            merged[name] = (list(rows) if isinstance(rows, list) else []) + value
            if value:
                added[name] = len(value)
                if name not in tagged:
                    untagged[name] = len(value)
        else:
            merged[name] = _fill(merged.get(name, _MISSING), value, name, f"the {line} part", notes,
                                 origins=origins, part_id=part_id)
    if added:
        notes.append(f"merge: the {line} part adds " + ", ".join(f"{n} {k}" for k, n in sorted(added.items())))
    if untagged:
        notes.append(f"merge: the {line} part's " + ", ".join(sorted(untagged))
                     + " rows carry no part (the common model has no part on them)")


@dataclass
class _Origins:
    """Which merged values a part supplied (their paths), and the part values that disagreed with them."""

    from_parts: dict[str, str] = field(default_factory=dict)     # path -> the part that supplied it
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    def supplier(self, path: str) -> str | None:
        for taken, part in self.from_parts.items():
            if path == taken or path.startswith(taken + ".") or path.startswith(taken + "["):
                return part
        return None


def _fill(base: Any, extra: Any, path: str, source: str, notes: list[str], *, quiet: bool = False,
          origins: _Origins | None = None, part_id: str | None = None) -> Any:
    """``base`` with what ``extra`` adds where ``base`` has nothing: never a value of ``base`` replaced. A
    list gains the rows of ``extra`` it lacks. Each value taken is noted (unless ``quiet``), and each value
    the two read differently. With ``origins`` (a part being added): a value a part supplied is remembered, and
    a second part reading it differently is a conflict - its value kept in ``origins.conflicts`` (delivered
    in the result's ``package.part_values``), flagged ``package:part_value_conflict`` by the merge (R2 M4)."""
    from common.canonical import is_field_value, values_view

    if path in _SYSTEM_PATHS:
        return base if base is not _MISSING else copy.deepcopy(extra)
    if _empty(base):
        if _empty(extra):
            return base if base is not _MISSING else copy.deepcopy(extra)
        if not quiet:
            notes.append(f"merge: {path} taken from {source} (nothing was merged there before)")
        if origins is not None and part_id is not None:
            origins.from_parts[path] = part_id
        return copy.deepcopy(extra)
    if isinstance(base, dict) and isinstance(extra, dict) and not is_field_value(base):
        out = dict(base)
        for key, value in extra.items():
            out[key] = _fill(base.get(key, _MISSING), value, _join(path, key), source, notes, quiet=quiet,
                             origins=origins, part_id=part_id)
        return out
    if isinstance(base, list) and isinstance(extra, list):
        return _fill_rows(base, extra, path, source, notes)
    if not _empty(extra) and values_view(base) != values_view(extra) and not quiet:
        supplier = origins.supplier(path) if origins is not None else None
        if supplier is not None and part_id is not None:
            origins.conflicts.append({"path": path, "part_id": part_id, "kept_from": supplier,
                                      "value": copy.deepcopy(extra)})
            notes.append(f"merge: {path} reads differently in {source} than in {supplier}; {supplier}'s value "
                         f"kept, {source}'s delivered in package.part_values ({part_id})")
        else:
            notes.append(f"merge: {path} reads differently in {source}; the common read's value kept")
    return base


def _fill_rows(base: list[Any], extra: list[Any], path: str, source: str, notes: list[str]) -> list[Any]:
    """A whole-policy list: the rows of ``extra`` it lacks appended (tagged with the part that read them).
    A row both hold stays the common read's, untagged: a common form every part's declarations page lists
    belongs to no one part, and tagging it with the first part that saw it would be a guess."""
    out = list(base)
    index = {_identity(r) for r in out if isinstance(r, dict)}
    index.discard(None)
    added = 0
    for row in extra:
        key = _identity(row) if isinstance(row, dict) else None
        if key is None or key in index:
            continue
        out.append(row)
        index.add(key)
        added += 1
    if added:
        notes.append(f"merge: {path} gains {added} row(s) from {source} the common read lacks")
    return out


def _with_every_key(merged: dict[str, Any], lines: list[str | None]) -> dict[str, Any]:
    """Every key of ``_fallback.json`` and of each merged line's schema, null where nothing was read
    (common.canonical.with_all_keys); values present are never changed."""
    from common.canonical import with_all_keys
    from common.schemas import _strip_prefixed, load_schema

    for line in [None, *dict.fromkeys(lines)]:
        merged = with_all_keys(merged, _strip_prefixed(load_schema("policy", None, line), ("fideon:",)))
    return merged


def _unique(flags: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(flags))
