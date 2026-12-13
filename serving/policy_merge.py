"""Merge a policy's section windows into one canonical document (arch v2.1 §7b).

A long policy is read as a cross product of section groups and page windows
(``configs/schema_sections.yaml``): every group over every page in several
windows, ``decl`` (and ``dtd``, where the line carries it) led by the declarations
pages. Each window returns its slice of the model form. This module
turns those partial answers into one document — and carries each value's token
spans with it, so confidence and ``flagged`` land on the value they describe.

**Deterministic, not model-mediated.** The same reason as
:mod:`serving.lossrun_merge`: asking the model to reconcile its own windows puts a
second sampling step between the extraction and the answer.

Rules, in order:

1. **Windows are merged in group order, then page order.** ``decl`` leads, so the
   declarations value wins any conflict by construction — the same rule
   ``policy.jinja`` states to the model. Within its group the window the
   declarations lead (``PolicyWindow.leads``) comes first: split by its text,
   or retried in halves, the declarations window's piece holding page 1 - a
   renewal notice printing the prior policy number - otherwise came before the
   piece holding the declarations page, and won. Training teaches the
   policy-level values in that piece (``PolicyWindowPlan.holds_unpaged``).
2. **A value already present is kept.** A later window's differing value is a
   recorded conflict, never a silent overwrite.
3. **Arrays concatenate**, then rows are de-duplicated. A table crossing a window
   boundary legitimately comes back twice, so this is load-bearing, not tidying.
   Top-level arrays use the identifying key the section map declares
   (``array_key``), compared on normalised values; a row with no key value at all
   is kept rather than guessed into another. Nested arrays with no declared key
   collapse only rows whose values are identical.
4. **Duplicates keep the more complete row**, take any field only the other row
   has, and union the page references of fields both carry.

Spans travel by object identity rather than by path. A row's path changes when
rows are concatenated and de-duplicated; the envelope object does not.

**A common-model line** (SPEC_21) links rows by id, numbered within each window.
Its windows are merged with those ids namespaced per window; units (locations,
vehicles, drivers, ...) are joined on their own keys (VIN, location number),
every reference is rewritten to the unit it now is, the other tables are joined
on the line's own keys with references compared that way, and the whole
document's ids are then renumbered in printed order (common.structural_ids) -
the one numbering function training also uses.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from common.canonical import is_field_value, values_view
from common.normalize import normalize_text, normalize_value

log = logging.getLogger(__name__)


@dataclass
class PolicyWindow:
    """One window's answer: which group, over which pages, and what came back.

    ``extraction`` is the model form (sparse ``raw``/``parsed``/``page_ref``
    envelopes), dates already normalised. ``spans`` is keyed by values-view path,
    as :func:`common.canonical.collapse_spans` produces it.
    """

    group: str
    pages: list[int]
    extraction: dict[str, Any]
    spans: Mapping[str, Any] = field(default_factory=dict)
    latency_ms: float | None = None
    #: The window its group's declarations lead (``PolicyWindowPlan.leads``):
    #: merged first within its group, so its values win (rule 1).
    leads: bool = False


@dataclass
class MergedPolicy:
    """The merged model-form document, its spans, and what merging did."""

    extraction: dict[str, Any] = field(default_factory=dict)
    spans: dict[str, Any] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    #: Rows that came back without their identifier and were joined to the one
    #: identified row of their table. Right when the table has one row; flagged,
    #: because a second row whose identifier was never read would look the same.
    joined_unidentified: list[str] = field(default_factory=list)
    #: References (common-model lines) that named no row of the merged answer:
    #: a link the model wrote that the document cannot hold. Dropped, flagged.
    dangling_references: list[str] = field(default_factory=list)
    #: Unit tables (common-model lines) where a row was the same unit as two or
    #: more units known to differ - one fragment, two vehicles of one model. It
    #: was kept apart rather than joined to a guess, and is flagged.
    ambiguous_units: list[str] = field(default_factory=list)
    #: Unit tables (common-model lines) where a row stating no unit key was
    #: left a unit of its own, with two or more identified units it could have
    #: been part of: possibly a phantom unit, so flagged.
    unplaced_fragments: list[str] = field(default_factory=list)
    #: Row pieces with no identifier of their own (a form with no number, a
    #: location with part of an address, a limit with only its wording) that
    #: no one row could be shown to own - none, or several - so they were kept
    #: as rows of their own: ``forms_and_endorsements[3]``. A person checks.
    unjoined_fragments: list[str] = field(default_factory=list)
    duplicates_collapsed: int = 0
    unkeyed_rows: int = 0
    #: ``(table, row)`` for each unjoined fragment, named by its place in the
    #: finished document once the merge is done (:func:`_name_unjoined`).
    _unjoined_rows: list[tuple[str, Any]] = field(default_factory=list, repr=False, compare=False)
    #: The windows each top-level row holds - its own, and those of every row joined into it - by the row's
    #: ``id()``, while the merge runs (:func:`_held_apart`).
    _row_windows: dict[int, frozenset[int]] = field(default_factory=dict, repr=False, compare=False)

    @property
    def review_flags(self) -> list[str]:
        """A conflict is two windows reading one field differently. The merge
        kept one mechanically; a person should see which."""
        flags = [f"{path}:merge_conflict" for path in sorted({c.split(":", 1)[0] for c in self.conflicts})]
        flags += [f"{path}:joined_without_identifier" for path in sorted(set(self.joined_unidentified))]
        flags += [f"{table}:ambiguous_unit" for table in sorted(set(self.ambiguous_units))]
        flags += [f"{table}:unplaced_fragment" for table in sorted(set(self.unplaced_fragments))]
        flags += [f"{path}:unjoined_fragment" for path in sorted(set(self.unjoined_fragments))]
        return flags + [
            f"{ref.split('=', 1)[0]}:dangling_reference" for ref in sorted(set(self.dangling_references))
        ]


# --------------------------------------------------------------------------
# Spans by identity
# --------------------------------------------------------------------------


def _index_spans(node: Any, path: str, spans: Mapping[str, Any], out: dict[int, Any]) -> None:
    """Map each envelope object to the span the window recorded at its path."""
    if is_field_value(node):
        span = spans.get(path)
        if span is not None:
            out[id(node)] = span
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _index_spans(value, f"{path}.{key}" if path else key, spans, out)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _index_spans(item, f"{path}[{index}]", spans, out)


def _collect_spans(node: Any, path: str, by_id: Mapping[int, Any], out: dict[str, Any]) -> None:
    """Re-key spans to the merged document's values-view paths."""
    if is_field_value(node):
        span = by_id.get(id(node))
        if span is not None:
            out[path] = span
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _collect_spans(value, f"{path}.{key}" if path else key, by_id, out)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _collect_spans(item, f"{path}[{index}]", by_id, out)


# --------------------------------------------------------------------------
# Merging
# --------------------------------------------------------------------------


def _filled(node: Any) -> int:
    """How many stated values a node holds — "the more complete row"."""
    if is_field_value(node):
        return int(node.get("raw") is not None or node.get("parsed") is not None)
    if isinstance(node, dict):
        return sum(_filled(v) for v in node.values())
    if isinstance(node, list):
        return sum(_filled(v) for v in node)
    return int(node is not None)


def _union_pages(kept: dict[str, Any], other: dict[str, Any]) -> None:
    kept["page_ref"] = sorted({*kept.get("page_ref", []), *other.get("page_ref", [])})


def _same_value(a: dict[str, Any], b: dict[str, Any], path: str) -> bool:
    va, vb = values_view(a), values_view(b)
    if va == vb:
        return True
    return normalize_value(va, field_path=path) == normalize_value(vb, field_path=path)


def _merge_into(
    kept: Any, other: Any, path: str, report: MergedPolicy, *, top: bool,
    lob: str | list[str] | None = None,
) -> Any:
    """Merge ``other`` into ``kept``, keeping ``kept`` wherever both say something."""
    # An explicit null is an absence, not a value: the other window may state it.
    if kept is None:
        return other
    if other is None:
        return kept
    if is_field_value(kept) and is_field_value(other):
        if not _same_value(kept, other, path):
            report.conflicts.append(
                f"{path}: kept {values_view(kept)!r}, a later window read {values_view(other)!r}"
            )
        else:
            _union_pages(kept, other)
        return kept
    if isinstance(kept, dict) and isinstance(other, dict):
        for key, value in other.items():
            child = f"{path}.{key}" if path else key
            if key in kept:
                kept[key] = _merge_into(kept[key], value, child, report, top=False, lob=lob)
            else:
                kept[key] = value
        return kept
    if isinstance(kept, list) and isinstance(other, list):
        section = path if top else None
        return _dedupe(kept + other, path, section, report, lob=lob)
    if not isinstance(kept, (dict, list)) and not isinstance(other, (dict, list)):
        # Two bare values - a common-model code or type, read by two windows.
        # The same value is agreement, not a shape disagreement.
        if kept != other:
            report.conflicts.append(f"{path}: kept {kept!r}, a later window read {other!r}")
        return kept
    # A shape disagreement — one window wrote an object, another a value. The
    # earlier window's answer stands; the other is recorded, never dropped silently.
    report.conflicts.append(f"{path}: windows disagree on the shape of this field")
    return kept


def _row_key(row: Any, key_fields: tuple[str, ...], path: str) -> tuple | None:
    """A row's identity on normalised values, or ``None`` when it has none."""
    if not isinstance(row, dict) or not key_fields:
        return None
    parts = []
    for name in key_fields:
        value = values_view(row.get(name))
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            # A common-model reference list, already rewritten to the units it
            # names: the same set in any order is the same reference.
            parts.append(tuple(sorted(value)) or None)
            continue
        if isinstance(value, dict):
            leaves = sorted(
                normalize_text(v) or "" for v in _leaf_values(value) if v is not None
            )
            parts.append(tuple(leaves) or None)
        else:
            normalised = normalize_value(value, field_path=f"{path}[].{name}")
            # A value the typed normaliser cannot read is still a value. A form
            # edition such as `05/11` is not a parseable date, and dropping it
            # to None would make `HO 00 03 05/11` and `HO 00 03 10/00` — two
            # different forms — one row.
            if normalised is None and value is not None:
                normalised = normalize_text(value)
            parts.append(normalised)
    return tuple(parts) if any(p for p in parts) else None


def _leaf_values(node: Any) -> list[Any]:
    if isinstance(node, dict):
        return [v for child in node.values() for v in _leaf_values(child)]
    if isinstance(node, list):
        return [v for child in node for v in _leaf_values(child)]
    return [node]


#: Tables whose rows are identified by their printed name when nothing stronger is filled in. A premium line read
#: by two windows - its name and amount on the schedule, its name, exposure and rate on the next page - stayed two
#: half-lines: with no identifier, only identical rows joined (wc, Hartford, 2026-12-08). Joined on the name only
#: when no value both state differs and the two cite no page in common, so two lines of one name and different
#: amounts, or two different lines of one name printed on one page (a class rated at two locations), stay apart
#: (the same line read by two windows sharing the page is identical, and joins as before). Not every table:
#: two buildings' surcharges of one name ("Unoccupied/Seasonal Surcharge", "Included") are two rows.
#: An extended reporting option is named by its premium percentage: the declarations print the options whole, the
#: policy wording again, and an answer citing the wording for some values only left half-options that stayed rows
#: of their own (professional E&O, Hartford, 2026-12-08).
_NAMED_ROWS: dict[str, tuple[str, ...]] = {
    "premium.items": ("description",),
    "claims_made_terms.extended_reporting_options": ("premium_percent",),
}

#: Common-model tables whose one row can stand on several units: a lienholder on
#: two vehicles, a multi-car discount. Their key leaves the units out.
_UNIT_SPANNING = ("interested_parties", "rating_modifiers")


def _dedupe(
    rows: list[Any], path: str, section: str | None, report: MergedPolicy,
    *, lob: str | list[str] | None = None,
) -> list[Any]:
    from common.schema_sections import array_key
    from common.schemas import is_common_model

    # A list of envelopes is a set of values, not a table: one entry per value.
    if rows and all(is_field_value(r) for r in rows):
        seen: dict[Any, dict[str, Any]] = {}
        out = []
        for row in rows:
            marker = normalize_value(values_view(row), field_path=path)
            if marker in seen:
                _union_pages(seen[marker], row)
                report.duplicates_collapsed += 1
                continue
            seen[marker] = row
            out.append(row)
        return out

    key_fields = array_key(section, lob) if section else ()
    # No declared key (the tables inside a line block: vehicles, units,
    # coverages): the identifier scoring matches rows on - VIN, unit number,
    # coverage name. Matching only identical rows left a vehicle read across two
    # windows as two half-rows. Rows sharing an identifier join only when no
    # field they both state disagrees; otherwise they are different rows.
    strong = () if key_fields else _identifiers(rows)
    inferred = strong or (() if key_fields else _NAMED_ROWS.get(path, ()))
    # Joined on a printed name alone: two lines of one name on one page are two lines (_NAMED_ROWS).
    by_name = bool(inferred) and not strong
    common_model = bool(key_fields) and is_common_model("policy", None, lob)
    out: list[Any] = []
    # Every row an identity names, not only the first: two real rows can share
    # an inferred identifier (two "Liability" coverages with different limits),
    # and a later window's re-read of the SECOND must join it, not be appended
    # again as a third.
    positions: dict[Any, list[int]] = {}
    forms = section == FORMS_SECTION and bool(key_fields)
    for row in rows:
        if forms and (readings := _form_identities(row)):
            # A form read twice - its schedule line and its own page - comes
            # back as one number written two ways ("SP 30 23 10 18" with
            # edition "10/18", "SP 30 23" with "2018"): keyed on number and
            # edition as written, it stayed two rows (542 of 1,939 form rows
            # on the first base-model baseline). One form when the number
            # agrees and the editions do not contradict each other. A row is
            # filed under every reading of its number (_form_identities).
            position = next((i for form in readings for i in positions.get(("form", form[0]), [])
                             if not _editions_conflict(form, _reading(out[i], form[0]))
                             and not _unit_numbers_differ(out[i], row)), None)
            if position is None:
                position = len(out)
                out.append(row)
            else:
                kept, other = out[position], row
                if _filled(other) > _filled(kept):
                    kept, other = other, kept
                out[position] = _merge_into(kept, other, f"{path}[{position}]", report, top=False, lob=lob)
                report.duplicates_collapsed += 1
            for form in _form_identities(out[position]) + readings:
                filed = positions.setdefault(("form", form[0]), [])
                if position not in filed:
                    filed.append(position)
            continue
        if key_fields:
            identity = _row_key(row, key_fields, path)
        elif inferred:
            # A row the inferred identifier is not filled in is identified as rows with no identifier are: only an
            # identical row is the same row. Appended unjoined, the policy's terrorism line read through a page two
            # windows share stayed two rows once the premium lines of vehicles carried a vehicle number
            # (decision 2026-12-07).
            identity = _row_key(row, inferred, path) or ("exact", repr(values_view(row)))
        else:
            # Nothing identifies these rows: only an identical row is the same row.
            identity = ("exact", repr(values_view(row)))
        if identity is None:
            out.append(row)
            continue
        candidates = positions.setdefault(identity, [])
        # A declared key with a part missing - a common-model coverage whose
        # window could not name its unit - is no longer an identity on its own:
        # the same coverage code on two vehicles. Such rows join only when
        # nothing they both state differs, as rows on an inferred key do.
        # A common-model party or modifier is keyed without the units it stands
        # on (a window links only those it sees), so its key is as weak: the
        # rows join, their links united, unless a value both state differs.
        weak = common_model and (any(part is None for part in identity) or section in _UNIT_SPANNING)
        eligible = [i for i in candidates if not ((inferred or weak) and _disagree(out[i], row, path))
                    and not (section == RATING_SECTION and _descriptions_differ(out[i], row))
                    and not (by_name and _row_pages(out[i]) & _row_pages(row)
                             and values_view(out[i]) != values_view(row))
                    and not (section in _ONE_WINDOW_APART and _held_apart(out[i], row, path, report))]
        # Of several rows one key names - kept apart because one window wrote them both - the one this row agrees
        # with: the second territory's row read again joins the second territory's row, not the first.
        position = next((i for i in eligible if not (isinstance(out[i], dict) and isinstance(row, dict)
                                                     and _disagree(out[i], row, path))),
                        eligible[0] if eligible else None)
        if position is None:
            candidates.append(len(out))
            out.append(row)
            continue
        kept, other = out[position], row
        if _filled(other) > _filled(kept):
            kept, other = other, kept
        windows = report._row_windows
        held = windows.get(id(kept), frozenset()) | windows.get(id(other), frozenset())
        out[position] = _merge_into(kept, other, f"{path}[{position}]", report, top=False, lob=lob)
        if held:
            windows[id(out[position])] = held
        report.duplicates_collapsed += 1
    return out


#: Tables whose two rows of one key, written by one window and stating a value differently, are two rows
#: (:func:`_held_apart`).
_ONE_WINDOW_APART = frozenset({"rating_exposures"})


def _held_apart(kept: Any, row: Any, path: str, report: MergedPolicy) -> bool:
    """Whether ``row`` and ``kept`` were written apart by one window and state a value differently.

    A rating row is keyed on its class code, location and rating column, and two rows of one key were one row,
    the second's rate and premium kept out as a conflict. One window writing both is two printed rows: Century
    Surety rates class 92478 in territory 018 at 25.003 and in territory 023 at 22.913, on one page, and the
    schema holds no territory (gl, 2026-12-08). The same row read again by another window, a value misread, is
    still one row and a conflict. A row one window wrote twice alike is still one row."""
    windows = report._row_windows
    mine = windows.get(id(row), frozenset())
    return (bool(mine & windows.get(id(kept), frozenset())) and isinstance(kept, dict) and isinstance(row, dict)
            and _disagree(kept, row, path))


#: The forms table: its rows are joined on the form, not on its key as written.
FORMS_SECTION = "forms_and_endorsements"

#: The rating table: keyed on class code, location and rating column, and kept apart by its description
#: (:func:`_descriptions_differ`).
RATING_SECTION = "rating_exposures"


def _descriptions_differ(a: Any, b: Any) -> bool:
    """Whether two rating rows state two class descriptions, neither the start of the other.

    One class code rates two classes ("49950 Additional Insured - Designated Person" and "49950 Primary and
    Non-Contributory wording for Scheduled Entities", one location, one rating column): keyed on the code, the
    second was joined into the first and lost (boppr, 2026-12-07). A row that states no description, or one cut
    short at a page's edge, is the same class read again."""
    first = normalize_text(values_view(a.get("class_description"))) if isinstance(a, dict) else None
    second = normalize_text(values_view(b.get("class_description"))) if isinstance(b, dict) else None
    return bool(first and second) and not (first.startswith(second) or second.startswith(first))

#: A workers' compensation form number (NCCI: "WC 00 04 14 A", "WC 31 03 08") cut after its third group, and the
#: rest the model wrote as the edition. A WC form's edition is printed apart ("(Ed. 1-15)"), never as its last group.
_WC_CUT_NUMBER = re.compile(r"^WC \d\d \d\d$")
_WC_CUT_REST = re.compile(r"^\d\d(?: ?[A-Z])?$")


def rejoin_cut_wc_numbers(extraction: dict[str, Any]) -> int:
    """A WC form number the model cut in two joined again, IN PLACE; how many.

    On a forms schedule that mixes forms whose last two groups ARE the edition ("MU 85 66 10 08") with WC forms whose
    last groups are part of the number, the model cut "WC 00 04 14 A" into "WC 00 04" and an edition "14 A" (v4's
    gate, Merchants WC, 2026-11-20: 9 rows, each paired with nothing). The number takes the rest back and the edition
    goes; the same form's own page, read whole, then joins it in the merge.
    """
    joined = 0
    for row in extraction.get(FORMS_SECTION) or []:
        if not isinstance(row, dict):
            continue
        number, edition = row.get("form_number"), row.get("edition_date")
        if not (is_field_value(number) and is_field_value(edition)):
            continue
        head, rest = str(number.get("raw") or "").strip(), str(edition.get("raw") or "").strip()
        if _WC_CUT_NUMBER.match(head) and _WC_CUT_REST.match(rest):
            number["raw"] = f"{head} {rest}"
            if isinstance(number.get("parsed"), str):
                number["parsed"] = number["raw"]
            row["edition_date"] = None
            joined += 1
    return joined


def _plain_key(value: Any) -> str:
    return re.sub(r"[^0-9a-z]", "", str(values_view(value) or "").casefold())


def join_repeated_rating_rows(extraction: dict[str, Any]) -> int:
    """A classification read twice kept once, IN PLACE; how many rows went.

    A schedule printed twice (the declarations and an extension), or read by two windows, comes back as two rows with
    the same class code, description, premium, location and rating column - but the exposure split another way in one
    of them ("6 Per Additional Insured" as basis "6 Per Additional" and amount "Insured"), so the merge's rule that
    rows stating different values are different rows kept both (v4's gate, U.S. Underwriters: every class twice). The
    first row stays, as the declarations-led window's value wins; it takes only fields it leaves empty.
    """
    rows = extraction.get("rating_exposures")
    if not isinstance(rows, list):
        return 0
    kept: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    out: list[Any] = []
    for row in rows:
        if not isinstance(row, dict):
            out.append(row)
            continue
        key = tuple(_plain_key(row.get(name)) for name in
                    ("class_code", "class_description", "premium", "location_ref", "rating_component"))
        # Only a row no value of which differs from the first's: two classes on
        # one code, description and premium, rated on 1 and on 3 exposures, are
        # two rows (review 2026-12-04, A2), however alike the rest reads.
        first = next((row_ for row_ in kept.get(key, []) if not _rating_rows_differ(row_, row)), None)
        if not (key[0] and key[2]) or first is None:
            if key[0] and key[2]:
                kept.setdefault(key, []).append(row)
            out.append(row)
            continue
        for name, value in row.items():
            if values_view(first.get(name)) in (None, "", []) and values_view(value) not in (None, "", []):
                first[name] = value
    gone = len(rows) - len(out)
    extraction["rating_exposures"] = out
    return gone


def _unit_number_key(value: Any) -> str:
    """A unit's number compared as printed, letters and digits only, a number without its leading zeros: "003",
    "3" and 3 are one vehicle or building."""
    text = re.sub(r"[^0-9a-z]", "", str(values_view(value) if is_field_value(value) else value or "").casefold())
    return text.lstrip("0") or text if text.isdigit() else text


def _unit_numbers_differ(a: Any, b: Any) -> bool:
    """Whether two rows state the numbers of two different units (``vehicle_number``, ``building_number``: a field
    the model alone writes, :data:`common.model_view.UNIT_NUMBER_LINKS`). A row that states none differs from no
    row: the same form read on its own page, with no building beside it, joins a row that names one."""
    from common.model_view import UNIT_NUMBER_LINKS

    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    names = {link.field for link in UNIT_NUMBER_LINKS} | {link.parent[0] for link in UNIT_NUMBER_LINKS if link.parent}
    for name in names:
        first, second = _unit_number_key(a.get(name)), _unit_number_key(b.get(name))
        if first and second and first != second:
            return True
    return False


def link_unit_numbers(extraction: dict[str, Any]) -> list[str]:
    """Each row's unit number (``vehicle_number`` on a premium line, ``building_number`` on a form: fields the model
    alone writes, ``common.model_view.UNIT_NUMBER_LINKS``) turned into its link to the one unit of that number, and
    removed, IN PLACE; the rows whose number names no unit, or several, as ``<path>=<number>`` (reported as dangling
    references, linked to nothing).

    The declarations group reads a premium line without the vehicles, the forms group a form without the buildings,
    so each writes the unit's number and not its id; kept on the row through the merge, the number holds the rows of
    two units apart ("PIP $8.00" for vehicle 3 and for vehicle 9; "SF-27A" for buildings 1, 2 and 3), and here
    becomes the ``applies_to`` the client's schema holds (decision 2026-12-07). A link the row already has is kept.
    A form's ``location_number`` narrows its building to the one of that number at that location ("Loc 2/Bldg 1"),
    and is removed too."""
    from common.model_view import UNIT_NUMBER_LINKS, rows_at

    unlinked: list[str] = []
    for link in UNIT_NUMBER_LINKS:
        rows = rows_at(extraction, link.rows)
        if rows is None:
            continue
        parent_field, parent_number = (link.parent[0], {}) if link.parent else (None, {})
        if link.parent:
            for parent in extraction.get(link.parent[1]) or []:
                if isinstance(parent, dict) and isinstance(parent.get("unit_id"), str):
                    parent_number[parent["unit_id"]] = _unit_number_key(parent.get(parent_field))
        by_number: dict[str, list[tuple[str, str]]] = {}
        for unit in extraction.get(link.units) or []:
            if isinstance(unit, dict) and isinstance(unit.get("unit_id"), str):
                key = _unit_number_key(unit.get(link.field))
                if key:
                    parent = parent_number.get(str(values_view(unit.get(link.parent[2])))) if link.parent else None
                    by_number.setdefault(key, []).append((unit["unit_id"], parent or ""))
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            within = _unit_number_key(row.pop(parent_field)) if parent_field and parent_field in row else ""
            if link.field not in row:
                continue
            number = row.pop(link.field)
            key = _unit_number_key(number)
            if not key or row.get("applies_to"):
                continue
            owners = [unit for unit, parent in by_number.get(key, []) if not within or parent == within]
            if len(owners) == 1:
                row["applies_to"] = [owners[0]]
            else:
                shown = values_view(number) if is_field_value(number) else number
                unlinked.append(f"{'.'.join(link.rows)}[{index}].{link.field}={shown}")
    return unlinked


def join_split_limits(extraction: dict[str, Any]) -> int:
    """A coverage's limits table read in two halves joined, IN PLACE; how many rows.

    Two windows read one limits table as its amounts (no wording) and its wording (no amounts): v4's gate, Merchants
    WC's employers liability, "Bodily Injury by Accident / by Disease / by Disease" beside $100,000 / $500,000 /
    $100,000 - six half-rows, the amounts unpaired. Joined only when the two halves hold the same limit types in the
    same order, each wording row to the amount row in its place; anything else is left as it is.
    """
    joined = 0
    for coverage in extraction.get("coverages") or []:
        limits = coverage.get("limits") if isinstance(coverage, dict) else None
        if not isinstance(limits, list):
            continue
        rows = [row for row in limits if isinstance(row, dict)]
        amounts = [row for row in rows if values_view(row.get("amount")) is not None
                   and values_view(row.get("description")) in (None, "")]
        words = [row for row in rows if values_view(row.get("amount")) is None
                 and values_view(row.get("description")) not in (None, "")]
        if not amounts or len(amounts) != len(words):
            continue
        if [values_view(r.get("limit_type")) for r in amounts] != [values_view(r.get("limit_type")) for r in words]:
            continue
        for amount, word in zip(amounts, words, strict=True):
            amount["description"] = word["description"]
        coverage["limits"] = [row for row in limits if not any(row is word for word in words)]
        joined += len(words)
    return joined


#: A rating row's exposure: its amount and basis are printed side by side
#: ("6 Per Additional Insured"), and a reader may cut the phrase in either place.
_EXPOSURE_FIELDS = ("exposure_amount", "exposure_basis")


def _raw_key(value: Any) -> str:
    """A value as printed, letters and digits only: ``raw`` before ``parsed``, so
    an exposure of 6 is ``6`` and not the ``6.0`` it parses to."""
    if is_field_value(value):
        value = value.get("raw") if value.get("raw") not in (None, "") else value.get("parsed")
    return re.sub(r"[^0-9a-z]", "", str(value or "").casefold())


def _exposure_words(row: dict[str, Any]) -> list[str]:
    """A rating row's exposure as its printed words, in no order: amount 6 with
    basis "Per Additional Insured" and amount "Insured" with basis "6 Per
    Additional" are the same four words. Thousands commas are dropped first, so
    "1,000" is one word as 1000 is."""
    words: list[str] = []
    for name in _EXPOSURE_FIELDS:
        value = row.get(name)
        if is_field_value(value):
            value = value.get("raw") if value.get("raw") not in (None, "") else value.get("parsed")
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        text = re.sub(r"(?<=\d),(?=\d)", "", str(value if value is not None else "").casefold())
        words.extend(re.findall(r"[0-9a-z]+", text))
    return sorted(words)


def _rating_rows_differ(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two rating rows state a different value for anything both state.

    The exposure is read as one phrase: amount 6 with basis "Per Additional
    Insured" and amount "Insured" with basis "6 Per Additional" are one exposure
    cut two ways (v4's gate, U.S. Underwriters), and differ only when the
    phrase's words do - compared in any order, as the cut may move a word from
    either side to the other. An exposure of 1 and one of 3 differ."""
    same_phrase = _exposure_words(a) == _exposure_words(b)
    for name in _EXPOSURE_FIELDS:
        mine, theirs = _raw_key(a.get(name)), _raw_key(b.get(name))
        if mine and theirs and mine != theirs and not same_phrase:
            return True
    rest = {k: v for k, v in a.items() if k not in _EXPOSURE_FIELDS}
    return _rows_conflict(rest, {k: v for k, v in b.items() if k not in _EXPOSURE_FIELDS}, "rating_exposures")


# --------------------------------------------------------------------------
# Row pieces with no identifier (review 2026-12-04, A2)
# --------------------------------------------------------------------------
#
# A window teaches a row's piece that holds values printed only on its pages
# (policy_windows.window_target: a form's title on its own page, a limit's
# wording on the page after its amount). Such a piece carries no identifier,
# so the joins above, which match rows on one, keep it as a row of its own: a
# second form, a second location, a limit with no amount. It is joined here
# when exactly one row can own it with nothing either states disagreeing, and
# otherwise kept and flagged ``unjoined_fragment`` for a person - never guessed
# into a row. What each join may trust was checked against every gold of the
# cycle 3 set (bundles_c3_preview, 2026-12-04), so that no two rows a gold holds
# apart are joined: a joined piece is never one of them.


def _stated(value: Any) -> bool:
    return is_field_value(value) and values_view(value) not in (None, "", [])


def _rows_conflict(a: dict[str, Any], b: dict[str, Any], path: str) -> bool:
    """Whether two rows state a different value for anything both state: a
    printed value (in nested blocks too, an address), a code, a type, a
    reference. A row's own id is its window's numbering and never compared."""
    for key, value in a.items():
        if key not in b or key.endswith("_id"):
            continue
        other = b[key]
        where = f"{path}.{key}"
        if is_field_value(value) or is_field_value(other):
            if _stated(value) and _stated(other) and not _same_value(value, other, where):
                return True
        elif isinstance(value, dict) and isinstance(other, dict):
            if _rows_conflict(value, other, where):
                return True
        elif isinstance(value, list) and isinstance(other, list):
            if (value and other and all(isinstance(v, str) for v in [*value, *other])
                    and set(value) != set(other)):
                return True
        elif (isinstance(value, (str, int, float, bool)) and isinstance(other, (str, int, float, bool))
              and value != other):
            return True
    return False


def _row_pages(node: Any) -> set[int]:
    """Every page a row's values cite."""
    if is_field_value(node):
        return {int(p) for p in node.get("page_ref") or [] if str(p).lstrip("-").isdigit()}
    if isinstance(node, dict):
        return set().union(*(_row_pages(v) for v in node.values())) if node else set()
    if isinstance(node, list):
        return set().union(*(_row_pages(v) for v in node)) if node else set()
    return set()


def _near(a: set[int], b: set[int]) -> bool:
    """Whether two rows cite the same page or neighbouring pages."""
    return any(abs(p - q) <= 1 for p in a for q in b)


def _form_owners(piece: dict[str, Any], numbered: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The numbered forms a form piece with no number could be part of.

    By its title: the forms of the same title. With no title, or a title no
    numbered form has: the forms that lack every value the piece states (it
    fills them) and are read on its page or the next - an edition printed on
    a form's own page, beside the schedule line that left it out."""
    candidates = [row for row in numbered if not _rows_conflict(row, piece, FORMS_SECTION)]
    title = _plain_key(piece.get("title"))
    if title:
        same = [row for row in candidates if _plain_key(row.get("title")) == title]
        if same:
            return same
    stated = [key for key, value in piece.items() if _stated(value)]
    pages = _row_pages(piece)
    return [row for row in candidates
            if all(not _stated(row.get(key)) for key in stated) and _near(_row_pages(row), pages)]


def join_form_fragments(extraction: dict[str, Any], report: MergedPolicy) -> int:
    """Form rows with no number joined, IN PLACE; how many rows went.

    Identical pieces read by two windows are one row. A piece then joins the
    one numbered form that can own it (:func:`_form_owners`); when two pieces
    claim one form, they join only if they do not disagree with each other.
    A piece no form owns, or several could, stays and is flagged. In the cycle
    3 golds no numbered form shares its title with a form printed with no
    number (68 such rows, 0 matches): a form that really has no number keeps
    its own row, flagged.
    """
    rows = extraction.get(FORMS_SECTION)
    if not isinstance(rows, list):
        return 0

    def piece(row: Any) -> bool:
        return isinstance(row, dict) and _form_identity(row) is None and bool(_row_values(row))

    out: list[Any] = []
    seen: dict[str, dict[str, Any]] = {}
    for row in rows:
        if piece(row):
            marker = repr(sorted(values_view(row).items()))
            if marker in seen:
                # Counted once, by the rows this returns gone (its callers add them).
                _merge_into(seen[marker], row, FORMS_SECTION, report, top=False)
                continue
            seen[marker] = row
        out.append(row)

    numbered = [row for row in out if isinstance(row, dict) and _form_identity(row) is not None]
    claims: dict[int, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    unowned: list[dict[str, Any]] = []
    for row in [r for r in out if piece(r)]:
        owners = _form_owners(row, numbered)
        if len(owners) == 1:
            claims.setdefault(id(owners[0]), (owners[0], []))[1].append(row)
        else:
            unowned.append(row)
    joined: set[int] = set()
    for owner, pieces in claims.values():
        if any(_rows_conflict(a, b, FORMS_SECTION) for i, a in enumerate(pieces) for b in pieces[i + 1:]):
            unowned.extend(pieces)
            continue
        for row in pieces:
            _merge_into(owner, row, FORMS_SECTION, report, top=False)
            report.joined_unidentified.append(FORMS_SECTION)
            joined.add(id(row))
    report._unjoined_rows.extend((FORMS_SECTION, row) for row in unowned)
    extraction[FORMS_SECTION] = [row for row in out if id(row) not in joined]
    return len(rows) - len(extraction[FORMS_SECTION])


def join_limit_fragments(extraction: dict[str, Any], report: MergedPolicy) -> int:
    """A coverage's limit pieces holding only wording joined, IN PLACE; how many.

    A limit row read again on another page as its wording alone ("Death", no
    amount) joins the one row of the coverage with the same wording; pieces
    of the same wording read twice are one. Never joined to a row only because
    it lacks wording: in the cycle 3 golds 21 limit rows with wording and no
    amount ("24 hours") stand beside an amount with no wording, and are two
    limits. Several rows of that wording: kept, flagged.
    """
    joined = 0
    for coverage in extraction.get("coverages") or []:
        limits = coverage.get("limits") if isinstance(coverage, dict) else None
        if not isinstance(limits, list):
            continue

        def wording_only(row: Any) -> bool:
            return (isinstance(row, dict) and _stated(row.get("description"))
                    and not _stated(row.get("amount")) and not _stated(row.get("percentage")))

        out = list(limits)
        for row in [r for r in limits if wording_only(r)]:
            words = _plain_key(row.get("description"))
            same = [other for other in out if isinstance(other, dict) and other is not row
                    and _plain_key(other.get("description")) == words
                    and not _rows_conflict(other, row, "coverages[].limits")]
            whole = [other for other in same if not wording_only(other)]
            owners = whole or same[:1]
            if len(whole) > 1:
                report._unjoined_rows.append(("coverages[].limits", row))
                continue
            if len(owners) == 1:
                _merge_into(owners[0], row, "coverages[].limits", report, top=False)
                report.duplicates_collapsed += 1
                out = [other for other in out if other is not row]
                joined += 1
        if len(out) != len(limits):
            coverage["limits"] = out
    return joined


def _join_partial_addresses(table: str, merged: list[dict[str, Any]], join: Callable[[dict[str, Any], dict[str, Any]], None],
                            report: MergedPolicy) -> list[dict[str, Any]]:
    """A location read as part of its address only (its state on one page, the
    whole address on another) joined to the one location whose address states
    every part it states alike, and more; flagged when several do. One no
    location owns is a location of its own - in the cycle 3 golds 97 locations
    print no street (a garaging city and state), none of them part of another's
    address - and is not flagged."""
    def parts(row: dict[str, Any]) -> dict[str, Any]:
        address = row.get("address")
        return {k: v for k, v in address.items() if _stated(v)} if isinstance(address, dict) else {}

    for row in [r for r in merged if not _stated(r.get("location_number"))]:
        mine = parts(row)
        if not mine or "street" in mine or not any(r is row for r in merged):
            continue
        owners = [other for other in merged if other is not row and len(parts(other)) > len(mine)
                  and all(key in parts(other) and _same_value(parts(other)[key], value, f"{table}[].address.{key}")
                          for key, value in mine.items())
                  and not _rows_conflict(other, row, table)]
        if len(owners) == 1:
            join(owners[0], row)
            report.joined_unidentified.append(table)
            merged = [r for r in merged if r is not row]
        elif len(owners) > 1:
            report._unjoined_rows.append((table, row))
    return merged


#: Tables :func:`join_owned_pieces` leaves alone: forms have their own join
#: (:func:`join_form_fragments`), and unit tables theirs (:func:`_merge_units`).
_OWNED_PIECES_SKIP = frozenset({FORMS_SECTION, "lob_parts", "locations", "buildings", "vehicles", "drivers",
                                "watercraft", "scheduled_items"})


def _shares_value(piece: dict[str, Any], row: dict[str, Any]) -> bool:
    """Whether ``piece`` states a printed value ``row`` states too, the same - in
    a nested block too: a party's rank and address read away from its name
    shares the address (gl, Utica First, 2026-12-07)."""
    for key, value in piece.items():
        if key.endswith("_id"):
            continue
        other = row.get(key)
        if _stated(value) and _stated(other) and normalize_text(str(values_view(value))) == normalize_text(
                str(values_view(other))):
            return True
        if (isinstance(value, dict) and isinstance(other, dict) and not is_field_value(value)
                and not is_field_value(other) and _shares_value(value, other)):
            return True
    return False


def _owned_pieces(rows: list[Any], path: str, report: MergedPolicy, lob: str | list[str] | None) -> list[Any]:
    """``rows`` with each piece that lacks the table's identifier joined to the
    one identified row that owns it; see :func:`join_owned_pieces`."""
    from common.schema_sections import array_key
    from contracts.rows import _infer_key_fields

    if not (rows and all(isinstance(r, dict) and not is_field_value(r) for r in rows)):
        return rows
    keys: tuple[str, ...] = tuple(array_key(path, lob) or ()) if "." not in path else ()
    keys = keys or _identifiers(rows) or tuple(_infer_key_fields(values_view(rows)))
    keys = tuple(k for k in keys if any(_stated(r.get(k)) for r in rows))
    if not keys:
        return rows

    def identified(row: dict[str, Any]) -> bool:
        return any(_stated(row.get(k)) for k in keys)

    owners_of = [row for row in rows if identified(row)]
    if len(owners_of) < 2:
        return rows
    joined: set[int] = set()
    for row in rows:
        if identified(row):
            continue
        owners = [o for o in owners_of if not _rows_conflict(o, row, path) and _shares_value(row, o)]
        if len(owners) == 1:
            _merge_into(owners[0], row, path, report, top=False, lob=lob)
            report.joined_unidentified.append(path)
            joined.add(id(row))
    return [row for row in rows if id(row) not in joined]


def join_owned_pieces(node: Any, report: MergedPolicy, lob: str | list[str] | None, path: str = "") -> None:
    """Row pieces that lack their table's identifier joined to their one owner, IN PLACE.

    A window that shows a row's figures but not its name teaches a piece with
    no identifier: a health plan's contribution on page 19 and its rate on page
    20, the plan named on page 4. The joins above match rows on an identifier,
    so the piece stayed a row of its own (health, 33 of 44 cycle 3 policies
    below 0.95 on the perfect-answer test). It joins the identified row that
    states one of its values the same and nothing different - a code or type
    included - when exactly one row does; otherwise it stays as it is. Only in
    a table with two or more identified rows; a table with one is left as it
    is (not measured). The identifier is the table's declared key (top level), else the
    merge's (:data:`JOIN_IDENTIFIERS`), else the one scoring pairs rows on.
    Forms and unit tables are left to their own joins.
    """
    if not isinstance(node, dict) or is_field_value(node):
        return
    for key in list(node):
        value = node[key]
        where = f"{path}.{key}" if path else str(key)
        if isinstance(value, list) and key not in _OWNED_PIECES_SKIP:
            for item in value:
                join_owned_pieces(item, report, lob, where)
            node[key] = _owned_pieces(value, where, report, lob)
        elif isinstance(value, dict):
            join_owned_pieces(value, report, lob, where)


def _limit_lines_within(smaller: list[Any], larger: list[Any]) -> bool:
    """Whether every limit line of ``smaller`` is one of ``larger``'s (by its values)."""
    lines = values_view(larger)
    return all(line in lines for line in values_view(smaller))


def _limits_apart(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two coverage rows both state limits and neither's lines each fit a line of the other's, a line
    fitting another when no value both state differs (an amount alone fits its line, as its wording alone does)."""
    mine = [line for line in a.get("limits") or [] if isinstance(line, dict)]
    other = [line for line in b.get("limits") or [] if isinstance(line, dict)]
    if not mine or not other:
        return False

    def within(lines: list[dict[str, Any]], among: list[dict[str, Any]]) -> bool:
        return all(any(not _disagree(line, them, "coverages[].limits") for them in among) for line in lines)

    return not within(mine, other) and not within(other, mine)


def _limits_fit(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two coverage rows' limits can be one coverage's: one has none, or one's lines are among the other's."""
    mine, other = a.get("limits") or [], b.get("limits") or []
    return not mine or not other or _limit_lines_within(mine, other) or _limit_lines_within(other, mine)


def _same_coverage(kept: Any, row: dict[str, Any], places: frozenset[str] = frozenset(),
                   parents: dict[str, str] | None = None) -> bool:
    """Whether ``row`` is the coverage ``kept`` read again: see :func:`join_overlapping_coverages`.
    ``places`` are the location ids: two rows that each link a unit other than a location share one of those, or
    they are the coverages of two units (buildings 1 and 2 at location 1). ``parents`` maps a building to its
    location: a link to the location is a link to its buildings' place."""
    if not isinstance(kept, dict):
        return False
    code, links, theirs = row.get("coverage_code"), set(row.get("applies_to") or []), set(kept.get("applies_to") or [])
    shared = _with_parents(links, parents) & _with_parents(theirs, parents)
    if not (code and kept.get("coverage_code") == code and links and shared):
        return False
    if links - places and theirs - places and not shared - places:
        return False
    return not _disagree(kept, row, "coverages") and _limits_fit(kept, row)


def _building_places(extraction: dict[str, Any]) -> dict[str, str]:
    """Each building's location, by id."""
    return {building["unit_id"]: building["location_ref"] for building in extraction.get("buildings") or []
            if isinstance(building, dict) and isinstance(building.get("unit_id"), str)
            and isinstance(building.get("location_ref"), str)}


def _with_parents(links: set[Any], parents: dict[str, str] | None) -> set[Any]:
    """``links`` with the location of each building among them."""
    return links | {parents[unit] for unit in links if parents and unit in parents}


def join_overlapping_coverages(extraction: dict[str, Any], report: MergedPolicy,
                               lob: str | list[str] | None) -> None:
    """One coverage read by two windows that each saw some of its units, joined IN PLACE.

    A coverage is keyed on its code and the units it applies to. Printed for ten
    vehicles across two pages, it was read by two windows that each linked the
    vehicles they saw - both seeing vehicles 6 and 7 on the shared page - and
    the two link lists made two keys: one coverage served as two rows (auto,
    Main Street America, 2026-12-07). Two rows of one code join when their
    links overlap, no value both state differs, and the limit lines of one are
    all among the other's (or one has none); the links are united and the fuller
    limits kept. Rows whose links do not overlap stay apart: one coverage on two
    vehicles printed apart may differ by vehicle. A shared location alone is no
    overlap when each row links a unit of its own: the coverages of buildings 1
    and 2, both at location 1, stayed one row (boppr, Leatherstocking, 2026-12-08).
    A window that saw fewer of a coverage's limit lines (a PIP row read once with
    its "separately stated" line and once without) is the same coverage (auto,
    Chenango Brokers, 2026-12-08). A link to a location overlaps a link to a
    building there: a window that did not hold the building links the coverage
    to its location (``policy_windows._buildings_as_locations``), and the same
    coverage read by a window holding the building is one coverage, linked to
    the building (boppr, Coterie, 2026-12-08).
    """
    rows = extraction.get("coverages")
    if not isinstance(rows, list):
        return
    places = frozenset(str(values_view(place.get("unit_id"))) for place in extraction.get("locations") or []
                       if isinstance(place, dict) and place.get("unit_id"))
    parents = _building_places(extraction)
    out: list[Any] = []
    for row in rows:
        if not isinstance(row, dict):
            out.append(row)
            continue
        mate = next((kept for kept in out if _same_coverage(kept, row, places, parents)), None)
        if mate is None:
            out.append(row)
            continue
        mine, theirs = mate.get("applies_to") or [], row.get("applies_to") or []
        united = list(dict.fromkeys([*mine, *theirs]))
        # A location one reading linked for want of the building the other linked: the building is the link.
        within = {parents[unit] for unit in united if unit in parents}
        united = [unit for unit in united if unit not in within or (unit in mine and unit in theirs)]
        fuller = max((mate.get("limits") or [], row.get("limits") or []), key=len)
        _merge_into(mate, row, "coverages", report, top=False, lob=lob)
        mate["applies_to"] = united
        if fuller:
            mate["limits"] = fuller
        report.duplicates_collapsed += 1
    extraction["coverages"] = out


def _name_unjoined(report: MergedPolicy) -> None:
    """Each unjoined fragment named by its place in the finished document."""
    extraction = report.extraction
    for table, row in report._unjoined_rows:
        if table == "coverages[].limits":
            for ci, coverage in enumerate(extraction.get("coverages") or []):
                limits = coverage.get("limits") if isinstance(coverage, dict) else None
                index = next((i for i, r in enumerate(limits or []) if r is row), None)
                if index is not None:
                    report.unjoined_fragments.append(f"coverages[{ci}].limits[{index}]")
            continue
        index = next((i for i, r in enumerate(extraction.get(table) or []) if r is row), None)
        if index is not None:
            report.unjoined_fragments.append(f"{table}[{index}]")
    report._unjoined_rows.clear()


def _form_identity(row: Any) -> tuple[str, str | None, str | None] | None:
    """A form row's identity for the merge: ``(number, MM/YY, YY)``.

    The number without the edition it may carry (label_rules.split_form_edition,
    the rule the labels follow), normalised; the edition as month and year
    (label_rules.edition_mm_yy) from the edition field or, failing that, the
    number; and its year alone, from either, for an edition printed as a year
    ("2018"). ``None`` for a row with no form number - joined as before.

    A number is not split when the row states its own edition and the digits the
    split would take for one name another: those digits are the form's number.
    Split regardless, "PI PR 01 20" with edition "05 24" was "PI PR" of 05/24, and
    every "PI PR" form of that edition - "PI PR 01 00", "PI PR 01 20", "PI PR 01 30"
    - one row (package policies, Lloyd's and Concert Specialty, 2026-12-08).
    """
    from contracts.label_rules import edition_mm_yy, split_form_edition

    if not isinstance(row, dict):
        return None
    number = values_view(row.get("form_number"))
    if not isinstance(number, str) or not number.strip():
        return None
    edition = values_view(row.get("edition_date"))
    stated = edition_mm_yy(edition)
    stated_year = stated[-2:] if stated else None
    if stated_year is None and edition is not None:
        found = re.search(r"\b(?:19|20)(\d\d)\b", str(edition))
        stated_year = found.group(1) if found else None
    split = split_form_edition(number)
    if split and ((stated and split[2] != stated) or (not stated and stated_year and split[2][-2:] != stated_year)):
        split = None
    base, from_number = (split[0], split[2]) if split else (number, None)
    # Its letters and digits alone: the forms schedule prints "IL0017" and the form's own page "IL 00 17" - one form,
    # which stayed two rows (v4's gate, Western World: IL0017/IL 00 17, CG2139/CG 21 39, 2026-11-19).
    base = re.sub(r"[^0-9a-z]", "", normalize_text(base) or "")
    if not base:
        return None
    month_year = stated or from_number
    year = month_year[-2:] if month_year else stated_year
    return base, month_year, year


def _form_identities(row: Any) -> list[tuple[str, str | None, str | None]]:
    """Every reading of a form row's number the merge files it under: :func:`_form_identity`, and - for a row stating
    no edition of its own, whose number the split cut - the number whole, with no edition. Read with its edition
    ("DEC MA 0502", 01/11) a number is not cut; read without one, "DEC MA 0502" was "DEC MA" of 05/02, and the two
    readings of one form were two rows (inland marine, Arch, 2026-12-08)."""
    from contracts.label_rules import split_form_edition

    form = _form_identity(row)
    if form is None:
        return []
    readings = [form]
    number = values_view(row.get("form_number"))
    if values_view(row.get("edition_date")) in (None, "") and split_form_edition(number):
        whole = re.sub(r"[^0-9a-z]", "", normalize_text(number) or "")
        if whole and whole != form[0]:
            readings.append((whole, None, None))
    return readings


def _reading(row: Any, base: str) -> tuple[str, str | None, str | None] | None:
    """``row``'s reading of its number filed under ``base`` (:func:`_form_identities`)."""
    return next((form for form in _form_identities(row) if form[0] == base), None)


def _editions_conflict(a: tuple[str, str | None, str | None] | None,
                       b: tuple[str, str | None, str | None] | None) -> bool:
    """Whether two readings of one form number name different editions:
    both give a month and year and they differ, or both give a year and it
    differs. An edition one side does not state is no conflict."""
    if a is None or b is None:
        return True
    if a[1] and b[1]:
        return a[1] != b[1]
    if a[2] and b[2]:
        return a[2] != b[2]
    return False


#: Identifiers strong enough to join two windows' rows on. Scoring may match on
#: weaker ones (``description``, ``state``, ``label``, ``rank``) because a wrong
#: match there costs one comparison; a wrong JOIN merges two real rows into one
#: and loses the second, so the merge only trusts a value that names one row.
JOIN_IDENTIFIERS: frozenset[str] = frozenset({
    "claim_number", "policy_number", "form_number", "vin", "vin_or_hull_id",
    "hull_identification_number", "serial_number", "loan_number", "license_number",
    "docket_number", "vehicle_number", "driver_number", "unit_number", "motor_number",
    "item_number", "installment_number", "location_number", "building_number",
    "structure_number", "residence_number", "object_number", "agreement_number",
    "coverage_code", "coverage_name", "endorsement_name", "discount_name", "name",
    "individual_name", "entity_name",
    # A benefit plan's printed name (health: "Statutory Benefits", "Paid Family
    # Leave Rider"): left out, a plan read by three windows stayed three rows.
    "plan_name",
})


def _attach_unidentified(node: Any, path: str, report: MergedPolicy, *, top: bool) -> Any:
    """Join rows that carry no identifier to the single identified row of their table.

    A row read across two windows comes back in two parts, and the part from the
    window that does not show the identifier (a vehicle's coverages, a page after
    its VIN) has nothing to be matched on. When the table holds exactly ONE
    identified row, the fragment is that row's; with two or more it is left as it
    is - which row owns it cannot be known. Tables inside a line block only: a
    top-level section's declared key already says what its rows are matched on.
    A fragment that states a different value for a field the row also states is
    never joined.
    """
    from contracts.rows import ROW_IDENTIFIERS

    if is_field_value(node):
        return node
    if isinstance(node, dict):
        for key, value in node.items():
            node[key] = _attach_unidentified(value, f"{path}.{key}", report, top=False)
        return node
    if not (isinstance(node, list) and node and all(isinstance(r, dict) and not is_field_value(r) for r in node)):
        return node
    rows = [_attach_unidentified(row, f"{path}[{i}]", report, top=False) for i, row in enumerate(node)]
    if top:
        return rows

    def stated(row: dict[str, Any], name: str) -> bool:
        return is_field_value(row.get(name)) and values_view(row[name]) not in (None, "")

    name = next((n for n in ROW_IDENTIFIERS if n in JOIN_IDENTIFIERS and any(stated(r, n) for r in rows)), None)
    if name is None:
        return rows
    identified = [i for i, row in enumerate(rows) if stated(row, name)]
    if len(identified) != 1:
        return rows
    owner = rows[identified[0]]
    out = []
    for row in rows:
        if row is owner or _disagree(owner, row, path):
            out.append(row)
            continue
        # In place: the owner keeps its position, and its envelopes their spans.
        _merge_into(owner, row, path, report, top=False)
        report.joined_unidentified.append(path)
    return out


def _identifiers(rows: list[Any]) -> tuple[str, ...]:
    """The strong identifier these rows carry, as scoring infers it; ``()``
    when none is filled in most rows - those rows join only when identical."""
    from contracts.rows import _infer_key_fields

    if not rows or not all(isinstance(r, dict) for r in rows):
        return ()
    keys = _infer_key_fields(values_view(rows))
    return tuple(k for k in keys if k in JOIN_IDENTIFIERS)


def _disagree(a: dict[str, Any], b: dict[str, Any], path: str) -> bool:
    """Whether two rows state a different value for any field both carry, in a
    nested block too (an address). Compared on the row's own values alone, two
    lenders of one name - "M&T Bank" at a Buffalo PO box and at a Baltimore one -
    were one party, and the second address was lost (auto, 2026-12-07)."""
    for key, value in a.items():
        other = b.get(key)
        if is_field_value(value) and is_field_value(other):
            stated = (values_view(value), values_view(other))
            if None not in stated and not _same_value(value, other, f"{path}[].{key}"):
                return True
        elif (isinstance(value, dict) and isinstance(other, dict) and not is_field_value(value)
              and not is_field_value(other) and _disagree(value, other, f"{path}.{key}")):
            return True
    return False


def _merge_order(windows: list[PolicyWindow], groups: tuple[str, ...]) -> list[PolicyWindow]:
    """``windows`` in the order they are merged (rule 1): by group, the window
    the declarations lead first within its group, then by first page."""
    rank = {name: index for index, name in enumerate(groups)}
    return sorted(windows, key=lambda w: (rank.get(w.group, len(rank)), not w.leads, min(w.pages or [0])))


def merge_policy_windows(
    windows: list[PolicyWindow], lob: str | list[str] | None = None
) -> MergedPolicy:
    """One canonical model-form document from a policy's windows.

    ``windows`` are merged in group order — :func:`common.schema_sections.group_names`
    order, which puts ``decl`` first — the window the declarations lead first
    within its group, then page order (:func:`_merge_order`), whatever order
    they arrive in. ``lob`` selects the common-model merge for a SPEC_21 line.
    """
    from common.schema_sections import group_names
    from common.schemas import is_common_model

    # Merged from copies: the merge edits what it merges in place (rows folded into the first window's, page lists
    # joined, ids namespaced), and scoring merges the same answers twice and saves them after (2026-11-11: a run's
    # saved answers were the merged-into ones, and its window score could not be re-made from them).
    windows = [dataclasses.replace(window, extraction=copy.deepcopy(window.extraction)) for window in windows]
    for window in windows:
        rejoin_cut_wc_numbers(window.extraction)

    # No line is the fallback, which composes the common model too.
    if is_common_model("policy", None, lob):
        return _merge_common_model(windows, lob)

    # The line named throughout: no line is the fallback, read with the
    # common-model profile, whose groups and row keys are not this line's.
    ordered = _merge_order(windows, group_names(lob))

    by_id: dict[int, Any] = {}
    report = MergedPolicy()
    for window in ordered:
        _index_spans(window.extraction, "", window.spans, by_id)
        for key, value in window.extraction.items():
            if key in report.extraction:
                report.extraction[key] = _merge_into(
                    report.extraction[key], value, key, report, top=True, lob=lob
                )
            else:
                report.extraction[key] = (
                    _dedupe(value, key, key, report, lob=lob) if isinstance(value, list) else value
                )

    # Once, on the finished document: only then is it known how many rows a
    # table has, and so whether a fragment has exactly one row it can belong to.
    for key, value in report.extraction.items():
        report.extraction[key] = _attach_unidentified(value, key, report, top=True)
    join_split_limits(report.extraction)
    report.duplicates_collapsed += join_form_fragments(report.extraction, report)
    join_limit_fragments(report.extraction, report)
    report.duplicates_collapsed += join_repeated_rating_rows(report.extraction)
    _name_unjoined(report)

    _collect_spans(report.extraction, "", by_id, report.spans)
    # Counted once, on the result: arrays are re-deduplicated as each window
    # merges in, so counting inside _dedupe would count one row several times.
    from common.schema_sections import array_key

    report.unkeyed_rows = sum(
        1
        for section, rows in report.extraction.items()
        if isinstance(rows, list) and array_key(section, lob)
        for row in rows
        if _row_key(row, array_key(section, lob), section) is None
    )
    if report.conflicts:
        log.info("merged %d policy windows with %d conflict(s)", len(windows), len(report.conflicts))
    return report


# --------------------------------------------------------------------------
# Common-model lines (SPEC_21)
# --------------------------------------------------------------------------


#: Tables whose rows refer to units and are joined on the line's keys once every
#: reference names a merged unit. A row whose reference its window could not
#: write (the unit was read elsewhere) still joins the one row it matches.
_REFERRING_TABLES = ("coverages", "deductibles", "interested_parties", "rating_exposures",
                     "rating_modifiers", "underlying_insurance")


#: Joins one unit row into another, recording what the joined row held.
_Join = Callable[[dict[str, Any], dict[str, Any]], None]


def _drop_shared_page_rows(ordered: list[PolicyWindow], units: frozenset[str]) -> int:
    """Rows read twice because two windows of a group share a page (a split
    run overlaps, ``run_overlap_pages``), dropped from one of them; the number
    dropped.

    A row the later window holds only on the shared pages is the earlier
    window's row, read again - dropped when the earlier window holds a row
    agreeing on its values. Then a fragment the earlier window holds only on
    the shared pages (a coverage's name at the foot of the page) is dropped
    where the later window holds the row whole. Left in, the second copy has
    lost what the shared page does not show - the vehicle or boat its row
    applies to, read in the other window - and the merge cannot tell which
    unit's row it is: two boats' identical coverage lines stayed unmatched.
    Spans were taken from the windows already; dropping a row moves no other.

    Never a unit's row (``units``: a vehicle, a building): other rows of its
    window refer to it by id, and dropped it left them pointing at nothing.
    Units are joined on their own keys (:func:`_merge_units`), before this
    runs, so the links compared here name merged units.
    """
    dropped = 0
    groups: dict[str, list[PolicyWindow]] = {}
    for window in ordered:
        groups.setdefault(window.group, []).append(window)
    for windows in groups.values():
        for earlier, later in zip(windows, windows[1:], strict=False):
            shared = {int(p) for p in earlier.pages} & {int(p) for p in later.pages}
            if shared:
                dropped += (_drop_read_again(later, earlier, shared, units)
                            + _drop_read_again(earlier, later, shared, units))
    return dropped


def _drop_read_again(window: PolicyWindow, other: PolicyWindow, shared: set[int], units: frozenset[str]) -> int:
    dropped = 0
    for table, rows in list(window.extraction.items()):
        if not isinstance(rows, list) or table in units:
            continue
        others = [row for row in other.extraction.get(table) or [] if isinstance(row, dict)]
        # Compared with what the other row reads on the shared pages only: a
        # coverage of the same name printed for another vehicle on another page
        # is not this row.
        theirs = [_row_values(row, within=shared) for row in others]
        kept = []
        used: set[int] = set()
        for row in rows:
            mine = _row_values(row) if isinstance(row, dict) else None
            match = None
            if mine and _cited_within(row, shared):
                # One copy per row of the other window, and only a row whose
                # links agree - veh_3's and veh_4's identical coverage lines are
                # two rows - preferring the one that names the same units.
                fits = [(_link_fit(row, o), -i, o) for i, (o, their) in enumerate(zip(others, theirs, strict=True))
                        if id(o) not in used and not (mine - their)]
                fits = [fit for fit in fits if fit[0] is not None]
                match = max(fits, key=lambda fit: fit[:2])[2] if fits else None
            if match is not None:
                used.add(id(match))
                # The copy dropped may be the one that names the row's unit -
                # the window that shows the vehicle - which the kept copy could
                # not: its links go to the kept row.
                for key, value in row.items():
                    if match.get(key) in (None, "", []) and isinstance(value, (str, list)) and not any(
                            is_field_value(v) or isinstance(v, dict) for v in (value if isinstance(value, list) else [])):
                        match[key] = value
                dropped += 1
                continue
            kept.append(row)
        if len(kept) != len(rows):
            window.extraction[table] = kept
    return dropped


def _link_fit(row: dict[str, Any], other: dict[str, Any]) -> int | None:
    """How many links ``row`` and ``other`` both state alike; ``None`` when one
    they both state differs (they are rows of different units)."""
    same = 0
    for key, value in row.items():
        theirs = other.get(key)
        if key.endswith("_id") or not _is_link(value) or not _is_link(theirs) or value in (None, "", []) \
                or theirs in (None, "", []):
            continue                      # a row's own id is its window's numbering
        if value != theirs:
            return None
        same += 1
    return same


def _is_link(value: Any) -> bool:
    """A structural value: an id, a code or a list of them, never a printed one."""
    return isinstance(value, str) or (isinstance(value, list) and all(isinstance(v, str) for v in value))


def _row_values(row: Any, path: str = "", *, within: set[int] | None = None) -> Counter:
    """A row's printed values as ``(field path without positions, normalised
    text)`` - those citing a page of ``within``, when given."""
    out: Counter = Counter()
    if is_field_value(row):
        raw = row.get("raw") if row.get("raw") not in (None, "") else row.get("parsed")
        cited = {int(p) for p in row.get("page_ref") or [] if str(p).lstrip("-").isdigit()}
        if raw not in (None, "") and (within is None or cited & within):
            out[(path, normalize_text(str(raw)))] += 1
    elif isinstance(row, dict):
        for key, value in row.items():
            out += _row_values(value, f"{path}.{key}" if path else key, within=within)
    elif isinstance(row, list):
        for item in row:
            out += _row_values(item, f"{path}[]", within=within)
    return out


def _cited_within(node: Any, pages: set[int]) -> bool:
    """Whether every value in ``node`` cites only ``pages`` (and one at least does)."""
    refs: list[set[int]] = []

    def walk(item: Any) -> None:
        if is_field_value(item):
            refs.append({int(p) for p in item.get("page_ref") or [] if str(p).lstrip("-").isdigit()})
        elif isinstance(item, dict):
            for value in item.values():
                walk(value)
        elif isinstance(item, list):
            for value in item:
                walk(value)

    walk(node)
    return bool(refs) and all(ref and ref <= pages for ref in refs)


def _merge_common_model(windows: list[PolicyWindow], lob: str | list[str]) -> MergedPolicy:
    from common.schema_sections import group_names, references, structural_ids
    from common.structural_ids import renumber_structural_ids

    ordered = _merge_order(windows, group_names(lob))
    ids, refs = structural_ids(lob), references(lob)

    by_id: dict[int, Any] = {}
    report = MergedPolicy()
    for index, window in enumerate(ordered):
        _index_spans(window.extraction, "", window.spans, by_id)
        # Ids are numbered within a window: veh_1 of one window is not veh_1 of
        # the next. Namespaced, they cannot be mistaken for each other.
        _namespace(window.extraction, f"w{index}", ids, refs)
        for value in window.extraction.values():
            for row in value if isinstance(value, list) else ():
                if isinstance(row, dict):
                    report._row_windows[id(row)] = frozenset({index})
    referenced = frozenset(_referenced_ids([w.extraction for w in ordered], refs))

    # Units first, in the section map's order: a table referred to (lob_parts,
    # locations) is merged before the tables that refer to it.
    aliases: dict[str, str] = {}
    units = [table for table in ids if table != "coverages"]
    for table in units:
        rows = [row for w in ordered for row in w.extraction.get(table) or [] if isinstance(row, dict)]
        if not rows:
            continue
        for row in rows:
            _rewrite_references(row, aliases, refs)
        _number_twins(table, rows, ids[table]["field"], lob, referenced)
        report.extraction[table] = _merge_units(table, rows, ids[table]["field"], lob, aliases, report)
        for row in report.extraction[table]:
            row.pop(_TWIN, None)

    for window in ordered:
        _rewrite_references(window.extraction, aliases, refs)
    # With every link now naming a merged unit, a row read twice through a
    # shared page can be told from another unit's identical row.
    report.duplicates_collapsed += _drop_shared_page_rows(ordered, frozenset(units))
    for window in ordered:
        for key, value in window.extraction.items():
            if key in units:
                continue
            if key in report.extraction:
                report.extraction[key] = _merge_into(
                    report.extraction[key], value, key, report, top=True, lob=lob)
            else:
                report.extraction[key] = (
                    _dedupe(value, key, key, report, lob=lob) if isinstance(value, list) else value)

    for table in _REFERRING_TABLES:
        if isinstance(report.extraction.get(table), list):
            report.extraction[table] = _join_unreferenced(
                report.extraction[table], table, lob, refs, report)
    report.duplicates_collapsed += join_form_fragments(report.extraction, report)

    # One numbering for the whole document, in printed order, by the function
    # training numbers each window with. In place: spans follow the envelopes.
    _merged, numbered = renumber_structural_ids(
        report.extraction, lob, assign=("coverage_id",), in_place=True)
    report.dangling_references.extend(numbered.dangling)
    report.dangling_references.extend(link_unit_numbers(report.extraction))
    join_split_limits(report.extraction)
    join_limit_fragments(report.extraction, report)
    report.duplicates_collapsed += join_repeated_rating_rows(report.extraction)
    join_owned_pieces(report.extraction, report, lob)
    join_overlapping_coverages(report.extraction, report, lob)
    _name_unjoined(report)

    _collect_spans(report.extraction, "", by_id, report.spans)
    from common.schema_sections import array_key

    report.unkeyed_rows = sum(
        1
        for section, rows in report.extraction.items()
        if isinstance(rows, list) and array_key(section, lob)
        for row in rows
        if _row_key(row, array_key(section, lob), section) is None
    )
    return report


def _namespace(extraction: dict[str, Any], prefix: str, ids: dict[str, Any],
               refs: dict[str, tuple[str, ...]]) -> None:
    """Prefix every id and every reference in one window's answer, in place."""
    for table, spec in ids.items():
        for row in extraction.get(table) or []:
            if isinstance(row, dict) and isinstance(row.get(spec["field"]), str):
                row[spec["field"]] = f"{prefix}/{row[spec['field']]}"

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key in refs:
                    if isinstance(value, list):
                        node[key] = [f"{prefix}/{v}" if isinstance(v, str) else v for v in value]
                    elif isinstance(value, str):
                        node[key] = f"{prefix}/{value}"
                else:
                    walk(value)

    walk(extraction)


def _rewrite_references(node: Any, aliases: dict[str, str], refs: dict[str, tuple[str, ...]]) -> None:
    """Every reference rewritten to the merged row it now names, in place."""
    def final(value: Any) -> Any:
        seen = set()
        while isinstance(value, str) and value in aliases and value not in seen:
            seen.add(value)
            value = aliases[value]
        return value

    if isinstance(node, list):
        for item in node:
            _rewrite_references(item, aliases, refs)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key in refs:
                if isinstance(value, list):
                    node[key] = list(dict.fromkeys(final(v) for v in value))
                else:
                    node[key] = final(value)
            else:
                _rewrite_references(value, aliases, refs)


def _merge_units(table: str, rows: list[dict[str, Any]], id_field: str, lob: str | list[str],
                 aliases: dict[str, str], report: MergedPolicy) -> list[dict[str, Any]]:
    """One row per unit; a joined row's id becomes an alias of the kept row's.

    Two rows are one unit when the first unit key both state agrees and no
    value both state differs (:func:`_one_unit`). The rows are joined in two
    stages, so that page order never decides which unit a row joins:

    1. **On the keys that name a unit** - a VIN, a vehicle or location number,
       a building's place at its location - to a fixed point. A row that joins
       can make its unit match rows kept earlier - a VIN-only row and a
       number-only row meet once a row states both - so the grown row takes in
       every such row, until none is left.
    2. **Then on the keys that only describe one** - a year, make and model,
       which two vehicles can share - with every unit of stage 1 in view
       (:func:`_join_descriptive`). A fragment read before two 2020 Honda Civics
       sees both of them, as one read after them does.

    In either stage a row joins only when what it matches is one unit: a row
    matching two units known to differ is kept apart and flagged
    ``ambiguous_unit``. So ``#1 2020 Honda Civic`` joins the VIN-A vehicle
    numbered 1 in stage 1, and is never weighed against the VIN-B Civic it
    matches only on the model.

    A row stating no unit key is then placed where only one place fits
    (:func:`_join_keyless`), or joins the table's only keyed row, when there
    is exactly one; both flagged, as the self-contained merge does for a
    fragment. One left a unit of its own beside two or more keyed rows is
    flagged ``unplaced_fragment``.
    """
    from common.structural_ids import unit_key

    # The windows each kept row holds: its own, and every one a row joined
    # into it came from. Two rows holding one window are two rows that window
    # wrote, whatever was joined into them since.
    windows: dict[int, frozenset[str]] = {}
    for row in rows:
        window = _window_of(row, id_field)
        windows[id(row)] = frozenset({window} if window is not None else ())

    def join(kept: dict[str, Any], other: dict[str, Any]) -> None:
        windows[id(kept)] = windows[id(kept)] | windows[id(other)]
        _join_unit(kept, other, id_field, table, aliases, report, lob)

    merged: list[dict[str, Any]] = []
    for row in rows:
        candidates = _unit_candidates(table, row, merged, lob, descriptive=False)
        if not candidates:
            merged.append(row)
            if candidates is None:
                report.ambiguous_units.append(table)
            continue
        # One unit, or several rows not known to differ that this row shows to
        # be one (it states a key of each): all joined, and the grown row takes
        # in the rest.
        target = candidates[0]
        join(target, row)
        for other in candidates[1:]:
            join(target, other)
        merged[:] = [kept for kept in merged if not any(kept is other for other in candidates[1:])]
        _absorb(target, merged, table, lob, join)
    while True:
        before = len(merged)
        for target in list(merged):
            if any(kept is target for kept in merged):
                _absorb(target, merged, table, lob, join)
        if len(merged) == before:
            break

    merged = _join_descriptive(table, merged, lob, join, report)
    merged = _join_keyless(table, merged, id_field, lob, join, windows, report)
    merged = _join_same_vin(table, merged, join)
    if table == "locations":
        merged = _join_partial_addresses(table, merged, join, report)

    keyed = [row for row in merged if unit_key(table, row, lob) is not None]
    if len(keyed) != 1:
        if len(keyed) > 1 and any(unit_key(table, row, lob) is None for row in merged):
            report.unplaced_fragments.append(table)
        return merged
    owner, out = keyed[0], []
    for row in merged:
        if row is not owner and unit_key(table, row, lob) is None and not _disagree(owner, row, table):
            join(owner, row)
            report.joined_unidentified.append(table)
        else:
            out.append(row)
    return out


#: The shortest VIN two rows are joined on: a full one is 17 characters; a "last 4" is no vehicle's own.
_VIN_MIN_LENGTH = 11


def _cited(envelope: Any) -> set[int]:
    if not is_field_value(envelope):
        return set()
    return {int(p) for p in envelope.get("page_ref") or [] if str(p).lstrip("-").isdigit()}


def _join_same_vin(table: str, merged: list[dict[str, Any]],
                   join: Callable[[dict[str, Any], dict[str, Any]], None]) -> list[dict[str, Any]]:
    """Rows of one VIN that differ only in their vehicle number, joined under the number printed beside the VIN.

    One vehicle read as two (smoke check 2026-12-13, auto policy_0002): VIN 1GTR9AEF9MZ118307 numbered "1" from page
    1's "Vehicle 001 Is Eliminated" and "2" from page 7's schedule, where the number sits on the VIN's own row. The
    unit merge keeps them apart, rightly, for it cannot know which number is the vehicle's. Here the number whose page
    is one the row's VIN is cited on is taken as the vehicle's: when exactly one row of the VIN has such a number, the
    others join it, their own number dropped. Any other value both state that differs, or no single such row, and
    they stay apart, as before: a wrong join loses a real vehicle.
    """
    if not any(isinstance(row, dict) and "vin" in row for row in merged):
        return merged
    by_vin: dict[str, list[dict[str, Any]]] = {}
    for row in merged:
        vin = re.sub(r"[^0-9A-Z]", "", str(values_view(row.get("vin")) or "").upper())
        if len(vin) >= _VIN_MIN_LENGTH:
            by_vin.setdefault(vin, []).append(row)
    gone: list[dict[str, Any]] = []
    for rows in by_vin.values():
        if len(rows) < 2:
            continue
        beside = [row for row in rows if _cited(row.get("vehicle_number")) & _cited(row.get("vin"))]
        if len(beside) != 1:
            continue
        winner = beside[0]
        others = [row for row in rows if row is not winner]
        unnumbered = [{k: v for k, v in row.items() if k != "vehicle_number"} for row in (winner, *others)]
        if any(_disagree(unnumbered[0], other, table) or _disagree(other, unnumbered[0], table)
               for other in unnumbered[1:]):
            continue
        for other in others:
            log.info("vehicle %r joined to vehicle %r of the same VIN: the number printed beside the VIN wins",
                     values_view(other.get("vehicle_number")), values_view(winner.get("vehicle_number")))
            other.pop("vehicle_number", None)
            join(winner, other)
            gone.append(other)
    return [row for row in merged if not any(row is other for other in gone)]


def _one_unit(table: str, a: dict[str, Any], b: dict[str, Any], lob: str | list[str]) -> bool:
    """Whether two unit rows are known to be one unit: the first unit key both
    state agrees, and no value both state differs. A part is its line, so two
    parts of one line are one part even when their titles differ - the
    difference is a recorded conflict, never a second part."""
    if not _same_unit(table, a, b, lob) or _twins_differ(a, b):
        return False
    return table == "lob_parts" or not _disagree(a, b, table)


def _may_be_one(table: str, a: dict[str, Any], b: dict[str, Any], lob: str | list[str]) -> bool:
    """Whether two kept unit rows could still be one unit: no key both state
    differs, and no value both state differs."""
    return _same_unit(table, a, b, lob) is not False and not _twins_differ(a, b) and not _disagree(a, b, table)


def _same_unit(table: str, a: dict[str, Any], b: dict[str, Any], lob: str | list[str]) -> bool | None:
    """:func:`common.structural_ids.same_unit`, with a location's address compared on the parts both state.

    The address is a location's key when it has no number, compared whole: one address read with its county on
    the declarations and without it on later pages was two locations, and the postal code read alone on page 3
    a third, owned by neither (boppr, Utica First, 2026-12-08). Two addresses that each state a street are one
    place when every part both state agrees. Scoring compares as before: only the merge reads it this way."""
    from common.schema_sections import unit_keys
    from common.structural_ids import deciding_key, same_unit

    decided = same_unit(table, a, b, lob)
    if decided is not False or table != "locations":
        return decided
    keys = unit_keys(lob).get(table, ())
    if "address" not in keys or deciding_key(table, a, b, lob) != keys.index("address"):
        return decided
    return _same_address(a.get("address"), b.get("address"))


def _same_address(a: Any, b: Any) -> bool:
    """Whether two addresses, each stating a street, agree on every part both state."""
    first, second = values_view(a), values_view(b)
    if not (isinstance(first, dict) and isinstance(second, dict)):
        return False
    shared = [key for key in first if first.get(key) not in (None, "") and second.get(key) not in (None, "")]
    if "street" not in shared:
        return False
    return all(normalize_text(str(first[key])) == normalize_text(str(second[key])) for key in shared)


#: A unit row's place among the rows one window wrote alike (:func:`_number_twins`); removed when its table is merged.
_TWIN = "_twin"


def _twins_differ(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two unit rows hold different places among rows a window wrote alike: two units."""
    first, second = a.get(_TWIN), b.get(_TWIN)
    return first is not None and second is not None and first != second


def _referenced_ids(extractions: list[Any], refs: dict[str, tuple[str, ...]]) -> set[str]:
    """Every id a reference names in these answers (namespaced: ``w0/loc_2``)."""
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key in refs:
                    found.update(v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str))
                else:
                    walk(value)

    walk(extractions)
    return found


def _number_twins(table: str, rows: list[dict[str, Any]], id_field: str, lob: str | list[str],
                  referenced: frozenset[str]) -> None:
    """Rows one window wrote alike, each named by another row of that window, numbered in order, in place.

    Three facilities at one address, with no location number, each with its own limits, were one location: the
    unit key, the address, was the same, and every coverage then folded into one row (inland marine, RT
    Specialty, 2026-12-08). Each row a window wrote, that the window's other rows name apart, is a unit of its
    own; another window's rows alike pair with them in order, as each window reads one schedule in its order. A
    row stating the table's first key (a location number, a VIN) is identified by it, and not numbered; nor is a
    row nothing names - one window's row written twice."""
    from common.schema_sections import unit_keys
    from common.structural_ids import unit_key

    keys = unit_keys(lob).get(table, ())
    if not keys:
        return
    first = tuple(keys[0]) if isinstance(keys[0], (list, tuple)) else (keys[0],)
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = unit_key(table, row, lob)
        window = _window_of(row, id_field)
        if key is None or window is None or key[1] == first or row.get(id_field) not in referenced:
            continue
        groups.setdefault((window, key), []).append(row)
    for group in groups.values():
        if len(group) > 1:
            for place, row in enumerate(group, 1):
                row[_TWIN] = place


def _match(table: str, a: dict[str, Any], b: dict[str, Any], lob: str | list[str],
           *, descriptive: bool) -> int | None:
    """The rank of the unit key on which two rows are one unit (0 the
    strongest), when that key is of the kind asked for - one that describes a
    unit, or one that names it; ``None`` otherwise."""
    from common.structural_ids import deciding_key, descriptive_key

    if not _one_unit(table, a, b, lob):
        return None
    rank = deciding_key(table, a, b, lob)
    if rank is None or descriptive_key(table, rank, lob) != descriptive:
        return None
    return rank


def _unit_candidates(table: str, row: dict[str, Any], merged: list[dict[str, Any]], lob: str | list[str],
                     *, descriptive: bool) -> list[dict[str, Any]] | None:
    """The kept rows ``row`` is one unit with on this stage's keys, in kept
    order; ``None`` when they are units known to differ - which one it is
    cannot be known.

    A candidate matched on a weaker key than another candidate known to differ
    from it is dropped: the row states the stronger key's value, and the unit
    holding that value is not the weaker match. A row stating VIN-A and number
    1 is the VIN-A vehicle, not another vehicle numbered 1.
    """
    ranked = []
    for kept in merged:
        if kept is not row:
            rank = _match(table, kept, row, lob, descriptive=descriptive)
            if rank is not None:
                ranked.append((kept, rank))
    candidates = [kept for kept, rank in ranked
                  if not any(stronger < rank and not _may_be_one(table, other, kept, lob)
                             for other, stronger in ranked)]
    if any(not _may_be_one(table, a, b, lob) for i, a in enumerate(candidates) for b in candidates[i + 1:]):
        return None
    return candidates


def _absorb(target: dict[str, Any], merged: list[dict[str, Any]], table: str, lob: str | list[str],
            join: _Join) -> None:
    """Join into ``target``, in place in ``merged``, every other kept row it is
    now one unit with on a key that names a unit, until none is left. A row
    that is also one unit with a third kept row is not ``target``'s to take:
    which it is cannot be known."""
    def one(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return _match(table, a, b, lob, descriptive=False) is not None

    while True:
        other = next((row for row in merged if row is not target and one(target, row)
                      and not any(kept is not target and kept is not row and one(kept, row)
                                  for kept in merged)), None)
        if other is None:
            return
        join(target, other)
        merged[:] = [row for row in merged if row is not other]


def _join_descriptive(table: str, merged: list[dict[str, Any]], lob: str | list[str], join: _Join,
                      report: MergedPolicy) -> list[dict[str, Any]]:
    """Rows that are one unit only on a key that describes it (a year, make and
    model), joined with every unit in view.

    Each row's candidates are found among all the units the first stage left,
    before any is joined here, so the order rows were read in plays no part.
    Two rows join when each is the other's candidate and neither matches units
    known to differ: a 2020 Honda Civic fragment beside two 2020 Honda Civics
    joins neither, and neither of them takes it, whichever came first.
    """
    candidates = {id(row): _unit_candidates(table, row, merged, lob, descriptive=True)
                  for row in merged}
    for row in merged:
        if candidates[id(row)] is None:
            report.ambiguous_units.append(table)

    def joins(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return all(candidates[id(x)] is not None and any(c is y for c in candidates[id(x)])
                   for x, y in ((a, b), (b, a)))

    # The rows that join, as groups in kept order: each group is one unit.
    groups: list[list[dict[str, Any]]] = []
    for row in merged:
        linked = [group for group in groups if any(joins(member, row) for member in group)]
        for group in linked:
            groups.remove(group)
        groups.append([member for group in linked for member in group] + [row])
    out = list(merged)
    for group in groups:
        if len(group) < 2:
            continue
        group.sort(key=lambda r: next(i for i, kept in enumerate(merged) if kept is r))
        if any(not _may_be_one(table, a, b, lob) for i, a in enumerate(group) for b in group[i + 1:]):
            report.ambiguous_units.append(table)
            continue
        for other in group[1:]:
            join(group[0], other)
        out = [row for row in out if not any(row is other for other in group[1:])]
    return out


def _window_of(row: dict[str, Any], id_field: str) -> str | None:
    """The window a unit row came from: its id's namespace (``w2/bldg_1``)."""
    value = row.get(id_field)
    return value.split("/", 1)[0] if isinstance(value, str) and "/" in value else None


def _join_keyless(table: str, merged: list[dict[str, Any]], id_field: str, lob: str | list[str],
                  join_unit: _Join, windows: dict[int, frozenset[str]],
                  report: MergedPolicy) -> list[dict[str, Any]]:
    """Rows stating no unit key, joined where only one reading fits. Flagged.

    * Two read in different windows with the same values are one row re-read.
    * A table whose unit key holds a reference (a building is its location and
      its number): a dwelling rarely prints a building number, so the rows at
      one location join into one when none states a key, the location has no
      keyed row of the table, no two disagree, and no window wrote two of them
      - two from one window are two buildings.
    * A row naming no such reference joins the table's only other row, when
      nothing disagrees.

    Two rows from one window are never joined here: the window wrote two. A
    row's windows are every window it holds (``windows``), so a dwelling one
    window re-read from another is still that window's when the same window's
    second structure is placed.
    """
    from common.schema_sections import references, unit_keys
    from common.structural_ids import unit_key

    def keyless(row: dict[str, Any]) -> bool:
        return unit_key(table, row, lob) is None

    def join(kept: dict[str, Any], other: dict[str, Any]) -> None:
        join_unit(kept, other)
        report.joined_unidentified.append(table)
        merged[:] = [row for row in merged if row is not other]

    def apart(rows: list[dict[str, Any]]) -> bool:
        """Whether no two rows hold a window in common (a row whose window is
        unknown is taken as sharing one)."""
        held = [windows.get(id(row), frozenset()) for row in rows]
        return all(held) and len(frozenset().union(*held)) == sum(len(h) for h in held)

    def values(row: dict[str, Any]) -> Any:
        return values_view({k: v for k, v in row.items() if k != id_field})

    merged = list(merged)
    for row in [r for r in merged if keyless(r)]:
        # Into an earlier row: the unit keeps the place it was first read in.
        earlier = merged[:next(i for i, r in enumerate(merged) if r is row)]
        same = next((kept for kept in earlier if keyless(kept) and apart([kept, row])
                     and values(kept) == values(row)), None)
        if same is not None:
            join(same, row)

    refs = references(lob)
    ref_fields = list(dict.fromkeys(
        name for key in unit_keys(lob).get(table, ())
        for name in (key if isinstance(key, (list, tuple)) else (key,)) if name in refs))
    if not ref_fields:
        return merged

    def where(row: dict[str, Any]) -> tuple | None:
        place = tuple(row.get(name) for name in ref_fields)
        return place if all(isinstance(p, str) and p for p in place) else None

    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in merged:
        if where(row) is not None:
            groups.setdefault(where(row), []).append(row)
    for group in groups.values():
        if (len(group) < 2 or not all(keyless(row) for row in group) or not apart(group)
                or any(_disagree(a, b, table) for i, a in enumerate(group) for b in group[i + 1:])):
            continue
        for other in group[1:]:
            join(group[0], other)

    for row in [r for r in merged if keyless(r) and where(r) is None]:
        others = [kept for kept in merged if kept is not row]
        if len(others) == 1 and apart([others[0], row]) and not _disagree(others[0], row, table):
            join(others[0], row)
    return merged


def _join_unit(kept: dict[str, Any], other: dict[str, Any], id_field: str, table: str,
               aliases: dict[str, str], report: MergedPolicy, lob: str | list[str]) -> None:
    kept_id, other_id = kept.get(id_field), other.get(id_field)
    if isinstance(other_id, str) and isinstance(kept_id, str) and other_id != kept_id:
        aliases[other_id] = kept_id
        other = {**other, id_field: kept_id}
    _merge_into(kept, other, table, report, top=False, lob=lob)
    report.duplicates_collapsed += 1


def _join_unreferenced(rows: list[Any], table: str, lob: str | list[str],
                       refs: dict[str, tuple[str, ...]], report: MergedPolicy) -> list[Any]:
    """A row that names no unit - its window did not show the unit, so wrote no
    reference - joins the one row that matches it on every other key and
    does name units. With two candidates which unit it is cannot be known, and
    it stays a row of its own.

    A coverage does not join one whose limits do not fit its own (:func:`_limits_apart`): the policy's own Damage
    to Premises Rented ($50,000 any one premises) and the same coverage at location 1 ($300,000, or $50,000 as its
    limit of insurance) are two coverages, and the first was folded into the second (boppr, NYCM, 2026-12-08).
    Limit lines read in halves (an amount in one window, its wording "CSL" in another) still join."""
    from common.schema_sections import array_key

    keys = tuple(k for k in array_key(table, lob) if k not in refs)
    if not keys:
        return rows

    def referenced(row: Any) -> bool:
        return isinstance(row, dict) and any(row.get(name) for name in refs)

    extraction = report.extraction
    places = frozenset(str(values_view(place.get("unit_id"))) for place in extraction.get("locations") or []
                       if isinstance(place, dict) and place.get("unit_id"))
    parents = _building_places(extraction)
    out = list(rows)
    for row in [r for r in rows if isinstance(r, dict) and not referenced(r)]:
        identity = _row_key(row, keys, table)
        if identity is None:
            continue
        candidates = [other for other in out if other is not row and referenced(other)
                      and _row_key(other, keys, table) == identity and not _disagree(other, row, table)
                      and not (table == "coverages" and _limits_apart(other, row))]
        if table == "coverages" and len(candidates) > 1 and all(
                _same_coverage(candidates[0], other, places, parents) for other in candidates[1:]):
            # One coverage read with its building and, by a window without the building, with its location: the
            # overlap join (join_overlapping_coverages) makes them one row, so they are one candidate here.
            candidates = candidates[:1]
        if len(candidates) == 1:
            _merge_into(candidates[0], row, table, report, top=False, lob=lob)
            report.joined_unidentified.append(table)
            report.duplicates_collapsed += 1
            out = [other for other in out if other is not row]
    return out
