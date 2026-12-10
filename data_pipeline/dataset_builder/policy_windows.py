"""How a policy is read: its windows, and each window's training target.

Every canonical policy — short or long — is read as the cross product of section
groups and page windows (``configs/schema_sections.yaml``): every group over
every page (decision 2026-10-19: every page, chunk by chunk, never selected
pages), ``decl`` and ``dtd`` with the declarations pages leading together in
their first window. Always, never above a length threshold: a threshold
computed from prompt length moves whenever the template, a schema or the vision
budget does, and would silently re-shape documents between two corpus builds.

**One planner, two callers.** :func:`plan_windows` is what the dataset build
expands a document with *and* what ``serving.pipeline`` extracts one with. It is
a function of the line, the page count and where the declarations were found —
never of a gold label — so the windows a model trains on are the windows it is
served. The declarations page comes from the same place on both sides too:
``serving.page_router.plan_pages`` over the OCR text the row actually carries
(none when there is no text).

**The target is the window's slice of the gold label** (:func:`window_target`):
the group's sections, narrowed to values printed on the window's own pages. A
value on a page the window was not shown is not in its target — asking the model
for it would teach it to invent. A row that spans a window boundary keeps the
fields each window can see, in both windows; the serving merge collapses the
halves. ``page_ref`` keeps the DOCUMENT's page numbers: the prompt's markers say
``<page 140 of 200>``, and a window-relative number would be wrong by an offset
nobody would notice - and only the window's own pages: a value printed on pages
1 and 30 is cited as ``[1]`` by the window showing page 1, which cannot see page
30 (Fideon SPEC_09 amendment item 1). The serving merge joins a value's pages
across windows again (``serving.policy_merge``).

Two sections are handled apart (Fideon SPEC_21): ``text_sections`` is never in
a target - the section builder attaches it at inference - and each
``additional_fields`` entry (label, value, section_hint, page_ref) is placed by
its own pages, as a field value is.

**A common-model line** (SPEC_21 overlays) links rows by id. Its ids, codes and
types are bare values no page prints, so they travel only with a row that keeps
a printed value on the window's pages, and only a printed value identifies a
row for the orphan rule; the target is narrowed to the window's own slice (a
reference to a table another group reads is not in it); and its ids are
renumbered from 1 in the window (common.structural_ids), so a window is taught
the ids it can see and never a reference to a row it is not shown. Its label
holds one part, of the line itself. Every finished target is checked against
the window's slice of the model view, the grammar its decoder is held to: a
target that grammar cannot write is refused, never taught. A value citing no
page is one it cannot write (``page_ref`` minItems 1), so on these lines the
corpus build first gives each such value every page whose clean text prints it
(:func:`with_placed_pages`, serving's matcher), and a window whose target would
still hold one is left out by the build (``window_target(unpaged=...)``), never
its whole document.

A window whose answer runs past its reservation is retried by serving in two
halves; the build cuts it the same way (:func:`window_halves`, serving's own
rule). Neither changes the plan: :func:`window_plan_id` is the planner's.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from jsonschema import Draft202012Validator

from common.canonical import (
    CanonicalLabelError,
    in_schema_order,
    is_field_value,
    page_numbers,
    to_model_target,
)
from common.model_view import PRINTED_STRING_FIELDS
from contracts.window_plan import (  # noqa: F401 - moved (review A1)
    ALIGNED_WINDOW_PLAN,
    WINDOW_PLAN_VERSION,
    PolicyWindowPlan,
    _home_window,
    _plan_aligned,
    pages_to_read,
    plan_windows,
    window_plan_id,
)

#: Never in an assistant target: attached at inference by the section builder
#: (Fideon SPEC_21, ``fideon:fsm_exclude``; SPEC_09 amendment item 1).
EXCLUDED_FROM_TARGETS = frozenset({"text_sections"})

#: Entries placed by their own page_ref (Fideon SPEC_21 §additional_fields).
ADDITIONAL_FIELDS = "additional_fields"

#: Keys of a common-model row whose plain strings are printed (a coverage's
#: form numbers): taught on a window only where its pages print them, not with
#: the ids and codes that ride with every fragment of the row.
PRINTED_STRINGS = frozenset(name for names in PRINTED_STRING_FIELDS.values() for name in names)


def _pages(refs: Any) -> set[int]:
    """The pages a ``page_ref`` names (:func:`common.canonical.page_numbers`)."""
    return set(page_numbers(refs))


@dataclass
class TargetReport:
    """What slicing a gold label into windows left out, and why."""

    #: Values with no ``page_ref`` in a group read over several windows: there
    #: is no page to decide which window may be asked for them.
    unplaced: list[str] = field(default_factory=list)
    #: Values printed only on pages no window of their group reads. The same
    #: value is unreachable at serving; counting it is how a router or a page
    #: rule that misses real content shows up at corpus build.
    unread: list[str] = field(default_factory=list)
    #: Row fragments left out of a window because they hold none of their row's
    #: identifiers there (a premium with no coverage name): no window, and no
    #: merge, can tell which row such a fragment belongs to. On a common-model
    #: line only a fragment whose every value is also printed outside the
    #: window, where its row is taught, is left out.
    orphaned: list[str] = field(default_factory=list)
    #: Values with no recorded page that were given the one page whose OCR
    #: text prints them (:func:`with_inferred_pages`).
    inferred: list[str] = field(default_factory=list)
    #: References a window target left out because they name a row that window
    #: does not hold, or a table its slice leaves to another group (common-model
    #: lines), as ``group:path=id``. Expected across windows; counted so a line
    #: whose links mostly cross windows shows up at corpus build.
    dangling: list[str] = field(default_factory=list)
    #: Common-model rows left out of a window that shows none of their home
    #: pages - where their name or a figure of theirs is printed - and only a
    #: caption or a word the policy wording prints too (:data:`HOME_FIELDS`).
    away: list[str] = field(default_factory=list)
    #: Every gold value path this window's target keeps (``coverages[3].limit``), in label indices: what the
    #: window teaches. Merged only for windows that are kept (``build_jsonl._merge_report``), so across a
    #: document it is what any window teaches - what an orphan's values are checked against.
    taught: list[str] = field(default_factory=list)
    #: The gold value paths each orphaned fragment held: lost only when no other window teaches them
    #: (:func:`orphans_taught_nowhere`).
    orphaned_values: list[str] = field(default_factory=list)


def orphans_taught_nowhere(report: TargetReport) -> list[str]:
    """The values of orphaned row fragments that no window of the document teaches, from a document's merged
    report. On a common-model line a fragment is orphaned only when its values are printed on another page too,
    but that page's window may leave its row out as well; this says which values that leaves taught nowhere
    (2026-11-09: data_health counted every orphan as lost). A value a later step drops from a kept window's
    target (a reference to another group's table) still counts as taught."""
    taught = set(report.taught)
    return sorted({path for path in report.orphaned_values if path not in taught})


def assert_window_plan(corpus_manifest: dict[str, Any], *, what: str = "this run") -> None:
    """Refuse a policy adapter windows its corpus never had.

    A corpus with no pin predates it: built when the declarations group read
    only its leading pages, so its adapter was never shown a declarations
    window over policy wording, and asked one it can invent the policy-level
    values the merge keeps wherever the first window had none. A corpus with
    another pin was cut into other windows - another rule, budget or prompt.
    """
    pinned = corpus_manifest.get("window_plan_version")
    current = window_plan_id()
    if pinned != current:
        raise ValueError(
            f"{what} rests on a corpus built with window plan {pinned or 'unversioned'}, "
            f"and this code reads policies with plan {current}. Rebuild the corpus "
            "and retrain: a model is served only the windows it trained on."
        )


#: A printed value shorter than this is too common to place by searching:
#: "1", "Yes" and "100" are on most pages of a policy.
MIN_PLACEABLE_CHARS = 4


def multi_window_sections(lob: str | list[str] | None, plans: Sequence[PolicyWindowPlan]) -> set[str]:
    """The label sections read over several windows: where a value that records
    no page is given one from the text (:func:`with_inferred_pages`) before any
    window takes it. One left without a page is taught in the window the
    declarations lead (:attr:`PolicyWindowPlan.holds_unpaged`), or reported
    unplaced in a group they do not lead."""
    from common.schema_sections import sections_for

    return {name for plan in plans if not plan.single for name in sections_for(plan.group, lob)}


def with_inferred_pages(
    label: dict[str, Any], page_texts: Sequence[str] | None, report: TargetReport | None = None,
    *, sections: set[str] | None = None,
) -> dict[str, Any]:
    """``label`` with a page given to each value that records none, where the
    document's OCR text prints it on exactly one page.

    A value with no page in a group read over several windows can be asked of
    no window, so it was left out of training - 1,589 values on the delivered
    bundles. Placed only when the search is unambiguous: the value's printed
    text, at least :data:`MIN_PLACEABLE_CHARS` characters, matched on word
    boundaries, on one page and no other. On none or several it stays
    unplaced; a guessed page would teach the model to cite the wrong one.
    A copy when anything is placed; ``label`` itself otherwise.

    ``sections`` limits the search to those top-level sections
    (:func:`multi_window_sections`). The declarations group is searched too: a
    policy number printed only on an endorsement on page 12 was taught in pages
    1-5, which never show it, and left out of the window that does. Printed on
    the declarations page and elsewhere it matches several pages and stays
    unplaced, so the declarations-led window still takes it.
    """
    import copy
    import re

    from common.normalize import normalize_text

    if not page_texts:
        return label
    pages = [normalize_text(text) or "" for text in page_texts]
    placed: list[tuple[list[str], int]] = []

    def find(value: Any) -> int | None:
        needle = normalize_text(value)
        if not needle or len(needle) < MIN_PLACEABLE_CHARS:
            return None
        pattern = re.compile(rf"(?<![0-9a-z]){re.escape(needle)}(?![0-9a-z])")
        hits = [number for number, text in enumerate(pages, start=1) if pattern.search(text)]
        return hits[0] if len(hits) == 1 else None

    def walk(node: Any, path: list[Any]) -> None:
        if is_field_value(node):
            if node.get("page_ref") or (node.get("raw") is None and node.get("parsed") is None):
                return
            page = find(node.get("raw") if node.get("raw") is not None else node.get("parsed"))
            if page is not None:
                placed.append((path, page))
            return
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, [*path, key])
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, [*path, index])

    for name, section in label.items():
        if sections is None or name in sections:
            walk(section, [name])
    if not placed:
        return label
    out = copy.deepcopy(label)
    for path, page in placed:
        node = out
        for step in path:
            node = node[step]
        node["page_ref"] = [page]
        if report is not None:
            report.inferred.append("".join(f"[{s}]" if isinstance(s, int) else f".{s}" for s in path)[1:])
    return out


@dataclass
class Placement:
    """What :func:`with_placed_pages` did with the values that record no page."""

    #: Path -> the pages it was given: every page whose clean text prints it.
    placed: dict[str, list[int]] = field(default_factory=dict)
    #: Printed on no page of the clean text: left without a page, so a window
    #: that would hold one is left out (``build_jsonl``), never the document.
    not_printed: list[str] = field(default_factory=list)
    #: Nothing the search can settle - a reading ("Yes", a ``bool``), a single
    #: character, or a document with no text: left without a page, as above.
    unchecked: list[str] = field(default_factory=list)


def places_by_search(lob: str | list[str] | None) -> bool:
    """Whether the corpus build gives a value with no page every page whose
    clean text prints it (:func:`with_placed_pages`): on the lines the label
    rules hold for (``label_rules.label_rules_apply``, the common-model
    lines), whose convention it is - a value printed several times is one
    value citing every page that prints it - and whose decoder cannot write a
    value with no page (``page_ref`` minItems 1). Elsewhere a value with no
    page is placed only on the one page that prints it
    (:func:`with_inferred_pages`), as before."""
    from data_pipeline.ingestion.label_rules import label_rules_apply

    return label_rules_apply("policy", lob)


def with_placed_pages(
    label: dict[str, Any], page_texts: Sequence[str | None] | None, *, skip: Collection[str] = (),
) -> tuple[dict[str, Any], Placement]:
    """``label`` with each stated value that records no page given every page
    whose clean text prints it, by serving's matcher
    (``label_verification.where_printed``: figure-aware, tolerant of OCR) -
    one page, or every page printing it (the value-once convention). Every
    section is searched, the overflow entries (``additional_fields``) by their
    value, an entry that cites a page of its own excepted; never the system's
    fields, nor ``text_sections``.

    ``skip``: paths listed as printed nowhere (``unprinted_values``), which keep
    that verdict. A value the search cannot place keeps no page and is named in
    the :class:`Placement`. A copy when anything is placed; ``label`` itself
    otherwise.
    """
    import copy

    from common import grounding
    from common.canonical import SYSTEM_SUPPLIED_FIELDS
    from data_pipeline.dataset_builder.label_verification import where_printed

    placement = Placement()
    pages = grounding.tolerant_pages(dict(enumerate(page_texts or [], start=1)))
    system = {f"{section}.{name}" for section, name in SYSTEM_SUPPLIED_FIELDS}
    skipped = set(skip)
    unpaged: list[tuple[list[Any], str, dict[str, Any]]] = []

    def stated(node: dict[str, Any]) -> bool:
        return node.get("raw") is not None or node.get("parsed") is not None

    def walk(node: Any, steps: list[Any], path: str) -> None:
        if is_field_value(node):
            if not node.get("page_ref") and stated(node) and path not in system and path not in skipped:
                unpaged.append((steps, path, node))
            return
        if isinstance(node, dict):
            for key, value in node.items():
                if not str(key).startswith("fideon:"):
                    walk(value, [*steps, key], f"{path}.{key}" if path else str(key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, [*steps, index], f"{path}[{index}]")

    for name, section in label.items():
        if name in EXCLUDED_FROM_TARGETS or str(name).startswith("fideon:"):
            continue
        if name == ADDITIONAL_FIELDS and isinstance(section, list):
            for index, entry in enumerate(section):
                value = entry.get("value") if isinstance(entry, dict) else None
                if is_field_value(value) and not entry.get("page_ref"):
                    walk(value, [name, index, "value"], f"{name}[{index}].value")
            continue
        walk(section, [name], str(name))

    if not unpaged:
        return label, placement
    has_text = any(page.has_text for page in pages.values())
    out: dict[str, Any] | None = None
    for steps, path, node in unpaged:
        where = where_printed(node, [], pages) if has_text else grounding.Grounding(grounding.UNCHECKED)
        if where.printed:
            out = out if out is not None else copy.deepcopy(label)
            target: Any = out
            for step in steps:
                target = target[step]
            target["page_ref"] = list(where.pages)
            placement.placed[path] = list(where.pages)
        elif where.status == grounding.NOT_PRINTED:
            placement.not_printed.append(path)
        else:
            placement.unchecked.append(path)
    return (out if out is not None else label), placement


def unpaged_paths(target: Any, path: str = "") -> list[str]:
    """The paths of a model-form target's values that cite no page - what a
    common-model window's decoder cannot write (``page_ref`` minItems 1)."""
    if is_field_value(target):
        return [] if target.get("page_ref") else [path]
    if isinstance(target, dict):
        return [found for key, value in target.items()
                for found in unpaged_paths(value, f"{path}.{key}" if path else str(key))]
    if isinstance(target, list):
        return [found for index, value in enumerate(target)
                for found in unpaged_paths(value, f"{path}[{index}]")]
    return []


def window_halves(plan: PolicyWindowPlan, declarations_page: int | None) -> list[PolicyWindowPlan]:
    """A window cut in two, exactly as serving cuts a window whose answer was
    cut off (``contracts.window_plan._halves``, imported here so the rule is one):
    in page order, the declarations leading the half that holds their page.

    A half is never its group's only window (``single`` False), so it takes a
    value with no page only where the declarations lead it. ``window_index``
    stays the parent's: the rows tell the halves apart by ``window_half``.
    """
    from contracts.window_plan import _halves, _Planned

    return [PolicyWindowPlan(plan.group, plan.window_index, tuple(piece.pages), single=False,
                             leads=piece.leads, homed=plan.homed)
            for piece in _halves(_Planned(plan.group, list(plan.pages), plan.leads), declarations_page)]


def with_unit_numbers(
    label: dict[str, Any], lob: Any, printed_pages: Callable[[Any], set[int]] | None = None,
) -> dict[str, Any]:
    """``label`` with each row the gold links to one unit given that unit's number as printed, for every
    :data:`common.model_view.UNIT_NUMBER_LINKS` the line has: a premium line's ``vehicle_number``, a form's
    ``building_number`` - fields the model alone writes (``common.model_view.MODEL_ONLY_FIELDS``).

    The declarations group reads the premium and not the vehicles, the forms group the forms and not the buildings,
    so a row's link to its unit is left out of its target (``common.schemas.cross_group_references``); with nothing
    naming the unit, the rows of two vehicles or two buildings were one row to the merge (decision 2026-12-07). The
    number cites the row's own pages - only those whose text prints it, given ``printed_pages``: a number the page
    does not print is not taught. A row linked to no unit, to several, or to one with no number printed is left as
    it is. A copy when anything is added."""
    from common.canonical import is_field_value, values_view
    from common.model_view import UNIT_NUMBER_LINKS, model_only_fields, rows_at

    def pages_of(node: Any) -> set[int]:
        if is_field_value(node):
            return {int(p) for p in node.get("page_ref") or [] if str(p).lstrip("-").isdigit()}
        if isinstance(node, dict):
            return set().union(*(pages_of(value) for value in node.values())) if node else set()
        return set()

    out: dict[str, Any] | None = None
    for link in UNIT_NUMBER_LINKS:
        if link.field not in model_only_fields(link.definition, lob):
            continue
        rows = rows_at(label, link.rows)
        if rows is None:
            continue
        units = {unit.get("unit_id"): unit for unit in label.get(link.units) or [] if isinstance(unit, dict)}
        parent_field = link.parent[0] if link.parent and link.parent[0] in model_only_fields(link.definition, lob) \
            else None
        parents = ({parent.get("unit_id"): parent.get(parent_field)
                    for parent in label.get(link.parent[1]) or [] if isinstance(parent, dict)}
                   if parent_field else {})
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or link.field in row:
                continue
            links = row.get("applies_to") or []
            unit = units.get(links[0]) if len(links) == 1 else None
            shown = _printed_number(unit.get(link.field) if unit else None, pages_of(row), printed_pages)
            if shown is None:
                continue
            out = out if out is not None else copy.deepcopy(label)
            target = rows_at(out, link.rows)[index]
            target[link.field] = shown
            # Its parent's number too, where it is printed with it: buildings are numbered within a location.
            parent = parents.get(values_view(unit.get(link.parent[2]))) if parent_field else None
            if (parent_shown := _printed_number(parent, pages_of(row), printed_pages)) is not None:
                target[parent_field] = parent_shown
    return out if out is not None else label


def _printed_number(
    number: Any, pages: set[int], printed_pages: Callable[[Any], set[int]] | None,
) -> dict[str, Any] | None:
    """A unit's number as a value citing ``pages`` - those whose text prints it, given ``printed_pages`` - or
    ``None`` when it is empty or no page prints it (:func:`with_unit_numbers`)."""
    from common.canonical import is_field_value, values_view

    if not is_field_value(number) or values_view(number) in (None, ""):
        return None
    raw = number.get("raw") if number.get("raw") not in (None, "") else number.get("parsed")
    if printed_pages is not None:
        pages = pages & printed_pages(raw)
    if not pages:
        return None
    return {"raw": raw, "parsed": number.get("parsed", raw), "page_ref": sorted(pages)}


def window_target(
    label: dict[str, Any],
    lob: str | list[str] | None,
    plan: PolicyWindowPlan,
    report: TargetReport | None = None,
    *,
    printed_pages: Callable[[Any], set[int]] | None = None,
    unpaged: list[str] | None = None,
) -> dict[str, Any]:
    """The model-form target for one window: its sections, on its pages.

    ``printed_pages`` (:func:`printed_pages_in` over the document's text) places
    a coverage's form numbers, plain strings with no page of their own, on the
    windows whose pages print them; without it they ride with their row.

    On a common-model line, raises :class:`CanonicalLabelError` for a label
    with more than one part or a part of another line (:func:`with_own_part`),
    and for a target the window's decoder could not write (:func:`_check_writable`).
    Given ``unpaged``, a target that holds a value citing no page - which no
    page was found to print - is not refused: the paths are added to it and the
    target returned unchecked, for the caller to leave the window out
    (:func:`unpaged_paths`).
    """
    from common.canonical import schema_label, within_schema
    from common.schema_sections import sections_for
    from common.schemas import (
        cross_group_references,
        is_common_model,
        required_fields,
        resolved_schema,
    )
    from common.structural_ids import renumber_structural_ids

    common_model = is_common_model("policy", None, lob)
    # A label written for another line's schema, moved into this line's block
    # (configs/label_mappings.yaml). Then narrowed to what the schema can hold: a key the grammar refuses must not
    # be taught (common.canonical.within_schema).
    label = schema_label(label, "policy", None, lob)
    if common_model:
        label = _without_single_part(with_own_part(label, lob))
        # Before the slice drops a row's link to its unit (a premium line's vehicle, a form's building): the row keeps
        # the unit's printed number.
        label = with_unit_numbers(label, lob, printed_pages)
    pages = set(plan.pages)
    sliced = {
        name: (_additional_within if name == ADDITIONAL_FIELDS else _within)(
            label[name], name, pages, plan, report, lob=lob, common_model=common_model,
            printed_pages=printed_pages)
        for name in sections_for(plan.group, lob)
        if name in label and name not in EXCLUDED_FROM_TARGETS
    }
    sliced = {k: v for k, v in sliced.items() if v not in (None, {}, [])}
    view = resolved_schema("policy", None, lob, plan.group)
    if common_model:
        # A reference to a table another group reads is not in this window's
        # slice (common.schemas.cross_group_references), so it is left out of
        # the target before the target is written against the slice - which
        # has no place for it - and dangles in this window.
        left_out: list[str] = []
        sliced = _buildings_as_locations(sliced, label)
        sliced = _without_fields(sliced, cross_group_references(lob, plan.group), "", left_out)
        target = to_model_target(
            sliced, required=required_fields("policy", None, lob, plan.group), schema=view)
        # Narrowed to this window's slice: a key it does not declare is not
        # taught (common.canonical.within_schema).
        target, _ = within_schema(target, view)
        target, ids = renumber_structural_ids(target, lob)
        if report is not None:
            report.dangling.extend(f"{plan.group}:{ref}" for ref in [*left_out, *ids.dangling])
        target = in_schema_order(target, view)
        if unpaged is not None and (missing := unpaged_paths(target)):
            unpaged.extend(missing)
            return target
        _check_writable(target, lob, plan)
        return target
    # Entries in SPEC_21's own shape (label, value, section_hint, page_ref), not
    # FieldValue envelopes: kept as they are rather than slimmed as envelopes.
    additional = sliced.pop(ADDITIONAL_FIELDS, None)
    target = to_model_target(sliced, required=required_fields("policy", None, lob, plan.group))
    if additional:
        target[ADDITIONAL_FIELDS] = [
            {key: entry[key] for key in ("label", "value", "section_hint", "page_ref") if key in entry}
            for entry in additional
        ]
    # In the order the decoding grammar writes keys (in_schema_order): the
    # window's own schema slice, the one it is constrained to.
    return in_schema_order(target, view)


def _without_single_part(label: dict[str, Any]) -> dict[str, Any]:
    """A single-part policy's label without ``part``: the schema says it is
    omitted then, and a window could not resolve it anyway (lob_parts is read
    with the declarations)."""
    parts = label.get("lob_parts")
    if isinstance(parts, list) and len(parts) > 1:
        return label

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "part"}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    return strip(label)


def with_own_part(label: dict[str, Any], lob: str | list[str] | None) -> dict[str, Any]:
    """A common-model label whose one part is written as the line itself, or refused.

    A common-model line's schema holds one part, of that line: the model view
    holds ``lob_parts[].lob`` to it. A package policy lists each of its lines
    in its lob and is read against the fallback schema
    (common.schemas.schema_key), so a label filed under one common-model line
    with two parts, or with a part of another line, is a mislabel - and its
    declarations target would fail the part's line anyway. A part whose line
    is read as this one (classic_auto, common.lob.merge_line) is written as
    this line, which is what the schema accepts. A copy when the part is
    rewritten; ``label`` itself otherwise.
    """
    from common.lob import schema_line
    from common.schemas import MULTI_PART_LINES, line_of_key, schema_key

    parts = label.get("lob_parts")
    if not isinstance(parts, list) or not parts:
        return label
    line = line_of_key(schema_key("policy", None, lob))
    if line is None or line in MULTI_PART_LINES:
        # The fallback: a package policy lists every one of its lines, each
        # written in the spelling the model view holds it to
        # (common.canonical._parts_as_line); one it cannot write is refused by
        # _check_writable.
        return label
    named = [part.get("lob") if isinstance(part, dict) else None for part in parts]
    # A part named by its enum or L1 spelling (general_liability, cgl) is the line.
    spelled = {name: str(schema_line(str(name).strip().lower())) for name in named if name is not None}
    foreign = [name for name, spelling in spelled.items() if spelling != line]
    if len(parts) > 1 or foreign:
        raise CanonicalLabelError(
            f"lob_parts lists {len(parts)} part(s) ({', '.join(map(str, named))}), but a {line} "
            f"label holds one part, of {line} itself. A package policy lists every line in its "
            "lob and is read against the fallback schema, so a two-part or foreign-line label "
            "filed under one common-model line is a mislabel: its declarations target would "
            f"fail the part's line, which this line's schema holds to {line!r}."
        )
    if named[0] is None or named[0] == line:
        return label
    return {**label, "lob_parts": [{**parts[0], "lob": line}]}


def _buildings_as_locations(sliced: dict[str, Any], label: dict[str, Any]) -> dict[str, Any]:
    """``sliced`` with each coverage's link to a building the window does not hold turned into a link to that
    building's location, where the window holds the location; a copy where anything changes.

    A building's page is often not its coverages' page: NYCM prints a location's coverages under "Coverage
    Information for Location 1" and the building on a page of its own. The window reading the coverages lost the
    link, the row then joined another location's coverage of the same code, or the policy's own, and its limits
    with it (boppr, NYCM, 2026-12-08). The location the page prints keeps the row apart."""
    rows = sliced.get("coverages")
    if not isinstance(rows, list):
        return sliced
    held_buildings = {row.get("unit_id") for row in sliced.get("buildings") or [] if isinstance(row, dict)}
    held_locations = {row.get("unit_id") for row in sliced.get("locations") or [] if isinstance(row, dict)}
    located = {row.get("unit_id"): row.get("location_ref") for row in label.get("buildings") or []
               if isinstance(row, dict) and isinstance(row.get("unit_id"), str)}

    def place(unit: Any) -> Any:
        if unit in located and unit not in held_buildings and located[unit] in held_locations:
            return located[unit]
        return unit

    changed = False
    out = []
    for row in rows:
        links = row.get("applies_to") if isinstance(row, dict) else None
        if isinstance(links, list) and any(place(unit) != unit for unit in links):
            row = {**row, "applies_to": list(dict.fromkeys(place(unit) for unit in links))}
            changed = True
        out.append(row)
    return {**sliced, "coverages": out} if changed else sliced


def _without_fields(node: Any, names: frozenset[str], path: str, left_out: list[str]) -> Any:
    """``node`` without the fields ``names``, at any depth, as a copy: every
    window reads the same label. Each id a removed field held is added to
    ``left_out`` as ``path=id``, as renumbering records a dangling reference
    (common.structural_ids)."""
    if not names:
        return node
    if isinstance(node, dict):
        kept = {}
        for key, value in node.items():
            where = f"{path}.{key}" if path else key
            if key in names:
                left_out.extend(f"{where}={item}" for item in (value if isinstance(value, list) else [value])
                                if _is_structural(item))
            else:
                kept[key] = _without_fields(value, names, where, left_out)
        return kept
    if isinstance(node, list):
        return [_without_fields(item, names, f"{path}[{index}]", left_out) for index, item in enumerate(node)]
    return node


def _check_writable(target: dict[str, Any], lob: str | list[str] | None, plan: PolicyWindowPlan) -> None:
    """Refuse a common-model target the window's decoder could not write.

    Structured decoding holds a window to its slice of the model view. A target
    outside it teaches output the grammar never lets the model produce, and at
    serving the grammar forces something else in its place - a type changed, a
    value invented. So it is raised, never taught around: the label, or the
    view, is wrong. The first failing path is named.
    """
    from common.schemas import line_of_key, schema_key

    line = line_of_key(schema_key("policy", None, lob))
    errors = list(_view_validator(line, plan.group).iter_errors(target))
    if not errors:
        return
    first = min(errors, key=lambda e: [(isinstance(p, str), p) for p in e.absolute_path])
    where = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in first.absolute_path)
    raise CanonicalLabelError(
        f"{plan.group} window {list(plan.pages)}: {where.lstrip('.') or '<root>'} is not what the "
        f"window's decoder can write ({first.message[:200]}); a target outside the model view is "
        "never taught"
    )


@cache
def _view_validator(line: str | None, group: str) -> Draft202012Validator:
    """A common-model line's slice of the model view, as a validator: the schema
    a window of ``group`` is decoded against (common.schemas.resolved_schema).
    Cached: every window of every document of the line asks for it."""
    from common.schemas import resolved_schema

    return Draft202012Validator(resolved_schema("policy", None, line, group))


def _is_structural(value: Any) -> bool:
    """A value no page prints: an id, a reference, a code or a type."""
    if isinstance(value, (str, int, float, bool)):
        return True
    return isinstance(value, list) and bool(value) and all(
        isinstance(v, (str, int, float, bool)) for v in value)


def _within(
    node: Any, path: str, pages: set[int], plan: PolicyWindowPlan, report: TargetReport | None,
    *, lob: str | list[str] | None = None, common_model: bool = False,
    printed_pages: Callable[[Any], set[int]] | None = None,
) -> Any:
    if is_field_value(node):
        if node.get("raw") is None and node.get("parsed") is None:
            return None
        shown = _on_pages(node, path, pages, plan, report)
        if shown is not None and report is not None:
            report.taught.append(path)       # taken back below if its row is left out
        return shown
    if isinstance(node, dict):
        kept = {}
        for key, value in node.items():
            if common_model and (key in PRINTED_STRINGS or _is_structural(value)):
                continue
            child = _within(value, f"{path}.{key}", pages, plan, report,
                            lob=lob, common_model=common_model, printed_pages=printed_pages)
            if child not in (None, {}, []):
                kept[key] = child
        if common_model and kept:
            # The row's ids, codes and types ride with what this window shows
            # of it, in the label's own order; a row the window shows nothing
            # of is not in its target at all. Its printed strings (a coverage's
            # form numbers) ride only where these pages print them.
            out = {}
            for key, value in node.items():
                if key in PRINTED_STRINGS:
                    shown = _printed_here(value, pages, printed_pages)
                    if shown:
                        out[key] = shown
                elif _is_structural(value) or key in kept:
                    out[key] = value if _is_structural(value) else kept[key]
            return out
        return kept
    if isinstance(node, list):
        keys = _row_identifiers(node, path, lob=lob, common_model=common_model)
        home_fields = HOME_FIELDS.get(path) if common_model and not plan.single else None
        rows = []
        for i, item in enumerate(node):
            start = len(report.taught) if report is not None else 0
            row = _within(item, f"{path}[{i}]", pages, plan, report,
                          lob=lob, common_model=common_model, printed_pages=printed_pages)
            if row in (None, {}, []):
                continue
            if common_model and path == FORMS_TABLE:
                row = _with_printed_form_number(row, item, f"{path}[{i}]", pages, printed_pages, report)
            # A row whose name or figures are printed elsewhere, reaching this
            # window only by a caption ("Each Occurrence Limit") or a word
            # ("Included") the policy wording prints too: a label lists every
            # page that prints a value, so those pages carry the row's caption
            # and nothing of the row. Taught here, the model writes coverages
            # from wording. It is taught on the windows that show its home.
            home = _home_pages(item, home_fields) if home_fields else set()
            if home and not home & pages:
                if report is not None:
                    report.away.append(f"{plan.group}:{path}[{i}]")
                    del report.taught[start:]
                continue
            # A fragment that kept none of its row's identifiers in this window
            # is an orphan: labels record a short value such as a premium of
            # "1.0" on every page it happens to be printed on, so it reaches
            # windows that never show its coverage. Taught, the model writes
            # fragments the merge cannot place; the window that shows the
            # identifier carries the whole row.
            #
            # Unless it holds table rows of its own that ARE identified here: a
            # vehicle whose VIN is on page 6 and whose coverages table is on
            # page 7 is real content of the page-7 window. Dropping it taught
            # those coverages in no window at all. The serving merge joins such
            # a fragment to its row when only one row can own it.
            #
            # On a common-model line a fragment is an orphan only when nothing
            # is lost by it: every value it holds is also cited on a page
            # outside this window, where the row can be taught whole (a premium
            # printed again on a summary page). A coverage split at the window
            # boundary - its name at the foot of page 3, its limits and premium
            # at the top of page 4 - holds values no other window shows, so it
            # is taught here, or they are taught nowhere.
            spared = ((_holds_identified_rows(item, row, f"{path}[{i}]", lob)
                       or _cited_only_here(item, pages, plan)) if common_model
                      else _holds_rows(row))
            if keys and _identified(item, keys) and not _identified(row, keys) and not spared:
                if report is not None:
                    report.orphaned.append(f"{plan.group}:{path}[{i}]")
                    report.orphaned_values.extend(report.taught[start:])
                    del report.taught[start:]
                continue
            rows.append(row)
        return rows
    return node


#: The forms table, whose row fragments are given their form number where the
#: window's pages print it (:func:`_with_printed_form_number`).
FORMS_TABLE = "forms_and_endorsements"


def _with_printed_form_number(
    row: dict[str, Any], item: dict[str, Any], path: str, pages: set[int],
    printed_pages: Callable[[Any], set[int]] | None, report: TargetReport | None,
) -> dict[str, Any]:
    """A forms-row fragment with its form number, where the window's pages print it.

    A form's own page shows its title or edition, and its number in the footer;
    a label citing the number only on the forms schedule left that window
    teaching a row with no number - a fragment the serving merge cannot tell
    from another form's. Added only when the document's text prints the
    number on one of the window's pages (``printed_pages``: the clean text,
    ``common.grounding``), citing those pages: never a value the window does
    not show. ``row`` itself when it has a number, or none is printed here."""
    if printed_pages is None or not isinstance(row, dict) or "form_number" in row:
        return row
    number = item.get("form_number")
    if not is_field_value(number):
        return row
    raw = number.get("raw") if number.get("raw") not in (None, "") else number.get("parsed")
    if raw in (None, ""):
        return row
    here = _form_pages(printed_pages, raw) & pages
    if not here:
        return row
    if report is not None:
        report.taught.append(f"{path}.form_number")
    # Key order is set by the window's schema later (in_schema_order).
    return {**row, "form_number": {**number, "page_ref": sorted(here)}}


def _on_pages(
    node: dict[str, Any], path: str, pages: set[int], plan: PolicyWindowPlan, report: TargetReport | None
) -> dict[str, Any] | None:
    """``node`` as this window sees it, or None when it is printed on none of its pages.

    A copy, with ``page_ref`` narrowed to the window's pages: the label is
    cached per document and read by every window and mode, so trimming it in
    place would trim it for the windows after this one.
    """
    refs = _pages(node.get("page_ref"))
    if not refs:
        if plan.holds_unpaged:
            return node
        if report is not None and plan.window_index == 0 and not plan.homed:
            report.unplaced.append(f"{plan.group}:{path}")
        return None
    seen = refs & pages
    return {**node, "page_ref": sorted(seen)} if seen else None


def _printed_here(value: Any, pages: set[int], printed_pages: Callable[[Any], set[int]] | None) -> Any:
    """The items of a printed string list that this window may be taught: those
    printed on its pages, its pieces printed apart or not (:meth:`PrintedPages.form`).
    An item the document's text shows on none of its pages stays - OCR misreads
    form numbers on scans, and dropping one the image shows would teach skipping
    it - as does every item when there is no text at all."""
    if printed_pages is None or not isinstance(value, list):
        return value
    return [item for item in value if not _form_pages(printed_pages, item) or _form_pages(printed_pages, item) & pages]


def printed_pages_in(page_texts: Mapping[int, str | None] | Sequence[str | None]) -> PrintedPages:
    """``value -> the pages whose text prints it``, looked up once per value: the
    lookup :func:`window_target` narrows a coverage's form numbers with. Takes a
    document's page texts by page number, or in page order from page 1. Its
    :meth:`PrintedPages.form` looks a form number up as a form is printed."""
    items = page_texts.items() if isinstance(page_texts, Mapping) else enumerate(page_texts, start=1)
    return PrintedPages({int(number): text for number, text in items})


class PrintedPages:
    """The pages of one document that print a value (:func:`printed_pages_in`)."""

    def __init__(self, page_texts: Mapping[int, str | None]) -> None:
        from common import grounding

        self._texts = {number: grounding.PageText(text) for number, text in page_texts.items()}
        self._found: dict[str, set[int]] = {}
        self._forms: dict[str, set[int]] = {}
        self._joined: dict[int, tuple[str, frozenset[int], frozenset[int]]] = {}

    def __call__(self, value: Any) -> set[int]:
        from common import grounding

        key = str(value)
        if key not in self._found:
            self._found[key] = ({number for number, text in self._texts.items() if grounding.on_page(value, text)}
                                if grounding.checkable(value) else set())
        return self._found[key]

    def form(self, value: Any) -> set[int]:
        """The pages that print a form number, its pieces printed apart or run together.

        A form's own pages print its number in their own way: the answer key's "8E3560" is "8-E-3560 Ed. 06-2020"
        in the endorsement's header and "BP0436" is "BP 04 36 07 07" on its schedule (boppr, Utica National,
        2026-12-09). Matched as words only, the number was printed on the forms list alone, and the coverage it
        grants was taught without it on its own page. A number is found where the page's printed pieces, in a row,
        spell it whole: beginning and ending with a piece, never part of a longer one. A number of digits alone is
        looked up as words only, as is one too short to look up."""
        key = str(value)
        if key not in self._forms:
            compact = _compact_form(value)
            found = set(self(value))
            if len(compact) >= _MIN_FORM_CHARS and any(ch.isalpha() for ch in compact)                     and any(ch.isdigit() for ch in compact):
                found |= {number for number in self._texts if self._spells(number, compact)}
            self._forms[key] = found
        return self._forms[key]

    def _spells(self, number: int, compact: str) -> bool:
        """Whether page ``number``'s printed pieces, in a row, spell ``compact``."""
        if number not in self._joined:
            joined, starts, ends, at = "", set(), set(), 0
            for piece in self._texts[number].padded.split():
                starts.add(at)
                joined += piece
                at += len(piece)
                ends.add(at)
            self._joined[number] = (joined, frozenset(starts), frozenset(ends))
        joined, starts, ends = self._joined[number]
        at = joined.find(compact)
        while at != -1:
            if at in starts and at + len(compact) in ends:
                return True
            at = joined.find(compact, at + 1)
        return False


#: The fewest letters and digits a form number is looked up by in pieces (:meth:`PrintedPages.form`).
_MIN_FORM_CHARS = 3


def _compact_form(value: Any) -> str:
    """A form number's letters and digits, run together and lower case: what :meth:`PrintedPages.form` spells."""
    from common.grounding import normalise

    return normalise(value).replace(" ", "")


def _form_pages(printed_pages: Callable[[Any], set[int]], value: Any) -> set[int]:
    """The pages that print form number ``value``: :meth:`PrintedPages.form`, or ``printed_pages`` itself when it
    is another lookup."""
    form = getattr(printed_pages, "form", None)
    return form(value) if callable(form) else printed_pages(value)


def _additional_within(
    node: Any, path: str, pages: set[int], plan: PolicyWindowPlan, report: TargetReport | None,
    *, lob: str | list[str] | None = None, common_model: bool = False,
    printed_pages: Callable[[Any], set[int]] | None = None,
) -> list[Any]:
    """The ``additional_fields`` entries printed on this window's pages, page_ref trimmed."""
    if not isinstance(node, list):
        return []
    kept = []
    for index, entry in enumerate(node):
        value = entry.get("value") if isinstance(entry, dict) else None
        if value in (None, "", [], {}) or (
                is_field_value(value) and value.get("raw") is None and value.get("parsed") is None):
            # Nothing stated: an empty SPEC_21 envelope is no value either.
            continue
        where = f"{path}[{index}]"
        placed = (_entry_on_pages(entry, where, pages, plan, report) if common_model
                  else _on_pages(entry, where, pages, plan, report))
        if placed is not None:
            kept.append(placed)
    return kept


def _entry_on_pages(
    entry: dict[str, Any], path: str, pages: set[int], plan: PolicyWindowPlan,
    report: TargetReport | None,
) -> dict[str, Any] | None:
    """A SPEC_21 overflow entry as this window sees it. Placed by its own pages
    and its value's, both trimmed to the window's: a value printed on pages 1
    and 30 is cited as [1] by the window showing page 1."""
    value = entry.get("value")
    entry_refs = _pages(entry.get("page_ref"))
    value_refs = _pages(value.get("page_ref") if isinstance(value, dict) else None)
    refs = entry_refs | value_refs
    if not refs:
        if plan.holds_unpaged:
            return entry
        if report is not None and plan.window_index == 0 and not plan.homed:
            report.unplaced.append(f"{plan.group}:{path}")
        return None
    seen = refs & pages
    if not seen:
        return None
    placed = dict(entry)
    if "page_ref" in entry:
        placed["page_ref"] = sorted(entry_refs & pages) or sorted(seen)
    if isinstance(value, dict):
        placed["value"] = {**value, "page_ref": sorted(value_refs & pages) or sorted(seen)}
    return placed


def _row_identifiers(
    rows: list[Any], path: str, *, lob: str | list[str] | None = None, common_model: bool = False,
) -> list[str]:
    """The fields that identify this table's rows: the identifier scoring
    matches them on, plus a top-level section's declared key
    (``array_keys`` in configs/schema_sections.yaml), whose fields the merge
    joins on - a location's address on the page after its number is a half the
    merge can place.

    On a common-model line only a printed value identifies a row
    (:func:`_printed_identifiers`)."""
    from common.canonical import values_view
    from common.schema_sections import array_key
    from evaluation.metrics.field_accuracy import ROW_IDENTIFIERS, _infer_key_fields

    if not rows or not all(isinstance(r, dict) for r in rows):
        return []
    declared = list(array_key(path, lob)) if "." not in path and "[" not in path else []
    if common_model:
        return _printed_identifiers(rows, declared)
    keys = _infer_key_fields(values_view(rows))
    # Only a named identifier, never the all-fields fallback: every field
    # being "the key" would make every partial row an orphan.
    named = [k for k in keys if k in ROW_IDENTIFIERS or k == "building_number"]
    return [*named, *(k for k in declared if k not in named)]


def _printed_identifiers(rows: list[dict[str, Any]], declared: list[str]) -> list[str]:
    """A common-model table's identifiers, chosen among the values its pages print.

    A coverage code or an id rides with every fragment of its row, so counted as
    an identifier it would keep every fragment alive in every window; and picked
    first, as scoring picks it (a coverage's code comes before its name), it
    would hide the printed identifier behind it and leave the table with none.
    So the walk is over :data:`ROW_IDENTIFIERS`, then the declared key, keeping
    only fields that hold a value envelope: the first stated in at least half
    the rows wins, with a companion only if that is printed too (for coverages,
    ``coverage_name``). A declared key field printed in any row is added, as on
    a self-contained line.
    """
    from evaluation.metrics.field_accuracy import _COMPANIONS, ROW_IDENTIFIERS

    def stated(row: dict[str, Any], key: str) -> bool:
        value = row.get(key)
        return is_field_value(value) and (value.get("raw") is not None or value.get("parsed") is not None)

    def printed(key: str) -> bool:
        return sum(1 for row in rows if stated(row, key)) >= len(rows) / 2

    named: list[str] = []
    for key in dict.fromkeys((*ROW_IDENTIFIERS, *declared)):
        if printed(key):
            named = [key, *(c for c in _COMPANIONS.get(key, ()) if printed(c))]
            break
    return [*named, *(k for k in declared
                      if k not in named and any(is_field_value(r.get(k)) for r in rows))]


#: What places a common-model table's row on a page: its printed name, or a
#: figure of its own - a limit's or a deductible's amount or percentage, a
#: premium. Its other printed values are captions and words policy wording
#: prints too, so they do not say the row is on a page (:func:`_within`).
HOME_FIELDS: dict[str, frozenset[str]] = {
    "coverages": frozenset({"coverage_name", "amount", "percentage", "premium", "coinsurance_percent"}),
    # A rating row's state is printed on the declarations, its class on the
    # rating schedule: taught on the declarations' window, every row became a
    # row holding only "NY" there (gl, Liberty Mutual, 2026-12-07).
    "rating_exposures": frozenset({"class_code", "class_description", "exposure_amount", "rate", "premium"}),
}


def _home_pages(node: Any, fields: frozenset[str]) -> set[int]:
    """The pages that print a row's :data:`HOME_FIELDS` values, its nested rows'
    included. Empty when it states none: a row of captions alone has no home,
    and stays wherever its values are cited."""
    pages: set[int] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if is_field_value(value):
                if key in fields and (value.get("raw") is not None or value.get("parsed") is not None):
                    pages.update(_pages(value.get("page_ref")))
            else:
                pages |= _home_pages(value, fields)
    elif isinstance(node, list):
        for value in node:
            pages |= _home_pages(value, fields)
    return pages


def _holds_rows(row: Any) -> bool:
    """Whether a row still carries a table of its own after slicing. Nested
    rows went through the same rule, so any that remain are identified on
    these pages (or belong to a table nothing identifies)."""
    return isinstance(row, dict) and any(
        isinstance(value, list) and value and all(isinstance(r, dict) and not is_field_value(r) for r in value)
        for value in row.values()
    )


def _holds_identified_rows(item: dict[str, Any], row: dict[str, Any], path: str,
                           lob: str | list[str] | None) -> bool:
    """Whether a common-model fragment still carries a table of its own whose
    rows are identified on these pages - read against the label's whole table
    (``item``), as the fragment's own rows are. A nested table with no printed
    identifier (a coverage's limits: their types are bare) spares nothing."""
    for key, value in row.items():
        if not (isinstance(value, list) and value
                and all(isinstance(r, dict) and not is_field_value(r) for r in value)):
            continue
        keys = _row_identifiers(item.get(key) or [], f"{path}.{key}", lob=lob, common_model=True)
        if keys and any(_identified(r, keys) for r in value):
            return True
    return False


def _cited_only_here(node: Any, pages: set[int], plan: PolicyWindowPlan) -> bool:
    """Whether the label's row ``node`` holds a stated value, nested rows
    included, that this window teaches and no page outside it cites - a value
    that, left out here, no window would teach. Read on the label, not the
    fragment: the fragment's ``page_ref`` is already narrowed to these pages.
    A value with no page is in the window only when the window takes such
    values (:func:`_on_pages`), and then it is cited nowhere else."""
    if is_field_value(node):
        if node.get("raw") is None and node.get("parsed") is None:
            return False
        refs = _pages(node.get("page_ref"))
        return refs <= pages if refs else plan.holds_unpaged
    if isinstance(node, dict):
        return any(_cited_only_here(value, pages, plan) for value in node.values())
    if isinstance(node, list):
        return any(_cited_only_here(value, pages, plan) for value in node)
    return False


def _identified(row: Any, keys: list[str]) -> bool:
    from common.canonical import values_view

    if not isinstance(row, dict):
        return False
    return any(values_view(row.get(k)) not in (None, "", []) for k in keys)


def unread_values(
    label: dict[str, Any], lob: str | list[str] | None, plans: Sequence[PolicyWindowPlan]
) -> list[str]:
    """Gold values printed on pages no window of their group reads."""
    from common.schema_sections import groups_for, sections_for

    out: list[str] = []
    for group in groups_for(lob):
        read = {p for plan in plans if plan.group == group for p in plan.pages}
        for name in sections_for(group, lob):
            if name in label:
                _collect_unread(label[name], name, read, out)
    return out


def _collect_unread(node: Any, path: str, read: set[int], out: list[str]) -> None:
    if is_field_value(node):
        refs = _pages(node.get("page_ref"))
        stated = node.get("raw") is not None or node.get("parsed") is not None
        if stated and refs and not refs & read:
            out.append(path)
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _collect_unread(value, f"{path}.{key}", read, out)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _collect_unread(item, f"{path}[{index}]", read, out)
