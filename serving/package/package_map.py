"""Design steps 1-2 of the hinted package read: map a package's pages to its lines, then confirm the lines.

Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md (section 2, A4) and
Documentation/Review Docs/ARCH_cpkge_hinted_read.html.

:func:`build_package_map` walks the pages in order. A page's text is its MinerU markdown, else the PDF text
layer, else none. The line evidence on a page (form prefixes, coverage-part titles, section banners - the
text detector's ``page_evidence``) starts or continues a line's part; a page with no line evidence continues
the part before it, so a part runs to the next banner. The common declarations ("master page"), common forms
(IL prefixes, common policy conditions, notices) and the pages before the first part are common pages.
No page is lost: every page lands exactly once, in a line's part or in the common pages, and the map is
checked before it is returned.

:func:`confirm_lines` asks the base model once, over the declarations page and the first page of each part,
whether the lines are right. It may add a line (no pages of its own) or drop one (its pages are kept); either
is flagged for the person who reviews every package.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from common.lob import adapter_lines, merge_line, schema_line
from serving.lob_detection.types import Evidence
from serving.package.types import FLAG_LINE_ADDED, FLAG_LINE_DROPPED, FLAG_PAGE_SHARED, PackageMap, PageSource

log = logging.getLogger(__name__)

#: The package itself, never one of its parts: evidence for it is a package / common-page signal.
PACKAGE_LINE = "commercial_package"
#: A businessowners policy as one line; split into its property and liability parts when the document prints both.
BOP_LINE = "business_owners"
BOP_PARTS = frozenset({"boppr", "bopgl"})
#: Inside a businessowners policy, property evidence is its property part and liability evidence its liability part.
BOP_TRANSLATE = {"property": "boppr", "commercial_fire": "boppr", "gl": "bopgl"}

#: A runner-up line at or above this share of the strongest line's weight on one page is "similar weight":
#: the stronger still takes the page, and a note says so (or the page is a common schedule, see below).
SIMILAR_WEIGHT = 0.75

#: The ISO common policy declarations - the "master page" listing the policy's coverage parts.
_MASTER_PATTERNS = (
    re.compile(r"\bcommon\s+policy\s+declarations?\b", re.IGNORECASE),
    re.compile(r"\bIL\s?DS\s?00\b"),
)
#: Common forms and notices: printed once for the whole policy, not for one line.
_COMMON_PATTERNS = (
    re.compile(r"\bIL\s?\d{2}\s?\d{2}\b"),
    re.compile(r"\bcommon\s+policy\s+conditions\b", re.IGNORECASE),
    re.compile(r"\bpolicyholder\s+(?:notice|disclosure)\b", re.IGNORECASE),
    re.compile(r"\bprivacy\s+(?:notice|policy)\b", re.IGNORECASE),
    re.compile(r"^\W*(?:important\s+)?notice\b", re.IGNORECASE | re.MULTILINE),
)
#: Where a master page prints its title (head) and its form number (head or foot).
MASTER_HEAD_CHARS = 600
MASTER_FOOT_CHARS = 300
#: The text detector's signal names (``text_detector.page_evidence``, configs/shared/lob_signals.yaml):
#: every package / common-page clue is ``package:<rule id>`` (common_policy_declarations, il_ds_00,
#: commercial_package_policy, businessowners, parts_listing); IL interline forms name no line, so they bring
#: no evidence at all (the text patterns above find them); indirect clues are ``indirect:<rule id>``; a
#: heading that names a line only beside other evidence is ``section_title``; title words inside a sentence
#: are ``mention``. No signal marks the master page: ``package:common_policy_declarations`` and
#: ``package:il_ds_00`` fire on a part's forms schedule too, so the master page is found from its text's head
#: and foot alone (:func:`_is_master`).
_COMMON_SIGNAL_PREFIXES = ("package:",)
_INDIRECT = "indirect:"
_SECTION_SIGNAL = "section_title"
_MENTION_SIGNAL = "mention"

_CONFIRM_TEMPLATE = "package/confirm_lines.jinja"
#: The confirm answer is two short fields; this is plenty and keeps a run-away answer short.
CONFIRM_MAX_TOKENS = 512

EvidenceFn = Callable[..., Sequence[Evidence]]


class PackageMapError(ValueError):
    """A package map that loses or doubles a page, names a line that is not an adapter line, or bad input."""


def build_package_map(
    page_texts: Mapping[int, str],
    *,
    page_count: int,
    lines_hint: Sequence[str] = (),
    text_layer: Mapping[int, str] | None = None,
    evidence_fn: EvidenceFn | None = None,
) -> PackageMap:
    """The package's lines, each line's pages, the common pages and the declarations page (design step 1).

    ``page_texts``: page -> MinerU markdown (1-based). ``text_layer``: page -> the PDF's own text, read when
    a page's markdown is empty or missing. ``lines_hint``: the lines the detector found; a textless page
    inside a hinted line's part stays in it (source ``line_hint``), and a hinted line with no page is kept
    only when the master page lists it - or when no page has any text at all (an image-only package): the
    hint is then the only evidence, its lines kept with no pages of their own, every page common. ``evidence_fn(page, text)`` -> the page's line evidence (default:
    the text detector's ``page_evidence``).
    """
    if not isinstance(page_count, int) or page_count < 1:
        raise PackageMapError(f"page_count must be a positive whole number, got {page_count!r}")
    for name, texts in (("page_texts", page_texts), ("text_layer", text_layer or {})):
        outside = sorted(p for p in texts if not (isinstance(p, int) and 1 <= p <= page_count))
        if outside:
            raise PackageMapError(f"{name} holds pages outside 1..{page_count}: {outside[:10]}")
    if evidence_fn is None:
        from serving.lob_detection.text_detector import page_evidence as evidence_fn

    allowed = adapter_lines()
    notes: list[str] = []
    hint = _canonical_hint(lines_hint, allowed, notes)

    assigned: dict[int, str | None] = {}           # page -> its line, None = common
    sources: dict[int, PageSource] = {}
    chosen_texts: dict[int, str] = {}
    master_pages: list[int] = []
    master_lines: list[str] = []
    rejected: set[str] = set()
    previous: str | None = None                    # the part the next evidence-less page continues
    in_bop = False
    shareable: list[int] = []                      # common pages a part's read also gets (R2 M7)

    # Every page's evidence first: a section heading (SECTION II - LIABILITY) names its line only beside
    # other evidence for that line somewhere in the document (the text detector's rule) - a homeowners
    # watercraft endorsement's "Section II - Liability" is no businessowners part.
    page_evidence_of: dict[int, list[Evidence]] = {}
    for page in range(1, page_count + 1):
        text, _source = _page_text(page, page_texts, text_layer)
        if text is not None:
            page_evidence_of[page] = [e for e in evidence_fn(page, text) or ()]
    supported = _supported_lines(page_evidence_of.values())

    for page in range(1, page_count + 1):
        text, source = _page_text(page, page_texts, text_layer)
        if text is None:
            if previous is not None and _hinted(previous, hint):
                assigned[page], sources[page] = previous, "line_hint"
            else:
                # Nothing to read the page from and no hinted part to keep it in: common. The part before it
                # still runs past it, so a scan's unreadable page does not cut a part in two.
                assigned[page], sources[page] = None, "unassigned"
            continue
        chosen_texts[page] = text
        sources[page] = source
        evidence = page_evidence_of[page]
        strong, package_signal, raw_lines = _score(evidence, allowed, rejected, in_bop, supported)
        if raw_lines:
            in_bop = bool(raw_lines & (BOP_PARTS | {BOP_LINE})) or (
                in_bop and raw_lines <= set(BOP_TRANSLATE))

        if _is_master(text, evidence):
            master_pages.append(page)
            master_lines.extend(line for line in strong if line not in master_lines)
            assigned[page] = previous = None
            continue
        common_signal = package_signal or any(p.search(text) for p in _COMMON_PATTERNS)
        if not strong:
            # No line evidence: a common form starts the common pages; anything else continues the part before.
            assigned[page] = None if common_signal else previous
            previous = assigned[page]
            if assigned[page] is None and any(assigned.get(q) for q in range(1, page)):
                # Inside the package (a part came before): a page left common here may be a part's schedule -
                # after a common form, or naming a line only indirectly beside a notice. Shared (R2 M7).
                indirect = any((e.signal or "").lower().startswith(_INDIRECT) for e in evidence)
                if not common_signal or indirect:
                    shareable.append(page)
            continue
        ranked = sorted(strong.items(), key=lambda item: -item[1])
        best_weight = ranked[0][1]
        tied = [line for line, weight in ranked if weight == best_weight]
        best = previous if previous in tied else tied[0]
        similar = [line for line, weight in ranked if line != best and weight >= SIMILAR_WEIGHT * best_weight]
        if similar and common_signal:
            notes.append(f"page {page} names {', '.join([best, *similar])} with similar weight beside common "
                         "forms: a common schedule, kept common (and shared with a part's read)")
            assigned[page] = previous = None
            shareable.append(page)
            continue
        if similar:
            notes.append(f"page {page} names {', '.join([best, *similar])} with similar weight: "
                         f"given to {best}, the stronger")
        assigned[page] = previous = best

    _split_businessowners(assigned, notes)
    lines = list(dict.fromkeys(line for _page, line in sorted(assigned.items()) if line is not None))
    pages_by_line = {line: tuple(p for p, a in sorted(assigned.items()) if a == line) for line in lines}
    common_pages = tuple(p for p, a in sorted(assigned.items()) if a is None)

    no_text = not chosen_texts
    for line in hint:
        if line in lines or (line == BOP_LINE and BOP_PARTS & set(lines)):
            continue
        if no_text:
            # No page has any text (an image-only package, no text layer): the line hint is the only evidence
            # (spec section 2's last backup). The line is kept with no pages of its own; every page is common.
            lines.append(line)
            pages_by_line[line] = ()
            continue
        if line in master_lines:
            lines.append(line)
            pages_by_line[line] = ()
            notes.append(f"hinted line {line} has no pages of its own; kept because the common declarations "
                         f"(page {master_pages[0]}) list it")
        else:
            notes.append(f"hinted line {line} was found on no page and is not listed on a common declarations "
                         "page; not added")
    for line in master_lines:
        if line not in lines:
            notes.append(f"the common declarations list {line} but no page of its own was found; not added")
    if rejected:
        notes.append(f"evidence named lines that are not adapter lines, ignored: {', '.join(sorted(rejected))}")
    if no_text and hint:
        notes.append(f"no page has text: the hinted lines {', '.join(hint)} are kept with no pages of their own "
                     "(each part is read over the declarations page); every page is common")
    unassigned = [p for p, s in sorted(sources.items()) if s == "unassigned"]
    if unassigned:
        notes.append(f"no text for page(s) {_pages(unassigned)} and no hinted part to keep them in: common")

    declarations = _declarations_page(master_pages, chosen_texts, page_count)
    if declarations is not None and declarations not in common_pages:
        # A page of one part (its own declarations) is no package's common declarations page: every other part
        # would read it as theirs (R2 M6).
        notes.append(f"page {declarations} reads as declarations but belongs to the "
                     f"{assigned.get(declarations)} part: no common declarations page")
        declarations = None
    shared = _shared_pages(shareable, assigned, set(lines))
    flags: list[str] = []
    if shared:
        flags.append(FLAG_PAGE_SHARED)
        notes.append("common page(s) that may hold a part's schedule, read with that part too: "
                     + "; ".join(f"{line}: {_pages(list(pages))}" for line, pages in shared.items()))
    package_map = PackageMap(
        page_count=page_count,
        lines=tuple(lines),
        pages_by_line=pages_by_line,
        common_pages=common_pages,
        declarations_page=declarations,
        page_sources=dict(sorted(sources.items())),
        notes=tuple(notes),
        flags=tuple(flags),
        shared_pages=shared,
    )
    check_package_map(package_map)
    return package_map


def _shared_pages(pages: Sequence[int], assigned: Mapping[int, str | None], lines: set[str]
                  ) -> dict[str, tuple[int, ...]]:
    """Each shareable common page given to the part before it - or, with none before, the part after (R2 M7)."""
    out: dict[str, list[int]] = {}
    for page in pages:
        before = next((assigned[q] for q in range(page - 1, 0, -1) if assigned.get(q) in lines), None)
        after = next((assigned[q] for q in sorted(assigned) if q > page and assigned.get(q) in lines), None)
        line = before or after
        if line is not None and page not in out.setdefault(line, []):
            out[line].append(page)
    return {line: tuple(sorted(pages)) for line, pages in out.items() if pages}


def check_package_map(package_map: PackageMap) -> None:
    """Raise unless every page 1..page_count is placed exactly once and every line is a canonical adapter line."""
    expected = tuple(range(1, package_map.page_count + 1))
    placed = list(package_map.common_pages)
    for pages in package_map.pages_by_line.values():
        placed.extend(pages)
    doubled = sorted({p for p in placed if placed.count(p) > 1})
    if doubled:
        raise PackageMapError(f"pages placed more than once: {doubled[:10]}")
    if package_map.all_pages() != expected:
        missing = sorted(set(expected) - set(placed))
        extra = sorted(set(placed) - set(expected))
        raise PackageMapError(f"the package map loses or invents pages: missing {missing[:10]}, extra {extra[:10]}")
    if set(package_map.pages_by_line) != set(package_map.lines) or len(set(package_map.lines)) != len(package_map.lines):
        raise PackageMapError(f"lines {package_map.lines} and pages_by_line {sorted(package_map.pages_by_line)} differ")
    allowed = adapter_lines()
    bad = [line for line in package_map.lines if line not in allowed or line == PACKAGE_LINE or merge_line(line) != line]
    if bad:
        raise PackageMapError(f"lines that are not canonical part lines: {bad}")
    if set(package_map.page_sources) != set(expected):
        raise PackageMapError("page_sources must name a source for every page")
    for line, pages in (package_map.shared_pages or {}).items():
        if line not in package_map.lines or not set(pages) <= set(package_map.common_pages):
            raise PackageMapError(f"shared pages {list(pages)} of {line}: a shared page is a common page given to a "
                                  "line of the map")
    if package_map.declarations_page is not None and package_map.declarations_page not in expected:
        raise PackageMapError(f"declarations page {package_map.declarations_page} is outside 1..{package_map.page_count}")


def confirm_lines(
    package_map: PackageMap,
    *,
    model: Any,
    generate: Callable[..., Any],
    image_paths: Sequence[str],
    page_texts: Mapping[int, str] | None,
    adapter: str | None = None,
) -> PackageMap:
    """One short model call over the declarations page and each part's first page (design step 2).

    ``adapter`` None reads with the base alone (``NO_ADAPTER``). The answer is held to
    ``{"lines": [adapter lines], "notes": str}``. A line the model adds is added with no pages of its own
    (``package:line_added_by_model``); a line it leaves out keeps its pages (``package:line_dropped_by_model``)
    - a person reviews the disagreement. A failed or unreadable call leaves the map as it was, with a note.
    ``page_texts`` None: images only (each page's marker, no text).
    """
    from common.prompts import _env, _pages_phrase
    from contracts.page_text import EMPTY_PAGE_TEXT, PAGE_MARKER
    from inference_core.input_builder import _image_block
    from inference_core.model_runner import NO_ADAPTER

    check_package_map(package_map)
    if len(image_paths) < package_map.page_count:
        raise PackageMapError(f"{len(image_paths)} page image(s) for a {package_map.page_count}-page package")
    pages = confirm_pages(package_map)
    choices = confirm_choices()
    system = _env().get_template(_CONFIRM_TEMPLATE).render(
        found=[(line, _pages_phrase(package_map.pages_by_line[line]) if package_map.pages_by_line[line]
                else "listed on the common declarations, no pages of its own")
               for line in package_map.lines],
        choices=choices,
    ).strip()
    content: list[dict[str, Any]] = []
    for page in pages:
        content.append(_image_block(image_paths[page - 1]))
        marker = PAGE_MARKER.format(page=page, total=package_map.page_count)
        if page_texts is None:
            content.append({"type": "text", "text": marker})
        else:
            text = page_texts.get(page) or ""
            content.append({"type": "text", "text": marker + "\n\n" + (text if text.strip() else EMPTY_PAGE_TEXT)})
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]

    try:
        result = generate(model, messages, adapter=NO_ADAPTER if adapter is None else adapter,
                          want_logprobs=False, json_schema=confirm_schema(choices),
                          max_new_tokens=CONFIRM_MAX_TOKENS)
        answered, model_notes = parse_confirm_answer(getattr(result, "text", result), choices)
    except Exception as exc:  # noqa: BLE001 - any failure leaves the map as it was, noted for the reviewer
        log.warning("package confirm call failed, map kept as built: %s", exc)
        return dataclasses.replace(package_map, notes=(*package_map.notes,
                                                       f"confirm call failed, map unchanged: {exc}"))

    added = [line for line in answered if line not in package_map.lines]
    dropped = [line for line in package_map.lines if line not in answered]
    notes = list(package_map.notes)
    flags = list(package_map.flags)
    pages_by_line = dict(package_map.pages_by_line)
    if added:
        for line in added:
            pages_by_line[line] = ()
        notes.append(f"the model added {', '.join(added)} (no pages of its own; a person checks)")
        flags.append(FLAG_LINE_ADDED)
    if dropped:
        notes.append(f"the model left out {', '.join(dropped)}; their pages are kept (a person checks)")
        flags.append(FLAG_LINE_DROPPED)
    if model_notes:
        notes.append(f"model: {model_notes}")
    confirmed = dataclasses.replace(
        package_map, lines=(*package_map.lines, *added), pages_by_line=pages_by_line,
        notes=tuple(notes), flags=tuple(dict.fromkeys(flags)),
    )
    check_package_map(confirmed)
    return confirmed


def confirm_pages(package_map: PackageMap) -> list[int]:
    """The pages the confirm call is shown: the declarations page and the first page of each part, in order."""
    pages = {package_map.declarations_page or 1}
    pages.update(line_pages[0] for line_pages in package_map.pages_by_line.values() if line_pages)
    return sorted(pages)


def confirm_choices() -> list[str]:
    """Every line the confirm answer may name: the adapter lines that can be parts - never the package itself,
    the businessowners policy as a whole (its parts are boppr / bopgl) or the catch-all (R2 L5)."""
    return sorted(adapter_lines() - {PACKAGE_LINE, BOP_LINE, "other"})


def confirm_schema(choices: Sequence[str]) -> dict[str, Any]:
    """The JSON the confirm answer is held to (structured decoding)."""
    return {
        "type": "object",
        "properties": {
            "lines": {"type": "array", "items": {"type": "string", "enum": list(choices)}},
            "notes": {"type": "string"},
        },
        "required": ["lines", "notes"],
        "additionalProperties": False,
    }


def parse_confirm_answer(text: str, choices: Sequence[str]) -> tuple[list[str], str]:
    """``(lines, notes)`` from the confirm answer; raises on anything that is not the schema's shape."""
    answer = json.loads(text)
    if not isinstance(answer, dict) or not isinstance(answer.get("lines"), list):
        raise PackageMapError(f"confirm answer is not {{'lines': [...], 'notes': ...}}: {text[:200]!r}")
    lines: list[str] = []
    for value in answer["lines"]:
        line = merge_line(value) if isinstance(value, str) else value
        if line not in choices:
            raise PackageMapError(f"confirm answer names {value!r}, not an adapter line")
        if line not in lines:
            lines.append(line)
    notes = answer.get("notes")
    return lines, notes.strip() if isinstance(notes, str) else ""


def _canonical_hint(lines_hint: Sequence[str], allowed: frozenset[str], notes: list[str]) -> list[str]:
    """The hinted lines in canonical names; the package itself is not a part line. Refuses a non-adapter line."""
    if isinstance(lines_hint, str):
        lines_hint = [lines_hint]
    hint: list[str] = []
    for value in lines_hint:
        # As training and scoring spell a line (common.lob.schema_line): a hint
        # naming cgl or workers_comp is the gl or wc part, not a refusal.
        line = schema_line(value.strip().lower() if isinstance(value, str) else value)
        if line == PACKAGE_LINE:
            notes.append("hint commercial_package names the package, not a part: its parts come from the pages")
            continue
        if line not in allowed:
            raise PackageMapError(f"lines_hint names {value!r}, not an adapter line (common.lob.adapter_lines)")
        if line not in hint:
            hint.append(line)
    return hint


def _hinted(line: str, hint: Sequence[str]) -> bool:
    """Whether a part's line is one the detector found (a businessowners part counts as the businessowners line)."""
    return line in hint or (line in BOP_PARTS and BOP_LINE in hint)


def _page_text(page: int, page_texts: Mapping[int, str], text_layer: Mapping[int, str] | None
               ) -> tuple[str | None, PageSource]:
    """The page's text and where it came from: the markdown, else the PDF text layer, else none."""
    markdown = page_texts.get(page)
    if isinstance(markdown, str) and markdown.strip():
        return markdown, "markdown"
    layer = (text_layer or {}).get(page)
    if isinstance(layer, str) and layer.strip():
        return layer, "text_layer"
    return None, "unassigned"


def _supported_lines(pages: Any) -> frozenset[str]:
    """The lines some evidence names other than a section heading, a mention or an indirect clue - a package
    signal naming the line counts (``package:businessowners`` names boppr and bopgl)."""
    out: set[str] = set()
    for evidence in pages:
        for item in evidence:
            signal = (item.signal or "").lower()
            if signal in (_SECTION_SIGNAL, _MENTION_SIGNAL) or signal.startswith(_INDIRECT):
                continue
            if isinstance(item.line, str):
                out.add(merge_line(item.line))
    return frozenset(out)


def _score(evidence: Sequence[Evidence], allowed: frozenset[str], rejected: set[str], in_bop: bool,
           supported: frozenset[str] | None = None) -> tuple[dict[str, float], bool, set[str]]:
    """``(line -> strong weight, package / common signal seen, the lines the strong evidence names)``.

    Indirect evidence (payroll, VIN, ...) never starts or switches a part on its own: it is everywhere a
    declarations page summarises the policy. Nor does a mention (a line's title words inside a sentence: a
    reference, not a part), nor a section heading for a line no other evidence in the document names
    (``supported``; None: every line). Inside a businessowners policy, property and liability evidence
    are its two parts; a specific part outweighs the businessowners line as a whole.
    """
    raw: dict[str, float] = {}
    package_signal = False
    for item in evidence:
        signal = (item.signal or "").lower()
        line = merge_line(item.line) if isinstance(item.line, str) else item.line
        if line == PACKAGE_LINE or signal.startswith(_COMMON_SIGNAL_PREFIXES):
            package_signal = True
            continue
        if line not in allowed:
            rejected.add(str(item.line))
            continue
        if signal.startswith(_INDIRECT) or signal == _MENTION_SIGNAL:
            continue
        if signal == _SECTION_SIGNAL and supported is not None and line not in supported and not in_bop:
            continue
        raw[line] = raw.get(line, 0.0) + float(item.weight)
    names = set(raw)
    bop = bool(names & (BOP_PARTS | {BOP_LINE})) or (in_bop and bool(names) and names <= set(BOP_TRANSLATE))
    if not bop:
        return raw, package_signal, names
    scores: dict[str, float] = {}
    for line, weight in raw.items():
        part = BOP_TRANSLATE.get(line, line)
        scores[part] = scores.get(part, 0.0) + weight
    if BOP_LINE in scores and BOP_PARTS & set(scores):
        scores.pop(BOP_LINE)
    return scores, package_signal, names


def _is_master(text: str, evidence: Sequence[Evidence]) -> bool:
    """The ISO common policy declarations: its title or form number printed in the page's head or foot.
    Head and foot only: a part's forms schedule lists "IL DS 00 ... Common Policy Declarations" in its body
    and is not the master page - which is also why the detector's common-declarations signals (they carry no
    position) do not decide it. ``evidence`` stays in the signature for its callers."""
    edges = text[:MASTER_HEAD_CHARS] + "\n" + text[-MASTER_FOOT_CHARS:]
    return any(pattern.search(edges) for pattern in _MASTER_PATTERNS)


def _split_businessowners(assigned: dict[int, str | None], notes: list[str]) -> None:
    """A businessowners policy printing its property or liability part is read as those parts: pages naming
    only the businessowners policy as a whole (its declarations, its shared conditions) become common."""
    if not BOP_PARTS & set(assigned.values()):
        return
    shared = [page for page, line in sorted(assigned.items()) if line == BOP_LINE]
    for page in shared:
        assigned[page] = None
    if shared:
        notes.append(f"businessowners page(s) {_pages(shared)} serve both its property and liability parts: common")


def _declarations_page(master_pages: Sequence[int], texts: Mapping[int, str], page_count: int) -> int:
    """The common declarations (master) page; else the page contracts.window_plan's rule finds; else 1."""
    if master_pages:
        return master_pages[0]
    from contracts.window_plan import pages_to_read

    _pages_read, found = pages_to_read(dict(texts), page_count)
    return found or 1


def _pages(pages: Sequence[int]) -> str:
    return ", ".join(str(p) for p in pages)
