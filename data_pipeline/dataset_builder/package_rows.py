"""Training rows for the reads serving now makes beyond one line's whole document
(spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md, sections 2, 4/A6 and 5).

**A package policy** is read by serving as one common read and one read per line
part (``serving.package``). Its gold arrives per part (decision D1): a common gold
against ``_fallback.json``, one gold per part against that line's schema, and the
page map (:class:`PackageGold`). Its training rows are those reads, built as
serving builds them:

* the **common read** - windows over the map's common pages, ``lob`` None (the
  fallback schema), hint ``render_hint("package_common", lines=..., pages_by_line=...)``,
  targets the common gold sliced per window as a single line's are;
* one **part read** per line - windows over the part's pages and the declarations
  page (``PackageMap.part_pages``, serving's own), ``lob`` the line, hint
  ``render_hint("package_part", line=..., declarations_page=...)``, targets that
  part's gold.

Each row records its read (``read``: ``package_common`` / ``package_part:<line>``)
and the line it trains and is scored as (``line``: ``commercial_package`` for the
common read, the part's line for a part read).

**A policy of one line with no schema** (:func:`line_named_hint`) is one read
against the fallback with hint ``render_hint("line_named", line=...)``.

Window planning, messages and targets are the corpus build's own
(``build_jsonl._policy_window_rows``), told the read's pages and hint: the same
``contracts.window_plan`` planner over the same restricted pages as
``serving.pipeline._extract_policy_windows``, and the same
``inference_core.input_builder.build_messages(..., hint=)`` serving sends, so a
row's prompt is byte-identical to the request it trains for.

**Where a package is stored** (``import_prepared``): the common gold is the
document's ``golden.json``; each part's gold ``golden.part.<line>.json`` beside it
(:func:`part_gold_key`); the page map in the label metadata under ``package``
(``{"declarations_page", "common_pages", "parts": [{"line", "pages"}]}``), with
``lob`` ``commercial_package`` and ``package_lines``. The corpus loader reads
them back with :func:`load_package`.

**The line question** (:func:`lob_question_rows`): the model detector's question
(``serving.lob_detection.model_detector.detection_messages``) over the gold
document's page groups, its answer (``detection_answer``) the gold's line(s) with
the evidence the text detector finds on those pages
(``serving.lob_detection.text_detector.page_evidence``) - only quotes the page
prints.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: The line a package's common read trains and is scored as.
PACKAGE_LINE = "commercial_package"

#: A row's ``read``: which of serving's reads it trains.
READ_COMMON = "package_common"
READ_PART = "package_part"            # written ``package_part:<line>``
READ_LINE_NAMED = "line_named"
READ_LOB_QUESTION = "lob_question"

#: The metadata key holding a package's page map, and its lines.
PACKAGE_KEY = "package"
PACKAGE_LINES_KEY = "package_lines"
#: Per part line, the label paths of values no page prints (prepare_bundles' label rules).
PACKAGE_UNPRINTED_KEY = "package_unprinted_values"

#: The model detector reads this many pages per call unless serving is configured
#: otherwise (spec section 1: ``batch_pages``, default 4).
DEFAULT_BATCH_PAGES = 4
#: At most this many quotes per line in one line-question answer.
MAX_QUOTES_PER_LINE = 3


class PackageError(ValueError):
    """Raised when a package's gold or page map cannot be trained on as delivered."""


# --------------------------------------------------------------------------
# The package gold
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PackageGold:
    """A package document's per-part gold: its page map and one gold per part.

    The common gold is the document's own ``golden_label``. ``parts`` keeps the
    delivered document order."""

    page_count: int
    declarations_page: int | None
    common_pages: tuple[int, ...]
    parts: tuple[tuple[str, tuple[int, ...]], ...]
    part_golds: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Per part line, label paths of values no page prints (windows holding one are left out).
    part_unprinted: dict[str, list[str]] = field(default_factory=dict)

    @property
    def lines(self) -> tuple[str, ...]:
        return tuple(line for line, _ in self.parts)

    @property
    def pages_by_line(self) -> dict[str, tuple[int, ...]]:
        return {line: pages for line, pages in self.parts}

    def package_map(self) -> Any:
        """The map as serving holds one (``serving.package.types.PackageMap``): its
        ``part_pages`` is what a part read is planned over, on both sides."""
        from serving.package.types import PackageMap

        return PackageMap(page_count=self.page_count, lines=self.lines, pages_by_line=self.pages_by_line,
                          common_pages=self.common_pages, declarations_page=self.declarations_page)

    def map_dict(self) -> dict[str, Any]:
        """The page map in its delivered shape (``parts.json``), as metadata stores it."""
        return {"declarations_page": self.declarations_page, "common_pages": list(self.common_pages),
                "parts": [{"line": line, "pages": list(pages)} for line, pages in self.parts]}


def package_line(name: object) -> str:
    """A part's line as the repository names it (``cgl`` is ``gl``, ``cpl`` is
    comprehensive_personal_liability), or :class:`PackageError`."""
    from common.lob import adapter_lines, lob_lines

    found = lob_lines(str(name)) if isinstance(name, str) and name.strip() else frozenset()
    if len(found) != 1:
        raise PackageError(f"a package part names its line as one string, got {name!r}")
    line = next(iter(found))
    if line == PACKAGE_LINE:
        raise PackageError("a package part cannot itself be commercial_package: name the part's own line")
    if line not in adapter_lines():
        raise PackageError(f"package part line {name!r} ({line}) is no line the adapter trains: "
                           f"one of {sorted(adapter_lines() - {PACKAGE_LINE})}")
    return line


def _pages(value: Any, what: str) -> tuple[int, ...]:
    if not isinstance(value, list) or any(isinstance(p, bool) or not isinstance(p, int) for p in value):
        raise PackageError(f"{what} is a list of page numbers, got {value!r}")
    return tuple(value)


def parse_package_map(data: Mapping[str, Any], page_count: int) -> PackageGold:
    """The delivered page map (``parts.json``), checked: at least two parts, each a
    line the adapter trains (named once), at least one common page, and every page
    of the document - 1..``page_count`` - placed exactly once. The golds are added
    by :func:`with_golds`."""
    if not isinstance(data, Mapping):
        raise PackageError(f"a package map is a JSON object, got {type(data).__name__}")
    if page_count < 1:
        raise PackageError(f"a package of {page_count} page(s) has no page to read")
    declarations = data.get("declarations_page")
    if declarations is not None and (isinstance(declarations, bool) or not isinstance(declarations, int)
                                     or not 1 <= declarations <= page_count):
        raise PackageError(f"declarations_page {declarations!r} is not a page of this {page_count}-page document")
    common = _pages(data.get("common_pages"), "common_pages")
    if not common:
        raise PackageError("a package has common pages (the declarations, the common forms): common_pages is "
                           "empty, so serving's common read would have no page to read")
    raw_parts = data.get("parts")
    if not isinstance(raw_parts, list) or len(raw_parts) < 2:
        raise PackageError("a package holds at least two line parts (parts: [{line, pages}, ...]); a policy of "
                           "one line is delivered as that line")
    parts: list[tuple[str, tuple[int, ...]]] = []
    for entry in raw_parts:
        if not isinstance(entry, Mapping):
            raise PackageError(f"a package part is {{line, pages}}, got {entry!r}")
        line = package_line(entry.get("line"))
        if line in {name for name, _ in parts}:
            raise PackageError(f"package part line {line} is named twice")
        pages = _pages(entry.get("pages"), f"part {line}'s pages")
        if not pages:
            raise PackageError(f"package part {line} places no page")
        parts.append((line, pages))
    placed = Counter([*common, *(page for _, pages in parts for page in pages)])
    twice = sorted(page for page, times in placed.items() if times > 1)
    outside = sorted(page for page in set(placed) if not 1 <= page <= page_count)
    missing = sorted(set(range(1, page_count + 1)) - set(placed))
    if twice or outside or missing:
        raise PackageError(
            f"every page of the document is placed exactly once (pages 1..{page_count}): "
            + "; ".join(text for text in (f"placed twice {twice}" if twice else "",
                                          f"not a page of the document {outside}" if outside else "",
                                          f"placed nowhere {missing}" if missing else "") if text))
    return PackageGold(page_count=page_count, declarations_page=declarations, common_pages=tuple(sorted(common)),
                       parts=tuple((line, tuple(sorted(pages))) for line, pages in parts))


def with_golds(package: PackageGold, part_golds: Mapping[str, dict[str, Any]],
               part_unprinted: Mapping[str, Sequence[str]] | None = None) -> PackageGold:
    """``package`` with a gold for each of its parts - exactly its parts, each a JSON object."""
    golds = {package_line(name): gold for name, gold in part_golds.items()}
    if set(golds) != set(package.lines):
        raise PackageError(f"the part golds are for {sorted(golds)} and the package's parts are "
                           f"{sorted(package.lines)}: one gold per part, no more")
    if bad := sorted(line for line, gold in golds.items() if not isinstance(gold, dict)):
        raise PackageError(f"the part gold(s) of {bad} are not JSON objects")
    unprinted = {package_line(name): list(paths) for name, paths in (part_unprinted or {}).items()}
    return dataclasses.replace(package, part_golds=golds, part_unprinted=unprinted)


def part_validation_errors(line: str, gold: dict[str, Any]) -> list[str]:
    """A part gold's errors against its line's schema (a line with no schema: ``_fallback.json``)."""
    from common.schemas import iter_validation_errors

    return [str(error) for error in iter_validation_errors(gold, "policy", None, line)]


def part_gold_key(doc_type: str, source_id: str, line: str, tenant_id: str | None = None) -> str:
    """Where a package part's gold is stored: ``golden.part.<line>.json`` beside the
    document's ``golden.json`` (which :func:`list_labeled_source_ids` does not take
    for a document of its own)."""
    from artifact_registry import paths

    return f"{paths.golden_label_dir(doc_type, source_id, tenant_id)}/golden.part.{line}.json"


def load_package(client: Any, doc_type: str, source_id: str, tenant_id: str | None, metadata: Mapping[str, Any],
                 page_count: int) -> PackageGold | None:
    """A labelled document's package gold, as ``import_prepared`` stored it, or None
    for a document that is no package. For the corpus loader
    (``orchestration.pipeline_dag.load_labeled_documents``: ``SourceDocument(package=...)``).
    Each part's gold is read under the form-edition rule, as ``load_golden_label``
    reads the common one."""
    stored = metadata.get(PACKAGE_KEY)
    if not stored:
        return None
    from data_pipeline.ingestion.label_rules import under_edition_rule

    package = parse_package_map(stored, page_count)
    golds = {line: under_edition_rule(client.read_json(part_gold_key(doc_type, source_id, line, tenant_id)),
                                      doc_type, line)
             for line in package.lines}
    return with_golds(package, golds, metadata.get(PACKAGE_UNPRINTED_KEY) or {})


# --------------------------------------------------------------------------
# The reads a document is trained as
# --------------------------------------------------------------------------


def line_named_hint(lob: object) -> str | None:
    """The hint serving sends with a policy of ONE line that has no schema of its
    own (mobile_homeowners, comprehensive_personal_liability, life, other:
    ``common.lob.fallback_schema_lines()`` minus commercial_package), else None.
    The same rule as ``serving.package.package_reads.line_named_hint``."""
    from common.lob import fallback_schema_lines, single_line
    from common.prompts import render_hint

    line = single_line(lob)
    if line is None or line == PACKAGE_LINE or line not in fallback_schema_lines():
        return None
    return render_hint("line_named", line=line)


@dataclass(frozen=True)
class PackageRead:
    """One of serving's reads of a package, as a training document of its own."""

    read: str                            # package_common / package_part:<line>
    line: str                            # what the rows train and score as
    lob: str | None                      # what the prompt and the target are read with
    read_pages: tuple[int, ...]
    hint: str
    document: Any                        # a SourceDocument: the read's gold over the package's pages


def package_reads(document: Any) -> list[PackageRead]:
    """The common read and the part reads of a package document, built once per
    document (each read's target is prepared once, whatever the mode).

    The common read: the common pages, ``lob`` None (``_fallback.json``), the
    common gold, hint ``package_common`` naming the lines and their own pages.
    A part read: ``PackageMap.part_pages`` (its pages and the declarations page),
    ``lob`` the line, its gold, hint ``package_part``."""
    cached = getattr(document, "_package_reads", None)
    if cached is not None:
        return cached
    from common.prompts import render_hint

    package: PackageGold = document.package
    if package.page_count != len(document.image_paths):
        raise PackageError(f"{document.source_id}: its package map places {package.page_count} pages and the "
                           f"document has {len(document.image_paths)}")
    package_map = package.package_map()

    def read_document(gold: dict[str, Any], lob: str | None, unprinted: list[str]) -> Any:
        # A copy of the document holding the read's gold: its own target cache, the same pages and text.
        return dataclasses.replace(document, golden_label=gold, lob=lob, package=None,
                                   unprinted_values=list(unprinted))

    reads = [PackageRead(
        read=READ_COMMON, line=PACKAGE_LINE, lob=None, read_pages=tuple(package_map.common_pages),
        hint=render_hint("package_common", lines=package_map.lines, pages_by_line=package_map.pages_by_line),
        document=read_document(document.golden_label, None, document.unprinted_values),
    )]
    for line in package_map.lines:
        reads.append(PackageRead(
            read=f"{READ_PART}:{line}", line=line, lob=line, read_pages=package_map.part_pages(line),
            hint=render_hint("package_part", line=line, declarations_page=package_map.declarations_page),
            document=read_document(package.part_golds[line], line, package.part_unprinted.get(line, [])),
        ))
    document._package_reads = reads
    return reads


def with_hint(row: dict[str, Any], hint: str | None, *, lob: str | list[str] | None, page_numbers: Sequence[int],
              total_pages: int, image_paths: Sequence[str], ocr_pages: Sequence[str] | None) -> dict[str, Any]:
    """``row`` (``build_training_row``'s) with its messages built again by
    ``build_messages(..., hint=)`` - what serving sends with a hint - and the same
    answer. A row with no hint is returned as it is."""
    if hint is None:
        return row
    from inference_core.input_builder import build_messages

    built = build_messages(
        row["doc_type"], image_paths, ocr_pages, row["modality_mode"],
        acord_form=row.get("acord_form"), lob=lob, sections=row.get("sections"),
        assistant_content=row["messages"][-1]["content"], page_numbers=page_numbers, total_pages=total_pages,
        hint=hint,
    )
    return {**row, "messages": built.messages}


# --------------------------------------------------------------------------
# The line question (A1's evidence, A2's question and answer)
# --------------------------------------------------------------------------


def detection_batch_pages() -> int:
    """Pages per model-detector call, as serving reads them: the decision chain's
    settings (``serving.lob_detection.decide.detection_settings``) where it is
    built, else ``routing.lob_detection.batch_pages`` in
    configs/inference/vllm_serving.yaml, else the spec's default 4."""
    try:
        from serving.lob_detection.decide import detection_settings
    except ImportError:
        from common.config import CONFIG_DIR, load_yaml

        path = CONFIG_DIR / "inference" / "vllm_serving.yaml"
        routing = (load_yaml(path).get("routing") or {}) if path.exists() else {}
        value = (routing.get("lob_detection") or {}).get("batch_pages")
        return int(value) if value else DEFAULT_BATCH_PAGES
    return int(detection_settings().batch_pages)


def detection_lines() -> list[str]:
    """The lines the model detector chooses among: every line the adapter trains
    (spec section 4/A1: ``common.lob.adapter_lines()``), sorted."""
    from common.lob import adapter_lines

    return sorted(adapter_lines())


def gold_lines(document: Any) -> tuple[list[str], bool]:
    """``(lines, package)``: the line(s) a document's gold says it is of. A package
    lists every part line; a single line itself; nothing for no line or an unknown one."""
    from common.lob import adapter_lines, lob_lines

    if document.package is not None:
        return list(document.package.lines), True
    found = sorted(lob_lines(document.lob) & adapter_lines())
    if not found or found != sorted(lob_lines(document.lob)):
        return [], False
    if found == [PACKAGE_LINE]:
        # A package whose parts were not delivered: its part lines are unknown.
        return [], False
    return found, len(found) > 1


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _printed(quote: str, text: str) -> bool:
    """Whether the page prints the quote (whitespace aside), as serving's quote check requires."""
    quote = _squash(quote)
    return bool(quote) and quote in _squash(text)


def group_evidence(lines: Sequence[str], pages: Sequence[int], texts: Sequence[str],
                   signals: dict | None = None) -> dict[str, list[Any]]:
    """Per gold line, the text detector's evidence on these pages - only quotes the
    page prints - strongest first, at most :data:`MAX_QUOTES_PER_LINE`."""
    from serving.lob_detection.text_detector import page_evidence

    wanted = set(lines)
    found: dict[str, list[Any]] = {line: [] for line in lines}
    for page in pages:
        text = texts[page - 1] if page <= len(texts) else ""
        if not (text or "").strip():
            continue
        for evidence in page_evidence(page, text, signals):
            if evidence.line in wanted and _printed(evidence.quote, text):
                found[evidence.line].append(evidence)
    out: dict[str, list[Any]] = {}
    for line, items in found.items():
        unique = {(e.page, _squash(e.quote)): e for e in sorted(items, key=lambda e: (-e.weight, e.page))}
        out[line] = list(unique.values())[:MAX_QUOTES_PER_LINE]
    return out


def _reasoning(found: Mapping[str, list[Any]], package: bool) -> str:
    """A short, factual reasoning: where each line's evidence is printed."""
    parts = [f"{line}: " + "; ".join(f'page {e.page} prints "{_squash(e.quote)}"' for e in items)
             for line, items in found.items() if items]
    lead = "A package policy with several line parts. " if package else ""
    return lead + ". ".join(parts) + "."


def lob_question_rows(document: Any, split: str, modes: Sequence[str], *, seed: int = 42,
                      counts: Any = None) -> list[dict[str, Any]]:
    """The model detector's line question over a gold document: one row per page
    group per mode.

    The groups are serving's (``batch_pages`` pages at a time, in order). Each row
    asks ``detection_messages`` over its group's images and - unless
    ``image_only`` - their text (under ``noisy_ocr_image``, corrupted per group as a
    window's text is), and answers ``detection_answer``: the gold's lines that the
    group prints evidence for, each with that evidence (the text detector's
    ``page_evidence`` on the document's own OCR text, the text serving checks a
    quote against; only quotes the page prints), and ``package`` true for a package.
    Groups are read until every gold line has been evidenced, as serving reads until
    sure; a group with no evidence for any gold line has no row - its answer would be
    a line named on no evidence. Nothing for a document that is no policy or whose
    line is unknown (a package delivered without its parts)."""
    from data_pipeline.dataset_builder.noisy_ocr_augment import corrupt_ocr_pages
    from serving.lob_detection.model_detector import detection_answer, detection_messages

    lines, package = gold_lines(document) if document.doc_type == "policy" else ([], False)
    if not lines:
        return []
    page_count = len(document.image_paths)
    size = detection_batch_pages()
    groups = [list(range(start, min(start + size, page_count + 1))) for start in range(1, page_count + 1, size)]
    texts = list(document.ocr_pages)
    choices = detection_lines()
    key = PACKAGE_LINE if document.package is not None else ",".join(lines)
    unseen = set(lines)
    rows: list[dict[str, Any]] = []
    for index, pages in enumerate(groups):
        if not unseen:
            break
        found = {line: items for line, items in group_evidence(lines, pages, texts).items() if items}
        if not found:
            if counts is not None:
                counts["lob_question.groups_without_evidence"] += 1
            continue
        unseen -= set(found)
        answer = detection_answer(
            [{"line": line, "confidence": 1.0,
              "evidence": [{"page": e.page, "quote": e.quote.strip()} for e in items]}
             for line, items in found.items()],
            package, _reasoning(found, package))
        images = [document.image_paths[page - 1] for page in pages]
        for mode_index, mode in enumerate(modes):
            group_texts: list[str] | None = None
            if mode != "image_only":
                group_texts = [texts[page - 1] if page <= len(texts) else "" for page in pages]
                if mode == "noisy_ocr_image":
                    group_texts, _details = corrupt_ocr_pages(
                        group_texts, f"{document.source_id}#lob_question:{index}", seed=seed)
            messages = list(detection_messages(images, group_texts, pages, page_count, choices))
            messages.append({"role": "assistant", "content": answer})
            rows.append({
                "doc_type": "policy", "acord_form": None, "lob": list(lines), "line": key,
                "read": READ_LOB_QUESTION, "modality_mode": mode, "source_id": document.source_id,
                "tenant_id": document.tenant_id, "split": split, "deidentified": False, "messages": messages,
                "task": "lob_detection", "mode_index": mode_index, "window_index": index, "window_pages": pages,
            })
    if counts is not None:
        counts["lob_question.rows"] += len(rows)
        if unseen:
            counts["lob_question.lines_without_evidence"] += len(unseen)
    return rows


def answer_json(row: dict[str, Any]) -> Any:
    """A row's answer, parsed (tests and reports)."""
    return json.loads(row["messages"][-1]["content"])
