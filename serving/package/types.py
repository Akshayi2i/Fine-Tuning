"""The shapes the hinted package read is built from - the contract its parts share.

Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

#: Where a page's line assignment came from, best first (the design's backups).
PageSource = Literal["markdown", "text_layer", "line_hint", "model", "unassigned"]

FLAG_PACKAGE_FALLBACK = "route:package_fallback"      # the audit reason: a package read
FLAG_PART_FAILED = "package:part_failed"              # one part's read failed; the rest is kept
FLAG_PART_INVALID = "package:part_invalid"            # one part's answer failed its schema
FLAG_LINE_ADDED = "package:line_added_by_model"       # the confirm call added a line the map missed
FLAG_LINE_DROPPED = "package:line_dropped_by_model"   # the confirm call dropped a mapped line
FLAG_LINE_WITHOUT_PAGES = "package:line_without_pages"  # a line no page is mapped to: read over the declarations page alone (G15)
FLAG_COMMON_FAILED = "package:common_failed"          # the common read failed; the parts are kept (G19)
FLAG_PAGE_SHARED = "package:page_shared"              # a common page also read with a part (it may hold its schedule)
FLAG_MANY_PARTS = "package:many_parts"                # more parts than FIDEON_PACKAGE_MAX_PARTS: all read, a person checks
FLAG_NO_PARTS = "package:no_parts"                    # the map holds no line: read whole against _fallback.json


@dataclass(frozen=True)
class PackageMap:
    """Which lines a package holds and which pages each is on. No page is lost:
    a page no line claims is a common page."""

    page_count: int
    lines: tuple[str, ...]                                    # canonical line names, document order
    pages_by_line: dict[str, tuple[int, ...]] = field(default_factory=dict)
    common_pages: tuple[int, ...] = ()                        # declarations, common forms, unclaimed pages
    declarations_page: int | None = None                      # the common declarations page
    page_sources: dict[int, PageSource] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    #: Common pages a part's read gets too (R2 M7): a page left common that may hold that part's schedule. Each
    #: page is still placed once (``all_pages``); the part reads it as well.
    shared_pages: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def all_pages(self) -> tuple[int, ...]:
        """Every page the map places, each once - must equal 1..page_count."""
        placed = set(self.common_pages)
        for pages in self.pages_by_line.values():
            placed.update(pages)
        return tuple(sorted(placed))

    def part_pages(self, line: str) -> tuple[int, ...]:
        """The pages a line's part is read over: its own, the common pages shared with it and the declarations
        page."""
        pages = set(self.pages_by_line.get(line, ())) | set((self.shared_pages or {}).get(line, ()))
        if self.declarations_page is not None:
            pages.add(self.declarations_page)
        return tuple(sorted(pages))


@dataclass(frozen=True)
class PartResult:
    """One read of a package: the common read (line None) or one line's part."""

    line: str | None
    schema_key: str                         # common.schemas.schema_key of what it was read against
    pages: tuple[int, ...]
    extraction: dict[str, Any] | None       # None when the read failed
    model: Literal["base", "adapter"]
    flags: tuple[str, ...] = ()
    error: str | None = None
    compare: dict[str, Any] | None = None   # under part model "both": the adapter's answer, kept beside
    printed_checked: bool = False           # the printed-values check ran on this read (its text was there)


@dataclass(frozen=True)
class PackageRead:
    """The merged package: one canonical JSON plus what each read did."""

    extraction: dict[str, Any]
    package_map: PackageMap
    parts: tuple[PartResult, ...]
    flags: tuple[str, ...] = ()
    needs_review: bool = True               # a package is never delivered straight through
    #: A part's value that disagreed with one another part supplied first: {path, part_id, kept_from, value}.
    conflicts: tuple[dict[str, Any], ...] = ()
