"""Steps 3-4 of the hinted package read: the common read and one read per line part
(Documentation/LOB_DETECTION_AND_PACKAGE_READ.md section 2; the design page
Documentation/Review Docs/ARCH_cpkge_hinted_read.html).

A package policy holds several lines. Read whole against ``_fallback.json`` it loses
every line's own sections (locations, buildings, vehicles...): the general schema has
no place for them. So it is read in pieces, each told what it is reading:

* the **common read** - the common pages, against ``_fallback.json``, with the hint
  ``package_common`` (the lines and their pages): the carrier, the insured, the policy,
  the premium, the forms;
* one **part read** per line - that line's pages and the declarations page, against the
  line's own schema (``_fallback.json`` for a line with none), with the hint
  ``package_part``;

and :func:`serving.package.package_merge.merge_package` makes one canonical JSON of them.

Each read is one ``serving.pipeline.extract`` call. A read that fails flags its part
(``package:part_failed``) and the rest is kept; only when nothing at all could be read
is the package refused.

Settings (environment):

* ``FIDEON_PACKAGE_READ``: ``hinted`` (default, the above), ``fallback`` (one read of the
  whole document against ``_fallback.json``, no hint - the behaviour before 2026-12-03),
  ``parts`` (one read per line, no hints, no common read - the older per-part read).
* ``FIDEON_PACKAGE_PART_MODEL``: ``base`` (no adapter), ``adapter`` (the release's), or
  ``both`` (default, decision D2: the base model's answer is the output, the adapter's is
  read too and kept in ``PartResult.compare`` for the comparison - about double the
  part calls).

The common read is made by the base model under ``base`` and ``both`` and by the
adapter under ``adapter``; it is never doubled.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Any

from serving.package.types import (
    FLAG_LINE_WITHOUT_PAGES,
    FLAG_MANY_PARTS,
    FLAG_NO_PARTS,
    FLAG_PART_FAILED,
    PackageMap,
    PackageRead,
    PartResult,
)

log = logging.getLogger(__name__)

READ_MODES = ("hinted", "fallback", "parts")
PART_MODELS = ("base", "adapter", "both")
DEFAULT_READ = "hinted"
DEFAULT_PART_MODEL = "both"

READ_ENV = "FIDEON_PACKAGE_READ"
PART_MODEL_ENV = "FIDEON_PACKAGE_PART_MODEL"
MAX_PARTS_ENV = "FIDEON_PACKAGE_MAX_PARTS"
#: More parts than this is unusual (a map gone wrong, or a very large package): every part is still read -
#: none is ever dropped - and the package is flagged ``package:many_parts`` (R2 H1).
DEFAULT_MAX_PARTS = 8

#: Part model ``both`` with no release adapter to compare with: the base reads only,
#: and the comparison D2 asks for is missing - said, not silently skipped.
FLAG_NO_ADAPTER_TO_COMPARE = "package:no_adapter_to_compare"

#: A read's hint that is deliberately none: the policy window read adds no line_named hint over it.
NO_HINT = ""

#: An error message kept in a part's record is cut to this length.
_ERROR_CHARS = 500


class PackageSettingsError(ValueError):
    """A package setting names no mode this code has."""


class PackageReadError(RuntimeError):
    """A package that cannot be read: nothing was read, or a setting cannot be honoured."""


@dataclass(frozen=True)
class PackageSettings:
    """How a package is read: ``read`` (``hinted`` / ``fallback`` / ``parts``) and the model the line
    parts are read with, ``part_model`` (``base`` / ``adapter`` / ``both``)."""

    read: str
    part_model: str
    max_parts: int = DEFAULT_MAX_PARTS

    def __post_init__(self) -> None:
        if isinstance(self.max_parts, bool) or not isinstance(self.max_parts, int) or self.max_parts < 1:
            raise PackageSettingsError(f"{MAX_PARTS_ENV}={self.max_parts!r} is not a whole number of at least 1")
        if self.read not in READ_MODES:
            raise PackageSettingsError(f"{READ_ENV}={self.read!r} is not a package read mode; one of {READ_MODES}")
        if self.part_model not in PART_MODELS:
            raise PackageSettingsError(
                f"{PART_MODEL_ENV}={self.part_model!r} is not a part model; one of {PART_MODELS}")


def package_settings() -> PackageSettings:
    """The package settings from the environment; an unset (or empty) variable is its default. A value
    no mode has is refused - a misspelt ``FIDEON_PACKAGE_READ`` must not read every package the
    default way unnoticed. Case and surrounding spaces are ignored."""
    read = (os.environ.get(READ_ENV) or "").strip().lower() or DEFAULT_READ
    part_model = (os.environ.get(PART_MODEL_ENV) or "").strip().lower() or DEFAULT_PART_MODEL
    raw = (os.environ.get(MAX_PARTS_ENV) or "").strip()
    try:
        max_parts = int(raw) if raw else DEFAULT_MAX_PARTS
    except ValueError as exc:
        raise PackageSettingsError(f"{MAX_PARTS_ENV}={raw!r} is not a whole number") from exc
    return PackageSettings(read=read, part_model=part_model, max_parts=max_parts)


def line_named_hint(lob: object) -> str | None:
    """The hint for a policy of one line with no schema of its own (``mobile_homeowners``,
    ``comprehensive_personal_liability``, ``life``, ``other`` - ``common.lob.fallback_schema_lines()``
    without ``commercial_package``, which is a package and is read as one): its line named, since the
    general schema it is read against does not name it. None for any other line, a package or no line."""
    from common.lob import fallback_schema_lines, single_line
    from common.prompts import render_hint

    line = single_line(lob)
    if line is None or line == "commercial_package" or line not in fallback_schema_lines():
        return None
    return render_hint("line_named", line=line)


# --------------------------------------------------------------------------
# The reads
# --------------------------------------------------------------------------


def read_package(*, source_id: str, name: str | None, image_paths: list[str], page_texts: dict[int, str],
                 modality_mode: str, package_map: PackageMap, model: Any, classifier: Any, calibration: Any,
                 adapter: str | None, settings: PackageSettings | None = None,
                 extract_fn: Callable[..., Any] | None = None, read_settings: Any = None,
                 adapter_model: Any = None) -> PackageRead:
    """Read a package policy the way ``settings`` says (default: :func:`package_settings`).

    ``adapter``: the release adapter the ``adapter`` / ``both`` part reads use (its name). ``adapter_model``:
    when the adapter is a model of its own - a release's LoRA served by name on the same engine as ``model``
    (the Azure worker's vLLM, ``lora_on_base``), which takes no per-request adapter - the adapter reads are
    made with it as served (``adapter`` is then its name, for the record); None: they are ``model`` asked
    with ``adapter`` (an engine that switches LoRAs per request). Part model ``adapter``
    with none is refused (:class:`PackageReadError`): the caller chose the adapter, and reading with the
    base instead would report an answer of a model nobody chose. Part model ``both`` with none reads with
    the base only, flagged :data:`FLAG_NO_ADAPTER_TO_COMPARE`.

    ``extract_fn``: ``serving.pipeline.extract`` unless given (a test's fake), called as
    ``extract_fn(request, model, classifier, calibration, settings=read_settings)``.

    ``read_settings``: the reading's ``serving.read_settings.ReadSettings``; default ``strict_schema=False``
    (a part whose answer fails its schema is kept and flagged ``package:part_invalid``, not lost). Line
    detection is always off in these reads (``detect_lob=False``): the common read's "no line" means
    ``_fallback.json`` and must not be re-detected into one line's schema.
    """
    from common.prompts import render_hint
    from serving.package.package_merge import merge_package

    settings = settings or package_settings()
    if settings.part_model == "adapter" and not adapter:
        raise PackageReadError(
            f"{source_id}: {PART_MODEL_ENV}=adapter, but no release adapter was given to read the package "
            "parts with; set the part model to base or both, or serve with a promoted release.")
    if extract_fn is None:
        from serving.pipeline import extract as extract_fn
    read_settings = _package_read_settings(read_settings)
    reader = _Reader(source_id=source_id, name=name, image_paths=image_paths, page_texts=page_texts,
                     modality_mode=modality_mode, model=model, classifier=classifier, calibration=calibration,
                     extract_fn=extract_fn, read_settings=read_settings, page_count=package_map.page_count,
                     adapter_model=adapter_model)
    if settings.read == "fallback":
        return _read_whole(reader, package_map)
    if not package_map.lines:
        # A package whose map found no part (an image-only scan with no line hint): there is nothing to read
        # part by part, so it is read whole against _fallback.json - flagged, and held as every package is.
        log.warning("%s: the package map holds no line; the package is read whole against _fallback.json",
                    source_id)
        whole = _read_whole(reader, package_map)
        return dc_replace(whole, flags=_unique((*whole.flags, FLAG_NO_PARTS)), package_map=dc_replace(
            whole.package_map, notes=(*whole.package_map.notes,
                                      "read: the package map holds no line; read whole against _fallback.json")))

    hinted = settings.read == "hinted"
    common: PartResult | None = None
    notes: list[str] = []
    if hinted:
        pages: tuple[int, ...] | None = package_map.common_pages or (
            (package_map.declarations_page,) if package_map.declarations_page is not None else None)
        if pages is None:
            notes.append("read: the map has no common page and no declarations page; the common read reads "
                         "every page")
        hint = render_hint("package_common", lines=package_map.lines, pages_by_line=package_map.pages_by_line)
        common = reader.read(line=None, read_pages=pages, hint=hint, adapter_override=_common_model(
            settings, adapter), model_name="adapter" if settings.part_model == "adapter" else "base")

    parts = [_read_part(reader, package_map, line, settings, adapter, hinted) for line in package_map.lines]
    reads = ([common] if common is not None else []) + parts
    if not any(r.extraction is not None for r in reads):
        raise PackageReadError(
            f"{source_id}: no read of the package succeeded ("
            + "; ".join(f"{r.line or 'common'}: {r.error}" for r in reads) + ")")
    merged = merge_package(common, parts, package_map)
    if notes:
        merged = dc_replace(merged, package_map=dc_replace(
            merged.package_map, notes=(*merged.package_map.notes, *notes)))
    if settings.part_model == "both" and not adapter:
        merged = dc_replace(merged, flags=_unique((*merged.flags, FLAG_NO_ADAPTER_TO_COMPARE)))
    if len(package_map.lines) > settings.max_parts:
        merged = dc_replace(merged, flags=_unique((*merged.flags, FLAG_MANY_PARTS)))
    return merged


def _package_read_settings(read_settings: Any) -> Any:
    from serving.read_settings import ReadSettings

    if read_settings is None:
        return ReadSettings(strict_schema=False)
    # Never strict: a part whose answer fails its schema is kept and flagged package:part_invalid by the merge,
    # not lost to a refusal (the endpoint's strict profile would refuse it).
    return dc_replace(read_settings, detect_lob=False, strict_schema=False)


def _common_model(settings: PackageSettings, adapter: str | None) -> str:
    """The adapter the common read uses: the release's under ``adapter``, else the base."""
    from inference_core.model_runner import NO_ADAPTER

    return adapter if settings.part_model == "adapter" and adapter else NO_ADAPTER


def _read_part(reader: _Reader, package_map: PackageMap, line: str, settings: PackageSettings,
               adapter: str | None, hinted: bool) -> PartResult:
    """One line's part, by the part model the settings choose."""
    from common.prompts import render_hint
    from inference_core.model_runner import NO_ADAPTER

    pages = package_map.part_pages(line)
    # A line found (by a detector or the confirm call) on no page of its own (G15): its part is read over the
    # declarations page alone - flagged, and the merge notes it.
    own = (FLAG_LINE_WITHOUT_PAGES,) if not package_map.pages_by_line.get(line) else ()
    if not pages:
        failed = _failed(line, pages, "base" if settings.part_model != "adapter" else "adapter",
                         "the package map gives this line no page and the package no declarations page")
        return dc_replace(failed, flags=_unique((*failed.flags, *own)))
    # FIDEON_PACKAGE_READ=parts: no hint at all - not even the line_named hint the policy window read adds for a
    # no-schema line (an empty hint is "none, deliberately"): training has no such rows (R2 L4; "parts" is the
    # untrained, older read).
    hint = (render_hint("package_part", line=line, declarations_page=package_map.declarations_page)
            if hinted else NO_HINT)
    if settings.part_model == "adapter":
        part = reader.read(line=line, read_pages=pages, hint=hint, adapter_override=adapter or "",
                           model_name="adapter")
        return dc_replace(part, flags=_unique((*part.flags, *own)))
    base = reader.read(line=line, read_pages=pages, hint=hint, adapter_override=NO_ADAPTER, model_name="base")
    base = dc_replace(base, flags=_unique((*base.flags, *own)))
    if settings.part_model == "base" or not adapter:
        if settings.part_model == "both":
            base = dc_replace(base, flags=_unique((*base.flags, FLAG_NO_ADAPTER_TO_COMPARE)))
        return base
    other = reader.read(line=line, read_pages=pages, hint=hint, adapter_override=adapter, model_name="adapter")
    compare = {"model": "adapter", "adapter": adapter, "extraction": other.extraction, "error": other.error,
               "flags": list(other.flags)}
    return dc_replace(base, compare=compare)


def _read_whole(reader: _Reader, package_map: PackageMap) -> PackageRead:
    """``fallback``: the whole document once against ``_fallback.json``, no hint, routed as any other read
    (the behaviour before the hinted read). A failure is the document's: raised."""
    from serving.package.types import FLAG_PACKAGE_FALLBACK

    result = reader.extract(line=None, read_pages=None, hint=None, adapter_override=None)
    used = "adapter" if (getattr(result, "route_info", None) or {}).get("adapter") else "base"
    part = PartResult(line=None, schema_key=_schema_key(None), pages=_all_pages(package_map.page_count),
                      extraction=result.extraction, model=used, flags=tuple(result.review_flags or ()))
    return PackageRead(extraction=result.extraction, package_map=package_map, parts=(part,),
                       flags=_unique((FLAG_PACKAGE_FALLBACK, *package_map.flags)), needs_review=True)


@dataclass(frozen=True)
class _Reader:
    """What every read of one package shares; one :meth:`read` per extract call."""

    source_id: str
    name: str | None
    image_paths: list[str]
    page_texts: dict[int, str]
    modality_mode: str
    model: Any
    classifier: Any
    calibration: Any
    extract_fn: Callable[..., Any]
    read_settings: Any
    page_count: int
    #: The adapter as a model of its own (a LoRA served by name), for the reads made as "adapter"; None: ``model``.
    adapter_model: Any = None

    def extract(self, *, line: str | None, read_pages: tuple[int, ...] | None, hint: str | None,
                adapter_override: str | None, model: Any = None) -> Any:
        """One ``extract`` call. ``allow_lob_fallback`` is always on: the common read has no line and a
        part of a line with no schema reads ``_fallback.json`` - both chosen here, not routed silently."""
        from serving.pipeline import ExtractionRequest

        # An image-only read shows the model no text, but its values are still held to the text the pages print
        # (serving.printed_values), as a single policy's are once fields first's text arrives (R1 M6, R2 H4).
        printed = dict(self.page_texts) if self.modality_mode == "image_only" and any(
            (text or "").strip() for text in self.page_texts.values()) else None
        request = ExtractionRequest(
            source_id=self.source_id, image_paths=list(self.image_paths), page_texts=dict(self.page_texts),
            modality_mode=self.modality_mode, known_doc_type="policy", known_lob=line,
            source_file_name=self.name, allow_lob_fallback=True, hint=hint,
            read_pages=tuple(read_pages) if read_pages is not None else None, adapter_override=adapter_override,
            printed_texts=printed)
        return self.extract_fn(request, self.model if model is None else model, self.classifier, self.calibration,
                               settings=self.read_settings)

    def read(self, *, line: str | None, read_pages: tuple[int, ...] | None, hint: str | None,
             adapter_override: str, model_name: str) -> PartResult:
        """One read as a :class:`PartResult`; a read that raises is a failed part, not a failed package."""
        pages = tuple(read_pages) if read_pages is not None else _all_pages(self.page_count)
        model = None
        if model_name == "adapter" and self.adapter_model is not None:
            # The adapter is a model of its own (a LoRA served by name): asked as it is served, with no
            # per-request adapter - NO_ADAPTER routes none, and its served name is the adapter.
            from inference_core.model_runner import NO_ADAPTER

            model, adapter_override = self.adapter_model, NO_ADAPTER
        try:
            result = self.extract(line=line, read_pages=read_pages, hint=hint, adapter_override=adapter_override,
                                  model=model)
        except Exception as exc:  # noqa: BLE001 - one part failing keeps the rest (package:part_failed)
            # The type only in the log: a parse failure's message can quote the document.
            log.warning("%s: the package's %s read failed (%s); the part is flagged and the rest kept",
                        self.source_id, line or "common", type(exc).__name__)
            return _failed(line, pages, model_name, f"{type(exc).__name__}: {exc}"[:_ERROR_CHARS])
        return PartResult(line=line, schema_key=_schema_key(line), pages=pages, extraction=result.extraction,
                          model=model_name, flags=tuple(result.review_flags or ()),  # type: ignore[arg-type]
                          printed_checked=getattr(result, "printed_check", None) is not None)


def _failed(line: str | None, pages: tuple[int, ...], model_name: str, error: str) -> PartResult:
    return PartResult(line=line, schema_key=_schema_key(line), pages=pages, extraction=None,
                      model=model_name, flags=(FLAG_PART_FAILED,), error=error)  # type: ignore[arg-type]


def _schema_key(line: str | None) -> str:
    from common.schemas import schema_key

    return schema_key("policy", None, line)


def _all_pages(page_count: int) -> tuple[int, ...]:
    return tuple(range(1, page_count + 1))


def _unique(flags: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(flags))
