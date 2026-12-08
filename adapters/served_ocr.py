"""A PDF's page images and page text, from a served MinerU, rendered while it reads.

The OCR of record since 2026-10-23 (``configs/shared/ocr.yaml``): the MinerU 4
API served on the pod reads the training corpus (:class:`ServedMinerUEngine`,
the OCR stage's engine) and every served document (:class:`ServedOcr`, for the
extraction routine and its test runners) - one MinerU, one version, one tier,
so the model is served the text it was trained on. Each task reports the
version and tier that read it, and a task read by another is refused - every
task of a PDF read as several, each also held to the pages it was sent.

* the pages are rendered by the shared renderer at the resolution cap - the
  pixels training and serving use - in ``render_workers`` processes at once;
* at the same time the PDF goes to MinerU's task API
  (:func:`data_pipeline.ocr.mineru_api.ocr_via_api`), in ``ocr_parts`` runs of
  pages when asked. Rendering is CPU work and MinerU's is the server's, so
  neither waits for the other: the slower one is the time both took;
* OCR or text mode is decided as the OCR stage decides it
  (:func:`data_pipeline.ocr.modality.reads_by_ocr`: a scan, a page without a
  text layer, or drawn figures send the whole document through OCR), unless an
  ``ocr_mode`` is given;
* when the pages go to the model as links (``publish_pages``,
  :class:`inference_core.page_links.PageLinks`), they are uploaded once the PDF
  is at MinerU - not before, where they would share the connection with it and
  hold MinerU back - while MinerU reads it.

Each page lands in ``<pages dir>/page_NNN.png`` and, read, ``page_NNN.md`` - the
names the OCR stage writes and :func:`serving.pipeline._image_for` reads.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Pages per MinerU run when it takes turns with the model on one GPU: a
#: document arriving while another's full text is read waits for at most this
#: many pages' reading (~1.3 s a page on the H100: about 25 s).
TURN_PAGES = 20

#: Where the served MinerU is, for the OCR stage: its base URL and bearer token.
MINERU_URL_ENV = "MINERU_URL"
MINERU_TOKEN_ENV = "MINERU_TOKEN"
#: Every server the OCR stage may read through, comma-separated (``scripts/mineru_server.sh start`` runs one per GPU
#: and writes them here; ``MINERU_URL`` stays the first, for everything that reads through one server).
MINERU_URLS_ENV = "MINERU_URLS"


#: Parse jobs each served MinerU runs at once (``scripts/mineru_server.sh``, ``MINERU_CONCURRENCY``): the documents
#: the OCR stage keeps in flight per server.
SERVER_JOBS = 4
#: Documents a server of a pool may fail in a row before it is taken out of the pool (:class:`PooledServedEngine`).
SERVER_FAILURES_OUT = 3


def served_urls(value: str | None) -> list[str]:
    """The server addresses in a ``MINERU_URLS``/``--mineru-url`` value: comma-separated, blanks dropped."""
    return [url.strip() for url in str(value or "").split(",") if url.strip()]


def configured_urls(environ: Mapping[str, str] | None = None) -> list[str]:
    """The served MinerU servers this environment names: every one in ``MINERU_URLS``, else the one ``MINERU_URL``.
    The one rule for everything that reads through them."""
    environ = os.environ if environ is None else environ
    return served_urls(environ.get(MINERU_URLS_ENV)) or served_urls(environ.get(MINERU_URL_ENV))


def render_share(documents_at_once: int) -> int:
    """Page-rendering processes for each document when ``documents_at_once`` are read together: the CPUs shared
    between them, not multiplied by them."""
    return max(1, (os.cpu_count() or 1) // max(1, documents_at_once))


class ServedOcrError(RuntimeError):
    """The served MinerU and the renderer disagree on a PDF, one of them failed,
    or the server is not the MinerU the model was trained on."""


def ocr_mode_for(pdf: bytes, *, modality: str | None = None, force_ocr: bool | None = None) -> str:
    """MinerU's mode for ``pdf`` by the OCR stage's rule: ``ocr`` or ``txt``."""
    from adapters.modality import reads_by_ocr

    return "ocr" if reads_by_ocr(pdf, modality=modality, force_ocr=force_ocr) else "txt"


class ServedOcr:
    """Reads PDFs with a served MinerU; also an ``OcrCall`` for the job server.

    ``expected_version``: the MinerU version every task must report (the pin,
    ``common.config.served_mineru``), and ``expected_tier`` the tier (the
    pinned one unless given): both are the pin, since another tier reads a page
    with other models. None checks nothing (a timing test against another
    MinerU, ``--any-mineru``): only then may ``tier`` be another than the pin's.
    ``ocr_mode``: forced for every document; None decides per document by the
    OCR stage's rule (:func:`ocr_mode_for`).
    """

    def __init__(self, mineru_url: str, token: str | None = None, *, tier: str = "basic",
                 ocr_mode: str | None = None, ocr_parts: int = 1, render_workers: int | None = None,
                 expected_version: str | None = None, expected_tier: str | None = None,
                 run_pages: int | None = TURN_PAGES) -> None:
        from common.transport import assert_encrypted

        assert_encrypted(mineru_url, "the MinerU server")
        if expected_version is not None:
            if expected_tier is None:
                from common.config import served_mineru

                expected_tier = served_mineru()["tier"]
            if tier != expected_tier:
                # Asked for, the other tier is what the server reads with: every
                # document would be refused after its reading, or - a server
                # that reports no tier - served text the model never saw.
                raise ServedOcrError(
                    f"tier {tier} is asked of MinerU, but the model is trained on text from MinerU "
                    f"{expected_version} (tier {expected_tier}): another tier reads a page with other models "
                    "(configs/shared/ocr.yaml). Another tier is for timing only, with no pin (--any-mineru)."
                )
        self.mineru_url = mineru_url
        self.token = token
        self.tier = tier
        self.ocr_mode = ocr_mode
        self.ocr_parts = ocr_parts
        self.render_workers = render_workers or min(8, os.cpu_count() or 1)
        self.expected_version = expected_version
        self.expected_tier = expected_tier if expected_version is not None else None
        #: Pages per run when MinerU takes turns with the model (``ocr_text``'s gate).
        self.run_pages = run_pages

    def read(self, pdf: bytes, pages_dir: Path, *, name: str = "document.pdf", with_text: bool = True,
             force_ocr: bool = False, ocr_mode: str | None = None,
             publish_pages: Callable[[list[str]], dict[str, Any]] | None = None) -> dict[str, Any]:
        """Render ``pdf`` into ``pages_dir`` while MinerU reads it.

        Returns the page image paths, the page texts by page number (none
        without ``with_text``), what MinerU reported and how long each part took.
        ``publish_pages`` is given the rendered pages once the PDF is at MinerU
        (``PageLinks.publish``); what it returns is reported as ``links``.

        When the rendering or ``publish_pages`` fails, MinerU's reading is
        abandoned at once: nobody waits for the text, and the reader would
        otherwise poll on for as long as a task may take (an hour).
        """
        from adapters.pdf_pages import render_pdf_pages
        from common.config import resolution_cap_px

        pages_dir.mkdir(parents=True, exist_ok=True)
        read: dict[str, Any] = {}
        uploaded = threading.Event()
        stop = threading.Event()
        mode = None
        if with_text:
            mode = ("ocr" if force_ocr else None) or ocr_mode or self.ocr_mode or ocr_mode_for(pdf)

        def ocr() -> None:
            try:
                text = self.ocr_text(pdf, name=name, ocr_mode=mode, uploaded=uploaded, stop=stop)
                read["pages"], read["info"], read["seconds"] = text["pages"], text["info"], text["seconds"]
            except Exception as exc:  # noqa: BLE001 - raised below, once the rendering is done
                read["error"] = exc

        began = time.perf_counter()
        reader = threading.Thread(target=ocr, name="served-ocr", daemon=True) if with_text else None
        if reader is not None:
            reader.start()
        links: dict[str, Any] | None = None
        try:
            images = render_pdf_pages(pdf, resolution_cap_px(), workers=self.render_workers)
            paths = []
            for number, image in enumerate(images, start=1):
                path = pages_dir / f"page_{number:03d}.png"
                path.write_bytes(image)
                paths.append(str(path))
            rendered = time.perf_counter() - began

            if publish_pages is not None:
                # Not while the PDF is still going up: the two would share the
                # connection, and MinerU, which everything waits for, would start later.
                while reader is not None and reader.is_alive() and not uploaded.wait(0.2):
                    pass
                links = publish_pages(paths)
        except BaseException:
            stop.set()                               # MinerU's runs stop polling: the document has failed
            raise

        texts: dict[int, str] = {}
        if reader is not None:
            reader.join()
            if "error" in read:
                raise read["error"]
            if len(read["pages"]) != len(images):
                raise ServedOcrError(f"{name}: MinerU read {len(read['pages'])} pages, the renderer {len(images)}")
            for number, text in enumerate(read["pages"], start=1):
                (pages_dir / f"page_{number:03d}.md").write_text(text, encoding="utf-8")
                texts[number] = text
        return {
            "images": paths,
            "texts": texts,
            "ocr": read.get("info") or {},
            "links": links,
            "timings_s": {
                "render": round(rendered, 2),
                "ocr": round(read["seconds"], 2) if "seconds" in read else None,
                "ocr_server": (read.get("info") or {}).get("server_seconds"),
                "links": links["seconds"] if links else None,
                # Rendering, OCR and the links at once: the time the pages and text took together.
                "pages_and_text": round(time.perf_counter() - began, 2),
            },
        }

    def ocr_text(self, pdf: bytes, *, name: str = "document.pdf", page_count: int | None = None,
                 ocr_mode: str | None = None, force_ocr: bool = False, uploaded: threading.Event | None = None,
                 gate: Callable[[], None] | None = None, pages: list[int] | None = None,
                 stop: threading.Event | None = None) -> dict[str, Any]:
        """MinerU's text of ``pdf`` alone, no rendering: ``{"pages", "texts", "info", "seconds"}``
        - ``pages`` the texts in order, ``texts`` by page number.

        Checked against the pin (``expected_version``, ``expected_tier``) run by
        run, each run against the pages it was sent (``ocr_via_api``) and, given
        ``page_count``, against the pages rendered. ``stop``, once set, abandons
        the reading (``ocr_via_api``). ``gate`` is called before each run of pages
        is sent, the runs then read one at a time, none longer than
        ``run_pages`` pages (``ocr_via_api``): the full text of a document whose
        fields are out, read in the GPU's idle turns, each turn short.

        ``pages`` (1-based) reads those pages alone - the pages a document's
        fields cite, to check them against before they are served
        (``serving.fields_first.verify_fields``) - in OCR or text mode as the
        whole document is read.
        """
        from adapters.mineru_api import ocr_via_api, select_pages

        mode = ("ocr" if force_ocr else None) or ocr_mode or self.ocr_mode or ocr_mode_for(pdf)
        numbers = sorted(set(pages)) if pages is not None else None
        sent = select_pages(pdf, numbers) if numbers is not None else pdf
        started = time.perf_counter()
        read, info = ocr_via_api(sent, self.mineru_url, self.token, filename=name, tier=self.tier,
                                 ocr_mode=mode, parts=self.ocr_parts, uploaded=uploaded, gate=gate,
                                 run_pages=self.run_pages if gate is not None else None, stop=stop)
        self._assert_version(info, name)
        expected = len(numbers) if numbers is not None else page_count
        if expected is not None and len(read) != expected:
            raise ServedOcrError(f"{name}: MinerU read {len(read)} pages, the renderer {expected}")
        texts = dict(zip(numbers or range(1, len(read) + 1), read, strict=True))
        return {"pages": read, "texts": texts, "info": {**info, "ocr_mode": mode},
                "seconds": time.perf_counter() - started}

    def _assert_version(self, info: dict[str, Any], name: str) -> None:
        """Refuse text from a MinerU other than the pinned one, tier included.

        Every run of pages is checked (``version_parts``, ``tier_parts``): a
        PDF read as several tasks may meet a server restarted with another
        MinerU between them. The tier is held to the pin, not to the tier asked
        for, and a reply that names none is refused: the pin cannot be seen.
        """
        if self.expected_version is None:
            return
        versions = info.get("version_parts") or [info.get("version")]
        tiers = info.get("tier_parts") or [info.get("tier")]
        for run, (version, tier) in enumerate(zip(versions, tiers, strict=True), start=1):
            if version == self.expected_version and tier == self.expected_tier:
                continue
            where = f" (run {run} of {len(versions)})" if len(versions) > 1 else ""
            raise ServedOcrError(
                f"{name} was read by MinerU {version} (tier {tier or 'not reported'}){where} at "
                f"{self.mineru_url}, but the model is trained on text from MinerU {self.expected_version} "
                f"(tier {self.expected_tier}): its text is formatted differently, input the model never saw "
                "(arch §8a). Serve the pinned MinerU, or re-OCR the corpus with this one and retrain "
                "(configs/shared/ocr.yaml)."
            )

    def __call__(self, pdf: Path, out: Path, *, force_ocr: bool = False) -> dict[str, Any]:
        """The job server's ``OcrCall``: ``{"ok", "pages", "modality", ...}``."""
        from adapters.modality import detect_modality

        data = pdf.read_bytes()
        try:
            read = self.read(data, out, name=pdf.name, force_ocr=force_ocr)
        except Exception as exc:  # noqa: BLE001 - reported to the job, as the OCR worker reports it
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": True, "pages": len(read["images"]), "modality": detect_modality(data),
                "ocr_failed_pages": [], "timings_s": read["timings_s"], "ocr": read["ocr"]}


class ServedMinerUEngine:
    """The served MinerU as the OCR stage's engine (``run_mineru.OcrEngine``).

    The training corpus is read by the same server, version and tier that
    serving reads with (``configs/shared/ocr.yaml``), so what the model learns
    MinerU's text to look like is what it is served. Runs anywhere that reaches
    the server - no MinerU, no GPU here: the GPU is the server's, which is why
    the environment it records is ``cuda``.
    """

    def __init__(self, mineru_url: str, token: str | None = None, *, version: str | None = None,
                 tier: str | None = None, parts: int = 1, render_workers: int | None = None) -> None:
        from common.config import served_mineru

        pin = served_mineru()
        self.version = version or pin["version"]
        self.tier = tier or pin["tier"]
        self.reader = ServedOcr(mineru_url, token, tier=self.tier, ocr_parts=parts,
                                render_workers=render_workers, expected_version=self.version,
                                expected_tier=self.tier)

    @classmethod
    def from_environment(cls) -> ServedMinerUEngine | PooledServedEngine | None:
        """The engine for ``$MINERU_URLS`` (every server, one per GPU), else ``$MINERU_URL`` (token
        ``$MINERU_TOKEN``, else ``$FIDEON_REMOTE_TOKEN``), or None when no served MinerU is configured."""
        urls = configured_urls()
        if not urls:
            return None
        token = os.environ.get(MINERU_TOKEN_ENV) or os.environ.get("FIDEON_REMOTE_TOKEN") or None
        return served_engine(urls, token)

    def environment(self) -> Any:
        """What the OCR stage records and checks a stored reading against."""
        from adapters.mineru_version import OcrEnvironment

        return OcrEnvironment(mineru_version=self.version, device="cuda", gpu_name=None)

    def meta(self) -> dict[str, Any]:
        """Added to each document's ``ocr_meta.json``: the tier and whether every
        page was read by OCR, both part of the OCR pin."""
        from common.config import ocr_every_page

        return {"mineru_backend": "api", "mineru_tier": self.tier, "read_every_page_by_ocr": ocr_every_page()}

    def process(self, pdf_bytes: bytes, *, device: str, max_long_side_px: int,
                modality: str | None = None, force_ocr: bool | None = None) -> list[Any]:
        import tempfile

        from adapters.ocr_pages import OcrError, PageOutput, text_layer_pages
        from common.config import resolution_cap_px
        from common.ocr_quality import assess as assess_ocr_quality
        from contracts.page_text import count_table_rows

        if max_long_side_px != resolution_cap_px():
            raise OcrError(f"the served reader renders at the resolution cap ({resolution_cap_px()} px), "
                           f"not {max_long_side_px}")
        mode = ocr_mode_for(pdf_bytes, modality=modality, force_ocr=force_ocr)
        text_layer = text_layer_pages(pdf_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            read = self.reader.read(pdf_bytes, Path(tmp), ocr_mode=mode)
            images = [Path(path).read_bytes() for path in read["images"]]
        scanned = mode == "ocr"
        return [
            PageOutput(
                page_number=number,
                markdown=text,
                image_bytes=image,
                table_row_count=count_table_rows(text),
                # As the in-process engine: nothing read on a page with no text
                # layer, or on any page of a document read by OCR, is a failure.
                ocr_failed=(scanned or not text_layer[number - 1]) and not text.strip(),
                scanned=not text_layer[number - 1],
                read_by_ocr=scanned,
                ocr_quality=assess_ocr_quality(text),
            )
            for number, (text, image) in enumerate(zip(read["texts"].values(), images, strict=True), start=1)
        ]


class PooledServedEngine:
    """Several served MinerU servers - one per GPU - read as one OCR engine (``run_mineru.OcrEngine``).

    Measured 2026-11-14 on the 4x H200 pod: one server reads about 1.7 pages a second whether it is sent one document
    or four at a time (its GPU 9% busy), so a fourth of the pod's GPUs read all its pages. Each document goes, whole,
    to the server with the fewest documents in progress; every server runs the same pinned MinerU (version and tier,
    ``configs/shared/ocr.yaml``), and what is recorded about a reading - ``environment()``, ``meta()`` - is theirs,
    so a reading is the same whichever server made it, as far as the pin can say.

    A failed server is not trusted to be free: a dead one fails in seconds, so it would always look the least busy
    and take most of what is left. A document that fails is read once more on another server (one that fails on
    two is the document's fault, and its error stands), and a server that fails :data:`SERVER_FAILURES_OUT`
    documents in a row is taken out of the pool for the rest of the batch - never the last one.
    """

    def __init__(self, urls: list[str], token: str | None = None, **kwargs: Any) -> None:
        if not urls:
            raise ValueError("a pool of served MinerU servers needs at least one URL")
        self.urls = list(urls)
        self.engines = [ServedMinerUEngine(url, token, **kwargs) for url in self.urls]
        pins = {(engine.version, engine.tier) for engine in self.engines}
        if len(pins) != 1:
            raise ValueError(f"the servers are held to different pins {sorted(pins)}: one corpus, one MinerU")
        self.version, self.tier = self.engines[0].version, self.engines[0].tier
        self._lock = threading.Lock()
        self._busy = [0] * len(self.engines)
        self._failed_in_a_row = [0] * len(self.engines)
        #: The servers taken out of the pool.
        self.out: set[int] = set()

    def environment(self) -> Any:
        return self.engines[0].environment()

    def meta(self) -> dict[str, Any]:
        return self.engines[0].meta()

    def _take(self, avoid: int | None = None) -> int | None:
        with self._lock:
            free = [i for i in range(len(self.engines)) if i not in self.out and i != avoid]
            if not free:
                return None
            index = min(free, key=lambda i: (self._busy[i], i))
            self._busy[index] += 1
            return index

    def _read(self, index: int, pdf_bytes: bytes, kwargs: dict[str, Any]) -> list[Any]:
        try:
            result = self.engines[index].process(pdf_bytes, **kwargs)
        except Exception:
            with self._lock:
                self._busy[index] -= 1
                self._failed_in_a_row[index] += 1
                left = len(self.engines) - len(self.out)
                if index not in self.out and left > 1 and self._failed_in_a_row[index] >= SERVER_FAILURES_OUT:
                    self.out.add(index)
                    log.warning("served MinerU %s failed %d documents in a row: taken out of the pool for the rest "
                                "of this batch (%d server(s) left)", self.urls[index],
                                self._failed_in_a_row[index], left - 1)
            raise
        with self._lock:
            self._busy[index] -= 1
            self._failed_in_a_row[index] = 0
        return result

    def process(self, pdf_bytes: bytes, **kwargs: Any) -> list[Any]:
        index = self._take()
        if index is None:                                   # cannot happen: the last server is never taken out
            raise ServedOcrError("no served MinerU is left in the pool")
        try:
            return self._read(index, pdf_bytes, kwargs)
        except Exception as exc:
            other = self._take(avoid=index)
            if other is None:
                raise
            log.warning("served MinerU %s could not read a document (%s: %s); reading it on %s",
                        self.urls[index], type(exc).__name__, exc, self.urls[other])
        return self._read(other, pdf_bytes, kwargs)


def served_engine(urls: list[str], token: str | None = None, **kwargs: Any) -> ServedMinerUEngine | PooledServedEngine:
    """One server's engine, or a pool over several (``PooledServedEngine``). A pool keeps :data:`SERVER_JOBS`
    documents in flight per server, so unless told otherwise each document renders its pages with its share of the
    CPUs (:func:`render_share`), not with the share one server alone would give it."""
    if len(urls) == 1:
        return ServedMinerUEngine(urls[0], token, **kwargs)
    kwargs.setdefault("render_workers", render_share(SERVER_JOBS * len(urls)))
    return PooledServedEngine(urls, token, **kwargs)
