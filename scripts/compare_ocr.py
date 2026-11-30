"""Two (or more) MinerU servers read the same policies: which reads our pages better, and how fast.

Run on the pod, with each server up on a GPU of its own (the decision of 2026-11-30: MinerU 4.2.3 "standard"
in place of 4.0.12 "basic", if it is fast enough for production; scripts/mineru_compare_server.sh starts the
4.2.3 one):

    python -m scripts.compare_ocr --set /workspace/ocr_compare_set --out /workspace/logs/ocr_compare \\
        --reader name=old,url=http://localhost:18001,version=4.0.12,tier=basic,gpu=0,token_file=/workspace/mineru-server/token.txt \\
        --reader name=new,url=http://localhost:18101,version=4.2.3,tier=standard,gpu=1,token_file=/workspace/mineru-423/token.txt

The set is a folder of PDFs, each with its answer key beside it when there is one (``<name>.pdf`` and
``<name>.gold.json``; scripts/make_ocr_compare_set.py builds it on the laptop). Every PDF is read whole, as one
task, by each server in turn, in the mode the OCR stage uses for it (``served_ocr.ocr_mode_for``).

**Quality, with no model involved.** Each answer-key value the audit can check (``data_pipeline.audit``: a value
of at least ``MIN_CHECKABLE_CHARS``) is looked up in each server's text of the pages it cites:

* ``exact``: printed there as written (``grounding.appears_on``, the audit's test);
* ``kept``: what serving's printed-values check decides (``label_verification.where_printed``, tolerant of OCR
  misreads): a value it cannot find is one serving would remove from a correct answer.

The better reader finds more of the values a person checked are printed on those pages.

**Speed.** Seconds per page from the start of the upload to the last page read, and the most GPU memory the
server's GPU held while it read (``nvidia-smi``, once a second) - what decides whether it fits on one H100 beside
the model.

Writes ``summary.json``, ``documents.csv`` (one row per server and document), ``differences.csv`` (each value
one server finds on its page and another does not, for a look by eye) and every page's text as each server
read it (``<server>/<document>/page_NNN.md``). The first document's answer from each server is also kept as it
came (``<server>/raw/``), to check how this client read it. These files hold the policies' text: they stay on
the pod.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: A page with fewer characters than this is counted as read blank.
BLANK_PAGE_CHARS = 20
#: Seconds between GPU memory samples.
GPU_SAMPLE_S = 1.0


@dataclass
class Reader:
    name: str
    url: str
    version: str
    tier: str
    token: str | None = None
    gpu: int | None = None


@dataclass
class Reading:
    reader: str
    document: str
    pages: int = 0
    seconds: float = 0.0
    server_seconds: float = 0.0
    version: str = ""
    tier: str = ""
    blank_pages: int = 0
    characters: int = 0
    checkable: int = 0
    exact: int = 0
    kept: int = 0
    error: str = ""
    #: (field path, raw, page_ref) -> (exact, kept), for differences.csv.
    values: dict[tuple[str, str, str], tuple[bool, bool]] = field(default_factory=dict)


def parse_reader(spec: str) -> Reader:
    """``name=...,url=...,version=...,tier=...[,gpu=N][,token_file=PATH]``."""
    parts = dict(item.split("=", 1) for item in spec.split(",") if "=" in item)
    missing = [key for key in ("name", "url", "version", "tier") if not parts.get(key)]
    if missing:
        raise argparse.ArgumentTypeError(f"--reader {spec!r} needs {', '.join(missing)}")
    token = None
    if parts.get("token_file"):
        token = Path(parts["token_file"]).read_text(encoding="utf-8").strip() or None
    gpu = int(parts["gpu"]) if parts.get("gpu", "").isdigit() else None
    return Reader(parts["name"], parts["url"].rstrip("/"), parts["version"], parts["tier"], token, gpu)


def documents(folder: Path) -> list[tuple[str, Path, Path | None]]:
    """``(name, pdf, answer key or None)`` for each PDF of the set, smallest first: a reader that fails, fails soon."""
    found = []
    for pdf in sorted(folder.glob("*.pdf")):
        gold = pdf.with_name(pdf.stem + ".gold.json")
        found.append((pdf.stem, pdf, gold if gold.exists() else None))
    return sorted(found, key=lambda item: item[1].stat().st_size)


class GpuPeak:
    """The most memory (MiB) one GPU held while in use, sampled by nvidia-smi once a second."""

    def __init__(self, gpu: int | None):
        self.gpu = gpu
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        for line in out.splitlines():
            index, _, used = line.partition(",")
            if index.strip() == str(self.gpu) and used.strip().isdigit():
                return int(used.strip())
        return None

    def _run(self) -> None:
        while not self._stop.wait(GPU_SAMPLE_S):
            value = self._sample()
            if value is not None:
                self.peak = max(self.peak or 0, value)

    def __enter__(self) -> GpuPeak:
        if self.gpu is not None:
            self.peak = self._sample()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)


def check_values(gold: dict[str, Any], texts: list[str]) -> tuple[int, int, int, dict]:
    """``(checkable, exact, kept, per value)`` for ``gold``'s values against the pages they cite in ``texts``."""
    from common import grounding
    from data_pipeline.audit import MIN_CHECKABLE_CHARS, _refs, iter_envelopes
    from data_pipeline.dataset_builder.label_verification import where_printed

    pages = {i + 1: grounding.PageText(text) for i, text in enumerate(texts)}
    tolerant = grounding.tolerant_pages({i + 1: text for i, text in enumerate(texts)})
    checkable = exact = kept = 0
    values: dict[tuple[str, str, str], tuple[bool, bool]] = {}
    for path, envelope in iter_envelopes(gold):
        if path.startswith("text_sections") or "fideon:" in path:
            continue
        raw = envelope.get("raw")
        if raw in (None, "") or isinstance(raw, (dict, list)):
            continue
        raw = str(raw)
        refs = [r for r in _refs(envelope) if isinstance(r, int) and 1 <= r <= len(texts)]
        if not refs or len(grounding.normalise(raw)) < MIN_CHECKABLE_CHARS:
            continue
        checkable += 1
        is_exact = any(grounding.appears_on(raw, pages[r]) for r in refs)
        verdict = where_printed(envelope, refs, {r: tolerant[r] for r in refs if r in tolerant})
        is_kept = verdict.status == grounding.ON_CITED_PAGE
        exact += is_exact
        kept += is_kept
        values[(path, raw, ",".join(map(str, refs)))] = (is_exact, is_kept)
    return checkable, exact, kept, values


def read_one(reader: Reader, name: str, pdf: Path, gold: Path | None, out: Path, *, keep_raw: bool) -> Reading:
    from adapters.mineru_api import ocr_via_api, protocol_for
    from adapters.served_ocr import ocr_mode_for

    reading = Reading(reader.name, name)
    data = pdf.read_bytes()
    started = time.monotonic()
    try:
        texts, info = ocr_via_api(data, reader.url, reader.token, filename=pdf.name, tier=reader.tier,
                                  ocr_mode=ocr_mode_for(data), protocol=protocol_for(reader.version),
                                  result_dir=out / reader.name / "raw" if keep_raw else None)
    except Exception as exc:  # noqa: BLE001 - one document failing is a row of the report, not the end of it
        reading.seconds = round(time.monotonic() - started, 2)
        reading.error = f"{type(exc).__name__}: {exc}"[:500]
        return reading
    reading.seconds = round(time.monotonic() - started, 2)
    reading.pages = len(texts)
    reading.server_seconds = float(info.get("server_seconds") or 0.0)
    reading.version, reading.tier = str(info.get("version")), str(info.get("tier"))
    reading.blank_pages = sum(1 for text in texts if len((text or "").strip()) < BLANK_PAGE_CHARS)
    reading.characters = sum(len(text or "") for text in texts)
    folder = out / reader.name / name
    folder.mkdir(parents=True, exist_ok=True)
    for number, text in enumerate(texts, start=1):
        (folder / f"page_{number:03d}.md").write_text(text or "", encoding="utf-8")
    if gold is not None:
        label = json.loads(gold.read_text(encoding="utf-8"))
        reading.checkable, reading.exact, reading.kept, reading.values = check_values(label, texts)
    return reading


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarise(readers: list[Reader], readings: list[Reading], peaks: dict[str, int | None]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for reader in readers:
        mine = [r for r in readings if r.reader == reader.name and not r.error]
        pages = sum(r.pages for r in mine)
        seconds = sum(r.seconds for r in mine)
        checkable = sum(r.checkable for r in mine)
        summary[reader.name] = {
            "asked": {"version": reader.version, "tier": reader.tier},
            "reported": sorted({f"{r.version} / {r.tier}" for r in mine}),
            "documents_read": len(mine),
            "documents_failed": [r.document for r in readings if r.reader == reader.name and r.error],
            "pages": pages,
            "seconds": round(seconds, 1),
            "seconds_per_page": round(seconds / pages, 3) if pages else None,
            "blank_pages": sum(r.blank_pages for r in mine),
            "values_checkable": checkable,
            "found_exact": _share(sum(r.exact for r in mine), checkable),
            "kept_by_printed_check": _share(sum(r.kept for r in mine), checkable),
            "gpu_memory_peak_mib": peaks.get(reader.name),
        }
    return summary


def differences(readings: list[Reading]) -> list[dict[str, Any]]:
    """Each value one reader keeps and another does not, on a document every reader read."""
    by_doc: dict[str, dict[str, Reading]] = {}
    for r in readings:
        if not r.error:
            by_doc.setdefault(r.document, {})[r.reader] = r
    names = sorted({r.reader for r in readings})
    rows = []
    for document, mine in sorted(by_doc.items()):
        if len(mine) < len(names):
            continue
        keys = set().union(*(r.values for r in mine.values()))
        for key in sorted(keys):
            verdicts = {name: mine[name].values.get(key, (False, False)) for name in names}
            if len({kept for _exact, kept in verdicts.values()}) > 1 or len({e for e, _k in verdicts.values()}) > 1:
                row = {"document": document, "field": key[0], "value": key[1], "page_ref": key[2]}
                for name, (is_exact, is_kept) in verdicts.items():
                    row[f"{name}_exact"], row[f"{name}_kept"] = is_exact, is_kept
                rows.append(row)
    return rows


def render(summary: dict[str, Any]) -> str:
    lines = ["", "OCR comparison - the same policies, read by each server", ""]
    names = list(summary)
    rows = [
        ("version / tier reported", lambda s: ", ".join(s["reported"]) or "-"),
        ("documents read (failed)", lambda s: f"{s['documents_read']} ({len(s['documents_failed'])})"),
        ("pages", lambda s: str(s["pages"])),
        ("seconds per page", lambda s: str(s["seconds_per_page"])),
        ("200-page scan, minutes", lambda s: "-" if not s["seconds_per_page"] else f"{s['seconds_per_page'] * 200 / 60:.1f}"),
        ("pages read blank", lambda s: str(s["blank_pages"])),
        ("answer-key values checked", lambda s: str(s["values_checkable"])),
        ("found on their page, exact", lambda s: "-" if s["found_exact"] is None else f"{s['found_exact']:.2%}"),
        ("kept by the printed check", lambda s: "-" if s["kept_by_printed_check"] is None else f"{s['kept_by_printed_check']:.2%}"),
        ("GPU memory peak, MiB", lambda s: str(s["gpu_memory_peak_mib"])),
    ]
    width = max(len(label) for label, _ in rows) + 2
    lines.append(" " * width + "".join(f"{name:>16}" for name in names))
    for label, value in rows:
        lines.append(f"{label:<{width}}" + "".join(f"{value(summary[name]):>16}" for name in names))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, type=Path, help="folder of <name>.pdf (+ <name>.gold.json)")
    parser.add_argument("--reader", required=True, action="append", type=parse_reader,
                        help="name=...,url=...,version=...,tier=...[,gpu=N][,token_file=PATH]; give it twice or more")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", nargs="*", default=None, help="read only these documents (names without .pdf)")
    args = parser.parse_args(argv)
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("scripts.compare_ocr", argv if argv is not None else sys.argv[1:]):
        return 0
    if len({reader.name for reader in args.reader}) != len(args.reader):
        parser.error("each --reader needs its own name")
    docs = documents(args.set)
    if args.only:
        docs = [doc for doc in docs if doc[0] in set(args.only)]
    if not docs:
        parser.error(f"no PDF in {args.set}")
    args.out.mkdir(parents=True, exist_ok=True)

    readings: list[Reading] = []
    peaks: dict[str, int | None] = {}
    for reader in args.reader:
        print(f"== {reader.name}: {reader.url} (MinerU {reader.version}, {reader.tier})", flush=True)
        with GpuPeak(reader.gpu) as gpu:
            for index, (name, pdf, gold) in enumerate(docs):
                reading = read_one(reader, name, pdf, gold, args.out, keep_raw=index == 0)
                readings.append(reading)
                if reading.error:
                    print(f"   {name}: FAILED after {reading.seconds} s - {reading.error}", flush=True)
                else:
                    found = f", {reading.kept}/{reading.checkable} values kept" if reading.checkable else ""
                    print(f"   {name}: {reading.pages} pages in {reading.seconds} s"
                          f" ({reading.seconds / max(reading.pages, 1):.2f} s/page){found}", flush=True)
        peaks[reader.name] = gpu.peak

    summary = summarise(args.reader, readings, peaks)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(args.out / "documents.csv", "w", newline="", encoding="utf-8") as handle:
        columns = ["reader", "document", "pages", "seconds", "server_seconds", "version", "tier", "blank_pages",
                   "characters", "checkable", "exact", "kept", "error"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for r in readings:
            writer.writerow({column: getattr(r, column) for column in columns})
    diff = differences(readings)
    with open(args.out / "differences.csv", "w", newline="", encoding="utf-8") as handle:
        if diff:
            writer = csv.DictWriter(handle, fieldnames=list(diff[0]))
            writer.writeheader()
            writer.writerows(diff)
    print(render(summary))
    print(f"\n{len(diff)} value(s) one server finds and another does not: {args.out / 'differences.csv'}")
    print(f"Files in {args.out} (they hold the policies' text: keep them on the pod).")
    failed = any(r.error for r in readings)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
