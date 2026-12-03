"""Measure the line-of-business detection chain on the GPU, before detection is switched on (D4).

    python scripts/measure_lob_detection.py --corpus v3 [--tenant T] [--mode ocr_plus_image]
        [--adapter <release adapter dir or Blob prefix>] [--held-out-carriers "Carrier A,Carrier B"]
        [--out reports/lob_detection.json]

Reads the tenant's frozen golden eval set the way the golden eval does, withholds each policy's line,
and decides it with ``decide_lob`` - the text detector over the page text AND the model detector, with
the base model (``NO_ADAPTER``) by default or ``--adapter`` to try the release's LoRA - at the configured
thresholds (``routing.lob_detection`` in configs/inference/vllm_serving.yaml), decided in mode ``on`` so
the decisions that would go straight through can be seen. A package's page map is built and scored
against its parts map. Scored by evaluation/lob_detection_measure.py against the switch-on bar (D4: at
most 1% wrong lines among sure decisions, a per-line floor, scans and held-out carriers held apart, real
documents only). Writes the JSON report and a Markdown summary beside it (``.md``): ids, lines, scores,
flags and page numbers, never page text.

``routing.lob_detection.mode`` stays ``shadow`` until this report PASSES. ``--corpus`` is the corpus the
set was frozen from; it names the page cache the golden eval shares. Needs the GPU to itself: stop any
running pipeline first. The laptop measurement of the text detector alone is
scripts/measure_lob_detection_text.py.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

log = logging.getLogger("measure_lob_detection")


def package_maps(client, documents, tenant_id):
    """``{source_id: parts map}`` for each frozen package, from its label metadata (``package``, as
    import_prepared stored it): the frozen metadata does not carry the map."""
    from artifact_registry import paths
    from common.lob import lob_lines
    from data_pipeline.dataset_builder.package_rows import PACKAGE_KEY
    from serving.lob_detection.decide import COMMERCIAL_PACKAGE

    out = {}
    for doc in documents:
        lines = lob_lines(doc.lob)
        if len(lines) < 2 and lines != {COMMERCIAL_PACKAGE}:
            continue
        key = paths.label_metadata(doc.doc_type, doc.source_id, tenant_id)
        if not client.exists(key):
            log.warning("%s is a package with no label metadata: its page map is not scored", doc.source_id)
            continue
        stored = (client.read_json(key) or {}).get(PACKAGE_KEY)
        if stored:
            out[doc.source_id] = stored
        else:
            log.warning("%s is a package whose label metadata holds no page map: not scored", doc.source_id)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", required=True,
                        help="the corpus the eval set was frozen from (names the local page cache)")
    parser.add_argument("--mode", choices=["ocr_plus_image", "noisy_ocr_image", "image_only"],
                        default="ocr_plus_image")
    parser.add_argument("--format", dest="quant_format", default=None)
    parser.add_argument("--limit", type=int, default=None, help="read only the first N policies")
    parser.add_argument("--tenant", default=None,
                        help="whose frozen eval set to read; each tenant has its own")
    parser.add_argument("--adapter", default=None,
                        help="the model detector reads with this LoRA (local dir or Blob prefix: the release's) "
                             "instead of the base model")
    parser.add_argument("--held-out-carriers", default=None,
                        help="carriers held out of training, comma-separated (or @file, one per line); without "
                             "it, each frozen document's own held_out_carrier")
    parser.add_argument("--line-min-docs", type=int, default=None,
                        help="the per-line floor applies to lines with at least this many real documents")
    parser.add_argument("--out", default="reports/lob_detection.json")
    args = parser.parse_args(argv)

    # On the pod, run detached in tmux: loading vLLM takes minutes.
    from orchestration.detach import detach_script_if_needed

    if detach_script_if_needed(__file__, argv, "lob-detection"):
        return 0

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    from artifact_registry import paths
    from artifact_registry.blob_client import BlobClient
    from evaluation.freeze_eval_set import is_frozen
    from evaluation.golden_eval import load_golden_set
    from evaluation.lob_detection_eval import chain_cases, measure_detection_chain
    from evaluation.lob_detection_measure import Bar, carrier_list, write_report
    from evaluation.run_eval import eval_set_keys
    from inference_core.model_runner import generate, load_model, release_model
    from training.stage_data import localize_keys

    client = BlobClient()
    # is_frozen first: it also refuses a set still frozen at the unscoped root.
    if not is_frozen(client, tenant_id=args.tenant) and eval_set_keys(client, args.tenant):
        print("the golden eval set has documents but no manifest: finish its freeze first", file=sys.stderr)
        return 1
    documents = load_golden_set(client, ["policy"], tenant_id=args.tenant)[: args.limit]
    local = localize_keys(client, sorted({key for doc in documents for key in doc.image_keys}),
                          paths.staging_train_images_dir(f"golden-{args.corpus}", args.tenant))
    cases = chain_cases(documents, local, mode=args.mode,
                        package_maps=package_maps(client, documents, args.tenant))
    if not cases:
        print("the frozen eval set holds no policy with a known line", file=sys.stderr)
        return 1

    model = load_model("base", client, quant_format=args.quant_format, adapter=args.adapter)
    # The LoRA as the engine serves it (the local copy load_model prepared), else the base alone.
    adapter = model.default_adapter if args.adapter else None

    def progress(i: int, n: int, source_id: str, status: str) -> None:
        log.info("%d/%d %s: %s", i, n, source_id, status)

    try:
        report = measure_detection_chain(
            cases, model=model, generate=generate, adapter=adapter,
            held_out_carriers=carrier_list(args.held_out_carriers),
            bar=Bar() if args.line_min_docs is None else Bar(line_min_docs=args.line_min_docs),
            progress=progress)
    finally:
        release_model(model)
    report["modality_mode"] = args.mode
    report["model"] = getattr(model, "tag", "base")

    path, md = write_report(report, args.out)
    real = report["real"]
    print(f"{report['documents']} policies, {real['documents']} real: coverage {real['coverage']}, wrong rate "
          f"among sure {real['wrong_rate']} ({real['sure_wrong']}/{real['sure']}); D4: {report['bar']['verdict']}")
    for reason in report["bar"]["reasons"]:
        print(f"  - {reason}")
    print(f"full report: {path}\nsummary: {md}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
