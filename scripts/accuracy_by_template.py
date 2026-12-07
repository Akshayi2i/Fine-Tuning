"""Served field-match accuracy per TEMPLATE (per carrier form / seed), not only per line.

A line's average can sit at 0.96 while one of its templates reads 0.60; the gate and
every per-line report group no finer than the line, so that template is invisible. This
tool joins the eval report's per-document served scores with each frozen document's
``template_id`` (written by ``evaluation.freeze_eval_set``) and shows the field match,
the real-policy count and the one-sided lower bound per template, flagging any template
below the target or with too few real documents to judge.

It changes no scoring code and reads an existing report, so it moves no yardstick and
needs no re-freeze. Read a stored report by release::

    python -m scripts.accuracy_by_template --version v5

or work offline from a downloaded report and a source_id->template_id map::

    python -m scripts.accuracy_by_template --file eval_report.json --templates templates.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.eval_set_power import CONFIDENCE, GAPS, SERVED_FIELD_MATCH, _find, line_power

#: The per-line / per-template target (accuracy_95_plan): served field match >= 0.95.
TARGET = 0.95


def by_template(
    report: Any, templates: dict[str, Any], confidence: float = CONFIDENCE, gaps: tuple[float, ...] = GAPS,
) -> dict[str, Any]:
    """Per template, and an ``all`` row pooling every real policy. ``templates`` maps a
    source id to its template id; a real document whose template is unknown (an older
    frozen set that did not record it) falls under ``unknown``. Only real documents carry
    a per-document served score, so synthetic twins never enter here."""
    scores = _find(report, "per_document").get(SERVED_FIELD_MATCH, {})
    weights = _find(report, "per_document_weights").get(SERVED_FIELD_MATCH, {})
    lines = _find(report, "per_document_lines")
    groups: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    line_of: dict[str, str] = {}
    pooled: list[tuple[str, float, float]] = []
    for source_id, score in scores.items():
        try:
            value = float(score)
        except (TypeError, ValueError):
            continue
        template = str(templates.get(source_id) or "unknown")
        member = (source_id, value, float(weights.get(source_id, 1.0) or 1.0))
        groups[template].append(member)
        line_of.setdefault(template, str(lines.get(source_id) or "unknown"))
        pooled.append(member)
    if not pooled:
        return {}
    out: dict[str, Any] = {"all": {**line_power(pooled, confidence, gaps), "line": "*"}}
    for template, members in sorted(groups.items(), key=lambda kv: kv[0]):
        power = line_power(members, confidence, gaps)
        power["line"] = line_of.get(template, "unknown")
        out[template] = power
    return out


def template_map_from_frozen(client: Any, tenant_id: str | None = None) -> dict[str, Any]:
    """``source_id -> template_id`` read from the frozen set's metadata."""
    from artifact_registry import paths
    from evaluation.golden_eval import eval_set_source_ids

    root = paths.golden_eval_set_dir(tenant_id)
    out: dict[str, Any] = {}
    for source_id in eval_set_source_ids(client, tenant_id=tenant_id):
        meta = client.read_json(f"{root}/{source_id}/metadata.json")
        out[source_id] = meta.get("template_id")
    return out


def render(summary: dict[str, Any], target: float = TARGET, min_docs: int | None = None) -> str:
    out = [
        f"Served field match per template (target {target:.0%}). 'line' is the template's line of business; "
        "'n' is its real policies.",
        "",
        f"  {'template':30} {'line':12} {'n':>4} {'mean':>7} {'lower':>7}  flag",
    ]
    for template, p in summary.items():
        lb = "n/a" if p["lower_bound"] is None else f"{p['lower_bound']:.3f}"
        flags = []
        if template != "all" and p["mean"] < target:
            flags.append("BELOW TARGET")
        if min_docs is not None and template != "all" and p["policies"] < min_docs:
            flags.append(f"THIN (<{min_docs})")
        out.append(f"  {template[:30]:30} {str(p['line'])[:12]:12} {p['policies']:>4} "
                   f"{p['mean']:>7.3f} {lb:>7}  {', '.join(flags)}")
    out.append("")
    out.append("  A template BELOW TARGET: pull its documents and diff gold vs model output "
               "(scripts/check_invented_values --show <source_id>). A THIN template's number is "
               "directional until it has more real policies (scripts/eval_set_power).")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--version", help="the release whose stored eval report to read, e.g. v5")
    source.add_argument("--file", help="a downloaded eval report (JSON)")
    parser.add_argument("--templates", help="JSON map source_id -> template_id; read from the frozen set when "
                        "omitted (needs --version or a live store)")
    parser.add_argument("--tenant", default=None)
    parser.add_argument("--template", help="show only this template (and the pooled 'all' row)")
    parser.add_argument("--lob", help="show only templates of this line of business")
    parser.add_argument("--min-docs", type=int, default=None,
                        help="flag a template with fewer than this many real policies as THIN")
    parser.add_argument("--target", type=float, default=TARGET)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.file:
        report: Any = json.loads(Path(args.file).read_text(encoding="utf-8"))
    else:
        from scripts.show_eval_errors import _from_blob

        report = _from_blob(args.version, args.tenant)

    if args.templates:
        templates = json.loads(Path(args.templates).read_text(encoding="utf-8"))
    elif args.file:
        raise SystemExit("--file needs --templates (a source_id -> template_id map); the report does not carry "
                         "template ids. Read them from the frozen set with --version, or pass --templates.")
    else:
        from artifact_registry.blob_client import BlobClient

        templates = template_map_from_frozen(BlobClient(), args.tenant)

    summary = by_template(report, templates)
    if args.template:
        summary = {k: v for k, v in summary.items() if k in (args.template, "all")}
    if args.lob:
        summary = {k: v for k, v in summary.items() if k == "all" or v.get("line") == args.lob}

    if args.json:
        print(json.dumps({"target": args.target, "by_template": summary}, indent=2, ensure_ascii=False))
    elif summary:
        print(render(summary, target=args.target, min_docs=args.min_docs))
    else:
        print("The report holds no per-document served scores on real documents, so there is nothing to "
              "break down by template.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
