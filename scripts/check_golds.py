"""Check every gold before training: what it misses, what it holds that no page prints, and which labelling rules it
breaks. Read-only: it reports; it never edits a gold.

On v3's own training documents (2026-11-09) 77 of the 102 values scored as the model inventing them were printed in the
document: the golds missed them, so the model was marked wrong for reading right, and was trained on answers that left
them out. This puts each gold through the checks that already exist, on a copy, and lists every finding:

* **printed, not in the gold** - a form number printed at the head or foot of a page (where an attached form prints its
  own number) that the gold's forms list does not hold (``scripts.missed_form_check``). Numbers in a page's body are
  listed apart: a number mentioned in passing is not a form attached. Other values (coverages, limits) have no search
  of their own that needs no model: ``check_invented_values --review-csv`` lists those a model run found;
* **in the gold, printed nowhere** - a figure (amount, date, number, identifier) no reliable page prints
  (``label_rules.printed_nowhere``: only pages whose text holds nearly every figure the gold cites on them settle it);
* **breaks a labelling rule** (the 2026-11-04 rules, where ``label_rules_apply`` holds) - each change the rules would
  make to this gold (``label_rules.apply_label_rules`` on a copy: an edition still in its form number, an edition not
  parsed, a value in the wrong field...), limits of one coverage on rows of their own (rule 2,
  ``merge_coverage_limits``), a form number that may still hold its edition (``edition_problems``), a name OCR broke
  inside a word that another gold prints whole (rule 3, ``split_name_repairs``), and a form or coverage row cited only
  on application pages (rule 5, ``audit.rows_only_on_application_pages``).

    python -m scripts.check_golds --input data/bundles_c1 --csv <outside the repo>/gold_check.csv

``--input`` is a folder of document folders, each with ``golden.json``, ``document.pdf`` and ``metadata.json`` (its
``lob``), as ``prepare_bundles`` leaves them. Page text is the PDF's own text layer, read as the label rules read it
(``label_rules.page_texts``; the OCR laid over a scanned page shows where a value is printed, never that one is not).
The CSV holds label values: keep it out of git, as golds and audit files are.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PRINTED_NOT_IN_GOLD = "printed, not in the gold"
PRINTED_NOT_IN_GOLD_BODY = "printed in a page's body, not in the gold (may be a mention)"
NOT_PRINTED = "in the gold, printed nowhere"
BREAKS_RULE = "breaks a labelling rule"
CHECKS = (PRINTED_NOT_IN_GOLD, PRINTED_NOT_IN_GOLD_BODY, NOT_PRINTED, BREAKS_RULE)
COLUMNS = ("document", "check", "rule", "where", "detail")

#: The labelling rules' own names for what they change, in plain words (``label_rules.apply_label_rules``).
RULE_NAMES = {
    "form edition moved": "rule 1: the edition is still inside the form number",
    "edition parsed": "rule 1: the edition date is not written as MM/YY yet",
    "coverage limits merged": "rule 2: limits of one coverage are on rows of their own",
    "page list": "a value lists fewer of the pages that print it",
    "link names the building": "a link names a building another way",
    "number not printed": "a number the pages print another way",
    "form reference edition removed": "R2: a coverage form reference carries its edition",
    "class code as description": "R5: the class code is written as the class description",
    "premium without an amount": "R3: a coverage premium is a word, not an amount",
    "broken character repaired": "R8: a broken character the page text repairs",
    "broken character left": "R8: a broken character to fix by hand",
    "premium unit type from its link": "a premium line's unit type is not what it is linked to",
}

#: The cycle 3 rules (2026-11-19) a person settles: where one may be broken or missing, with the pages to look at.
_FORM_TITLE = re.compile(r"\b(form|endorsement|declarations?|policy|coverage part)\b", re.IGNORECASE)
_PRINT_DATE = re.compile(r"\b(?:date\s+printed|printed\s+(?:on|date)|print\s+date)\b", re.IGNORECASE)
_COUNTERSIGN = re.compile(r"\bcounter-?\s?sign", re.IGNORECASE)
_OFFICERS = re.compile(r"\b(?:name\s+of\s+officers?|officers?\b.{0,80}\b(?:included|excluded))", re.IGNORECASE | re.DOTALL)
#: A rating table's products column, as tables print it ("Pr/Co", "Prod/Comp", "Prod/Ops Rate", "Prod./" over "Comp. Ops.",
#: "Products / Completed Operations"). Searched on the pages the rating rows cite, and the words written out count
#: only on a line that is no limit, aggregate or hazard: "Products-Completed Operations Hazard" (form wording) and
#: "Products/Completed Operations Aggregate limit" flagged policies with no such column (pilot of 2026-12-14).
_RATING_COLUMNS = re.compile(r"\bPr\s?/\s?Co\b|\bProd\.?\s{0,3}/\s{0,3}(?:Comp\w*|Ops)\b|\bproducts\s{0,3}[-/]\s{0,3}completed\s+op",
                             re.IGNORECASE)
_NOT_A_COLUMN = re.compile(r"aggregate|limit|hazard|other\s+than", re.IGNORECASE)
#: A premises column ("Prem./ Ops.", "Premise/Operations", "Premises & Operations").
_PREMISES_COLUMN = re.compile(r"\bPrem(?:ise)?s?\.?\s{0,3}[/&]\s{0,3}Op", re.IGNORECASE)


class _RatingColumns:
    """``search(text)`` like a pattern: a products column, not a limit or form wording on the same line."""

    @staticmethod
    def search(text: str) -> bool:
        for match in _RATING_COLUMNS.finditer(text):
            if not match.group(0).lower().startswith("products"):
                return True
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.end())
            if not _NOT_A_COLUMN.search(text[line_start: line_end if line_end >= 0 else len(text)]):
                return True
        return False


#: A coverage part's own minimum premium ("MINIMUM PREMIUM FOR GENERAL LIABILITY COVERAGE PART").
_PART_MINIMUM = re.compile(r"\bminimum\s+premium\s+for\s+(?:the\s+)?([a-z][a-z /&-]{2,60}?)\s+coverage\s+part\b",
                           re.IGNORECASE)


def _printing(pages: dict[int, str], pattern: Any) -> list[int]:
    return sorted(page for page, text in pages.items() if text and pattern.search(text))


def _filled(cell: Any) -> bool:
    from common.canonical import values_view

    return values_view(cell) not in (None, "", [], {})


def _cited(node: Any) -> set[int]:
    """Every page a value in ``node`` cites, nested blocks included."""
    if isinstance(node, dict):
        found = {int(page) for page in node.get("page_ref") or [] if str(page).isdigit()}
        for value in node.values():
            if isinstance(value, (dict, list)):
                found |= _cited(value)
        return found
    if isinstance(node, list):
        return set().union(*(_cited(value) for value in node)) if node else set()
    return set()


def cycle3_findings(gold: dict[str, Any], pages: dict[int, str], *, lob: Any) -> list[tuple[str, str, str]]:
    """``[(rule, where, detail)]``: each place a cycle 3 rule may be broken or a value it asks for may be missing.
    Hints for a person, never changes: the pages are where the words that announce the value are printed."""
    out: list[tuple[str, str, str]] = []
    form_numbers = set()
    for index, row in enumerate(gold.get("forms_and_endorsements") or []):
        if not isinstance(row, dict):
            continue
        number, title = row.get("form_number"), row.get("title")
        where = f"forms_and_endorsements[{index}]"
        if _filled(number):
            form_numbers.add(re.sub(r"[^0-9A-Z]", "", str(number.get("raw") or "").upper()))
        elif not _filled(title):
            out.append(("R9: a form row with no form number and no title", where, ""))
        elif not _FORM_TITLE.search(str(title.get("raw") or "")):
            out.append(("R1: a form with no number, not titled as a form (a service or marketing page?)", where,
                        f"{title.get('raw')!r} pages {title.get('page_ref')}"))
    # No hint asks for a coverage's premium when the premium list holds it (removed 2026-12-14): a premium by
    # coverage on a unit is held in `premium.items` (unit_type coverage, coverage_code, applies_to) and "not counted
    # a second time in coverages[]" (CHANGELOG_auto.md, how a business auto policy is held); on the lines whose audit
    # rule adds coverages[].premium and premium.items to the total (boppr, commercial_fire), copying it would count it
    # twice. All 87 such hints on the 629 originals (318 on the twins) had the amount in premium.items already.
    for index, row in enumerate(gold.get("coverages") or []):
        if not isinstance(row, dict):
            continue
        where = f"coverages[{index}]"
        # A coverage on a unit (`applies_to`: a vehicle's own limits, deductibles, INCL marks) is printed under its
        # name only as a schedule's column header: 80 of the 104 hints on the originals were such rows.
        if not _filled(row.get("coverage_name")) and not row.get("applies_to"):
            out.append(("R9: a coverage row with no coverage name", where, str(row.get("coverage_code") or "")))
        for ref in row.get("form_refs") or []:
            text = ref.get("raw") if isinstance(ref, dict) else ref
            if form_numbers and re.sub(r"[^0-9A-Z]", "", str(text or "").upper()) not in form_numbers:
                out.append(("R2: a coverage form reference not in the forms list", where, repr(text)))
    # A location's number cited on no page its address is cited on: a window reading the address page is taught the
    # address without the number, one reading the number's page the number without the address, and the merge holds
    # them as two locations (property, Westchester: "Loc. No. 1" printed beside the address on page 4, cited on
    # page 6 only, 2026-12-08). Cite the number on the page that prints it beside the address.
    for index, row in enumerate(gold.get("locations") or []):
        if not isinstance(row, dict) or not _filled(row.get("location_number")):
            continue
        number_pages, address_pages = _cited(row.get("location_number")), _cited(row.get("address"))
        if address_pages and not number_pages & address_pages:
            out.append(("R12: a location's number is cited on no page its address is cited on",
                        f"locations[{index}]", f"number pages {sorted(number_pages)}, address pages "
                        f"{sorted(address_pages)}: cite the number where it is printed beside the address"))
    rows = [row for row in gold.get("rating_exposures") or [] if isinstance(row, dict)]
    for index, row in enumerate(rows):
        if not _filled(row.get("class_code")) and not _filled(row.get("class_description")):
            out.append(("R9: a rating row with no class code and no description", f"rating_exposures[{index}]", ""))
    rating_pages = _cited(rows)
    columns = _printing({page: text for page, text in pages.items() if page in rating_pages} if rating_pages else pages,
                        _RatingColumns)
    with_component = sum(_filled(row.get("rating_component")) for row in rows)
    if rows and columns and not with_component:
        out.append(("R6: Pr/Co and All Other columns may be printed, no rating component labelled", "rating_exposures",
                    f"pages {columns}"))
    if with_component and not columns and not _printing(
            {page: text for page, text in pages.items() if page in rating_pages} if rating_pages else pages,
            _PREMISES_COLUMN):
        out.append(("R6: rating component labelled, no Pr/Co column found in the text", "rating_exposures", ""))
    policy = gold.get("policy") if isinstance(gold.get("policy"), dict) else {}
    if not _filled(policy.get("policy_type")):
        out.append(("R4: policy type empty (fill if a product name is printed on the declarations)",
                    "policy.policy_type", ""))
    # R11 (2026-11-23): premium.minimum is the policy's one minimum; a policy printing a minimum per coverage part
    # keeps each as an extra field and leaves premium.minimum empty.
    premium = gold.get("premium") if isinstance(gold.get("premium"), dict) else {}
    parts = sorted({re.sub(r"\s+", " ", m.group(1)).strip().upper()
                    for text in pages.values() if text for m in _PART_MINIMUM.finditer(text)})
    if _filled(premium.get("minimum")) and len(parts) >= 2:
        out.append(("R11: premium.minimum filled, but the policy prints a minimum per coverage part (leave it empty)",
                    "premium.minimum", f"parts {parts}"))
    document = gold.get("document") if isinstance(gold.get("document"), dict) else {}
    if not _filled(document.get("print_date")) and (found := _printing(pages, _PRINT_DATE)):
        out.append(("R7: print date empty, a print date may be printed", "document.print_date", f"pages {found}"))
    if not _filled(gold.get("countersignature")) and (found := _printing(pages, _COUNTERSIGN)):
        out.append(("R7: countersignature empty, may be printed", "countersignature", f"pages {found}"))
    wc = gold.get("wc") if isinstance(gold.get("wc"), dict) else None
    if str(lob) == "wc" and not _filled((wc or {}).get("officers")) and (found := _printing(pages, _OFFICERS)):
        out.append(("R7: WC officers empty, an officers schedule may be printed", "wc.officers", f"pages {found}"))
    return out


def _rule_name(kind: str) -> str:
    if kind in RULE_NAMES:
        return RULE_NAMES[kind]
    return f"additional fields: {kind[len('extra field '):]}" if kind.startswith("extra field ") else kind


def _names(gold: dict[str, Any]) -> list[str]:
    """The coverage names a gold prints, for the broken-name rule across golds."""
    from common.canonical import values_view

    rows = values_view(gold).get("coverages") or []
    return [str(row["coverage_name"]) for row in rows if isinstance(row, dict) and row.get("coverage_name")]


def check_gold(gold: dict[str, Any], pages: dict[int, str], *, lob: Any, scanned: set[int] = frozenset(),
               name_repairs: dict[str, str] | None = None) -> list[dict[str, str]]:
    """Every finding for one gold, as ``{check, rule, where, detail}``. ``gold`` is not changed."""
    from data_pipeline.audit import application_pages, rows_only_on_application_pages
    from data_pipeline.ingestion.label_rules import (
        PRINTED_NOWHERE,
        apply_cycle3_rules,
        apply_label_rules,
        edition_problems,
        label_rules_apply,
        merge_coverage_limits,
    )
    from scripts.missed_form_check import check_document

    findings: list[dict[str, str]] = []

    def add(check: str, rule: str, where: str, detail: str = "") -> None:
        findings.append({"check": check, "rule": rule, "where": where, "detail": detail})

    texts = {page: text for page, text in pages.items() if text and text.strip()}
    if texts:
        forms = check_document(gold, texts)
        for number in forms["new_edge"]:
            add(PRINTED_NOT_IN_GOLD, "", "forms_and_endorsements", number)
        for number in forms["new_body"]:
            add(PRINTED_NOT_IN_GOLD_BODY, "", "forms_and_endorsements", number)
    if not label_rules_apply("policy", lob):
        return findings
    from data_pipeline.audit import iter_envelopes

    printed_as = {path: envelope.get("raw") if envelope.get("raw") is not None else envelope.get("parsed")
                  for path, envelope in iter_envelopes(gold)}
    trial = copy.deepcopy(gold)
    for kind, detail in apply_label_rules(trial, texts, scanned=scanned):
        if kind == PRINTED_NOWHERE:
            add(NOT_PRINTED, "", str(detail), f"gold value {printed_as.get(str(detail))!r}")
        else:
            add(BREAKS_RULE, _rule_name(str(kind)), "", str(detail))
    for kind, detail in merge_coverage_limits(copy.deepcopy(gold)):
        add(BREAKS_RULE, _rule_name(str(kind)), "coverages", str(detail))
    fixed = copy.deepcopy(gold)
    for kind, detail in apply_cycle3_rules(fixed, texts, scanned=scanned, lob=lob if isinstance(lob, str) else None):
        add(BREAKS_RULE, _rule_name(str(kind)), "", str(detail))
    # What a person must settle, read after the automatic fixes: an edition the preparation removes is not listed twice.
    for rule, where, detail in cycle3_findings(fixed, texts, lob=lob):
        add(BREAKS_RULE, rule, where, detail)
    # The editions the rules would move are reported above, one by one; only the numbers they cannot settle here.
    _errors, warnings = edition_problems(gold, "policy", lob)
    for message in warnings:
        add(BREAKS_RULE, "rule 1: a form number may hold its edition (check by hand)", "forms_and_endorsements",
            message)
    for name in _names(gold):
        if name in (name_repairs or {}):
            add(BREAKS_RULE, "rule 3: a coverage name is broken inside a word", "coverages",
                f"{name!r} -> {name_repairs[name]!r}")
    ordered = [pages.get(page, "") for page in range(1, max(pages, default=0) + 1)]
    for path, refs in rows_only_on_application_pages(gold, application_pages(ordered)):
        add(BREAKS_RULE, "rule 5: a form or coverage is read only from application pages", path, f"pages {refs}")
    return findings


def ocr_pages(folder: Path | None) -> dict[int, str]:
    """A document's OCR reading as ``page_<n>.md`` files (our own OCR keeps each page's header and footer); empty
    when there is none."""
    if folder is None or not folder.is_dir():
        return {}
    out: dict[int, str] = {}
    for page in folder.glob("page_*.md"):
        match = re.fullmatch(r"page_(\d+)\.md", page.name)
        if match:
            out[int(match.group(1))] = page.read_text(encoding="utf-8")
    return out


def check_folder(root: Path, ocr_root: Path | None = None) -> tuple[dict[str, list[dict[str, str]]], list[str]]:
    """Every gold under ``root``: ``({document: findings}, documents with no text layer)``.

    ``ocr_root``: a folder of OCR readings, one sub-folder per document (``page_<n>.md``). Each page's reading is
    added to its text, and the page counts as read by OCR - it shows where a value is printed, never that one is
    not - so a form number printed only in a header or footer the text layer lacks is listed for a person to add
    ("printed, not in the gold"; item 9, user 2026-12-13)."""
    from data_pipeline.ingestion.label_rules import page_texts, scanned_pages, split_name_repairs

    folders = sorted(p for p in root.iterdir() if (p / "golden.json").is_file())
    golds = {folder.name: json.loads((folder / "golden.json").read_text(encoding="utf-8")) for folder in folders}
    repairs = split_name_repairs(name for gold in golds.values() for name in _names(gold))
    out: dict[str, list[dict[str, str]]] = {}
    without_text: list[str] = []
    for folder in folders:
        metadata_file = folder / "metadata.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}
        pages = page_texts(folder / "document.pdf")
        scanned = set(scanned_pages(folder / "document.pdf"))
        for number, text in ocr_pages(ocr_root / folder.name if ocr_root else None).items():
            pages[number] = f"{pages.get(number) or ''}\n{text}".strip()
            scanned.add(number)
        if not any((text or "").strip() for text in pages.values()):
            without_text.append(folder.name)
        out[folder.name] = check_gold(golds[folder.name], pages, lob=metadata.get("lob"),
                                      scanned=scanned, name_repairs=repairs)
    for document, finding in template_form_ref_findings(golds):
        out[document].append(finding)
    return out, without_text


def template_key(document: str) -> str:
    """A document's template, by its name without a trailing copy number ("hartford_bopgl_policy_2" -> "..._policy")."""
    return re.sub(r"_\d+$", "", document)


#: How far below its template's best-labelled gold a gold's share of coverages with form references may fall before it
#: is flagged: Hartford's BOP GL policies had 0, 0, 27 and 30 of 64-69 coverages linked (2026-11-19).
TEMPLATE_SHARE_GAP = 0.25


def template_form_ref_findings(golds: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, str]]]:
    """R2: within one template, coverages labelled with form references in one gold and none in another."""
    counts: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
    for document, gold in golds.items():
        rows = [row for row in gold.get("coverages") or [] if isinstance(row, dict)]
        counts[template_key(document)][document] = (sum(bool(row.get("form_refs")) for row in rows), len(rows))
    out = []
    for documents in counts.values():
        if len(documents) < 2 or not any(linked for linked, _ in documents.values()):
            continue
        seen = ", ".join(f"{name} {linked}/{total}" for name, (linked, total) in sorted(documents.items()))
        top = max(linked / total for linked, total in documents.values() if total)
        for document, (linked, total) in documents.items():
            if total and linked / total < top - TEMPLATE_SHARE_GAP:
                out.append((document, {"check": BREAKS_RULE, "where": "coverages",
                                       "rule": "R2: same template, form references labelled differently",
                                       "detail": f"coverages with form refs: {seen}"}))
    return out


def summarise(results: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    by_check = Counter(f["check"] for findings in results.values() for f in findings)
    by_rule = Counter(f["rule"] for findings in results.values() for f in findings if f["check"] == BREAKS_RULE)
    by_document = {document: dict(Counter(f["check"] for f in findings)) for document, findings in results.items()
                   if findings}
    return {"golds": len(results), "golds_with_findings": len(by_document),
            "by_check": {check: by_check.get(check, 0) for check in CHECKS},
            "rules_broken": dict(by_rule.most_common()), "by_document": by_document}


def render(summary: dict[str, Any], results: dict[str, list[dict[str, str]]], without_text: list[str],
           shown: int = 20) -> str:
    out = [f"{summary['golds']} gold(s) checked; {summary['golds_with_findings']} with something to look at"]
    for check, count in summary["by_check"].items():
        out.append(f"  {check:<62} {count:>6}")
    if summary["rules_broken"]:
        out.append("\nRules broken")
        for rule, count in summary["rules_broken"].items():
            out.append(f"  {count:>6}  {rule}")
    out.append(f"\nBy document (most first, {shown} shown)")
    ranked = sorted(summary["by_document"].items(), key=lambda kv: -sum(kv[1].values()))
    for document, counts in ranked[:shown]:
        out.append(f"  {document:<70} " + ", ".join(f"{n} {check.split(',')[0]}" for check, n in counts.items()))
    examples: dict[str, list[str]] = defaultdict(list)
    for document, findings in results.items():
        for f in findings:
            key = f["rule"] or f["check"]
            if len(examples[key]) < 3:
                examples[key].append(f"{document}: {f['where']} {f['detail']}".strip())
    out.append("\nExamples")
    for key, lines in examples.items():
        out.append(f"  {key}")
        out.extend(f"    {line[:160]}" for line in lines)
    if without_text:
        out.append(f"\n{len(without_text)} document(s) with no text layer: only the rules that need no text were "
                   f"checked ({', '.join(without_text[:5])}{'...' if len(without_text) > 5 else ''})")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="a folder of document folders (golden.json, document.pdf)")
    parser.add_argument("--csv", default=None, help="also write every finding here (keep it out of git)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument("--ocr", default=None,
                        help="a folder of OCR readings, <document>/page_<n>.md, added to each page's text (our own "
                             "OCR keeps headers and footers: their form numbers are then listed for a person)")
    args = parser.parse_args(argv)
    # About 1.9 s a gold on a laptop (84 cycle-1 golds in 2 min 39 s, 2026-11-10): a 1,000-gold cycle is half an hour,
    # so on the pod it runs in tmux like every long job (orchestration.detach).
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("scripts.check_golds", argv):
        return 0
    results, without_text = check_folder(Path(args.input), Path(args.ocr) if args.ocr else None)
    summary = summarise(results)
    print(json.dumps(summary, indent=1, ensure_ascii=False) if args.json else render(summary, results, without_text))
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for document, findings in sorted(results.items()):
                writer.writerows({"document": document, **f} for f in findings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
