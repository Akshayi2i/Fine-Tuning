"""The TEXT line-of-business detector: the policy's line from its printed words, page by page.

It is the first, cheap and literal link of the detection chain (spec
Documentation/LOB_DETECTION_AND_PACKAGE_READ.md §1): no model, no network, only the
rules in ``configs/shared/lob_signals.yaml`` - bureau form prefixes, declarations and
coverage-part titles, indirect clues and package clues - matched against the MinerU
page text. Every clue it uses is an :class:`Evidence` quoting the page verbatim, so a
person (and the model detector's cross-check) can see why a line was chosen.

Why rules and not the model here: a printed "COMMERCIAL GENERAL LIABILITY COVERAGE PART
DECLARATIONS" or a column of CG form numbers is close to proof, costs nothing to read,
and cannot be invented. Where the words are only indirect, or two confusable lines are
close, the detector says it is not sure and leaves the decision to the model detector
and a person (decision D3) - it never guesses.

Scoring (documented in the rules file too)::

    score(L) = 1 - prod over L's distinct clues k of (1 - w_k)

A clue counts once per document at its highest weight: a title by its printed text, a
form by its number, an indirect or package rule by its id. Before scoring, a clue that
names several lines goes only to those of them that print a title (when some do), and a
line's prefixes, indirect clues and generic titles move to a more specific line it
``yields_to`` when that line prints a title and this one prints none (a builders risk
title takes the CP forms). A line is sure when its score reaches ``thresholds.sure``,
it leads every other line by ``margin`` (by ``confusable_margin`` a line of its own
confusable group) and no package or container clue is open.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from common.config import ROOT, load_yaml
from common.lob import adapter_lines, lob_lines
from serving.lob_detection.types import DetectorResult, Evidence, LineFinding

#: The rules file every reader uses.
SIGNALS_PATH = ROOT / "configs" / "shared" / "lob_signals.yaml"

#: Kinds of clue, as the rules file weighs them.
KINDS = ("title", "generic_title", "section_title", "declarations_part", "form_number",
         "form_prefix", "mention", "indirect", "package")
#: Kinds that show a line's PART is printed (a package needs two lines with one).
STRONG_KINDS = frozenset({"title", "generic_title", "section_title", "declarations_part"})
#: Kinds that name the line on their own, so a line printing one does not yield.
SPECIFIC_KINDS = frozenset({"title", "section_title", "declarations_part"})
#: Kinds a line hands to a more specific line it yields to.
YIELDABLE_KINDS = frozenset({"form_prefix", "form_number", "mention", "indirect", "generic_title"})

_TITLE_KINDS = ("title", "generic_title", "section_title")
_LINE_KEYS = frozenset({"titles", "generic_titles", "section_titles", "heading_cores", "part_names", "yields_to"})
#: A ``heading_cores`` entry as a title: the core words, heading their own line, with qualifier words before
#: (PHYSICIANS AND SURGEONS ...), the usual filler words after (LIABILITY, INSURANCE, COVERAGE, POLICY) and a
#: title ending (POLICY, DECLARATIONS, COVERAGE PART / FORM) that ends the line. Qualifiers stay on the
#: heading's own line and never deny the coverage (NOT, EXCLUSION ...); the line must end at the title, so a
#: sentence that runs on is never a title.
_QUALIFIER = (r"(?:(?!(?:NOT|NO|NON|EXCLUSIONS?|EXCLUDED|EXCLUDES|WITHOUT|ENDORSEMENTS?|THIS|IS|UNDER|OF|THE)\b)"
              r"[^\W\d_][\w&'’.,/-]*[ \t]+){0,6}?")
_FILLER = r"(?:[ \t]+(?:LIABILITY|INSURANCE|COVERAGE|PROFESSIONAL|POLICY))*"
_ENDING = (r"[ \t]+(?:POLICY(?:[ \t]+DECLARATIONS)?|DECLARATIONS(?:[ \t]+PAGE)?|COVERAGE[ \t]+(?:PART|FORM)"
           r"(?:[ \t]+DECLARATIONS)?)(?=[ \t]*(?:\r?\n|$|<|\|))")
_DASH_CHARS = frozenset("-–—:")
_BOUND_L = r"(?<![A-Za-z0-9])"
_BOUND_R = r"(?![A-Za-z0-9])"
_ROW_SPLIT = re.compile(r"\n|</tr\s*>", re.IGNORECASE)
#: What may stand before a title on its line for it to be a HEADING: spaces, markdown marks, HTML tags
#: (MinerU table cells), bullets and list numbers. Anything else makes it a mention in running text.
_HEADING_PREFIX = re.compile(r"(?:\s|[#*_>|•·–—-]|<[^>\n]*>|\(?\d{1,3}[.)]|\(?[A-Za-z][.)])*")


class LobSignalsError(ValueError):
    """The rules file is broken: a line nobody knows, a regex that does not compile, a threshold out
    of range. Raised at load, so a typo stops the service at start instead of misreading policies."""


# --------------------------------------------------------------------------
# The rules, compiled
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Pat:
    """A compiled pattern and the words it cannot match without (casefolded). The words are a
    prefilter only - a page lacking one cannot match, so the regex is not run - which keeps a dense
    200-page policy fast without changing a single match."""

    regex: re.Pattern[str]
    needs: tuple[str, ...] = ()

    def search(self, text: str, low: str) -> re.Match[str] | None:
        return self.regex.search(text) if all(w in low for w in self.needs) else None

    def finditer(self, text: str, low: str):
        return self.regex.finditer(text) if all(w in low for w in self.needs) else iter(())


@dataclass(frozen=True)
class _Rule:
    kind: str
    lines: tuple[str, ...]
    signal: str
    weight: float
    patterns: tuple[_Pat, ...]


@dataclass(frozen=True)
class _Compiled:
    weights: Mapping[str, float]
    sure: float
    uncertain: float
    margin: float
    confusable_margin: float
    containers: frozenset[str]
    group_of: Mapping[str, int]                     # line -> confusable group index
    group_packages: tuple[bool, ...]                # per group: can two of it be parts of one policy
    title_rules: tuple[_Rule, ...]
    indirect_rules: tuple[_Rule, ...]
    package_rules: tuple[_Rule, ...]
    form_re: re.Pattern[str]
    prefixes: Mapping[str, tuple[tuple[str, ...], int]]   # prefix -> (lines, min number pairs)
    ignored: Mapping[str, tuple[str, bool]]               # prefix -> (reason, write a note)
    form_numbers: Mapping[str, tuple[str, ...]]           # "CP 00 20" -> lines
    yields: Mapping[str, tuple[str, ...]]
    part_names: tuple[tuple[str, _Pat], ...]
    listing_min_parts: int
    listing_weight: float
    amount_re: re.Pattern[str]
    page_requires: tuple[re.Pattern[str], ...]
    page_excludes: tuple[re.Pattern[str], ...]
    not_followed: re.Pattern[str] | None
    not_preceded: re.Pattern[str] | None
    skip_after: re.Pattern[str] | None
    skip_window: int
    titles_on_package_pages: bool
    not_detected: Mapping[str, str] = field(default_factory=dict)
    #: Headings that open a section whose lines are named but are not parts (an umbrella's underlying
    #: insurance schedule): titles from there to the next markdown heading do not count.
    skip_sections: tuple[re.Pattern[str], ...] = ()
    #: A business named insured (insured.business): a clue naming several lines leaves out the personal ones.
    business_insured: re.Pattern[str] | None = None
    personal_lines: frozenset[str] = frozenset()


def detectable_lines() -> frozenset[str]:
    """The lines a detector may answer with: the adapter's lines in their canonical spelling, never
    ``other`` (the catch-all is what is left when nothing is detected, not a finding)."""
    return frozenset(line for line in adapter_lines() if line != "other" and lob_lines(line) == {line})


def _check_line(name: object, where: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise LobSignalsError(f"{where}: a line must be a name, got {name!r}")
    if name == "other":
        raise LobSignalsError(f"{where}: 'other' is the catch-all - it is never detected, so no rule may name it")
    if name not in detectable_lines():
        canonical = sorted(lob_lines(name))
        if canonical and canonical != [name]:
            raise LobSignalsError(f"{where}: {name!r} is read as {canonical} (common.lob) - write that name")
        raise LobSignalsError(f"{where}: {name!r} is not a line the adapter serves; known: "
                              f"{sorted(detectable_lines())}")
    return name


def _lines(value: object, where: str) -> tuple[str, ...]:
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values:
        raise LobSignalsError(f"{where}: lines must be a non-empty list, got {value!r}")
    out = tuple(_check_line(v, where) for v in values)
    if len(set(out)) != len(out):
        raise LobSignalsError(f"{where}: a line is named twice in {list(out)}")
    return out


def _weight(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < float(value) < 1.0:
        raise LobSignalsError(f"{where}: a weight must be a number between 0 and 1 (exclusive), got {value!r}")
    return float(value)


def _compile_regex(pattern: object, where: str, *, bounded: bool = True, flags: int = re.IGNORECASE
                   ) -> re.Pattern[str]:
    if not isinstance(pattern, str) or not pattern.strip():
        raise LobSignalsError(f"{where}: a regex must be non-empty text, got {pattern!r}")
    source = f"{_BOUND_L}(?:{pattern}){_BOUND_R}" if bounded else pattern
    try:
        return re.compile(source, flags)
    except re.error as exc:
        raise LobSignalsError(f"{where}: regex {pattern!r} does not compile: {exc}") from exc


def phrase_regex(phrase: str) -> str:
    """A people-written phrase as a tolerant regex: any whitespace between words, an optional
    apostrophe after each word (WORKERS' COMPENSATION), a lone dash token as an optional dash of any
    kind with any spacing. Case is ignored where it is compiled."""
    out = ""
    after_dash = False
    for token in phrase.split():
        if set(token) <= _DASH_CHARS:
            out += r"\s*[-–—:]?\s*"
            after_dash = True
            continue
        if out and not after_dash:
            out += r"\s+"
        after_dash = False
        out += re.escape(token).replace("'", "['’]?") + "['’]?"
    if not out:
        raise LobSignalsError(f"an empty phrase: {phrase!r}")
    return out


def _phrase_needs(phrase: str) -> tuple[str, ...]:
    """The words a phrase match must contain: each word's apostrophe-free pieces of 3+ letters."""
    pieces = (piece for token in phrase.split() if not set(token) <= _DASH_CHARS
              for piece in re.split(r"['’]", token))
    return tuple(dict.fromkeys(p.casefold() for p in pieces if len(p) >= 3))


def _regex_needs(pattern: str) -> tuple[str, ...]:
    """The literal word a regex starts with, when it has one and no top-level alternation: the leading
    letters, less a last letter made optional (``HOMES?``). Anything less certain needs nothing."""
    depth = 0
    for i, ch in enumerate(pattern):
        if ch == "\\":
            continue
        if i and pattern[i - 1] == "\\":
            continue
        depth += ch == "("
        depth -= ch == ")"
        if ch == "|" and depth == 0:
            return ()
    m = re.match(r"(?:\\b)?([A-Za-z]+)(.?)", pattern)
    if not m:
        return ()
    word = m.group(1)[:-1] if m.group(2) in ("?", "*", "{") else m.group(1)
    return (word.casefold(),) if len(word) >= 3 else ()


def _phrase_pat(phrase: str, where: str) -> _Pat:
    return _Pat(_compile_regex(phrase_regex(phrase), where), _phrase_needs(phrase))


def _regex_pat(pattern: object, where: str) -> _Pat:
    return _Pat(_compile_regex(pattern, where), _regex_needs(str(pattern)))


def _entry_pattern(entry: object, where: str) -> tuple[_Pat, float | None]:
    """A title / part-name entry: a phrase, or ``{regex: ..., weight: ...}`` / ``{phrase: ...}``."""
    if isinstance(entry, str):
        return _phrase_pat(entry, where), None
    if isinstance(entry, dict):
        unknown = set(entry) - {"regex", "phrase", "weight"}
        if unknown or ("regex" in entry) == ("phrase" in entry):
            raise LobSignalsError(f"{where}: an entry is a phrase, or a mapping with exactly one of "
                                  f"regex/phrase (and an optional weight), got {entry!r}")
        weight = _weight(entry["weight"], where) if "weight" in entry else None
        if "regex" in entry:
            return _regex_pat(entry["regex"], where), weight
        return _phrase_pat(str(entry["phrase"]), where), weight
    raise LobSignalsError(f"{where}: an entry is a phrase or a mapping, got {entry!r}")


def _rule_patterns(spec: dict, where: str) -> tuple[_Pat, ...]:
    patterns = [_phrase_pat(str(p), where) for p in spec.get("phrases") or []]
    patterns += [_regex_pat(r, where) for r in spec.get("regex") or []]
    if not patterns:
        raise LobSignalsError(f"{where}: a rule needs phrases or regex")
    return tuple(patterns)


def _id_rules(items: object, kind: str, weights: Mapping[str, float], section: str) -> tuple[_Rule, ...]:
    if not isinstance(items, list):
        raise LobSignalsError(f"{section}: must be a list of rules")
    rules: list[_Rule] = []
    seen: set[str] = set()
    for i, spec in enumerate(items):
        where = f"{section}[{i}]"
        if not isinstance(spec, dict):
            raise LobSignalsError(f"{where}: a rule is a mapping, got {spec!r}")
        unknown = set(spec) - {"id", "lines", "weight", "phrases", "regex"}
        if unknown:
            raise LobSignalsError(f"{where}: unknown keys {sorted(unknown)}")
        rule_id = spec.get("id")
        if not isinstance(rule_id, str) or not re.fullmatch(r"[a-z0-9_]+", rule_id):
            raise LobSignalsError(f"{where}: id must be lower_snake_case, got {rule_id!r}")
        if rule_id in seen:
            raise LobSignalsError(f"{where}: id {rule_id!r} is used twice")
        seen.add(rule_id)
        weight = _weight(spec["weight"], where) if "weight" in spec else weights[kind]
        rules.append(_Rule(kind, _lines(spec.get("lines"), where), f"{kind}:{rule_id}", weight,
                           _rule_patterns(spec, where)))
    return tuple(rules)


def _form_key(text: str) -> str:
    return " ".join(text.split()).upper()


def _compile(data: Mapping[str, Any], source: str) -> _Compiled:
    """Validate the rules file and compile every pattern once. Refuses anything it cannot read."""
    if data.get("version") != 1:
        raise LobSignalsError(f"{source}: version must be 1, got {data.get('version')!r}")

    raw_weights = data.get("weights") or {}
    if set(raw_weights) != set(KINDS):
        raise LobSignalsError(f"{source}: weights must name exactly {list(KINDS)}, got {sorted(raw_weights)}")
    weights = {k: _weight(raw_weights[k], f"weights.{k}") for k in KINDS}

    th = data.get("thresholds") or {}
    try:
        sure, uncertain = float(th["sure"]), float(th["uncertain"])
        margin, confusable_margin = float(th["margin"]), float(th["confusable_margin"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LobSignalsError(f"{source}: thresholds need numeric sure, uncertain, margin, "
                              f"confusable_margin ({exc})") from exc
    if not 0.0 < uncertain < sure <= 1.0:
        raise LobSignalsError(f"{source}: thresholds need 0 < uncertain < sure <= 1, got {uncertain}, {sure}")
    if not 0.0 < margin <= confusable_margin < 1.0:
        raise LobSignalsError(f"{source}: thresholds need 0 < margin <= confusable_margin < 1, "
                              f"got {margin}, {confusable_margin}")

    containers = frozenset(_lines(data.get("container_lines") or [], "container_lines"))

    group_of: dict[str, int] = {}
    group_packages: list[bool] = []
    for i, group in enumerate(data.get("confusable_groups") or []):
        where = f"confusable_groups[{i}]"
        if not isinstance(group, dict) or set(group) - {"lines", "can_package"}:
            raise LobSignalsError(f"{where}: a group is {{lines: [...], can_package: bool}}, got {group!r}")
        members = _lines(group.get("lines"), where)
        if len(members) < 2:
            raise LobSignalsError(f"{where}: a confusable group needs two lines at least")
        can_package = group.get("can_package", False)
        if not isinstance(can_package, bool):
            raise LobSignalsError(f"{where}: can_package must be true or false")
        for line in members:
            if line in group_of:
                raise LobSignalsError(f"{where}: {line} is already in another confusable group")
            group_of[line] = i
        group_packages.append(can_package)

    ctx = data.get("title_context") or {}
    not_followed = _compile_regex(ctx["not_followed_by"], "title_context.not_followed_by", bounded=False) \
        if ctx.get("not_followed_by") else None
    not_preceded = _compile_regex(ctx["not_preceded_by"], "title_context.not_preceded_by", bounded=False) \
        if ctx.get("not_preceded_by") else None
    skip_after = _compile_regex(ctx["skip_after"], "title_context.skip_after") if ctx.get("skip_after") else None
    skip_window = int(ctx.get("skip_window") or 0)
    if skip_after is not None and skip_window <= 0:
        raise LobSignalsError("title_context: skip_after needs a positive skip_window")
    skip_sections = tuple(_compile_regex(p, f"title_context.skip_sections[{i}]")
                          for i, p in enumerate(ctx.get("skip_sections") or []))
    titles_on_package_pages = ctx.get("titles_on_package_pages", False)
    if not isinstance(titles_on_package_pages, bool):
        raise LobSignalsError("title_context.titles_on_package_pages must be true or false")

    prefixes: dict[str, tuple[tuple[str, ...], int]] = {}
    for prefix, spec in (data.get("form_prefixes") or {}).items():
        where = f"form_prefixes.{prefix}"
        if not re.fullmatch(r"[A-Z]{2}", str(prefix)):
            raise LobSignalsError(f"{where}: a prefix is two capital letters")
        if not isinstance(spec, dict) or set(spec) - {"lines", "min_numbers"}:
            raise LobSignalsError(f"{where}: is {{lines: [...], min_numbers: 2|3}}, got {spec!r}")
        min_numbers = spec.get("min_numbers", 2)
        if min_numbers not in (2, 3):
            raise LobSignalsError(f"{where}: min_numbers must be 2 or 3")
        prefixes[str(prefix)] = (_lines(spec.get("lines"), where), min_numbers)
    ignored: dict[str, tuple[str, bool]] = {}
    for prefix, spec in (data.get("ignored_prefixes") or {}).items():
        where = f"ignored_prefixes.{prefix}"
        if not re.fullmatch(r"[A-Z]{2}", str(prefix)) or prefix in prefixes:
            raise LobSignalsError(f"{where}: two capital letters, not also a line's prefix")
        if not isinstance(spec, dict) or not spec.get("reason"):
            raise LobSignalsError(f"{where}: needs a reason")
        ignored[str(prefix)] = (str(spec["reason"]), bool(spec.get("note", False)))
    if not prefixes:
        raise LobSignalsError(f"{source}: form_prefixes is empty")
    template = data.get("form_number_regex")
    if not isinstance(template, str) or "{prefixes}" not in template:
        raise LobSignalsError("form_number_regex: must be a regex with a {prefixes} placeholder")
    alternation = "|".join(sorted([*prefixes, *ignored]))
    try:
        form_source = template.format(prefixes=alternation)
    except (KeyError, IndexError, ValueError) as exc:
        raise LobSignalsError(f"form_number_regex: braces must be doubled for str.format ({exc})") from exc
    form_re = _compile_regex(form_source, "form_number_regex", bounded=False, flags=0)
    if not {"prefix", "n1", "n2", "n3"} <= set(form_re.groupindex):
        raise LobSignalsError("form_number_regex: needs the groups prefix, n1, n2, n3")

    form_numbers: dict[str, tuple[str, ...]] = {}
    for number, lines in (data.get("form_numbers") or {}).items():
        where = f"form_numbers.{number!r}"
        key = _form_key(str(number))
        parts = key.split()
        if len(parts) not in (3, 4) or parts[0] not in prefixes:
            raise LobSignalsError(f"{where}: written as printed with a known prefix (CP 00 20, WC 00 00 00)")
        form_numbers[key] = _lines(lines, where)

    lines_cfg = data.get("lines") or {}
    if not isinstance(lines_cfg, dict) or not lines_cfg:
        raise LobSignalsError(f"{source}: lines must be a non-empty mapping")
    title_rules: list[_Rule] = []
    yields: dict[str, tuple[str, ...]] = {}
    part_names: list[tuple[str, _Pat]] = []
    for line, spec in lines_cfg.items():
        _check_line(line, f"lines.{line}")
        if line in containers:
            raise LobSignalsError(f"lines.{line}: a container line has no titles of its own (package_signals)")
        if not isinstance(spec, dict) or set(spec) - _LINE_KEYS:
            raise LobSignalsError(f"lines.{line}: keys must be among {sorted(_LINE_KEYS)}, got {spec!r}")
        for kind, key in zip(_TITLE_KINDS, ("titles", "generic_titles", "section_titles"), strict=True):
            for i, entry in enumerate(spec.get(key) or []):
                pattern, weight = _entry_pattern(entry, f"lines.{line}.{key}[{i}]")
                title_rules.append(_Rule(kind, (line,), kind, weight or weights[kind], (pattern,)))
        for i, core in enumerate(spec.get("heading_cores") or []):
            where = f"lines.{line}.heading_cores[{i}]"
            if not isinstance(core, str) or not core.strip():
                raise LobSignalsError(f"{where}: a heading core is the line's own words, got {core!r}")
            pattern = _Pat(_compile_regex(_QUALIFIER + phrase_regex(core) + _FILLER + _ENDING, where),
                           _phrase_needs(core))
            title_rules.append(_Rule("title", (line,), "title", weights["title"], (pattern,)))
        for i, entry in enumerate(spec.get("part_names") or []):
            pattern, _ = _entry_pattern(entry, f"lines.{line}.part_names[{i}]")
            part_names.append((line, pattern))
        if spec.get("yields_to"):
            targets = _lines(spec["yields_to"], f"lines.{line}.yields_to")
            if line in targets:
                raise LobSignalsError(f"lines.{line}.yields_to: a line cannot yield to itself")
            yields[line] = targets
        if not any(spec.get(k) for k in ("titles", "generic_titles", "section_titles", "heading_cores")):
            raise LobSignalsError(f"lines.{line}: needs at least one title")

    indirect_rules = _id_rules(data.get("indirect") or [], "indirect", weights, "indirect")
    package_rules = _id_rules(data.get("package_signals") or [], "package", weights, "package_signals")

    listing = data.get("parts_listing") or {}
    try:
        min_parts = int(listing["min_parts"])
        listing_weight = _weight(listing["package_weight"], "parts_listing.package_weight")
        amount_re = _compile_regex(listing["amount_regex"], "parts_listing.amount_regex", bounded=False)
    except KeyError as exc:
        raise LobSignalsError(f"parts_listing: missing {exc}") from exc
    if min_parts < 2:
        raise LobSignalsError("parts_listing.min_parts: a package lists two parts at least")
    if not containers:
        raise LobSignalsError("parts_listing: needs a container line (container_lines) to carry the package clue")
    page_requires = tuple(_compile_regex(p, "parts_listing.page_requires")
                          for p in listing.get("page_requires") or [])
    page_excludes = tuple(_compile_regex(p, "parts_listing.page_excludes")
                          for p in listing.get("page_excludes") or [])

    insured = data.get("insured") or {}
    if not isinstance(insured, dict) or set(insured) - {"business", "personal_lines"}:
        raise LobSignalsError(f"insured: is {{business: regex, personal_lines: [...]}}, got {insured!r}")
    business_insured = (_compile_regex(insured["business"], "insured.business", bounded=False)
                        if insured.get("business") else None)
    personal_lines = frozenset(_lines(insured["personal_lines"], "insured.personal_lines")) \
        if insured.get("personal_lines") else frozenset()
    if business_insured is not None and not personal_lines:
        raise LobSignalsError("insured: business needs personal_lines (the lines a business insured leaves out)")

    not_detected = data.get("not_detected") or {}
    if not isinstance(not_detected, dict):
        raise LobSignalsError("not_detected: a mapping of line -> reason")
    for line, reason in not_detected.items():
        _check_line(line, f"not_detected.{line}")
        if not reason or not str(reason).strip():
            raise LobSignalsError(f"not_detected.{line}: say why it is not detected")

    named: set[str] = set(containers) | set(group_of) | set(yields)
    named |= {line for rule in (*title_rules, *indirect_rules, *package_rules) for line in rule.lines}
    named |= {line for lines, _ in prefixes.values() for line in lines}
    named |= {line for lines in form_numbers.values() for line in lines}
    named |= {line for line, _ in part_names}
    named |= {t for targets in yields.values() for t in targets}
    both = named & set(not_detected)
    if both:
        raise LobSignalsError(f"not_detected: {sorted(both)} are detected by rules too - one or the other")
    missing = detectable_lines() - named - set(not_detected)
    if missing:
        raise LobSignalsError(f"{source}: no rule and no not_detected reason for {sorted(missing)}: "
                              f"detect each line the adapter serves, or say why not")
    titled = {rule.lines[0] for rule in title_rules} | containers
    untitled = sorted(named - titled - set(not_detected))
    if untitled:
        raise LobSignalsError(f"{source}: {untitled} have clues but no title under lines: - a line "
                              f"detected only by prefixes or indirect clues cannot be told part from mention")

    return _Compiled(
        weights=weights, sure=sure, uncertain=uncertain, margin=margin, confusable_margin=confusable_margin,
        containers=containers, group_of=group_of, group_packages=tuple(group_packages),
        title_rules=tuple(title_rules), indirect_rules=indirect_rules, package_rules=package_rules,
        form_re=form_re, prefixes=prefixes, ignored=ignored, form_numbers=form_numbers, yields=yields,
        part_names=tuple(part_names), listing_min_parts=min_parts, listing_weight=listing_weight,
        amount_re=amount_re, page_requires=page_requires, page_excludes=page_excludes,
        not_followed=not_followed, not_preceded=not_preceded, skip_after=skip_after,
        skip_window=skip_window, titles_on_package_pages=titles_on_package_pages,
        not_detected={str(k): str(v) for k, v in not_detected.items()}, skip_sections=skip_sections,
        business_insured=business_insured, personal_lines=personal_lines,
    )


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime_ns: int) -> dict:
    data = load_yaml(path)
    return {**data, "_compiled": _compile(data, path)}


def load_signals(path: Path | None = None) -> dict:
    """The rules file, validated and compiled (cached per file and modification time).

    The returned mapping is the file's content plus ``_compiled`` (the compiled patterns the
    detector uses); pass it as ``signals=`` to skip the lookup. Raises :class:`LobSignalsError`
    on anything it cannot read - a broken rules file must stop the service, not misread policies.
    """
    target = Path(path) if path is not None else SIGNALS_PATH
    if not target.is_absolute():
        target = ROOT / target
    if not target.exists():
        raise LobSignalsError(f"rules file not found: {target}")
    return _load_cached(str(target.resolve()), target.stat().st_mtime_ns)


def _compiled_of(signals: Mapping[str, Any] | None) -> _Compiled:
    if signals is None:
        return load_signals()["_compiled"]
    compiled = signals.get("_compiled")
    if isinstance(compiled, _Compiled):
        return compiled
    return _compile(signals, "signals")


# --------------------------------------------------------------------------
# One page
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Hit:
    """One clue on one page, before the document decides which line it goes to."""

    page: int
    lines: tuple[str, ...]        # empty: a printed prefix that names no line (noted only)
    kind: str
    signal: str
    quote: str
    weight: float
    key: str                      # counts once per document under this key
    start: int


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _title_allowed(text: str, start: int, end: int, comp: _Compiled, skips: list[tuple[int, int]]) -> bool:
    if any(a <= start < b for a, b in skips):
        return False
    if comp.not_followed is not None and comp.not_followed.search(text[end:end + 40]):
        return False
    return not (comp.not_preceded is not None and comp.not_preceded.search(text[max(0, start - 24):start]))


#: Where a skipped section ends: the next markdown heading line.
_NEXT_HEADING = re.compile(r"\n[ \t]*#")


def _section_skips(text: str, low: str, comp: _Compiled) -> list[tuple[int, int]]:
    """The spans of the sections whose named lines are not parts (``title_context.skip_sections``): from a
    heading that opens one - an umbrella's REQUIRED UNDERLYING INSURANCE, SCHEDULE OF UNDERLYING POLICIES ...
    - to the next markdown heading, or the page's end. The opening words count only as a heading: in running
    text ("the underlying insurance must be maintained") they open nothing."""
    spans: list[tuple[int, int]] = []
    for pattern in comp.skip_sections:
        for m in pattern.finditer(text):
            if not _HEADING_PREFIX.fullmatch(text, text.rfind("\n", 0, m.start()) + 1, m.start()):
                continue
            nxt = _NEXT_HEADING.search(text, m.end())
            spans.append((m.end(), nxt.start() if nxt else len(text)))
    return spans


def _title_hits(page: int, text: str, low: str, comp: _Compiled) -> list[_Hit]:
    skips = [(m.end(), m.end() + comp.skip_window) for m in comp.skip_after.finditer(text)] \
        if comp.skip_after is not None else []
    skips += _section_skips(text, low, comp)
    found: list[tuple[int, int, _Rule, str]] = []
    for rule in comp.title_rules:
        for pattern in rule.patterns:
            for m in pattern.finditer(text, low):
                if _title_allowed(text, m.start(), m.end(), comp, skips):
                    found.append((m.start(), m.end(), rule, m.group(0)))
    # Overlapping titles are one printed title read two ways. The one starting first wins (the longer at
    # the same start): a title's qualifier comes first - MOBILE HOMEOWNERS beats the HOMEOWNERS POLICY
    # DECLARATIONS inside it, PERSONAL UMBRELLA POLICY beats UMBRELLA POLICY. The same span read for
    # two lines keeps both (and the document stays not sure between them).
    found.sort(key=lambda f: (f[0], f[0] - f[1]))
    kept: list[tuple[int, int, _Rule, str]] = []
    for start, end, rule, quote in found:
        if any(a < end and start < b and (a, b) != (start, end) for a, b, _r, _q in kept):
            continue
        kept.append((start, end, rule, quote))
    # A title heads its line. The same words inside a sentence refer to a form ("...LIMITS OF INSURANCE
    # of the Errors and Omissions Insurance Coverage Form", seen on a real CGL): a weak mention, never part
    # evidence - and a section heading in running text is nothing.
    hits: dict[tuple[str, str], _Hit] = {}
    for start, _end, rule, quote in sorted(kept, key=lambda f: f[0]):
        kind, signal, weight = rule.kind, rule.signal, rule.weight
        if not _HEADING_PREFIX.fullmatch(text, text.rfind("\n", 0, start) + 1, start):
            if kind == "section_title":
                continue
            kind, signal, weight = "mention", "mention", min(weight, comp.weights["mention"])
        key = (rule.lines[0], f"{kind}|{_norm(quote)}")
        if key not in hits:
            hits[key] = _Hit(page, rule.lines, kind, signal, quote, weight, key[1], start)
    return list(hits.values())


def _form_hits(page: int, text: str, comp: _Compiled) -> list[_Hit]:
    hits: list[_Hit] = []
    seen: set[str] = set()
    for m in comp.form_re.finditer(text):
        prefix, n1, n2, n3 = m.group("prefix"), m.group("n1"), m.group("n2"), m.group("n3")
        if prefix in comp.ignored:
            hits.append(_Hit(page, (), "ignored", f"ignored_prefix:{prefix}", m.group(0), 0.0,
                             f"ignored|{prefix}", m.start()))
            continue
        lines, min_numbers = comp.prefixes[prefix]
        if min_numbers == 3 and n3 is None:
            continue
        number = f"{prefix} {n1} {n2}" + (f" {n3}" if min_numbers == 3 else "")
        specific = (comp.form_numbers.get(f"{prefix} {n1} {n2} {n3}") if n3 else None) \
            or comp.form_numbers.get(f"{prefix} {n1} {n2}")
        if specific:
            kind, signal, weight, lines = ("form_number", f"form_number:{number}",
                                           comp.weights["form_number"], specific)
        else:
            kind, signal, weight = "form_prefix", f"form_prefix:{prefix}", comp.weights["form_prefix"]
        key = f"form|{number}"
        if key in seen:
            continue
        seen.add(key)
        hits.append(_Hit(page, lines, kind, signal, m.group(0), weight, key, m.start()))
    return hits


def _rule_hits(page: int, text: str, low: str, rules: tuple[_Rule, ...]) -> list[_Hit]:
    """The first match of each rule on the page (a rule counts once per document anyway)."""
    hits: list[_Hit] = []
    for rule in rules:
        matches = [m for p in rule.patterns if (m := p.search(text, low))]
        if matches:
            m = min(matches, key=lambda x: x.start())
            hits.append(_Hit(page, rule.lines, rule.kind, rule.signal, m.group(0), rule.weight, rule.signal,
                             m.start()))
    return hits


def _listing_hits(page: int, text: str, low: str, comp: _Compiled) -> list[_Hit]:
    """A declarations page listing several coverage parts with their premiums: each part is evidence
    for its line, and the page a package clue."""
    if not all(p.search(text) for p in comp.page_requires) or any(p.search(text) for p in comp.page_excludes):
        return []
    parts: dict[str, tuple[str, int]] = {}
    start = 0  # rows are sliced from the page itself, so every quote and offset is the page's own
    for sep in [*_ROW_SPLIT.finditer(text), None]:
        end = sep.start() if sep is not None else len(text)
        row = text[start:end]
        if comp.amount_re.search(row):
            for line, pattern in comp.part_names:
                m = pattern.search(row, row.casefold())
                if m and line not in parts:
                    parts[line] = (m.group(0), start + m.start())
        start = sep.end() if sep is not None else end
    if len(parts) < comp.listing_min_parts:
        return []
    weight = comp.weights["declarations_part"]
    hits = [_Hit(page, (line,), "declarations_part", "declarations_part", quote, weight,
                 f"declarations_part|{_norm(quote)}", offset) for line, (quote, offset) in parts.items()]
    first_quote, first_offset = min(parts.values(), key=lambda q: q[1])
    hits.append(_Hit(page, (min(comp.containers),), "package", "package:parts_listing", first_quote,
                     comp.listing_weight, "package:parts_listing", first_offset))
    return hits


def _page_hits(page: int, text: str, comp: _Compiled) -> list[_Hit]:
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError(f"a page number is a 1-based int, got {page!r}")
    if text is None:
        return []
    if not isinstance(text, str):
        raise TypeError(f"page {page}: the page text must be a string, got {type(text).__name__}")
    low = text.casefold()
    hits = [*_title_hits(page, text, low, comp), *_form_hits(page, text, comp),
            *_rule_hits(page, text, low, comp.indirect_rules), *_rule_hits(page, text, low, comp.package_rules),
            *_listing_hits(page, text, low, comp)]
    if comp.business_insured is not None:
        m = comp.business_insured.search(text)
        if m:
            # Names no line (no Evidence): the document's insured is a business - read in _credit.
            hits.append(_Hit(page, (), "insured", "insured:business", m.group(0), 0.0, "insured|business",
                             m.start()))
    if not comp.titles_on_package_pages and any(h.kind == "package" and set(h.lines) <= comp.containers
                                                for h in hits):
        # A common declarations page names coverage parts as a form's labels, filled or not (a real CGL's
        # common declarations listed property, GL and auto): its parts count only through the
        # parts-with-premiums rule (declarations_part), never as titles.
        hits = [h for h in hits if h.kind not in (*_TITLE_KINDS, "mention")]
    return sorted(hits, key=lambda h: h.start)


def page_evidence(page: int, text: str, signals: dict | None = None) -> list[Evidence]:
    """Every clue one page prints, one :class:`Evidence` per line it points to, in reading order.

    ``quote`` is the page's own text span (verbatim). These are the RAW clues of the page: the
    document-level crediting (a shared clue going to the titled line, ``yields_to``, a section heading
    counting only beside other evidence for its line) happens in :func:`detect_from_text`, which sees
    the whole document. Package clues carry the container line (``commercial_package``) or the
    businessowners parts, with a ``package:`` signal.
    """
    comp = _compiled_of(signals)
    return [Evidence(line, h.page, h.quote, h.signal, h.weight)
            for h in _page_hits(page, text, comp) for line in h.lines]


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------


@dataclass
class _Assessment:
    scores: dict[str, float]
    evidence: dict[str, list[Evidence]]
    strong: set[str]
    package_seen: bool
    package: bool
    parts: list[str]
    ranked: list[str]                     # non-container lines, strongest first
    container_listed: list[str]
    sure: bool
    notes: list[str]


def _credit(hits: list[_Hit], comp: _Compiled) -> list[tuple[str, _Hit, str]]:
    """Which line each clue counts for, in the document's context: ``(line, hit, signal)``."""
    support = {line for h in hits if h.kind != "section_title" for line in h.lines}
    live = [h for h in hits if h.lines and (h.kind != "section_title" or h.lines[0] in support)]
    titled = {line for h in live if h.kind in STRONG_KINDS for line in h.lines}
    specific = {line for h in live if h.kind in SPECIFIC_KINDS for line in h.lines}
    # A line may take another's clues when it prints its own title - or when a package clue names it as a
    # part (a policy calling itself a businessowners policy: its liability clues are bopgl's, not gl's).
    targets_ok = specific | {line for h in live if h.kind == "package" for line in h.lines
                             if line not in comp.containers}
    business = any(h.kind == "insured" for h in hits)
    credited: list[tuple[str, _Hit, str]] = []
    for h in live:
        lines = h.lines
        if len(lines) > 1:
            named = tuple(line for line in lines if line in titled)
            if named:
                lines = named
            elif business and h.kind == "indirect":
                # A business named insured: an indirect clue shared by commercial and personal lines
                # (construction class, VIN ...) is the commercial line's (spec section 1: "business vs
                # individual named insured decides which").
                lines = tuple(line for line in lines if line not in comp.personal_lines) or lines
        for line in lines:
            targets = ()
            if h.kind in YIELDABLE_KINDS and line not in specific:
                targets = tuple(t for t in comp.yields.get(line, ()) if t in targets_ok)
            if targets:
                credited += [(t, h, f"{h.signal} (from {line})") for t in targets]
            else:
                credited.append((line, h, h.signal))
    return credited


def _score(weights: list[float]) -> float:
    remaining = 1.0
    for w in weights:
        remaining *= 1.0 - w
    return 1.0 - remaining


def _assess(hits: list[_Hit], comp: _Compiled) -> _Assessment:
    notes: list[str] = []
    clues: dict[str, dict[str, float]] = {}
    evidence: dict[str, list[Evidence]] = {}
    strong: set[str] = set()
    for line, h, signal in _credit(hits, comp):
        best = clues.setdefault(line, {})
        best[h.key] = max(best.get(h.key, 0.0), h.weight)
        evidence.setdefault(line, []).append(Evidence(line, h.page, h.quote, signal, h.weight))
        if h.kind in STRONG_KINDS and line not in comp.containers:
            strong.add(line)
    scores = {line: _score(list(k.values())) for line, k in clues.items()}
    ranked = sorted((ln for ln in scores if ln not in comp.containers), key=lambda ln: (-scores[ln], ln))
    package_seen = any(h.kind == "package" for h in hits)

    def unit(line: str) -> str:
        group = comp.group_of.get(line)
        return f"group{group}" if group is not None and not comp.group_packages[group] else line

    sure_lines = [ln for ln in ranked if scores[ln] >= comp.sure]
    package = len({unit(ln) for ln in strong}) >= 2 or (package_seen and len({unit(ln) for ln in sure_lines}) >= 2)
    parts: list[str] = []
    if package:
        chosen = strong | (set(sure_lines) if package_seen else set())
        parts = [ln for ln in ranked if ln in chosen]
        for ln in ranked:
            if ln not in chosen:
                notes.append(f"{ln} ({scores[ln]:.2f}) found but not as a part: no title or declarations "
                             f"entry prints it")
        by_unit: dict[str, list[str]] = {}
        for ln in parts:
            by_unit.setdefault(unit(ln), []).append(ln)
        for same in by_unit.values():
            if len(same) > 1:
                notes.append(f"{' and '.join(same)} both print a part, but cannot both be parts of one "
                             f"policy: a person decides which")
    container_listed = [c for c in sorted(comp.containers) if scores.get(c, 0.0) >= comp.uncertain and not package]

    sure = False
    if not package and ranked:
        top = ranked[0]
        top_score = scores[top]
        sure = top_score >= comp.sure
        if not sure:
            notes.append(f"best line {top} at {top_score:.2f} is below sure ({comp.sure})")
        group = comp.group_of.get(top)
        tied = [other for other in ranked[1:] if scores[other] == top_score]
        if tied:
            # A tie is never broken by name: no line, a note (and the findings lead with no one of them).
            sure = False
            notes.append(f"{', '.join([top, *tied])} tie at {top_score:.2f}: not sure - no line is chosen by name")
        for other in ranked[1:]:
            gap = top_score - scores[other]
            if group is not None and comp.group_of.get(other) == group and gap < comp.confusable_margin:
                sure = False
                notes.append(f"{top} ({top_score:.2f}) and {other} ({scores[other]:.2f}) are a confusable "
                             f"pair and close: not sure - the model detector or a person decides")
            elif gap < comp.margin:
                sure = False
                notes.append(f"{top} ({top_score:.2f}) leads {other} ({scores[other]:.2f}) by less than "
                             f"the margin ({comp.margin}): not sure")
        if container_listed:
            sure = False
            notes.append(f"the policy names itself a package ({', '.join(container_listed)}) but fewer than "
                         f"two parts were found: not sure")
        if all(e.signal.startswith("indirect:") for e in evidence[top]):
            notes.append(f"{top} rests on indirect clues only (no title, no form number)")
    if package_seen and not package:
        first = next(h for h in hits if h.kind == "package")
        notes.append(f"package clue {first.quote!r} on page {first.page}, but fewer than two parts were found")
    return _Assessment(scores, evidence, strong, package_seen, package, parts, ranked, container_listed,
                       sure, notes)


def _finding(line: str, a: _Assessment) -> LineFinding:
    ev = tuple(a.evidence.get(line, ()))
    return LineFinding(line=line, score=round(a.scores.get(line, 0.0), 6), evidence=ev,
                       pages=tuple(sorted({e.page for e in ev})))


def detect_from_text(page_texts: Mapping[int, str], *, signals: dict | None = None,
                     stop_when_sure: bool = True, max_pages: int | None = None) -> DetectorResult:
    """The document's line(s) from its page text, read page by page from the first.

    Stops after the page on which one line became sure, unless a package clue has been seen (a
    package signal, or two lines printing their parts): then every page is read, because the
    package map needs each part's pages. ``max_pages`` (tests, emergencies) caps the pages read.

    ``findings`` strongest first; for a package only its parts, each with the pages that print it.
    ``line`` is the single answer when sure and not a package, else None. ``confidence`` is the top
    part line's score. ``notes`` say why the detector is not sure, and anything ambiguous.
    """
    if not isinstance(page_texts, Mapping):
        raise TypeError(f"page_texts must map page number -> text, got {type(page_texts).__name__}")
    if max_pages is not None and (isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1):
        raise ValueError(f"max_pages must be a positive int or None, got {max_pages!r}")
    comp = _compiled_of(signals)
    pages = sorted(page_texts)
    to_read = pages if max_pages is None else pages[:max_pages]
    hits: list[_Hit] = []
    read: list[int] = []
    package_seen = False
    for page in to_read:
        new = _page_hits(page, page_texts[page], comp)
        read.append(page)
        hits += new
        package_seen = package_seen or any(h.kind == "package" for h in new)
        if stop_when_sure and new and not package_seen:
            a = _assess(hits, comp)
            if a.sure and not a.package and not a.package_seen:
                break
    a = _assess(hits, comp)
    notes = list(a.notes)
    reported: set[str] = set()
    for h in hits:
        if h.kind == "ignored":
            prefix = h.signal.split(":", 1)[1]
            reason, note = comp.ignored[prefix]
            if note and prefix not in reported:
                reported.add(prefix)
                notes.append(f"{prefix} forms printed ({h.quote!r}, page {h.page}): {reason}")
    if not a.ranked and not a.container_listed:
        notes.append(f"no line evidence in the {len(read)} page(s) read")
    if len(to_read) < len(pages) and len(read) == len(to_read) and not a.sure:
        notes.append(f"read only the first {len(to_read)} of {len(pages)} pages (max_pages)")

    if a.package:
        findings = tuple(_finding(ln, a) for ln in a.parts)
    else:
        lines = sorted([*a.ranked, *a.container_listed], key=lambda ln: (-a.scores[ln], ln))
        findings = tuple(_finding(ln, a) for ln in lines)
    top = a.parts[0] if a.package else (a.ranked[0] if a.ranked else None)
    return DetectorResult(
        source="text",
        findings=findings,
        pages_read=tuple(read),
        package=a.package,
        line=a.ranked[0] if (a.sure and not a.package and a.ranked) else None,
        confidence=round(a.scores[top], 6) if top else 0.0,
        reasoning="",
        notes=tuple(dict.fromkeys(notes)),
    )
