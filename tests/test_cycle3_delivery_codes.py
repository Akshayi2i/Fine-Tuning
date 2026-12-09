"""The cycle-3 delivery (the 629 set) tags each policy with its own short code.

Every one of the 28 codes must resolve to exactly one canonical line the adapter
can train on, score and serve (:func:`common.lob.adapter_lines`) - otherwise a
policy is mis-routed to the generic fallback schema instead of its own line. The
14 short codes that did not resolve before were added to
:data:`common.lob.DELIVERY_LINE_SPELLINGS`; the rest already resolved (``cgl`` via
``LOB_SCHEMA_ALIASES``, ``cpl`` via fallback_lines.yaml, and the codes that already
equal their canonical line).
"""

from __future__ import annotations

import pytest

from common.lob import adapter_lines, known_lines, lob_lines

#: Every cycle-3 delivery code -> the one canonical line it is read as.
CYCLE3_CODES: dict[str, str] = {
    "LIFE": "life",
    "OTHER": "other",
    "AUTOP": "personal_auto",
    "MHOME": "mobile_homeowners",
    "CPKGE": "commercial_package",
    "CYCLE": "motorcycle",
    "PUMBR": "personal_umbrella",
    "BOAT": "ocean_marine",
    "CPL": "comprehensive_personal_liability",
    "HOME": "homeowners",
    "RECV": "recreational_vehicle",
    "DFIRE": "dwelling_fire",
    "CYBER": "cyber",
    "CUMBR": "umbrella",
    "HEALTH": "health",
    "WORK": "wc",
    "DO": "directors_officers",
    "PL": "pl",
    "AUTOB": "auto",
    "BOPPR": "boppr",
    "PROP": "property",
    "CFIRE": "commercial_fire",
    "INMRC": "inland_marine",
    "CGL": "gl",
    "BOPGL": "bopgl",
    "EO": "professional_eo",
    "FLOOD": "flood",
    "BLDRK": "builders_risk",
}

#: The 14 short codes added for cycle 3 (the rest already resolved). These must
#: read as a line with a schema of its own, not the fallback.
NEW_CODES = {
    "AUTOP", "CYCLE", "PUMBR", "BOAT", "HOME", "RECV", "CUMBR", "WORK", "DO",
    "PROP", "CFIRE", "INMRC", "EO", "BLDRK",
}


@pytest.mark.parametrize("code,line", sorted(CYCLE3_CODES.items()))
def test_every_cycle3_code_reads_as_its_canonical_line(code: str, line: str) -> None:
    # The delivery spells codes upper-case; the pipeline reads them lower-case.
    assert lob_lines(code.lower()) == frozenset({line}), code


@pytest.mark.parametrize("code,line", sorted(CYCLE3_CODES.items()))
def test_every_cycle3_code_is_one_the_adapter_handles(code: str, line: str) -> None:
    # Recognised (not dumped to the generic fallback because it is unknown):
    # either a line with its own schema or a line read against _fallback.json.
    assert line in adapter_lines(), f"{code} -> {line} is not an adapter line"


@pytest.mark.parametrize("code", sorted(NEW_CODES))
def test_the_14_new_codes_route_to_their_own_schema(code: str) -> None:
    assert CYCLE3_CODES[code] in known_lines(), code
