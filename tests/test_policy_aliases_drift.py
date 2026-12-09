"""Guard: ``schemas/aliases/policy.aliases.json`` must not drift from the schemas.

The registry is DERIVED by ``scripts/derive_aliases_from_canonical.py`` from the
per-line schemas (and the original documents, which add document-attested
labels). A 2026-12-09 review found it had silently gone stale — stuck at
``_common`` 1.4.0 while the schemas had moved on — with no test guarding it.

This test catches the **schema-derived** drift WITHOUT needing the document
corpus, so it runs in ordinary CI (the 528 original documents are not on the
laptop). It compares the committed registry against a schema-only rebuild
(``render(None)``) and checks only the parts that do not depend on documents:

* ``schema_versions`` match exactly — the exact drift the review found;
* the set of canonical fields matches;
* every schema-derived alias is present in the committed file, and every
  confusable matches exactly. The committed file is a *superset* on aliases
  because a full (document-mined) build also records attested own-name labels
  like "Expiration Date"; it is exact on confusables, which are hand-written and
  corpus-independent.

SKIPPED until the registry is regenerated on the pod with the document corpus.
To enable (pod session): run

    python -m scripts.derive_aliases_from_canonical --write

then delete the ``pytestmark`` line below, confirm this test passes, and commit.
See ``Documentation/POD_SESSION_CHECKLIST_cycle3.md`` section 6.
"""

from __future__ import annotations

import json

import pytest

import scripts.derive_aliases_from_canonical as derive

pytestmark = pytest.mark.skip(
    reason="Enable after schemas/aliases/policy.aliases.json is regenerated on the "
    "pod with the document corpus; see Documentation/POD_SESSION_CHECKLIST_cycle3.md "
    "section 6."
)


def _fields(registry: dict) -> dict:
    """The per-field entries, dropping the ``$``-prefixed metadata keys."""
    return {k: v for k, v in registry.items() if not k.startswith("$")}


def test_policy_alias_registry_matches_canonical_schemas() -> None:
    committed = json.loads(derive.TARGET.read_text(encoding="utf-8"))
    schema_only = derive.render(None)  # no documents: the schema-derived view

    # 1) The version track must be current — this is the drift the review found.
    assert (
        committed["$source"]["schema_versions"]
        == schema_only["$source"]["schema_versions"]
    ), (
        "policy.aliases.json schema_versions are stale; regenerate with "
        "`python -m scripts.derive_aliases_from_canonical --write` on the pod."
    )

    cf, sf = _fields(committed), _fields(schema_only)

    # 2) Same set of canonical fields (documents never add or drop fields, only
    #    attach labels to existing ones), so at one schema version the two agree.
    assert set(sf) == set(cf), (
        "policy.aliases.json field set differs from the canonical schemas; "
        "regenerate on the pod."
    )

    # 3) Every schema-derived alias present (committed may carry MORE: the
    #    document-attested own-name labels), and confusables exact.
    for name, cell in sf.items():
        missing = set(cell.get("aliases", [])) - set(cf[name].get("aliases", []))
        assert not missing, (
            f"{name}: schema aliases missing from the registry {sorted(missing)}; "
            "regenerate on the pod."
        )
        assert cf[name].get("confusables", []) == cell.get("confusables", []), (
            f"{name}: confusables differ from the generator; regenerate on the pod."
        )
