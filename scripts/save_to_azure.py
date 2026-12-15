"""Save what a run produced to Azure - the one write to Azure a run makes.

Decision 2026-12-13 (user): the stages of a run pass their data on the
machine's own disk (``FIDEON_STORAGE=local``, ``artifact_registry.blob_client.LocalBackend``);
Azure is used only to pull source data the first time and, at the end, to save
the trained adapter and its records. This is that save.

    # keys of the local store, e.g. the run's selection report and the packaged adapter
    python -m scripts.save_to_azure --prefix eval-reports/v4/ --prefix adapters/scope/policy/v4/
    # a folder on disk, e.g. the checkpoint selection chose
    python -m scripts.save_to_azure --dir /workspace/staging/adapters/scope/policy/v4/<run>/checkpoint-300 \
        --to adapters/scope/policy/v4/checkpoint-300
    # a whole version: its adapter, reports, run record and release (scripts/full_cycle.sh runs this)
    python -m scripts.save_to_azure --version v5
    # before a long run: could that save be made at its end? Writes one small probe, nothing else
    python -m scripts.save_to_azure --version v5 --check --needs-hours 120
    # what would be sent, sending nothing
    python -m scripts.save_to_azure --prefix eval-reports/v4/ --dry-run

Azure is named here, never taken from ``FIDEON_STORAGE``: the run's own store
is local, the target is Azure, as ``.env`` logs in to it (``AZURE_STORAGE_*``).
A blob already holding the same bytes (by MD5) is left alone, so a second save
sends only what changed. The SAS token is checked first: one that cannot write,
or has run out, is refused before anything is sent.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from artifact_registry import paths
from artifact_registry.blob_client import (
    BlobClient,
    BlobError,
    LocalBackend,
    azure_from_environment,
    local_store_root,
)


def _under(store: BlobClient, prefix: str) -> list[str]:
    """The store's keys under ``prefix``. A listing is by text, its last slash dropped - ``eval-reports/v5/`` lists
    v50's reports too - so a prefix that ends in one keeps that folder's keys only."""
    return [key for key in store.list(prefix) if not prefix.endswith("/") or key.startswith(prefix)]


def _keys(store: BlobClient, prefixes: list[str]) -> list[str]:
    keys: list[str] = []
    for prefix in prefixes:
        found = _under(store, prefix)
        if not found:
            raise BlobError(f"the local store ({store._backend.root}) holds nothing under {prefix!r}")
        keys += found
    return sorted(set(keys))


def save_prefixes(store: BlobClient, azure: BlobClient, prefixes: list[str], *, dry_run: bool = False) -> tuple[int, int]:
    """Copy every store key under ``prefixes`` to the same key on Azure. Returns (sent, already there)."""
    sent = same = 0
    for key in _keys(store, prefixes):
        data = store.read_bytes(key)
        if azure.md5(key) == store.md5(key):
            same += 1
            continue
        if not dry_run:
            azure.write_bytes(key, data)
        sent += 1
        print(f"{'would send' if dry_run else 'sent'} {key} ({len(data):,} bytes)", flush=True)
    return sent, same


def save_dir(azure: BlobClient, local_dir: Path, prefix: str, *, dry_run: bool = False) -> int:
    """Upload a folder under ``prefix`` on Azure, skipping files Azure already holds. Returns files sent."""
    if not local_dir.is_dir():
        raise BlobError(f"not a folder: {local_dir}")
    if dry_run:
        files = sorted(p for p in local_dir.rglob("*") if p.is_file())
        for path in files:
            print(f"would send {prefix.rstrip('/')}/{path.relative_to(local_dir).as_posix()}", flush=True)
        return len(files)
    return azure.upload_dir(local_dir, prefix, skip_identical=True)


#: Written by :func:`version_problems` to prove the login can write. Overwritten each time: the login cannot delete.
PROBE_KEY = "save-checks/probe.txt"


def _weights_key(version: str) -> str:
    from common.adapter import ADAPTER

    return f"{paths.scoped_adapter_dir(ADAPTER.name, version)}/adapter_model.safetensors"


def version_prefixes(store: BlobClient, version: str, tenant_id: str | None = None) -> list[str]:
    """Every prefix of the local store that is ``version``'s own: its adapter, eval reports, run record, run
    artifacts and release. The corpus and the frozen eval set are not the model's and are not among them.

    Refused when the adapter's weights are not in the store: a save that sent the records and not the model
    would read as a model saved.
    """
    from artifact_registry.transfer import ADAPTER_FILES
    from common.adapter import ADAPTER

    adapter = paths.scoped_adapter_dir(ADAPTER.name, version)
    if missing := [name for name in ADAPTER_FILES if not store.exists(f"{adapter}/{name}")]:
        raise BlobError(f"the trained adapter of {version} is not in the local store: {adapter}/ holds no "
                        f"{', '.join(missing)}. Nothing was sent.")
    run_id = ADAPTER.run_id(version)
    records = [f"eval-reports/{version}", paths.run_artifact_dir(run_id, tenant_id),
               paths.run_manifest(run_id, "unified").rsplit("/", 1)[0],
               paths.run_manifest(run_id, "scoped", scope=ADAPTER.name).rsplit("/", 1)[0],
               paths.release_dir(version, tenant_id)]
    return [f"{adapter}/", *(f"{p}/" for p in dict.fromkeys(records) if _under(store, f"{p}/"))]


def another_model_there(store: BlobClient, azure: BlobClient, version: str) -> str | None:
    """Why ``version`` must not be saved: Azure already holds other weights under that name. A run on a machine
    with a new local store counts its versions from that store, so it can take a name an earlier cycle used."""
    key = _weights_key(version)
    if not azure.exists(key) or (store.exists(key) and azure.md5(key) == store.md5(key)):
        return None
    return (f"Azure already holds another model as {version} ({key}). Saving would overwrite it: run under a "
            "version name no earlier cycle used")


def version_problems(store: BlobClient, azure: BlobClient, version: str, environ: Mapping[str, str], *,
                     needs_hours: float = 0.0, now: datetime | None = None) -> list[str]:
    """What would stop ``version`` being saved at the end of a run of ``needs_hours``: asked before it starts."""
    from artifact_registry.sas import sas_expiry, sas_problems

    now = now or datetime.now(UTC)
    problems, _warnings = sas_problems(environ, now)
    expiry = sas_expiry(environ.get("AZURE_STORAGE_SAS_TOKEN"))
    if not problems and expiry and expiry - now < timedelta(hours=needs_hours):
        problems.append(f"the Azure login (AZURE_STORAGE_SAS_TOKEN) ends {expiry:%Y-%m-%d %H:%M} UTC, less than the "
                        f"{needs_hours:g} hours this run may take: the model could not be saved at its end")
    if problems:
        return problems
    try:
        azure.write_bytes(PROBE_KEY, now.isoformat().encode())
        if taken := another_model_there(store, azure, version):
            problems.append(taken)
    except BlobError as exc:
        problems.append(f"Azure cannot be written to: {exc}")
    return problems


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI over the functions above
    parser = argparse.ArgumentParser(description="Save a run's adapter and records to Azure")
    parser.add_argument("--prefix", action="append", default=[],
                        help="a key prefix in the local store to copy to Azure (repeatable)")
    parser.add_argument("--dir", type=Path, help="a local folder to upload (with --to)")
    parser.add_argument("--to", help="the Azure key prefix --dir goes under")
    parser.add_argument("--version", help="save everything of one version: adapter, reports, run record, release")
    parser.add_argument("--tenant", default=None, help="the tenant --version was run for")
    parser.add_argument("--check", action="store_true",
                        help="with --version: say whether it could be saved, before a run starts; saves nothing")
    parser.add_argument("--needs-hours", type=float, default=0.0,
                        help="with --check: refuse a login that ends sooner than this")
    parser.add_argument("--dry-run", action="store_true", help="list what would be sent; send nothing")
    args = parser.parse_args(argv)
    if not args.prefix and not args.dir and not args.version:
        parser.error("name what to save: --version, --prefix and/or --dir with --to")
    if args.check and not args.version:
        parser.error("--check goes with --version")
    if bool(args.dir) != bool(args.to):
        parser.error("--dir and --to go together")
    # On the pod, run detached in tmux: a merged model is ~17 GB, and a closed laptop must not cut it off.
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("scripts.save_to_azure", argv):
        return 0

    from artifact_registry.sas import sas_problems

    refusals, warnings = sas_problems(os.environ)
    for warning in warnings:
        print(f"warning: {warning}", flush=True)
    if refusals and not args.dry_run:
        print("refused: " + "; ".join(refusals) + ". Nothing was sent.", flush=True)
        return 1

    azure = BlobClient(backend=azure_from_environment())
    store = BlobClient(backend=LocalBackend(local_store_root()))
    if args.check:
        problems = version_problems(store, azure, args.version, os.environ, needs_hours=args.needs_hours)
        for problem in problems:
            print(f"cannot be saved: {problem}", flush=True)
        if not problems:
            print(f"{args.version} can be saved to Azure at the end of the run", flush=True)
        return 1 if problems else 0
    try:
        if args.version:
            if taken := another_model_there(store, azure, args.version):
                raise BlobError(f"{taken}. Nothing was sent.")
            args.prefix = [*args.prefix, *version_prefixes(store, args.version, args.tenant)]
        if args.prefix:
            sent, same = save_prefixes(store, azure, args.prefix, dry_run=args.dry_run)
            print(f"store keys: {sent} {'to send' if args.dry_run else 'sent'}, {same} already on Azure", flush=True)
        if args.dir:
            count = save_dir(azure, args.dir, args.to, dry_run=args.dry_run)
            print(f"folder {args.dir}: {count} file(s) {'to send' if args.dry_run else 'sent'}", flush=True)
    except BlobError as exc:
        print(f"save_to_azure: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
