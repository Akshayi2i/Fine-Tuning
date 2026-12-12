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
from pathlib import Path

from artifact_registry.blob_client import (
    BlobClient,
    BlobError,
    LocalBackend,
    azure_from_environment,
    local_store_root,
)


def _keys(store: BlobClient, prefixes: list[str]) -> list[str]:
    keys: list[str] = []
    for prefix in prefixes:
        found = store.list(prefix)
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


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI over the functions above
    parser = argparse.ArgumentParser(description="Save a run's adapter and records to Azure")
    parser.add_argument("--prefix", action="append", default=[],
                        help="a key prefix in the local store to copy to Azure (repeatable)")
    parser.add_argument("--dir", type=Path, help="a local folder to upload (with --to)")
    parser.add_argument("--to", help="the Azure key prefix --dir goes under")
    parser.add_argument("--dry-run", action="store_true", help="list what would be sent; send nothing")
    args = parser.parse_args(argv)
    if not args.prefix and not args.dir:
        parser.error("name what to save: --prefix and/or --dir with --to")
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
    try:
        if args.prefix:
            store = BlobClient(backend=LocalBackend(local_store_root()))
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
