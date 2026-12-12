"""Azure Blob access — the only module that imports the Azure SDK.

Everything else reaches storage through here (master §7). Beyond wrapping the
SDK, this module enforces two access rules that the architecture treats as
security properties rather than conventions:

**The raw container is separate.** ``raw-documents/`` is the only layer holding
unredacted PII, so it lives in its own container with tighter RBAC. Reading it
from a training or serving context is *refused*, not merely discouraged — by the
time data reaches ``corpus/`` it has already been through OCR and labeling, so
nothing downstream has a legitimate reason to touch the originals (arch §18a).

**Raw documents are write-once.** Overwriting ``original.pdf`` raises. A
corrected document is ingested as a new ``source_id`` so historical training runs
stay reproducible against the exact bytes they trained on.

The :class:`InMemoryBackend` exists so the entire test suite runs with no Azure
account and no network. It is not a toy: it enforces the same write-once and
container-isolation rules, so a test that passes against it is testing the real
contract.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging as _logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from artifact_registry.paths import requires_raw_container

# The Azure SDK logs every HTTP request and response (headers, request ids) at
# INFO. With the pipeline's INFO logging that buried a run's own progress under
# thousands of lines per upload; its warnings and errors still come through.
_logging.getLogger("azure").setLevel(_logging.WARNING)

log = _logging.getLogger(__name__)


def file_md5(path: str | Path, chunk: int = 8 << 20) -> bytes:
    """A local file's MD5, read in chunks: model shards run to gigabytes."""
    digest = hashlib.md5()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.digest()

#: Contexts permitted to touch ``raw-documents/``. Anything else is refused.
RAW_ALLOWED_CONTEXTS = frozenset({"ingestion", "ocr"})


class BlobError(RuntimeError):
    """Raised on auth failure, a missing container, or an access-rule violation."""


class ImmutableBlobError(BlobError):
    """Raised on an attempt to overwrite a write-once artifact."""


class AccessDeniedError(BlobError):
    """Raised when a context reaches for a layer it has no business reading."""


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class BlobBackend(ABC):
    """Minimal storage surface. Three implementations: Azure, the local disk, and in-memory."""

    @abstractmethod
    def read(self, container: str, key: str) -> bytes: ...

    @abstractmethod
    def write(self, container: str, key: str, data: bytes) -> None: ...

    @abstractmethod
    def exists(self, container: str, key: str) -> bool: ...

    @abstractmethod
    def list(self, container: str, prefix: str) -> Iterator[str]: ...

    @abstractmethod
    def delete(self, container: str, key: str) -> None: ...

    def md5(self, container: str, key: str) -> bytes | None:
        """The blob's recorded MD5, or ``None`` when it is missing or records
        none. A backend that cannot tell says ``None``: then nothing is skipped."""
        return None

    def read_link(self, container: str, key: str, *, expiry_s: int, read_token: str | None = None) -> str:
        """A URL anyone holding it can read the blob by, and nothing else."""
        raise BlobError(f"{type(self).__name__} cannot give a link to a blob")


def read_only_sas(token: str) -> str:
    """``token`` without its leading ``?``, once it is seen to grant reading
    one container or one blob, and nothing else.

    A link carries its token to whoever is sent it - a served model, its logs -
    so a token that may also write, delete or list is refused, not trimmed. So
    is an account SAS (``ss``/``srt``), however read-only: it reads every
    container of the account, ``raw-documents/`` - the unredacted originals -
    included. Only a service SAS for a container (``sr=c``) or a blob
    (``sr=b``) passes. A key given twice is refused too: which of the two
    Azure would honour is not this check's to guess. Keys are compared
    ignoring case.
    """
    from urllib.parse import parse_qsl

    token = token.strip().lstrip("?")
    fields: dict[str, list[str]] = {}
    for key, value in parse_qsl(token, keep_blank_values=True):
        fields.setdefault(key.lower(), []).append(value)
    doubled = sorted(key for key, values in fields.items() if len(values) > 1)
    if doubled:
        raise BlobError(f"a link's SAS token gives {', '.join(doubled)} more than once: refused, since what it "
                        "grants cannot be told. Make a read-only SAS for the container.")
    if "ss" in fields or "srt" in fields:
        raise BlobError(
            "a link's SAS token is an account SAS (it has ss/srt): it reads every container of the storage "
            "account, the raw documents' too, and the link hands it to the model server. Make a read-only "
            "SAS for the main container (sr=c, sp=r)."
        )
    permissions = (fields.get("sp") or [""])[0]
    if permissions != "r":
        raise BlobError(
            f"a link's SAS token must grant read only (sp=r), this one grants sp={permissions or '(none)'}: "
            "the link hands it to the model server. Make a read-only SAS for the container."
        )
    resource = (fields.get("sr") or [""])[0]
    if resource not in ("c", "b"):
        raise BlobError(
            f"a link's SAS token must be for one container (sr=c) or one blob (sr=b), this one is for "
            f"sr={resource or '(none)'}: the link hands it to the model server. Make a read-only SAS for "
            "the main container."
        )
    return token


class InMemoryBackend(BlobBackend):
    """Dict-backed backend for tests. Same rules as the real one."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], bytes] = {}

    def read(self, container: str, key: str) -> bytes:
        try:
            return self._store[(container, key)]
        except KeyError:
            raise BlobError(f"blob not found: {container}/{key}") from None

    def write(self, container: str, key: str, data: bytes) -> None:
        self._store[(container, key)] = data

    def exists(self, container: str, key: str) -> bool:
        return (container, key) in self._store

    def list(self, container: str, prefix: str) -> Iterator[str]:
        prefix = prefix.strip("/")
        for (c, k) in sorted(self._store):
            if c == container and k.startswith(prefix):
                yield k

    def delete(self, container: str, key: str) -> None:
        self._store.pop((container, key), None)

    def md5(self, container: str, key: str) -> bytes | None:
        data = self._store.get((container, key))
        return None if data is None else hashlib.md5(data).digest()

    def read_link(self, container: str, key: str, *, expiry_s: int, read_token: str | None = None) -> str:
        return f"memory://{container}/{key}"


#: Prefix of a file being written by :class:`LocalBackend` (renamed into place when complete):
#: never listed, so a reader never sees half a blob.
_LOCAL_PARTIAL = ".partial-"


class LocalBackend(BlobBackend):
    """The machine's own disk, one folder per container: ``<root>/<container>/<key>``.

    Decision 2026-12-13 (user): the stages of a run pass their data on the
    machine's disk; Azure is touched only to pull source data the first time and
    to save the trained adapter at the end (``scripts/save_to_azure.py``). Every
    stage still goes through :class:`BlobClient`, so nothing above this class
    changes - the keys, the raw-document guard and the write-once rules hold as
    they do on Azure. Switched on by ``FIDEON_STORAGE=local``
    (:func:`storage_from_environment`).

    Same rules as :class:`AzureBackend`: a key is a flat name (``a/b/c.json``),
    a listing is every key starting with the prefix, a write replaces the whole
    blob. A write lands complete or not at all (written aside, then renamed),
    so a crash never leaves half a file under a real key.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, container: str, key: str) -> Path:
        parts = key.strip("/").split("/")
        if not container or "/" in container or container in (".", ".."):
            raise BlobError(f"not a container name: {container!r}")
        if not key.strip("/") or any(part in ("", ".", "..") for part in parts):
            raise BlobError(f"not a blob key: {key!r}")
        return self.root.joinpath(container, *parts)

    def read(self, container: str, key: str) -> bytes:
        try:
            return self._path(container, key).read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise BlobError(f"blob not found: {container}/{key}") from None

    def write(self, container: str, key: str, data: bytes) -> None:
        path = self._path(container, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{_LOCAL_PARTIAL}{os.getpid()}-{threading.get_ident()}-{path.name}")
        try:
            partial.write_bytes(data)
            os.replace(partial, path)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise BlobError(f"failed writing {container}/{key}: {exc}") from exc

    def exists(self, container: str, key: str) -> bool:
        return self._path(container, key).is_file()

    def list(self, container: str, prefix: str) -> Iterator[str]:
        prefix = prefix.strip("/")
        base = self.root / container
        # Walk only the folder the prefix's complete part names: `corpus/t/v1` walks corpus/t/.
        folder = prefix.rsplit("/", 1)[0] if "/" in prefix else ""
        start = base.joinpath(*folder.split("/")) if folder else base
        if not start.is_dir():
            return
        keys = (path.relative_to(base).as_posix() for path in start.rglob("*")
                if path.is_file() and not path.name.startswith(_LOCAL_PARTIAL))
        yield from sorted(key for key in keys if key.startswith(prefix))

    def delete(self, container: str, key: str) -> None:
        self._path(container, key).unlink(missing_ok=True)

    def md5(self, container: str, key: str) -> bytes | None:
        path = self._path(container, key)
        return file_md5(path) if path.is_file() else None


#: Connections kept per host: the default of 10 is below the threads the pipeline reads Blob with,
#: and every surplus connection was discarded with a "Connection pool is full" warning.
POOL_SIZE = 32

#: Seconds a connection may take to open, and a read may wait for the next bytes. Both are the SDK's own
#: defaults made explicit, so a stalled connection fails (and is retried) after a known time, not never.
CONNECTION_TIMEOUT_S = 30
READ_TIMEOUT_S = 120

#: Seconds before the first retry of a failed Azure call; each further retry waits twice as long.
AZURE_RETRY_BACKOFF_S = 2.0


def _pooled_transport():
    """An HTTP transport whose connection pool is large enough for the pipeline's parallel reads.

    The time limits are given to the transport itself: the storage client applies its own
    ``connection_timeout`` / ``read_timeout`` only to a transport it builds (azure-storage-blob
    ``_shared/base_client.py``: ``if not transport: transport = RequestsTransport(**kwargs)``), so a
    supplied one kept azure-core's 300 s defaults (2026-11-12, pod 1703c655187d: test 2's rows-file
    download stalled at 56.6 MB with no data for over 3 minutes and no retry)."""
    import requests
    from azure.core.pipeline.transport import RequestsTransport
    from requests.adapters import HTTPAdapter

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=POOL_SIZE, pool_maxsize=POOL_SIZE)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return RequestsTransport(session=session, session_owner=False,
                             connection_timeout=CONNECTION_TIMEOUT_S, read_timeout=READ_TIMEOUT_S)


class AzureBackend(BlobBackend):
    """Real Azure Blob Storage. Imported lazily so CI needs no Azure SDK."""

    def __init__(
        self, connection_string: str | None = None, *,
        account_url: str | None = None, credential: str | None = None,
        raw_container: str | None = None, raw_credential: str | None = None,
    ) -> None:
        """A connection string (it carries the account key), or an account URL
        with a SAS token as ``credential`` - short-lived and scoped by its
        permissions, so a leaked pod ``.env`` exposes less.

        ``raw_credential`` is a second SAS token, used for ``raw_container``
        alone. The raw container has tighter permissions: a token issued for the
        main container is refused there (403), and the only single token valid
        for both is an account SAS, which hands the raw PDFs to every holder."""
        try:
            from azure.storage.blob import BlobServiceClient
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise BlobError(
                "azure-storage-blob is not installed. Install the [data] extra: "
                'pip install -e ".[data]"'
            ) from exc
        if account_url:
            self._service = BlobServiceClient(account_url=account_url, credential=credential,
                                              transport=_pooled_transport(),
                                              connection_timeout=CONNECTION_TIMEOUT_S, read_timeout=READ_TIMEOUT_S)
        elif connection_string:
            self._service = BlobServiceClient.from_connection_string(
                connection_string, transport=_pooled_transport(),
                connection_timeout=CONNECTION_TIMEOUT_S, read_timeout=READ_TIMEOUT_S)
        else:
            raise BlobError("AzureBackend needs a connection string or an account URL")
        self._raw_container = raw_container
        self._raw_service = None
        if raw_credential:
            if not (account_url and raw_container):
                raise BlobError("a raw-container SAS token needs the account URL and the raw container's name")
            self._raw_service = BlobServiceClient(account_url=account_url, credential=raw_credential,
                                                  transport=_pooled_transport(),
                                                  connection_timeout=CONNECTION_TIMEOUT_S,
                                                  read_timeout=READ_TIMEOUT_S)

    def _service_for(self, container: str):
        """The raw container's own login when it has one; the main login otherwise."""
        if self._raw_service is not None and container == self._raw_container:
            return self._raw_service
        return self._service

    def _client(self, container: str, key: str):
        return self._service_for(container).get_blob_client(container=container, blob=key)

    def read(self, container: str, key: str) -> bytes:
        try:
            return self._client(container, key).download_blob().readall()
        except Exception as exc:
            raise BlobError(f"failed reading {container}/{key}: {exc}") from exc

    def write(self, container: str, key: str, data: bytes) -> None:
        from azure.storage.blob import ContentSettings

        try:
            # The MD5 recorded with the blob: Azure stores one itself only for a
            # single-shot upload, and a multi-gigabyte model shard goes up in
            # blocks - without it a later push could not tell it is already there.
            self._client(container, key).upload_blob(
                io.BytesIO(data), overwrite=True,
                content_settings=ContentSettings(content_md5=bytearray(hashlib.md5(data).digest())),
            )
        except Exception as exc:
            raise BlobError(f"failed writing {container}/{key}: {exc}") from exc

    def md5(self, container: str, key: str) -> bytes | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            recorded = self._client(container, key).get_blob_properties().content_settings.content_md5
        except ResourceNotFoundError:
            return None
        except Exception as exc:
            raise BlobError(f"failed reading the properties of {container}/{key}: {exc}") from exc
        return bytes(recorded) if recorded else None

    def exists(self, container: str, key: str) -> bool:
        try:
            return bool(self._client(container, key).exists())
        except Exception as exc:
            raise BlobError(f"failed checking {container}/{key}: {exc}") from exc

    def list(self, container: str, prefix: str) -> Iterator[str]:
        try:
            container_client = self._service_for(container).get_container_client(container)
            for blob in container_client.list_blobs(name_starts_with=prefix.strip("/")):
                yield blob.name
        except Exception as exc:
            raise BlobError(f"failed listing {container}/{prefix}: {exc}") from exc

    def delete(self, container: str, key: str) -> None:
        try:
            self._client(container, key).delete_blob()
        except Exception as exc:
            raise BlobError(f"failed deleting {container}/{key}: {exc}") from exc

    def read_link(self, container: str, key: str, *, expiry_s: int, read_token: str | None = None) -> str:
        """The blob's URL with a read-only SAS: ``read_token`` when given (already
        checked read-only), else one signed here for this blob alone, which needs
        the account key (a connection-string login). A SAS login cannot sign one."""
        from datetime import UTC, datetime, timedelta

        client = self._client(container, key)
        base = client.url.split("?", 1)[0]               # a SAS login's URL carries its own token
        if read_token:
            return f"{base}?{read_token}"
        account_key = getattr(getattr(self._service_for(container), "credential", None), "account_key", None)
        if not account_key:
            raise BlobError(
                "a link to a blob needs a read-only SAS token (PAGE_LINK_SAS_TOKEN) or a login holding the "
                "account key (AZURE_STORAGE_CONNECTION_STRING): this login is a SAS token, which cannot sign "
                "a narrower one"
            )
        from azure.storage.blob import BlobSasPermissions, generate_blob_sas

        now = datetime.now(UTC)
        sas = generate_blob_sas(
            account_name=client.account_name, container_name=container, blob_name=key,
            account_key=account_key, permission=BlobSasPermissions(read=True),
            start=now - timedelta(minutes=5), expiry=now + timedelta(seconds=expiry_s),
        )
        return f"{base}?{sas}"


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

class BlobClient:
    """Typed access to the two containers, with the access rules enforced.

    Args:
        backend: storage backend; defaults to Azure from the environment.
        container: the main container.
        raw_container: the separately-permissioned container for
            ``raw-documents/``. Defaults to ``container`` only when unset, which
            is a valid single-container deployment but loses the RBAC split.
            Logged in to with ``AZURE_RAW_SAS_TOKEN`` when that is set
            (:func:`azure_from_environment`).
        context: what is doing the reading — ``ingestion`` and ``ocr`` may reach
            ``raw-documents/``; everything else is refused.
        max_retries: transient-failure retries, with exponential backoff from ``retry_backoff_s``
            (2 s on a real store, 0.1 s on the in-memory one).
    """

    def __init__(
        self,
        backend: BlobBackend | None = None,
        container: str | None = None,
        raw_container: str | None = None,
        context: str = "general",
        max_retries: int = 3,
        retry_backoff_s: float | None = None,
    ) -> None:
        self.container = container or os.environ.get("AZURE_BLOB_CONTAINER") or "insurance-extraction"
        self.raw_container = raw_container or os.environ.get("AZURE_RAW_CONTAINER") or self.container
        self.context = context
        self.max_retries = max_retries
        # A real store needs seconds between tries (a network that dropped is not back in 0.1 s); the
        # in-memory test store has no network to wait for.
        if backend is not None:
            self._backend = backend
        else:
            # The raw container named only when it is a separate one: its own
            # token (AZURE_RAW_SAS_TOKEN) has nothing to apply to otherwise.
            self._backend = storage_from_environment(
                self.raw_container if self.raw_container != self.container else None
            )
        self.retry_backoff_s = retry_backoff_s if retry_backoff_s is not None else (
            0.1 if isinstance(self._backend, InMemoryBackend | LocalBackend) else AZURE_RETRY_BACKOFF_S)

    # -- routing and guards -------------------------------------------------

    def _container_for(self, key: str) -> str:
        """Route to the raw container, refusing contexts that may not read it."""
        if requires_raw_container(key):
            if self.context not in RAW_ALLOWED_CONTEXTS:
                raise AccessDeniedError(
                    f"context {self.context!r} may not access {key!r}. raw-documents/ holds "
                    f"unredacted PII and is reachable only from {sorted(RAW_ALLOWED_CONTEXTS)}. "
                    "By the time data reaches corpus/ it has already been through OCR and "
                    "labeling, so training and serving have no reason to read originals (arch §18a)."
                )
            return self.raw_container
        return self.container

    @staticmethod
    def _is_write_once(key: str) -> bool:
        return requires_raw_container(key) and key.endswith("original.pdf")

    def _retry(self, op, *args):
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return op(*args)
            except (ImmutableBlobError, AccessDeniedError):
                raise  # never retry a rule violation
            except BlobError as exc:
                last = exc
                if attempt < self.max_retries - 1:
                    delay = 2**attempt * self.retry_backoff_s
                    log.warning("Blob call failed (%s); try %d of %d again in %.1f s",
                                str(exc)[:200], attempt + 2, self.max_retries, delay)
                    time.sleep(delay)
        assert last is not None  # the loop cannot exit without one
        raise last

    # -- operations ---------------------------------------------------------

    def exists(self, key: str) -> bool:
        return self._backend.exists(self._container_for(key), key)

    def read_bytes(self, key: str) -> bytes:
        return self._retry(self._backend.read, self._container_for(key), key)

    def write_bytes(self, key: str, data: bytes, *, allow_overwrite: bool = True) -> None:
        container = self._container_for(key)
        if self._is_write_once(key) and self._backend.exists(container, key):
            raise ImmutableBlobError(
                f"{key} already exists and raw documents are write-once (arch §18a). "
                "Ingest a corrected document as a NEW source_id — overwriting would make every "
                "historical training run irreproducible against the bytes it actually trained on."
            )
        if not allow_overwrite and self._backend.exists(container, key):
            raise BlobError(f"{key} already exists and allow_overwrite=False")
        self._retry(self._backend.write, container, key, data)

    def read_text(self, key: str) -> str:
        return self.read_bytes(key).decode("utf-8")

    def write_text(self, key: str, text: str, **kwargs: Any) -> None:
        self.write_bytes(key, text.encode("utf-8"), **kwargs)

    def read_json(self, key: str) -> Any:
        return json.loads(self.read_text(key))

    def write_json(self, key: str, obj: Any, **kwargs: Any) -> None:
        self.write_text(key, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False), **kwargs)

    def list(self, prefix: str) -> list[str]:
        return list(self._backend.list(self._container_for(prefix), prefix))

    def delete(self, key: str) -> None:
        if self._is_write_once(key):
            raise ImmutableBlobError(
                f"{key} is write-once. Deleting a raw document is a compliance action (a client "
                "purge request), not a routine operation — it must also cascade to processed/, "
                "golden-labels/ and any corpus entries derived from it (arch §18a)."
            )
        self._retry(self._backend.delete, self._container_for(key), key)

    def read_link(self, key: str, *, expiry_s: int = 3600, read_token: str | None = None) -> str:
        """A read-only URL to ``key`` for someone with no login of ours (a served
        model fetching a page image). Never to the raw container: its blobs
        leave our storage only through ingestion and OCR."""
        if requires_raw_container(key):
            raise AccessDeniedError(f"no link is given to {key!r}: raw documents are never handed out (arch §18a)")
        token = read_only_sas(read_token) if read_token else None
        return self._backend.read_link(self._container_for(key), key, expiry_s=expiry_s, read_token=token)

    # -- file and directory transfer ---------------------------------------

    def upload_file(self, local: str | Path, key: str, **kwargs: Any) -> None:
        self.write_bytes(key, Path(local).read_bytes(), **kwargs)

    def download_file(self, key: str, local: str | Path) -> None:
        path = Path(local)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.read_bytes(key))

    def md5(self, key: str) -> bytes | None:
        """The MD5 recorded with ``key``'s blob (one properties call), or None when it records none."""
        return self._retry(self._backend.md5, self._container_for(key), key)

    def holds(self, local: str | Path, key: str) -> bool:
        """Whether ``key`` already holds exactly the bytes of ``local``: by the
        MD5 recorded with the blob. A blob that records none does not count."""
        # Retried as reads and writes are: one throttled properties call must not
        # fail an 18 GB push.
        recorded = self._retry(self._backend.md5, self._container_for(key), key)
        return recorded is not None and recorded == file_md5(local)

    def upload_dir(
        self, local_dir: str | Path, prefix: str, *, names: Iterable[str] | None = None,
        skip_identical: bool = False, **kwargs: Any,
    ) -> int:
        """Upload a folder under ``prefix``; returns the files written.

        ``names``: only these paths, relative to the folder (each must exist).
        ``skip_identical``: leave a blob that already holds the file's bytes
        (:meth:`holds`) - a re-push of the same model sends nothing.
        """
        root = Path(local_dir)
        if not root.is_dir():
            raise BlobError(f"not a directory: {root}")
        if names is None:
            files = sorted(p for p in root.rglob("*") if p.is_file())
        else:
            files = [root / name for name in names]
            missing = [str(p) for p in files if not p.is_file()]
            if missing:
                raise BlobError(f"cannot upload {missing}: no such file")
        count = skipped = 0
        for path in files:
            key = f"{prefix.rstrip('/')}/{path.relative_to(root).as_posix()}"
            if skip_identical and self.holds(path, key):
                skipped += 1
                continue
            self.write_bytes(key, path.read_bytes(), **kwargs)
            count += 1
        if skipped:
            log.info("%s: %d file(s) already held their bytes, %d written", prefix, skipped, count)
        return count

    def download_dir(self, prefix: str, local_dir: str | Path) -> int:
        root = Path(local_dir)
        prefix = prefix.rstrip("/")
        count = 0
        # The boundary matters: `corpus/default/v1` is a prefix of
        # `corpus/default/v10`, so without it a v1 download also pulled v10 in
        # and wrote it to a mangled path built from the leftover "0".
        boundary = prefix.rstrip("/") + "/"
        for key in self.list(prefix):
            if not key.startswith(boundary):
                continue
            rel = key[len(boundary):].lstrip("/")
            self.download_file(key, root / rel)
            count += 1
        return count


#: ``FIDEON_STORAGE``: where a run's stages keep their data. ``azure`` (the default) or ``local``.
STORAGE_ENV = "FIDEON_STORAGE"
#: ``FIDEON_LOCAL_STORE``: the folder of the local store (default ``<workspace>/store``).
LOCAL_STORE_ENV = "FIDEON_LOCAL_STORE"


def local_store_root(environ: dict[str, str] | None = None) -> Path:
    """The local store's folder: ``FIDEON_LOCAL_STORE``, else ``store/`` on the workspace volume."""
    env = os.environ if environ is None else environ
    explicit = (env.get(LOCAL_STORE_ENV) or "").strip()
    if explicit:
        return Path(explicit)
    return Path((env.get("FIDEON_WORKSPACE") or "").strip() or "/workspace") / "store"


def uses_local_storage(environ: dict[str, str] | None = None) -> bool:
    """Whether the stages keep their data on this machine's disk (``FIDEON_STORAGE=local``)."""
    env = os.environ if environ is None else environ
    mode = (env.get(STORAGE_ENV) or "azure").strip().lower()
    if mode not in ("azure", "local"):
        raise BlobError(f"{STORAGE_ENV}={mode!r}: say azure or local")
    return mode == "local"


def storage_from_environment(raw_container: str | None = None) -> BlobBackend:
    """The backend a :class:`BlobClient` with none given uses.

    ``FIDEON_STORAGE=local``: the machine's disk (:class:`LocalBackend`, under
    :func:`local_store_root`) - decision 2026-12-13, Azure only for the first pull
    of source data and the final save of the adapter (``scripts/save_to_azure.py``,
    which asks for Azure by name). Otherwise Azure, as the environment logs in.
    """
    if uses_local_storage():
        return LocalBackend(local_store_root())
    return azure_from_environment(raw_container)


def azure_from_environment(raw_container: str | None = None) -> AzureBackend:
    """The Azure backend the environment logs in to.

    A SAS token (``AZURE_STORAGE_ACCOUNT_URL`` + ``AZURE_STORAGE_SAS_TOKEN``) when
    set - preferred, because the connection string carries the account key, which
    reaches everything for ever - and the connection string otherwise.

    ``raw_container`` is the separately-permissioned raw container, when it is a
    separate one (``raw-documents/``, ``intake/`` and ``exports/`` live there).
    ``AZURE_RAW_SAS_TOKEN``, when set, is the login for it alone, so the main
    token can be a container SAS that cannot read raw PDFs. When it is not set,
    the one token serves both containers and must be valid for both - which only
    an account SAS is. Neither token is ever logged or put in an error message.
    """
    url = (os.environ.get("AZURE_STORAGE_ACCOUNT_URL") or "").strip()
    sas = (os.environ.get("AZURE_STORAGE_SAS_TOKEN") or "").strip().lstrip("?")
    raw_sas = (os.environ.get("AZURE_RAW_SAS_TOKEN") or "").strip().lstrip("?")
    if url or sas or raw_sas:
        if not (url and sas):
            missing = " and ".join(
                name for name, value in (("AZURE_STORAGE_ACCOUNT_URL", url), ("AZURE_STORAGE_SAS_TOKEN", sas))
                if not value
            )
            raise BlobError(
                f"{missing} {'are' if ' and ' in missing else 'is'} not set: a SAS login needs the "
                "account URL and the token both (AZURE_RAW_SAS_TOKEN only adds the raw container's own "
                "token to one). Half of one is refused rather than falling back to the connection string."
            )
        if raw_sas and not raw_container:
            raise BlobError(
                "AZURE_RAW_SAS_TOKEN is set but there is no separate raw container for it: "
                "AZURE_RAW_CONTAINER is not set, or names the main container. Set it, or leave "
                "AZURE_RAW_SAS_TOKEN empty."
            )
        return AzureBackend(
            account_url=url, credential=sas,
            raw_container=raw_container if raw_sas else None, raw_credential=raw_sas or None,
        )
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not conn:
        raise BlobError(
            "no storage login: set AZURE_STORAGE_ACCOUNT_URL and AZURE_STORAGE_SAS_TOKEN "
            "(preferred), or AZURE_STORAGE_CONNECTION_STRING. For tests, pass InMemoryBackend() "
            "explicitly rather than relying on a live account."
        )
    return AzureBackend(conn)


def for_ingestion(**kwargs: Any) -> BlobClient:
    """A client permitted to write ``raw-documents/``."""
    return BlobClient(context="ingestion", **kwargs)


def for_ocr(**kwargs: Any) -> BlobClient:
    """A client permitted to read ``raw-documents/`` and write ``processed/``."""
    return BlobClient(context="ocr", **kwargs)
