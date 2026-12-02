"""MinerU 4.1+'s Tasks API (adapters.mineru_api, protocol "4.1"), against a fake local server built from the
docs' description and their tasks-curl.sh example: a JSON POST naming the file, a PUT of its bytes to the upload
URL the answer gives, polling the file's status, and a ZIP from its result_url holding structured_content.json."""

from __future__ import annotations

import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from adapters import mineru_api
from adapters.mineru_api import MinerUApiError, ocr_via_api, protocol_for

STRUCTURED = {"pages": [
    {"page_idx": 0, "blocks": [{"type": "doc_title", "level": 1, "content": "Common Policy Declarations"},
                               {"type": "text", "content": "Policy Number CPP 1234567"}]},
    {"page_idx": 1, "blocks": [{"type": "table", "content": "| Form | Edition |\n| --- | --- |\n| IL 00 17 | 11 98 |"}]},
], "metadata": {}, "extensions": {}, "is_full_document": True}


def _zip(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return out.getvalue()


class _Fake:
    """One fake server's state: what it was sent and what it answers."""

    def __init__(self, *, result: bytes | None = None, final: str = "completed", result_host: str | None = None):
        self.created: list[dict] = []
        self.uploaded: list[bytes] = []
        self.auth: dict[str, str | None] = {}
        self.upload_headers: dict[str, str] = {}
        self.polls = 0
        self.final = final
        self.result = result if result is not None else _zip({
            "a/markdown.md": b"# whole document", "a/structured_content.json": json.dumps(STRUCTURED).encode()})
        self.result_host = result_host

    def handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, body: bytes, status=200, kind="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.created.append(body)
                fake.auth["create"] = self.headers.get("Authorization")
                self._send(json.dumps({"task_id": "t-1", "status": "waiting-file", "files": [{
                    "file_id": "f-1", "file_name": body["files"][0]["file_name"], "status": "waiting-file",
                    "upload": {"url": "/v1/tasks/t-1/files/f-1/upload", "headers": {"Content-Type": "application/pdf",
                                                                                     "X-Upload-Token": "u-9"},
                               "expires_at": "2026-12-01T00:00:00Z"}}]}).encode(), status=202)

            def do_PUT(self):  # noqa: N802
                fake.uploaded.append(self.rfile.read(int(self.headers["Content-Length"])))
                fake.auth["upload"] = self.headers.get("Authorization")
                fake.upload_headers = {"type": self.headers.get("Content-Type"),
                                       "token": self.headers.get("X-Upload-Token")}
                self._send(b"{}")

            def do_GET(self):  # noqa: N802
                if self.path.startswith("/v1/files/"):
                    fake.auth["result"] = self.headers.get("Authorization")
                    self._send(fake.result, kind="application/zip")
                    return
                fake.polls += 1
                status = "running" if fake.polls < 2 else fake.final
                file = {"file_id": "f-1", "status": status,
                        "parse": {"tier": "standard", "duration_ms": 4200, "parser_version": "4.2.3"}}
                if status == "completed":
                    host = fake.result_host or f"http://{self.headers['Host']}"
                    file["result_url"] = f"{host}/v1/files/f-1/content"
                body = {"task_id": "t-1", "status": status, "files": [file]}
                if status == "failed":
                    body["error"] = {"code": "parse_failed", "message": "the PDF has no pages", "param": None}
                self._send(json.dumps(body).encode())

        return Handler


@pytest.fixture
def serve():
    servers = []

    def start(fake: _Fake) -> str:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in servers:
        httpd.shutdown()


def test_the_version_names_the_api():
    assert protocol_for("4.0.12") == "4.0"
    assert protocol_for("4.1.0") == "4.1"
    assert protocol_for("4.2.3") == "4.1"
    assert protocol_for("5.0") == "4.1"
    with pytest.raises(MinerUApiError, match="not a version number"):
        protocol_for("latest")


def test_a_pdf_is_read_through_the_41_task_api(serve, tmp_path):
    fake = _Fake()
    url = serve(fake)
    pages, info = ocr_via_api(b"%PDF-1.7 two pages", url, "tok", filename="a.pdf", tier="standard",
                              ocr_mode="ocr", poll_s=0.01, protocol="4.1", result_dir=tmp_path)
    # The task names the file and its size; the bytes go up separately, with the upload's own headers.
    assert fake.created == [{"files": [{"file_name": "a.pdf", "bytes": 18}], "tier": "standard", "ocr_mode": "ocr",
                             "output_formats": ["default"]}]
    assert fake.uploaded == [b"%PDF-1.7 two pages"]
    assert fake.upload_headers == {"type": "application/pdf", "token": "u-9"}
    assert fake.auth == {"create": "Bearer tok", "upload": "Bearer tok", "result": "Bearer tok"}
    # Formatted as the 4.0 path formats a page: one string per page, from structured_content.
    assert pages == ["# Common Policy Declarations\n\nPolicy Number CPP 1234567",
                     "| Form | Edition |\n| --- | --- |\n| IL 00 17 | 11 98 |"]
    assert info["version"] == "4.2.3" and info["tier"] == "standard" and info["server_seconds"] == 4.2
    # The answer is kept as it came, to check this reading of it by hand.
    [saved] = list(tmp_path.iterdir())
    assert saved.name == "t-1.zip" and saved.read_bytes() == fake.result


def test_the_pinned_version_picks_the_api(serve, monkeypatch):
    fake = _Fake()
    url = serve(fake)
    monkeypatch.setattr("common.config.served_mineru", lambda: {"version": "4.2.3", "tier": "standard"})
    pages, _info = ocr_via_api(b"%PDF", url, "tok", filename="a.pdf", tier="standard", poll_s=0.01)
    assert len(pages) == 2 and fake.uploaded == [b"%PDF"]


def test_a_result_on_another_host_is_fetched_without_the_token(serve):
    # A signed URL elsewhere (storage) carries its own permission: the server's token stays with the server.
    result_fake = _Fake()
    result_url = serve(result_fake)
    fake = _Fake(result_host=result_url.replace("127.0.0.1", "localhost"))
    url = serve(fake)
    ocr_via_api(b"%PDF", url, "tok", filename="a.pdf", poll_s=0.01, protocol="4.1")
    assert fake.auth["create"] == "Bearer tok" and result_fake.auth["result"] is None


def test_a_failed_file_names_the_servers_reason(serve):
    url = serve(_Fake(final="failed"))
    with pytest.raises(MinerUApiError, match="task t-1 failed: the PDF has no pages"):
        ocr_via_api(b"%PDF", url, "tok", filename="a.pdf", poll_s=0.01, protocol="4.1")


def test_a_result_without_structured_content_is_refused(serve):
    url = serve(_Fake(result=_zip({"a/markdown.md": b"# whole"})))
    with pytest.raises(MinerUApiError, match="holds no structured_content.json"):
        ocr_via_api(b"%PDF", url, "tok", filename="a.pdf", poll_s=0.01, protocol="4.1")


def test_a_page_the_result_leaves_out_is_refused(serve):
    one_page = {"pages": STRUCTURED["pages"][:1]}
    url = serve(_Fake(result=_zip({"structured_content.json": json.dumps(one_page).encode()})))
    with pytest.raises(MinerUApiError, match="returned no page 2"):
        mineru_api._ocr_task(b"%PDF", url, "tok", filename="a.pdf", tier="standard", ocr_mode="auto",
                             poll_s=0.01, timeout_s=10, page_count=2, protocol="4.1")


def test_an_unknown_api_is_refused():
    with pytest.raises(MinerUApiError, match="unknown MinerU Tasks API"):
        ocr_via_api(b"%PDF", "http://127.0.0.1:9", "tok", protocol="4.5")


def test_the_shipped_pin_is_minerU_4_2_3_standard_and_speaks_the_41_api():
    """Decision 2026-12-02: MinerU 4.2.3, tier standard, everywhere (training and production)."""
    from common.config import served_mineru

    assert served_mineru() == {"version": "4.2.3", "tier": "standard"}
    assert protocol_for(served_mineru()["version"]) == "4.1"
