"""scripts.compare_ocr: two MinerU servers read the same policies; the answer key's values are looked up in each
one's text of the pages they cite. Here against fake 4.1 servers (tests.test_mineru_tasks_41)."""

from __future__ import annotations

import csv
import json
import threading
import zipfile
from http.server import ThreadingHTTPServer

import pymupdf
import pytest

from scripts import compare_ocr
from tests.test_mineru_tasks_41 import _Fake, _zip

GOLD = {"policy": {
    "policy_number": {"raw": "CPP 1234567", "parsed": "CPP 1234567", "page_ref": [1]},
    "form": {"raw": "IL 00 17 11 98", "parsed": "IL 00 17 11 98", "page_ref": [2]},
    "short": {"raw": "Y", "parsed": True, "page_ref": [1]},
    "unpaged": {"raw": "Somewhere Else LLC", "parsed": "Somewhere Else LLC", "page_ref": []},
}}


def _structured(first: str, second: str) -> bytes:
    content = {"pages": [{"page_idx": 0, "blocks": [{"type": "text", "content": first}]},
                         {"page_idx": 1, "blocks": [{"type": "text", "content": second}]}]}
    return _zip({"structured_content.json": json.dumps(content).encode()})


def _pdf(path):
    with pymupdf.open() as doc:
        for text in ("Policy Number CPP 1234567", "IL 00 17 11 98 Common Policy Conditions"):
            doc.new_page().insert_text((72, 72), text)
        doc.save(path)


@pytest.fixture
def servers():
    started = []

    def start(fake):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in started:
        httpd.shutdown()


def test_values_are_looked_up_on_the_pages_they_cite():
    checkable, exact, kept, values = compare_ocr.check_values(
        GOLD, ["Policy Number CPP 1234567", "IL 00 17 11 98 Common Policy Conditions"])
    # The one-letter value and the one citing no page are not checked, as the audit does not check them.
    assert (checkable, exact, kept) == (2, 2, 2)
    # Misread on its page ("I" for "1", a common scan misread): not there exactly, but the printed check forgives it.
    checkable, exact, kept, _ = compare_ocr.check_values(GOLD, ["Policy Number CPP I234567", "nothing here"])
    assert (checkable, exact, kept) == (2, 0, 1)


def test_a_reader_spec_names_its_server(tmp_path):
    token = tmp_path / "token.txt"
    token.write_text("secret\n")
    reader = compare_ocr.parse_reader(f"name=new,url=http://h:1/,version=4.2.3,tier=standard,gpu=1,token_file={token}")
    assert (reader.name, reader.url, reader.version, reader.tier, reader.token, reader.gpu) == (
        "new", "http://h:1", "4.2.3", "standard", "secret", 1)
    with pytest.raises(Exception, match="needs version, tier"):
        compare_ocr.parse_reader("name=x,url=http://h:1")


def test_two_servers_are_compared_on_the_same_policies(servers, tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    _pdf(folder / "policy_a.pdf")
    (folder / "policy_a.gold.json").write_text(json.dumps(GOLD))
    _pdf(folder / "nogold.pdf")
    good = servers(_Fake(result=_structured("Policy Number CPP 1234567", "IL 00 17 11 98 Common Policy Conditions")))
    poor = servers(_Fake(result=_structured("Policy Number CPP 1234567", "garbled")))
    out = tmp_path / "out"
    code = compare_ocr.main(["--set", str(folder), "--out", str(out),
                             "--reader", f"name=good,url={good},version=4.2.3,tier=standard",
                             "--reader", f"name=poor,url={poor},version=4.2.3,tier=standard"])
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["good"]["found_exact"] == 1.0 and summary["poor"]["found_exact"] == 0.5
    assert summary["good"]["pages"] == 4 and summary["good"]["reported"] == ["4.2.3 / standard"]
    # Every page as each server read it, and the one value only one of them finds, for a look by eye.
    assert (out / "poor" / "policy_a" / "page_002.md").read_text() == "garbled"
    with open(out / "differences.csv", encoding="utf-8") as handle:
        [row] = list(csv.DictReader(handle))
    assert row["field"] == "policy.form" and row["good_kept"] == "True" and row["poor_kept"] == "False"
    # The first document's answer is kept as it came, from each server.
    assert zipfile.is_zipfile(next((out / "good" / "raw").iterdir()))


def test_a_server_that_fails_a_document_is_a_row_not_the_end(servers, tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    _pdf(folder / "policy_a.pdf")
    broken = servers(_Fake(final="failed"))
    code = compare_ocr.main(["--set", str(folder), "--out", str(tmp_path / "out"),
                             "--reader", f"name=broken,url={broken},version=4.2.3,tier=standard"])
    assert code == 1
    with open(tmp_path / "out" / "documents.csv", encoding="utf-8") as handle:
        [row] = list(csv.DictReader(handle))
    assert "the PDF has no pages" in row["error"]
