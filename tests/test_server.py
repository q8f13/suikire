"""Tests for the FastAPI reader server and HTML template."""

from pathlib import Path

from fastapi.testclient import TestClient

import comic_panel.server as server
from comic_panel.types import PageResult, Panel


def test_health_endpoint():
    client = TestClient(server.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_reader_renders_pages_and_rtl(monkeypatch):
    pages = [
        PageResult(
            filename="page_01.jpg",
            size=[800, 1200],
            panels=[Panel(10, 20, 300, 400, conf=0.9)],
        )
    ]
    monkeypatch.setattr(server, "pages_data", pages)
    monkeypatch.setattr(server, "rtl_mode", True)

    client = TestClient(server.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "page_01.jpg" in resp.text
    # Reader container must stay LTR so Kumiko's left/position() math stays accurate
    assert "dir='rtl'" not in resp.text
    assert "direction: rtl" not in resp.text
    assert "numbering:" not in resp.text


def test_serve_image_success_and_errors(tmp_path: Path, monkeypatch):
    img_file = tmp_path / "001.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xd9")

    monkeypatch.setattr(server, "extraction_dir", tmp_path)
    client = TestClient(server.app)

    ok = client.get("/images/001.jpg")
    assert ok.status_code == 200
    assert ok.content == b"\xff\xd8\xff\xd9"

    missing = client.get("/images/missing.jpg")
    assert missing.status_code == 404

    traversal = client.get("/images/..secret.jpg")
    assert traversal.status_code == 400


def test_serve_image_without_extraction_dir(monkeypatch):
    monkeypatch.setattr(server, "extraction_dir", None)
    client = TestClient(server.app)
    resp = client.get("/images/001.jpg")
    assert resp.status_code == 500
