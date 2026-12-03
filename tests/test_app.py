import io

import pytest
from conftest import SAMPLE_PDF

import app as webapp


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(webapp, "HAS_ML_PIPELINE", False)
    monkeypatch.setattr(webapp.tempfile, "tempdir", str(tmp_path))
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def test_index_renders(client):
    assert b"Persona-Driven Document Intelligence" in client.get("/").data


def test_requires_persona_and_job(client):
    assert client.post("/api/analyze", data={"persona": "", "job": "x"}).status_code == 400


def test_sample_pdf_fallback_ranks_relevant_section(client):
    resp = client.post("/api/analyze", data={
        "persona": "Financial Risk Analyst",
        "job": "Evaluate credit facility terms, debt maturities and covenants",
    })
    data = resp.get_json()
    assert resp.status_code == 200, data
    assert data["metadata"]["input_documents"] == [SAMPLE_PDF.name]
    assert data["extracted_sections"][0]["importance_rank"] == 1
    assert data["subsection_analysis"]


def test_upload_filename_cannot_escape_temp_dir(client, tmp_path):
    payload = SAMPLE_PDF.read_bytes()
    resp = client.post(
        "/api/analyze",
        data={"persona": "Analyst", "job": "debt", "pdfs": (io.BytesIO(payload), "../../evil.pdf")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.get_json()["metadata"]["input_documents"] == ["evil.pdf"]
    assert not (tmp_path.parent / "evil.pdf").exists()
    assert not (tmp_path.parent.parent / "evil.pdf").exists()


def test_fallback_excerpt_is_a_paragraph_not_a_heading(client):
    data = client.post("/api/analyze", data={"persona": "Analyst", "job": "debt maturities and credit"}).get_json()
    top = data["extracted_sections"][0]
    assert top["section_title"] == "3. Credit Facility and Debt Maturities"
    assert len(data["subsection_analysis"][0]["refined_text"]) > 40


def test_non_pdf_upload_is_rejected_not_silently_replaced_by_sample(client):
    resp = client.post(
        "/api/analyze",
        data={"persona": "Analyst", "job": "debt", "pdfs": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
