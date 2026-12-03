# Persona-Driven Document Intelligence

[![CI](https://github.com/pratstick/persona-driven-doc-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/pratstick/persona-driven-doc-intel/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Docker](https://img.shields.io/badge/docker-CPU--only%2C%20offline-informational)

Given a set of PDFs, a **persona** ("Financial Risk Analyst") and a **job-to-be-done** ("evaluate debt maturities and covenants"), this system finds the sections that matter most to that person, ranks them, and pulls out the single most relevant paragraph from each.

Built for **Adobe India Hackathon, Challenge 1B**. It runs fully offline on CPU inside Docker (`--network none`) and also ships a small web UI for interactive use.

**Highlights**

- Two-stage pipeline: a YOLOv11 vision model finds headings, then semantic embeddings rank the sections and paragraphs under them.
- Runs offline on CPU in Docker. The ML libraries load lazily, so the logic is tested in CI without torch or model weights.
- Sections follow the document's headings, not its pages, so they can cross page breaks and several can share a page.
- The web UI uses the full pipeline when the models are present and a BM25 engine when they are not, and labels which one produced each result.

| Ranked sections | JSON output |
| :---: | :---: |
| ![Ranked sections view](docs/screenshots/ranked_sections.png) | ![JSON output view](docs/screenshots/json_payload.png) |

---

## How it works

```mermaid
flowchart LR
    PDF[PDFs] --> R[Render pages<br/>72 dpi]
    R --> Y[YOLOv11s DocLayNet<br/>title + section-header boxes]
    PDF --> T[PyMuPDF<br/>text spans and blocks]
    Y --> H[Heading text + H1-H3 levels<br/>from font size / weight]
    T --> H
    H --> S[Sections = text between<br/>consecutive headings]
    T --> S
    Q[Persona + job] --> E[Static MRL embeddings]
    S --> E
    E --> K[Cosine ranking<br/>top 10 sections]
    K --> P[Paragraph re-ranking<br/>top 5 sections]
    P --> J[Challenge JSON]
```

1. **Layout analysis.** Every page is rendered and passed through a YOLOv11s model fine-tuned on [DocLayNet](https://github.com/DS4SD/DocLayNet) in a single batch. Detected `Section-header` boxes are matched to PyMuPDF text spans to recover the exact heading text. Pages are rendered at 72 dpi so model pixel coordinates line up 1:1 with PDF points.
2. **Heading levels.** Headings are grouped by style (font size rounded to 0.5 pt, bold or not) and the groups are ranked to give H1–H3. Rounding stops tiny rendering differences from creating spurious levels.
3. **Sectioning.** A section is everything from one heading to the next, in reading order. Sections can cross page breaks, several can share a page, and text before the first heading becomes an intro section. Documents without detectable headings fall back to one section per page.
4. **Ranking.** `Persona: … Job: …` is embedded as one query. Each section is embedded as `title + body` with [`static-similarity-mrl-multilingual-v1`](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1), a static-embedding model that runs quickly on CPU. Sections are ranked by cosine similarity.
5. **Refinement.** For the top 5 sections, each paragraph (a PyMuPDF text block) is scored against the same query, and the best one, with bullet characters removed, becomes `refined_text`.

### Design decisions

| Decision | Why |
| :--- | :--- |
| Detect layout with a vision model rather than font heuristics alone | Heading styles vary wildly between documents; DocLayNet covers reports, manuals, papers and forms. Font metrics are still used, but only to *order* the headings the model finds. |
| Static embeddings rather than a transformer encoder | The challenge runs offline on CPU under a time limit. Static embeddings are a lookup plus pooling, so encoding hundreds of sections takes milliseconds. |
| Bound sections by headings, not pages | Ranking whole pages made every heading on a page look identical and cut sections at page breaks. |
| Load the ML libraries lazily | The text-processing logic can be unit-tested in CI without torch or model weights. |
| BM25 fallback in the web UI | The UI still works without the ML stack: it finds headings from font size and weight, reuses the same sectioning, and ranks with BM25. Each result says which engine produced it. |

---

## Quick start

### Docker (full pipeline, offline)

The model weights are stored with Git LFS. Fetch them before building; the build fails with a clear message if they are missing.

```bash
git lfs install && git lfs pull
docker build --platform linux/amd64 -t persona-doc-intel .
```

Put the challenge input in `input/`:

```
input/
  input.json        # persona, job_to_be_done, documents[]
  PDFs/             # the PDFs listed in input.json
```

```bash
docker run --rm --network none \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  persona-doc-intel
```

The result is written to `output/<challenge_id>_<test_case_name>_output.json` (or `output/challenge1b_output.json` if `challenge_info` is absent).

### Web UI

```bash
pip install -r requirements.txt   # full pipeline (torch, YOLO, embeddings)
# or, for the lightweight BM25 engine only:
pip install flask pymupdf numpy
python app.py                     # http://localhost:5000
```

Set `PORT` to change the port, and `HOST=0.0.0.0` to serve it from inside a container.

Upload PDFs, or press **Run** with no upload to try the bundled sample report. Pick a persona preset or type your own, then view the ranked sections or copy/download the JSON.

### CLI without Docker

```bash
python process_pdfs_1b.py input/input.json output/ [--pdf-dir path/to/pdfs] [--top-k 10]
```

---

## Input and output

<details>
<summary><code>input.json</code></summary>

```json
{
  "challenge_info": {"challenge_id": "round_1b_002", "test_case_name": "travel_planner"},
  "documents": [{"filename": "South of France - Cities.pdf", "title": "Cities"}],
  "persona": {"role": "Travel Planner"},
  "job_to_be_done": {"task": "Plan a 4-day trip for a group of 10 college friends."}
}
```
</details>

```json
{
  "metadata": {
    "input_documents": ["sample_quarterly_report.pdf"],
    "persona": "Financial Risk Analyst",
    "job_to_be_done": "Evaluate credit facility terms and debt maturities",
    "processing_timestamp": "2026-12-03T10:14:00"
  },
  "extracted_sections": [
    {
      "document": "sample_quarterly_report.pdf",
      "page_number": 1,
      "section_title": "3. Credit Facility and Debt Maturities",
      "importance_rank": 1
    }
  ],
  "subsection_analysis": [
    {
      "document": "sample_quarterly_report.pdf",
      "page_number": 1,
      "refined_text": "Senior unsecured notes of $800 million mature in November 2027. ..."
    }
  ]
}
```

`subsection_analysis[i]` refines `extracted_sections[i]` for the top 5 sections.

---

## Project layout

```
process_pdfs_1b.py        pipeline: layout analysis, sectioning, ranking, CLI
app.py                    Flask web UI + BM25 fallback engine (font-based headings)
models/                   YOLOv11s DocLayNet weights, embedding model (Git LFS)
samples/                  demo PDF used by the web UI and tests
scripts/make_sample_pdf.py  regenerates the demo PDF
tests/                    pytest suite (no ML dependencies needed)
Dockerfile                CPU-only, offline image
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests use synthetic PDFs and a deterministic keyword embedder in place of the real models. They cover heading levels, title detection, section boundaries across pages, ranking and refinement, upload sanitisation, and the LFS pointer check. CI runs them on every push.

## Limitations and next steps

- Scanned PDFs without a text layer produce no sections; an OCR pass (e.g. Tesseract via PyMuPDF) would fix that.
- Sections are bounded by position on the page (top to bottom), so in two-column layouts text from the other column can fall into the wrong section. Assigning lines to columns before sectioning would fix that.
- Heading levels come from style ranking within one document, so a document whose largest heading is an H2 will label it H1.
- A query is a single embedding of persona + job; expanding the job into several sub-queries, or adding a cross-encoder re-ranker, would likely improve recall on multi-part tasks.
- There is no labelled evaluation set yet; adding the hackathon's sample collections with expected rankings would allow precision@k tracking.

See [approach_explanation.md](approach_explanation.md) for the short write-up submitted with the challenge.
