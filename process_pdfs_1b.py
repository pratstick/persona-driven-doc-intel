"""
Persona-driven document intelligence pipeline (Adobe India Hackathon, Challenge 1B).

Stages:
  1. Layout analysis (1A): YOLOv11 DocLayNet finds titles and section headers on
     every page; headers are assigned H1-H3 levels from their font styling.
  2. Sectioning: the text between one heading and the next (across pages) becomes
     a section, split into paragraphs using PyMuPDF text blocks.
  3. Ranking: persona + job are embedded as one query and sections are ranked by
     cosine similarity with a static MRL sentence-embedding model.
  4. Refinement: the paragraphs of the top sections are re-ranked to pick the most
     relevant excerpt.

Heavy ML imports (torch, ultralytics, sentence-transformers) are deferred to the
functions that need them so the text-processing logic can be tested without them.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pymupdf as fitz

BASE_DIR = Path(__file__).resolve().parent
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolov11s-doclaynet.pt"
EMBED_MODEL_DIR = BASE_DIR / "models" / "static-similarity-mrl-multilingual-v1"
EMBED_MODEL_ID = "sentence-transformers/static-similarity-mrl-multilingual-v1"

MAX_HEADING_LEVELS = 3
TITLE_REGION_MAX_Y = 400  # PDF points from the top of page 1
MIN_PARAGRAPH_CHARS = 40
_BULLET_RE = re.compile(r"^\s*[•▪◦‣●*-]\s+")


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def is_lfs_pointer(path: Path) -> bool:
    """True if `path` is a Git LFS pointer stub rather than the real file."""
    try:
        with open(path, "rb") as f:
            return f.read(64).startswith(b"version https://git-lfs")
    except OSError:
        return False


def _usable_file(path: Path) -> bool:
    return path.is_file() and not is_lfs_pointer(path)


def embed_model_available(model_dir: Path = EMBED_MODEL_DIR) -> bool:
    return all(_usable_file(model_dir / f) for f in ("model.safetensors", "modules.json"))


def yolo_model_available(model_path: Path = YOLO_MODEL_PATH) -> bool:
    return _usable_file(model_path)


def ensure_models(download_missing: bool = False) -> None:
    """Verify model weights; optionally download the embedding model.

    Used at Docker build time so a clone without Git LFS fails loudly instead of
    producing an image that breaks at runtime under --network none.
    """
    if not yolo_model_available():
        raise SystemExit(
            f"YOLO weights missing or an un-pulled Git LFS pointer: {YOLO_MODEL_PATH}\n"
            "Run `git lfs pull` before building."
        )
    if embed_model_available():
        return
    if not download_missing:
        raise SystemExit(f"Embedding model missing or incomplete: {EMBED_MODEL_DIR}")
    from sentence_transformers import SentenceTransformer

    print(f"Embedding model not found locally; downloading {EMBED_MODEL_ID} ...")
    shutil.rmtree(EMBED_MODEL_DIR, ignore_errors=True)
    SentenceTransformer(EMBED_MODEL_ID).save(str(EMBED_MODEL_DIR))


def load_yolo_model(model_path: Path | str = YOLO_MODEL_PATH):
    model_path = Path(model_path)
    if not yolo_model_available(model_path):
        raise FileNotFoundError(
            f"YOLO weights not found (or Git LFS pointer): {model_path}. Run `git lfs pull`."
        )
    from ultralytics import YOLO

    return YOLO(str(model_path))


def load_embedding_model(model_dir: Path = EMBED_MODEL_DIR):
    from sentence_transformers import SentenceTransformer

    if embed_model_available(model_dir):
        return SentenceTransformer(str(model_dir))
    print(f"Local embedding model unavailable; loading {EMBED_MODEL_ID} from the hub.")
    return SentenceTransformer(EMBED_MODEL_ID)


def load_models():
    return load_yolo_model(), load_embedding_model()


# --------------------------------------------------------------------------- #
# 1A: layout analysis -> title + outline
# --------------------------------------------------------------------------- #
def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def _text_spans(text_blocks):
    for block in text_blocks:
        if block.get("type") == 0:
            for line in block["lines"]:
                yield from line["spans"]


def _render_page(page):
    """Render at 72 dpi so pixel coordinates equal PDF points (YOLO boxes map 1:1)."""
    from PIL import Image

    pix = page.get_pixmap()
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _headings_from_detections(page, detections, text_blocks):
    """Turn (class_name, box) detections into heading dicts plus an optional page title."""
    headings, page_title = [], ""
    for class_name, (x1, y1, x2, y2) in detections:
        if class_name == "Title" and not page_title:
            page_title = _normalize(page.get_text(clip=(x1, y1, x2, y2)))
        elif class_name == "Section-header":
            spans = [
                s for s in _text_spans(text_blocks)
                if not (x2 < s["bbox"][0] or x1 > s["bbox"][2] or y2 < s["bbox"][1] or y1 > s["bbox"][3])
            ]
            if not spans:
                continue
            spans.sort(key=lambda s: (s["bbox"][1], s["bbox"][0]))
            text = _normalize(" ".join(s["text"] for s in spans))
            if not text:
                continue
            headings.append({
                "level": "Section-header",
                "text": text,
                "page": page.number + 1,
                "y0": min(s["bbox"][1] for s in spans),
                "font_size": max(s["size"] for s in spans),
                "is_bold": any(s["flags"] & 16 for s in spans),
            })
    return headings, page_title


def _dedupe_headings(headings):
    """Drop overlapping YOLO detections of the same heading."""
    seen, out = set(), []
    for h in headings:
        key = (h["page"], h["text"].lower())
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def classify_headings(headings, max_levels: int = MAX_HEADING_LEVELS):
    """Assign H1..Hn by font size (rounded to 0.5pt) then boldness.

    Styles are grouped coarsely so near-identical headings share a level, and
    levels are capped at `max_levels` (everything smaller becomes the last level).
    """
    def style(h):
        return (round(h["font_size"] * 2) / 2, bool(h["is_bold"]))

    candidates = [h for h in headings if h["level"] == "Section-header"]
    styles = sorted({style(h) for h in candidates}, key=lambda s: (-s[0], not s[1]))
    level_of = {s: f"H{min(i + 1, max_levels)}" for i, s in enumerate(styles)}
    for h in candidates:
        h["level"] = level_of[style(h)]
    return headings


def determine_title(headings, model_detected_title, first_page_spans):
    """Pick a document title: model detection, else largest text near the top of page 1."""
    if model_detected_title and 2 <= len(model_detected_title.split()) <= 30:
        return model_detected_title

    candidates = [
        s for s in first_page_spans
        if s["text"] and s["bbox"][1] < TITLE_REGION_MAX_Y
        and ((s["is_bold"] and s["font_size"] > 12) or s["font_size"] >= 22)
    ]
    if candidates:
        biggest = max(s["font_size"] for s in candidates)
        # Lines of a multi-line title share (roughly) the largest size; keep reading order.
        title_spans = sorted(
            (s for s in candidates if s["font_size"] >= biggest - 1),
            key=lambda s: (round(s["bbox"][1]), s["bbox"][0]),
        )
        title = _normalize(" ".join(s["text"] for s in title_spans))
        if title:
            return title

    if headings:
        def rank(h):
            return (h["page"], int(h["level"][1:]) if h["level"][1:].isdigit() else 99, h["y0"])
        return min(headings, key=rank)["text"]

    return next((s["text"] for s in first_page_spans if s["text"]), "")


def process_pdf_1a(pdf_path, yolo_model, conf: float = 0.5):
    """Return {"title": str, "outline": [{level, text, page, y0}]} for one PDF."""
    with fitz.open(pdf_path) as doc:
        images, blocks_per_page = [], []
        for page in doc:
            images.append(_render_page(page))
            blocks_per_page.append(page.get_text("dict")["blocks"])

        first_page_spans = [
            {
                "text": _normalize(s["text"]),
                "bbox": s["bbox"],
                "font_size": s["size"],
                "is_bold": bool(s["flags"] & 16),
            }
            for s in _text_spans(blocks_per_page[0] if blocks_per_page else [])
        ]

        results = yolo_model.predict(images, save=False, conf=conf, verbose=False) if images else []

        headings, model_title = [], ""
        for page, result, text_blocks in zip(doc, results, blocks_per_page, strict=True):
            detections = [
                (yolo_model.names[int(box.cls)], box.xyxy[0].tolist()) for box in result.boxes
            ]
            page_headings, page_title = _headings_from_detections(page, detections, text_blocks)
            headings.extend(page_headings)
            model_title = model_title or page_title

    headings.sort(key=lambda h: (h["page"], h["y0"]))
    headings = classify_headings(_dedupe_headings(headings))
    title = determine_title(headings, model_title, first_page_spans)
    outline = [{k: h[k] for k in ("level", "text", "page", "y0")} for h in headings]
    return {"title": title, "outline": outline}


def heuristic_outline(doc, max_heading_chars: int = 120):
    """Font-based heading detection, used when the YOLO model is unavailable.

    A line counts as a heading if it is short and either bold or at least 2pt
    larger than the dominant body font size.
    """
    from collections import Counter

    lines = []
    for page in doc:
        for line_spans in (ln["spans"] for b in page.get_text("dict")["blocks"] if b.get("type") == 0 for ln in b["lines"]):
            text = _normalize("".join(s["text"] for s in line_spans))
            if text:
                lines.append((page, line_spans, text))

    sizes = Counter()
    for _page, spans, _text in lines:
        for s in spans:
            sizes[round(s["size"])] += len(s["text"])
    body_size = sizes.most_common(1)[0][0] if sizes else 0

    headings, first_page_spans = [], []
    for page, spans, text in lines:
        size = max(s["size"] for s in spans)
        bold = all(s["flags"] & 16 for s in spans if s["text"].strip())
        if page.number == 0:
            first_page_spans.append({"text": text, "bbox": spans[0]["bbox"], "font_size": size, "is_bold": bold})
        if len(text) <= max_heading_chars and (bold or size >= body_size + 2):
            headings.append({
                "level": "Section-header", "text": text, "page": page.number + 1,
                "y0": min(s["bbox"][1] for s in spans), "font_size": size, "is_bold": bold,
            })

    title = determine_title([], "", first_page_spans)
    # The title line(s) at the top of page 1 are not section headings.
    headings = [
        h for h in headings
        if not (h["page"] == 1 and h["y0"] < TITLE_REGION_MAX_Y and h["text"] in title)
    ]
    headings = classify_headings(_dedupe_headings(headings))
    outline = [{k: h[k] for k in ("level", "text", "page", "y0")} for h in headings]
    return {"title": title, "outline": outline}


# --------------------------------------------------------------------------- #
# 1B: sectioning, ranking, refinement
# --------------------------------------------------------------------------- #
def _doc_lines(doc):
    """All text lines in reading order as (page_1based, y0, block_key, text).

    Boundaries are decided per line (a heading can sit mid-block), while
    `block_key` lets consecutive lines be regrouped into paragraphs.
    """
    lines = []
    for page in doc:
        blocks = page.get_text("dict", sort=True)["blocks"]
        for b_idx, block in enumerate(blocks):
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                text = _normalize("".join(s["text"] for s in line["spans"]))
                if text:
                    lines.append((page.number + 1, line["bbox"][1], (page.number, b_idx), text))
    return lines


def _group_paragraphs(lines):
    """Join consecutive lines from the same block into paragraphs."""
    paragraphs, current, current_key = [], [], None
    for _page, _y, key, text in lines:
        if key != current_key and current:
            paragraphs.append(" ".join(current))
            current = []
        current.append(text)
        current_key = key
    if current:
        paragraphs.append(" ".join(current))
    return paragraphs


def _strip_heading_lines(body, heading: str):
    """Drop the leading line(s) that spell out `heading` (it may wrap onto several lines).

    Lines are only consumed while together they form a prefix of the heading, so a
    body line that merely appears somewhere inside the heading text is kept.
    """
    target = _normalize(heading).lower()
    consumed = ""
    for i, line in enumerate(body):
        candidate = f"{consumed} {line[3].lower()}".strip()
        if not target.startswith(candidate):
            return body[i:] if consumed else body
        consumed = candidate
        if consumed == target:
            return body[i + 1:]
    return body if not consumed else []


def build_sections(doc, outline, doc_name: str, doc_title: str = ""):
    """Split a document into sections bounded by consecutive headings.

    Each section holds the paragraphs from its heading up to the next heading,
    so sections can span pages and several sections can share a page. Text
    before the first heading becomes a section named after the document.
    Without an outline, each page becomes a section.
    """
    lines = _doc_lines(doc)
    if not lines:
        return []

    def section(title, page, paras):
        return {
            "doc_name": doc_name,
            "page": page,
            "section_title": title,
            "section_text": "\n".join(paras),
            "paragraphs": paras,
        }

    if not outline:
        by_page: dict[int, list] = {}
        for ln in lines:
            by_page.setdefault(ln[0], []).append(ln)
        sections = []
        for page, page_lines in by_page.items():
            first = page_lines[0][3]
            title = first if len(first) <= 80 else f"Page {page}"
            sections.append(section(title, page, _group_paragraphs(page_lines)))
        return sections

    tolerance = 2.0  # points: absorbs rounding between heading spans and line boxes
    headings = sorted(outline, key=lambda h: (h["page"], h["y0"]))
    starts = [(h["page"], h["y0"] - tolerance) for h in headings]

    sections = []
    preamble = [ln for ln in lines if (ln[0], ln[1]) < starts[0]]
    # Skip a preamble that is nothing but the document title.
    if preamble and " ".join(ln[3] for ln in preamble).lower() != doc_title.lower():
        sections.append(section(doc_title or Path(doc_name).stem, preamble[0][0], _group_paragraphs(preamble)))

    for i, h in enumerate(headings):
        end = starts[i + 1] if i + 1 < len(headings) else (float("inf"), 0.0)
        body = [ln for ln in lines if starts[i] <= (ln[0], ln[1]) < end]
        body = _strip_heading_lines(body, h["text"])
        if body:
            sections.append(section(h["text"], h["page"], _group_paragraphs(body)))
    return sections


def create_corpus_from_pdfs(pdf_paths, outline_data_map):
    corpus = []
    for pdf_path in pdf_paths:
        pdf_name = Path(pdf_path).name
        outline_data = outline_data_map.get(pdf_name)
        if outline_data is None:
            print(f"Warning: no outline data for {pdf_name}; skipping.")
            continue
        with fitz.open(pdf_path) as doc:
            corpus.extend(
                build_sections(doc, outline_data.get("outline", []), pdf_name, outline_data.get("title", ""))
            )
    return corpus


def _encode(model, texts):
    emb = np.asarray(model.encode(texts, convert_to_numpy=True), dtype=np.float32)
    if emb.ndim == 1:
        emb = emb[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms == 0, 1, norms)


def build_query(persona: str, job: str) -> str:
    return f"Persona: {persona}. Job: {job}"


def encode_query_and_corpus(persona, job, corpus, model):
    query_embedding = _encode(model, [build_query(persona, job)])[0]
    texts = [f"{c['section_title']}\n{c['section_text']}" for c in corpus]
    corpus_embeddings = _encode(model, texts) if texts else np.zeros((0, query_embedding.shape[0]))
    return query_embedding, corpus_embeddings


def clean_excerpt(text: str) -> str:
    return _BULLET_RE.sub("", text).strip()


def retrieve_and_rank_sections(query_embedding, corpus_embeddings, corpus, model, top_k=10, refine_k=5):
    """Rank sections by cosine similarity and pick the best paragraph of the top `refine_k`."""
    if not corpus or len(corpus_embeddings) == 0:
        return [], []

    scores = corpus_embeddings @ query_embedding
    order = np.argsort(-scores, kind="stable")[: min(top_k, len(corpus))]

    extracted_sections, subsection_analysis = [], []
    for rank, idx in enumerate(order, start=1):
        sec = corpus[int(idx)]
        extracted_sections.append({
            "document": sec["doc_name"],
            "page_number": sec["page"],
            "section_title": sec["section_title"],
            "importance_rank": rank,
        })
        if rank > refine_k:
            continue
        paras = [p for p in sec["paragraphs"] if len(p) >= MIN_PARAGRAPH_CHARS] or sec["paragraphs"]
        para_scores = _encode(model, paras) @ query_embedding
        subsection_analysis.append({
            "document": sec["doc_name"],
            "page_number": sec["page"],
            "refined_text": clean_excerpt(paras[int(np.argmax(para_scores))]),
        })
    return extracted_sections, subsection_analysis


def run_pipeline(pdf_paths, persona, job, yolo_model, embed_model, top_k=10, refine_k=5):
    """End-to-end: PDFs + persona/job -> challenge output dict."""
    pdf_paths = [Path(p) for p in pdf_paths]
    outlines = {p.name: process_pdf_1a(p, yolo_model) for p in pdf_paths}
    corpus = create_corpus_from_pdfs(pdf_paths, outlines)
    q_emb, c_emb = encode_query_and_corpus(persona, job, corpus, embed_model)
    sections, subsections = retrieve_and_rank_sections(q_emb, c_emb, corpus, embed_model, top_k, refine_k)
    return {
        "metadata": {
            "input_documents": [p.name for p in pdf_paths],
            "persona": persona,
            "job_to_be_done": job,
            "processing_timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        },
        "extracted_sections": sections,
        "subsection_analysis": subsections,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input_json", type=Path, help="Challenge input JSON (persona, job, documents)")
    parser.add_argument("output_dir", type=Path, help="Directory for the output JSON")
    parser.add_argument("--pdf-dir", type=Path, help="PDF folder (default: <input_json dir>/PDFs)")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args(argv)

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    persona = data["persona"]["role"]
    job = data["job_to_be_done"]["task"]
    pdf_dir = args.pdf_dir or args.input_json.parent / "PDFs"

    pdf_paths = []
    for doc_info in data["documents"]:
        path = pdf_dir / doc_info["filename"]
        if path.is_file():
            pdf_paths.append(path)
        else:
            print(f"Warning: document not found: {path}")
    if not pdf_paths:
        print("Error: no input PDFs found.", file=sys.stderr)
        return 1

    yolo_model, embed_model = load_models()
    result = run_pipeline(pdf_paths, persona, job, yolo_model, embed_model, top_k=args.top_k)

    info = data.get("challenge_info", {})
    name = "_".join(filter(None, [info.get("challenge_id"), info.get("test_case_name")])) or "challenge1b"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{name}_output.json"
    out_path.write_text(json.dumps(result, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
