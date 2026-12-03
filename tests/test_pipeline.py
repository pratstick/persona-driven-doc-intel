import pymupdf as fitz

import process_pdfs_1b as pipe


def _heading(text, page, y0, size, bold=True):
    return {"level": "Section-header", "text": text, "page": page, "y0": y0, "font_size": size, "is_bold": bold}


# --- heading levels -------------------------------------------------------- #
def test_classify_groups_near_identical_styles():
    hs = [_heading("A", 1, 10, 16.0), _heading("B", 1, 50, 16.1), _heading("C", 1, 90, 12.0)]
    pipe.classify_headings(hs)
    assert [h["level"] for h in hs] == ["H1", "H1", "H2"]


def test_classify_caps_levels_at_three():
    hs = [_heading(str(s), 1, s, s) for s in (24, 20, 18, 16, 14, 12)]
    pipe.classify_headings(hs)
    assert {h["level"] for h in hs} == {"H1", "H2", "H3"}
    assert hs[0]["level"] == "H1" and hs[-1]["level"] == "H3"


def test_classify_bold_outranks_regular_at_same_size():
    hs = [_heading("regular", 1, 10, 14, bold=False), _heading("bold", 1, 20, 14, bold=True)]
    pipe.classify_headings(hs)
    assert hs[1]["level"] == "H1" and hs[0]["level"] == "H2"


# --- title ----------------------------------------------------------------- #
def _span(text, y, size, bold=True, x=50):
    return {"text": text, "bbox": (x, y, x + 100, y + size), "font_size": size, "is_bold": bold}


def test_title_prefers_model_detection():
    assert pipe.determine_title([], "Annual Report 2024", [_span("Other Big Text", 10, 30)]) == "Annual Report 2024"


def test_title_joins_multiline_largest_text_in_reading_order():
    spans = [
        _span("Second Line", 80, 24),
        _span("Section Heading", 150, 14),  # bold but smaller: not part of the title
        _span("First Line", 50, 24),
    ]
    assert pipe.determine_title([], "", spans) == "First Line Second Line"


# --- sectioning ------------------------------------------------------------ #
def _outline(pdf_path, *titles):
    """Outline entries positioned where each heading actually appears in the PDF."""
    out = []
    with fitz.open(pdf_path) as doc:
        for title in titles:
            for page in doc:
                hits = page.search_for(title)
                if hits:
                    out.append({"level": "H1", "text": title, "page": page.number + 1, "y0": hits[0].y0})
                    break
    assert len(out) == len(titles)
    return out


def test_sections_are_bounded_by_headings_and_span_pages(two_page_pdf):
    outline = _outline(two_page_pdf, "Alpha Overview", "Beta Liquidity", "Gamma Outlook")
    with fitz.open(two_page_pdf) as doc:
        sections = pipe.build_sections(doc, outline, "two_page.pdf")

    by_title = {s["section_title"]: s for s in sections}
    assert list(by_title) == ["Alpha Overview", "Beta Liquidity", "Gamma Outlook"]
    assert "Alpha paragraph" in by_title["Alpha Overview"]["section_text"]
    assert "Beta" not in by_title["Alpha Overview"]["section_text"]
    # Beta runs onto page 2 but stops before Gamma
    beta = by_title["Beta Liquidity"]["section_text"]
    assert "Beta paragraph" in beta and "debt maturities" in beta and "Gamma" not in beta
    # the heading itself is not repeated as a paragraph
    assert all(p != "Beta Liquidity" for p in by_title["Beta Liquidity"]["paragraphs"])


def test_sections_fall_back_to_pages_without_outline(two_page_pdf):
    with fitz.open(two_page_pdf) as doc:
        sections = pipe.build_sections(doc, [], "two_page.pdf")
    assert [s["page"] for s in sections] == [1, 2]


def test_text_before_first_heading_becomes_preamble(two_page_pdf):
    outline = _outline(two_page_pdf, "Beta Liquidity")
    with fitz.open(two_page_pdf) as doc:
        sections = pipe.build_sections(doc, outline, "two_page.pdf", doc_title="Doc Title")
    assert sections[0]["section_title"] == "Doc Title"
    assert "Alpha paragraph" in sections[0]["section_text"]


# --- ranking and refinement ------------------------------------------------ #
def test_ranking_and_refinement(two_page_pdf, embedder):
    outline = _outline(two_page_pdf, "Alpha Overview", "Beta Liquidity", "Gamma Outlook")
    corpus = pipe.create_corpus_from_pdfs([two_page_pdf], {"two_page.pdf": {"title": "", "outline": outline}})
    q, c = pipe.encode_query_and_corpus("Credit analyst", "Review debt maturities", corpus, embedder)
    sections, subs = pipe.retrieve_and_rank_sections(q, c, corpus, embedder, top_k=3, refine_k=1)

    assert sections[0]["section_title"] == "Beta Liquidity"
    assert [s["importance_rank"] for s in sections] == [1, 2, 3]
    assert len(subs) == 1 and "debt maturities" in subs[0]["refined_text"]


def test_ranking_handles_empty_corpus(embedder):
    q, c = pipe.encode_query_and_corpus("p", "j", [], embedder)
    assert pipe.retrieve_and_rank_sections(q, c, [], embedder) == ([], [])


def test_clean_excerpt_strips_bullets_but_not_negative_numbers():
    assert pipe.clean_excerpt("• Revenue grew") == "Revenue grew"
    assert pipe.clean_excerpt("-5% decline in costs") == "-5% decline in costs"


# --- model checks ---------------------------------------------------------- #
def test_lfs_pointer_detection(tmp_path):
    pointer = tmp_path / "model.safetensors"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    (tmp_path / "modules.json").write_text("[]")
    assert pipe.is_lfs_pointer(pointer)
    assert not pipe.embed_model_available(tmp_path)


def test_heuristic_outline_on_sample_report():
    from conftest import SAMPLE_PDF

    with fitz.open(SAMPLE_PDF) as doc:
        outline = pipe.heuristic_outline(doc)
        sections = pipe.build_sections(doc, outline["outline"], SAMPLE_PDF.name, outline["title"])
    assert outline["title"] == "Northwind Holdings Q3 Financial Report"
    assert [s["section_title"] for s in sections][:3] == [
        "1. Executive Summary", "2. Liquidity Position", "3. Credit Facility and Debt Maturities",
    ]
    assert len(sections) == 6


def test_heading_strip_keeps_body_lines_that_only_occur_inside_the_heading():
    body = [(1, 10, (0, 0), "Results"), (1, 20, (0, 0), "2024"), (1, 30, (0, 1), "2024")]
    # heading wraps onto two lines -> both dropped, the real "2024" body line kept
    assert [ln[3] for ln in pipe._strip_heading_lines(body, "Results 2024")] == ["2024"]
    # "2024" is inside the heading text but not a prefix of it -> kept
    body = [(1, 10, (0, 0), "2024"), (1, 20, (0, 1), "Revenue rose.")]
    assert [ln[3] for ln in pipe._strip_heading_lines(body, "Results 2024")] == ["2024", "Revenue rose."]
