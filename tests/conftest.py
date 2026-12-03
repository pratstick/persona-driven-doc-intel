import sys
from pathlib import Path

import numpy as np
import pymupdf as fitz
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_PDF = ROOT / "samples" / "sample_quarterly_report.pdf"


@pytest.fixture
def two_page_pdf(tmp_path):
    """Page 1: two headings. Section B continues onto page 2, followed by heading C."""
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((50, 80), "Alpha Overview", fontsize=16, fontname="hebo")
    p1.insert_text((50, 110), "Alpha paragraph about revenue growth and margins.", fontsize=11)
    p1.insert_text((50, 300), "Beta Liquidity", fontsize=16, fontname="hebo")
    p1.insert_text((50, 330), "Beta paragraph about cash and credit facilities.", fontsize=11)
    p2 = doc.new_page()
    p2.insert_text((50, 80), "Beta continued: debt maturities in 2027.", fontsize=11)
    p2.insert_text((50, 300), "Gamma Outlook", fontsize=16, fontname="hebo")
    p2.insert_text((50, 330), "Gamma paragraph about next year's guidance.", fontsize=11)
    path = tmp_path / "two_page.pdf"
    doc.save(path)
    doc.close()
    return path


class KeywordEmbedder:
    """Deterministic stand-in for SentenceTransformer: bag-of-keywords vectors."""

    VOCAB = ["revenue", "cash", "credit", "debt", "guidance", "encryption", "emissions", "liquidity"]

    def encode(self, texts, convert_to_numpy=True):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        vecs = np.array(
            [[t.lower().count(w) for w in self.VOCAB] + [0.01] for t in texts], dtype=np.float32
        )
        return vecs[0] if single else vecs


@pytest.fixture
def embedder():
    return KeywordEmbedder()
