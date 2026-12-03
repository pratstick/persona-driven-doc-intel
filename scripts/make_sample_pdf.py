"""Generate samples/sample_quarterly_report.pdf, the demo document used by the web UI.

    python scripts/make_sample_pdf.py
"""

from pathlib import Path

import pymupdf as fitz

OUT = Path(__file__).resolve().parent.parent / "samples" / "sample_quarterly_report.pdf"

TITLE = "Northwind Holdings Q3 Financial Report"

# (heading, [paragraphs]) - several sections per page so section boundaries matter
SECTIONS = [
    ("1. Executive Summary", [
        "Northwind Holdings delivered revenue of $2.8 billion in the third quarter, up 6% year over year, "
        "driven by growth in the logistics and industrial software segments.",
        "Operating margin expanded to 14.2% as procurement savings offset higher freight costs.",
    ]),
    ("2. Liquidity Position", [
        "The company ended the quarter with total available liquidity of $4.2 billion, consisting of "
        "$2.7 billion in cash and equivalents and $1.5 billion of undrawn committed revolving credit.",
        "Operating cash flow of $610 million funded capital expenditure and the quarterly dividend "
        "without drawing on the revolving facility.",
    ]),
    ("3. Credit Facility and Debt Maturities", [
        "Senior unsecured notes of $800 million mature in November 2027. Management intends to refinance "
        "them through a new term loan, subject to market conditions.",
        "Covenants require a minimum consolidated interest coverage ratio of 3.0x; the ratio was 7.4x at "
        "quarter end and the company was in compliance with all debt covenants.",
        "No principal repayments are due before 2027, and the weighted average maturity of debt is 6.1 years.",
    ]),
    ("4. Cybersecurity and Data Privacy", [
        "All customer data is encrypted at rest with AES-256 and in transit with TLS 1.3. The security team "
        "completed an external penetration test with no critical findings.",
        "The incident response plan was exercised in August; breach notification procedures meet GDPR "
        "72-hour reporting requirements.",
    ]),
    ("5. Sustainability and Emissions", [
        "Scope 1 and 2 carbon emissions fell 11% year over year following the switch to renewable "
        "electricity at four distribution centres.",
        "The board reaffirmed the commitment to net-zero operational emissions by 2040, with progress "
        "reviewed quarterly by the sustainability committee.",
    ]),
    ("6. Market Outlook and Strategy", [
        "Management expects mid-single-digit revenue growth next year, supported by new product launches "
        "in warehouse automation and a growing share of recurring software revenue.",
        "Competitive pressure in the freight brokerage market remains elevated; pricing discipline and "
        "cost control remain priorities.",
    ]),
]

PAGE_W, PAGE_H, MARGIN = 612, 792, 56


def main() -> None:
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = MARGIN
    page.insert_text((MARGIN, y + 22), TITLE, fontsize=22, fontname="hebo")
    y += 56

    def ensure_space(height):
        nonlocal page, y
        if y + height > PAGE_H - MARGIN:
            page = doc.new_page(width=PAGE_W, height=PAGE_H)
            y = MARGIN

    for heading, paragraphs in SECTIONS:
        ensure_space(60)
        page.insert_text((MARGIN, y + 15), heading, fontsize=15, fontname="hebo")
        y += 30
        for para in paragraphs:
            ensure_space(80)
            rect = fitz.Rect(MARGIN, y, PAGE_W - MARGIN, y + 80)
            unused = page.insert_textbox(rect, para, fontsize=11, fontname="helv")
            assert unused >= 0, f"paragraph does not fit its box: {para[:40]}"
            y += 80 - unused + 10
        y += 12

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT, garbage=4, deflate=True)
    print(f"Wrote {OUT} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
