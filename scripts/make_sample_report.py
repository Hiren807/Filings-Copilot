"""Generate a small, fictional annual report PDF for demos and tests.

The company "Sahyadri Foods Ltd" is invented; numbers are illustrative only.
Usage: python scripts/make_sample_report.py data/sample/sahyadri_fy26.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
    (
        "Chairman's Letter",
        ("Dear Shareholders, FY2025-26 was a year of disciplined growth for Sahyadri Foods Ltd. "
        "We expanded into three new states, Gujarat, Karnataka and Telangana, and our packaged "
        "snacks brand crossed one crore households. The Board has recommended a final dividend "
        "of Rs 4.50 per equity share, subject to shareholder approval at the Annual General "
        "Meeting."),
    ),
    (
        "Financial Highlights",
        ("Revenue from operations grew 18.4 percent to Rs 2,846 crore compared with Rs 2,404 "
        "crore in the previous year. EBITDA rose to Rs 412 crore, an EBITDA margin of 14.5 "
        "percent. Profit after tax was Rs 231 crore. Earnings per share stood at Rs 23.10. "
        "Net debt reduced to Rs 118 crore and the net debt to equity ratio improved to 0.09."),
    ),
    (
        "Operations and Capacity",
        ("The new manufacturing plant at Chakan, Pune commenced commercial production in "
        "October 2025 with an installed capacity of 60,000 tonnes per annum. Plant utilisation "
        "across the network averaged 71 percent. Capital expenditure for the year was Rs 265 "
        "crore, funded entirely through internal accruals."),
    ),
    (
        "Risk Management",
        ("Key risks include volatility in edible oil and potato prices, monsoon variability, "
        "and competitive intensity from regional brands. The company hedges a portion of its "
        "palm oil requirement through forward contracts and maintains a Risk Management "
        "Committee that meets quarterly."),
    ),
    (
        "Sustainability and People",
        ("Sahyadri Foods employs 6,420 permanent employees, of whom 38 percent are women. "
        "Renewable energy met 42 percent of total power consumption, up from 29 percent. "
        "CSR expenditure was Rs 4.6 crore, focused on child nutrition programmes in rural "
        "Maharashtra."),
    ),
]


def build(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = []
    for i, (title, body) in enumerate(PAGES):
        story += [Paragraph(title, styles["Heading1"]), Spacer(1, 12), Paragraph(body, styles["BodyText"])]
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(out), pagesize=A4, title="Sahyadri Foods Ltd Annual Report FY26").build(story)


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample/sahyadri_fy26.pdf"))
