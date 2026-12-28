Questions: 39 over asianpaints_fy26, infosys_fy26, titan_fy26. Embedding model: `BAAI/bge-small-en-v1.5`.

| Chunk size | Method | Scope | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|---|---|
| 120 | BM25 | all reports | 0.282 | 0.590 | 0.641 | 0.430 |
| 120 | Dense | all reports | 0.385 | 0.641 | 0.718 | 0.508 |
| 120 | Hybrid (RRF) | all reports | 0.359 | 0.744 | 0.821 | 0.544 |
| 120 | BM25 | one report | 0.410 | 0.667 | 0.744 | 0.539 |
| 120 | Dense | one report | 0.436 | 0.667 | 0.744 | 0.552 |
| 120 | Hybrid (RRF) | one report | 0.538 | 0.744 | 0.872 | 0.652 |
| 200 | BM25 | all reports | 0.359 | 0.590 | 0.667 | 0.472 |
| 200 | Dense | all reports | 0.308 | 0.564 | 0.692 | 0.451 |
| 200 | Hybrid (RRF) | all reports | 0.308 | 0.641 | 0.769 | 0.488 |
| 200 | BM25 | one report | 0.487 | 0.667 | 0.718 | 0.570 |
| 200 | Dense | one report | 0.359 | 0.615 | 0.692 | 0.488 |
| 200 | Hybrid (RRF) | one report | 0.385 | 0.641 | 0.718 | 0.518 |

### Rank of the first correct page per question (200-word chunks, one report)

| Question | BM25 | Dense | Hybrid (RRF) |
|---|---|---|---|
| What was Titan's standalone total income for FY 2025-26? | 1 | 1 | 2 |
| What was the consolidated total income of Titan for the year ended March 2026? | 3 | 3 | 3 |
| How much profit after tax did Titan report on a standalone basis? | 5 | - | - |
| What final dividend per share has the Board proposed for FY26? | 1 | 1 | 1 |
| How many stores did Titan operate at the end of the year? | - | - | - |
| How many members does the Encircle loyalty programme have? | 1 | 1 | 1 |
| What was the total income of the Watches division and how much did it grow? | 10 | 2 | 4 |
| What total income did the EyeCare division achieve? | 7 | 2 | 3 |
| What was CaratLane's total income in the year? | 1 | 1 | 1 |
| By how much did the jewellery business grow its total income? | 8 | 2 | 2 |
| How much did Titan spend on corporate social responsibility? | 6 | - | 9 |
| What is the overall employee attrition rate at Titan? | 5 | 4 | 1 |
| How many women employees does Titan have on its rolls? | - | 1 | 2 |
| What were Infosys's total revenues in fiscal 2026? | 1 | 1 | 7 |
| What was the net profit attributable to owners in FY 2026? | 1 | 7 | 1 |
| How many employees does Infosys have? | 10 | 1 | 1 |
| How many active clients does Infosys serve? | 3 | 5 | 2 |
| What was the adjusted operating margin for the year? | 2 | - | 9 |
| What was the total contract value of large deals won last year? | 1 | - | 6 |
| What final dividend per share was announced for the year? | 1 | 1 | 1 |
| What was the size and price of the share buyback completed? | 1 | 1 | 1 |
| What percentage of the Infosys workforce are women? | 1 | 3 | 3 |
| How much did Infosys spend on CSR globally? | - | 9 | 7 |
| How many fresh graduates were hired during the year? | 1 | - | 7 |
| What was free cash flow for fiscal 2026? | 8 | 2 | 5 |
| What were basic earnings per share for fiscal 2026? | 2 | 6 | 2 |
| What was Asian Paints' standalone revenue from sale of products and services? | 3 | 1 | 4 |
| What EBITDA did Asian Paints report for FY 2025-26? | 1 | 6 | 7 |
| What was the standalone net profit for the year? | 1 | 1 | 1 |
| What were Asian Paints' basic earnings per share? | 1 | 4 | 1 |
| What final dividend has the Board recommended per equity share? | 1 | 2 | 1 |
| What is Asian Paints' installed decorative paint manufacturing capacity in India? | 1 | 1 | 1 |
| What was volume growth in the India decorative paints business? | 1 | 3 | 1 |
| How many paint manufacturing plants does Asian Paints have worldwide? | 1 | 1 | 1 |
| How many Beautiful Homes stores are there across India? | 2 | 1 | 1 |
| How much was spent on CSR activities? | - | - | - |
| What was the free cash flow generated during the year? | - | - | - |
| Where was the new white cement plant commissioned? | 3 | 2 | 2 |
| How many new retail touchpoints were added in the year? | 1 | 3 | 2 |

Top-5 misses fixed by dense (6):
- What was the total income of the Watches division and how much did it grow?
- What total income did the EyeCare division achieve?
- By how much did the jewellery business grow its total income?
- How many women employees does Titan have on its rolls?
- How many employees does Infosys have?
- What was free cash flow for fiscal 2026?

Top-5 hits lost by dense (7):
- How much profit after tax did Titan report on a standalone basis?
- What was the net profit attributable to owners in FY 2026?
- What was the adjusted operating margin for the year?
- What was the total contract value of large deals won last year?
- How many fresh graduates were hired during the year?
- What were basic earnings per share for fiscal 2026?
- What EBITDA did Asian Paints report for FY 2025-26?
