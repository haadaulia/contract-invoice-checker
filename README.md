# Quantize Trial Task – Contract vs Invoice Discrepancy Checker

## Overview

This script compares a supplier contract (PDF) against an invoice (CSV) and flags pricing discrepancies. It extracts contracted unit prices from a messy, multi-page contract and compares them against invoiced prices, applying a tolerance rule to detect overcharging.

A line item is flagged as **FAIL** if the invoiced unit price exceeds the contracted price by more than **0.5%**.

---

## Running it

```bash
pip install pymupdf

# Auto-detects the input files when the folder contains exactly one PDF and one CSV:
python check_discrepancies.py

# Or pass them explicitly (use this if the folder has more than one PDF/CSV):
python check_discrepancies.py --contract supplier_contract_FreshCo.pdf \
                              --invoice invoice_INV-2025-03847.csv \
                              --threshold 0.5

# Optional LLM cross-check (needs GROQ_API_KEY):
export GROQ_API_KEY=...; python check_discrepancies.py --llm-crosscheck
```

Writes `discrepancies.json` and prints it to stdout.

---

## Approach

The solution is fully deterministic at its core:

### 1. Contract parsing (PDF)
- Uses **PyMuPDF** to extract raw text
- Reconstructs a fragmented pricing table that spans multiple pages
- Identifies structured item codes (e.g. `FRH-001`)
- Handles multi-line descriptions and missing alignment in the PDF layout

### 2. Footnote handling
- Scans contract text for footnotes that override base pricing
- Applies the override only when the footnote has no effective date, or the invoice date is on/after the effective date; if the invoice predates the override, the table value is used and the line is noted for manual review
- Overrides are traceable (stored with the verbatim footnote source text)
- Note: in the provided files the table value and the footnote value coincide at **£14.20**, so the override is applied and recorded but does not change the flag on this invoice. The logic is exercised; this dataset simply happens to agree.

### 3. Invoice parsing (CSV)
- Detects the table header dynamically (not fixed row indexing)
- Extracts item code, unit price, quantity, and line totals (if present)

### 4. Comparison logic
- Matches items by contract/invoice item code
- Computes variance percentage and direction (overcharge / undercharge / match)
- Flags only overcharges above the threshold (> 0.5%)
- Still reports undercharges and mismatches for transparency

---

## Output

The script outputs a structured JSON report containing:

- Item-level comparison (contracted vs invoiced unit price, variance %, Pass/Fail/Review flag)
- Notes (including overrides and line-total reconciliation issues)
- Summary totals (overcharge, undercharge, counts)
- Coverage checks (items missing from either dataset, supplier/buyer mismatches)

Money is handled with `Decimal`, not float. Contract metadata (reference, parties, term) is parsed from the PDF, not hard-coded.

---

## LLM Usage (Optional Cross-Check)

An optional LLM pass (Groq API) re-extracts the contract prices as a **secondary audit layer**. The LLM output is **never used as the source of truth**.

How reliability is handled:
- The deterministic parser always drives the final result
- The LLM output is compared against the deterministic extraction
- Any mismatch is surfaced under `llm_crosscheck.mismatches` for human review
- If it can't run (no key, no network, unparseable output) it skips with a reason and the core result is unaffected

So the answer to "how would I know if it extracted something wrong": two independent extractions must agree, and any divergence surfaces as an explicit review item rather than a silent error. The model never decides money.

---

## Key Design Decisions

- Deterministic parsing is prioritised over AI for correctness and auditability
- Regex + structure-based extraction for resilience against the messy PDF layout
- Footnotes treated as authoritative overrides with date validation
- Overcharge-only FAIL rule, to match the business requirement exactly

---

## Result for the provided files

12 line items: **3 FAIL** — Beef Mince (+2.55%), Double Cream (+7.69%), Olive Oil (+11.27%) — 9 exact matches, 0 undercharges. Total overcharge **£101.50** ex-VAT. All line totals reconcile and the parties match.

---

## Limitations / Improvements

With more time, I would:

- Add OCR support for scanned PDFs
- Replace regex-heavy parsing with layout-aware table extraction (e.g. a camelot/pdfplumber hybrid) and test against differently-formatted contracts
- Loosen the contract price pattern so whole-number or single-decimal prices (e.g. `100`, `5.5`) are not silently skipped
- Add stronger validation for invoice schema consistency, and guard against empty/zero/symbol-prefixed price cells
- Add fuzzy item matching for invoices that use free-text descriptions instead of codes
- Add automated test cases using known contract/invoice pairs (variance exactly at threshold, pre-override invoice dates, missing/extra codes, line-total mismatches)

---

## Summary

This solution focuses on **correctness, auditability, and deterministic output**, with optional LLM assistance strictly limited to validation, not decision-making.
