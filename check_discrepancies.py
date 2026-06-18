#!/usr/bin/env python3
"""
check_discrepancies.py
======================

Compare a supplier contract (PDF) against an invoice (CSV) and report price
discrepancies between the two.

Per the task, a line is **flagged (FAIL)** when the invoiced unit price *exceeds*
the contracted unit price by more than a threshold (default 0.5%). That flag is
deliberately overcharge-only, matching the requirement exactly.

Alongside the flag, the report also surfaces *every* difference honestly — the
direction of each variance (overcharge / undercharge / match), under-billing as
well as over-billing, money impact in both directions, line-total reconciliation,
and contract/invoice coverage — so nothing is hidden behind the pass/fail flag.

Design
------
The pipeline is deterministic. Every decision affecting financial output
is computed in code and fully reproducible.

An optional LLM cross-check can re-extract contract prices for audit
purposes. It does not affect results.

Usage
-----
    python check_discrepancies.py
    python check_discrepancies.py --contract contract.pdf --invoice invoice.csv
    python check_discrepancies.py --threshold 1.0 --output result.json
    python check_discrepancies.py --llm-crosscheck        # needs GROQ_API_KEY

Dependencies: PyMuPDF (``pip install pymupdf``). The cross-check uses only the
standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional

import fitz  # PyMuPDF

logging.basicConfig(
    level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr
)
log = logging.getLogger("checker")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_THRESHOLD_PCT = Decimal("0.5")
ITEM_CODE_RE = re.compile(r"FRH-\d{3}")
MONEY_RE = re.compile(r"\d[\d,]*\.\d{2}")
KNOWN_UNITS = {"kg", "each", "litre"}
DATE_FORMATS = ("%d %B %Y", "%d %b %Y")  # "1 March 2025", "1 Mar 2025"
PENNY = Decimal("0.005")  # tolerance for floating CSV/line-total comparisons

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_LLM_MODEL = "llama-3.3-70b-versatile"  # current Groq free-tier model


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class ContractItem:
    code: str
    description: str
    unit: str
    price: Decimal


@dataclass
class Override:
    code: str
    price: Decimal
    effective_date: Optional[date]
    source: str  # verbatim footnote text — the audit trail


@dataclass
class InvoiceLine:
    code: str
    description: str
    unit: str
    qty: Decimal
    unit_price: Decimal
    line_total: Optional[Decimal]


@dataclass
class Result:
    item_code: str
    item_name: str
    unit: str
    qty: Decimal
    contracted_price: Optional[Decimal]
    invoiced_price: Decimal
    variance_pct: Optional[Decimal]
    direction: Optional[str]  # OVERCHARGE | UNDERCHARGE | MATCH | None
    flag: str                 # PASS | FAIL | REVIEW  (FAIL = overcharge > threshold)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _parse_date(text: str) -> Optional[date]:
    text = text.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None

def _money(text: str) -> Decimal:
    cleaned = re.sub(r"[^\d.]", "", text or "")
    cleaned = cleaned.replace(",", "")
    return Decimal(cleaned) if cleaned else Decimal("0")

def _q2(value: Decimal) -> Decimal:
    """Round to 2 decimal places, half-up (how money and percentages display)."""
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------- #
# Contract parsing (PDF)
# --------------------------------------------------------------------------- #

def extract_contract_lines(pdf_path: str) -> list[str]:
    """Return non-empty text lines across all pages, in reading order.

    PyMuPDF emits each table cell on its own line, so the pricing table reads
    out as repeating (code, description, unit, price) blocks — including across
    the page break, which is why we flatten every page into one list.
    """
    doc = fitz.open(pdf_path)
    lines: list[str] = []
    for page in doc:
        for raw in page.get_text().splitlines():
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)
    doc.close()
    return lines


def parse_contract_metadata(lines: list[str]) -> dict[str, Optional[str]]:
    """Pull the agreement's header fields from the PDF (not hard-coded)."""
    meta: dict[str, Optional[str]] = {
        "contract_reference": None, "supplier": None, "buyer": None,
        "effective_date": None, "term": None,
    }
    for line in lines:
        if (m := re.search(r"Quantize Reference:\s*([A-Za-z0-9\-]+)", line)):
            meta["contract_reference"] = m.group(1)
        if line.startswith("Supplier:") and "Buyer:" in line:
            meta["supplier"] = line.split("Buyer:")[0].replace("Supplier:", "").strip()
            meta["buyer"] = line.split("Buyer:")[1].strip()
        if line.startswith("Effective Date:") and "Term:" in line:
            meta["effective_date"] = line.split("Term:")[0].replace("Effective Date:", "").strip()
            meta["term"] = line.split("Term:")[1].strip()
    return meta


def parse_contract_table(lines: list[str]) -> dict[str, ContractItem]:
    """Extract {code: ContractItem} from the (two-page) pricing table.

    A code line is a line that is *exactly* an item code (e.g. "FRH-001"). This
    deliberately ignores the footnote, where the code is embedded in prose. From
    each code we read forward: description lines until a standalone unit token,
    then the unit, then the price. Reading forward (rather than assuming fixed
    offsets) tolerates a description that wraps onto two lines.
    """
    items: dict[str, ContractItem] = {}
    i = 0
    while i < len(lines):
        if ITEM_CODE_RE.fullmatch(lines[i]):
            code = lines[i]
            j = i + 1
            desc_parts: list[str] = []
            while j < len(lines) and lines[j].lower() not in KNOWN_UNITS:
                if ITEM_CODE_RE.fullmatch(lines[j]):  # ran into next code/section
                    break
                desc_parts.append(lines[j])
                j += 1
            if j + 1 < len(lines) and lines[j].lower() in KNOWN_UNITS:
                unit = lines[j].lower()
                price_str = lines[j + 1]
                if MONEY_RE.fullmatch(price_str):
                    items[code] = ContractItem(
                        code=code,
                        description=" ".join(desc_parts).strip(),
                        unit=unit,
                        price=_money(price_str),
                    )
                    i = j + 2
                    continue
                log.warning("Code %s: expected a price after unit, got %r", code, price_str)
            else:
                log.warning("Code %s: could not locate unit/price block", code)
        i += 1

    if not items:
        raise ValueError("No contract line items found — check the PDF layout.")
    log.info("Parsed %d contract line items", len(items))
    return items


def parse_footnote_overrides(lines: list[str]) -> dict[str, Override]:
    """Find footnotes that override a contracted price.

    A footnote runs from a line beginning "Footnote" until the next section
    header (e.g. "5. Signatures") or the next footnote. Within it we look for the
    code, an authoritative "correct contracted price is GBP X", and an effective
    date. The corrected price supersedes the table value.
    """
    section_re = re.compile(r"^\d+\.\s")
    overrides: dict[str, Override] = {}

    i = 0
    while i < len(lines):
        if lines[i].lower().startswith("footnote"):
            buf = [lines[i]]
            i += 1
            while i < len(lines) and not section_re.match(lines[i]) \
                    and not lines[i].lower().startswith("footnote"):
                buf.append(lines[i])
                i += 1
            text = " ".join(buf)

            code_m = ITEM_CODE_RE.search(text)
            price_m = re.search(
                r"contracted\s+price\s+is\s+GBP\s*([\d,]+\.\d{2})",
                text, re.IGNORECASE,
            )
            date_m = re.search(
                r"effective\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", text, re.IGNORECASE
            )
            if code_m and price_m:
                ov = Override(
                    code=code_m.group(0),
                    price=_money(price_m.group(1)),
                    effective_date=_parse_date(date_m.group(1)) if date_m else None,
                    source=text,
                )
                overrides[ov.code] = ov
                log.info(
                    "Footnote override: %s -> GBP %s (effective %s)",
                    ov.code, ov.price, ov.effective_date or "unspecified",
                )
            continue
        i += 1
    return overrides


def resolve_contracted_price(
    item: ContractItem, override: Optional[Override], invoice_date: Optional[date]
) -> tuple[Decimal, list[str]]:
    """Return the contracted price that applies to this invoice, plus notes.

    A footnote override applies only to invoices dated on/after its effective
    date. If the invoice predates the override, the table price is the best
    available figure (the contract does not state the prior price), and we say so.
    """
    notes: list[str] = []
    if override is None:
        return item.price, notes

    if override.effective_date is None:
        notes.append("Footnote override applied (no effective date stated).")
        return override.price, notes

    if invoice_date is None:
        notes.append(
            f"Footnote override exists (GBP {override.price} effective "
            f"{override.effective_date}) but invoice date is unknown; using table price."
        )
        return item.price, notes

    if invoice_date >= override.effective_date:
        note = (
            f"Footnote override applied: GBP {override.price} effective "
            f"{override.effective_date}; invoice dated {invoice_date} is on/after it."
        )
        note += (
            f" (Table showed GBP {item.price}.)" if override.price != item.price
            else " (Consistent with table value.)"
        )
        notes.append(note)
        return override.price, notes

    notes.append(
        f"Invoice dated {invoice_date} predates the override effective date "
        f"{override.effective_date}; the pre-override price is not stated in the "
        f"contract, so the table value GBP {item.price} is used — verify manually."
    )
    return item.price, notes


# --------------------------------------------------------------------------- #
# Invoice parsing (CSV)
# --------------------------------------------------------------------------- #

def parse_invoice(csv_path: str) -> tuple[dict[str, str], date | None, list[InvoiceLine]]:
    """Parse the invoice's metadata header, the line-item table, and the date.

    The CSV has a key/value header block, then a row whose first cell is
    "Item Code" marking the table, then line items, then a totals footer. We key
    off those structural markers rather than fixed row numbers.
    """
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))

    metadata: dict[str, str] = {}
    header_idx: Optional[int] = None
    for idx, row in enumerate(rows):
        if row and row[0].strip() == "Item Code":
            header_idx = idx
            break
        if len(row) >= 2 and row[0].strip() and row[1].strip():
            metadata[row[0].strip()] = row[1].strip()

    if header_idx is None:
        raise ValueError("Invoice table header ('Item Code') not found.")

    lines: list[InvoiceLine] = []
    for row in rows[header_idx + 1:]:
        if not row or not ITEM_CODE_RE.fullmatch(row[0].strip()):
            continue  # blank separator or totals footer
        line_total = _money(row[5]) if len(row) > 5 and row[5].strip() else None
        lines.append(
            InvoiceLine(
                code=row[0].strip(),
                description=row[1].strip(),
                unit=row[2].strip().lower(),
                qty=Decimal(row[3].strip() or "0") if row[3].strip() else Decimal("0"),
                unit_price=_money(row[4]),
                line_total=line_total,
            )
        )

    invoice_date = _parse_date(metadata.get("Invoice Date", ""))
    log.info(
        "Parsed invoice %s, dated %s, %d line items.",
        metadata.get("Invoice Number", "?"), invoice_date or "unknown", len(lines),
    )
    return metadata, invoice_date, lines


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
# Core business rule:
# FAIL only when invoiced price exceeds contracted price by > threshold.
# Undercharges are reported but never flagged as FAIL.

def compare(
    contract: dict[str, ContractItem],
    overrides: dict[str, Override],
    invoice_lines: list[InvoiceLine],
    invoice_date: Optional[date],
    threshold_pct: Decimal,
) -> list[Result]:
    results: list[Result] = []
    for line in invoice_lines:
        item = contract.get(line.code)
        if item is None:
            results.append(Result(
                item_code=line.code, item_name=line.description, unit=line.unit,
                qty=line.qty, contracted_price=None, invoiced_price=line.unit_price,
                # variance is expressed in percentage terms
                variance_pct=None, direction=None, flag="REVIEW",
                notes=["No contracted price for this code; cannot compare."],
            ))
            continue

        contracted, notes = resolve_contracted_price(
            item, overrides.get(line.code), invoice_date
        )

        if contracted == 0:
            results.append(Result(
                item_code=line.code,
                item_name=item.description,
                unit=item.unit,
                qty=line.qty,
                contracted_price=contracted,
                invoiced_price=line.unit_price,
                variance_pct=None,
                direction=None,
                flag="REVIEW",
                notes=["Contracted price is 0 — variance undefined; manual review required."]
            ))
            continue
        
        else:
            variance = (line.unit_price - contracted) / contracted * Decimal(100)
   
        if line.unit_price > contracted:
            direction = "OVERCHARGE"
        elif line.unit_price < contracted:
            direction = "UNDERCHARGE"
        else:
            direction = "MATCH"

        # Per the requirement, FAIL only when the invoice EXCEEDS contract by > threshold.
        if variance is None:
            flag = "REVIEW"
        elif direction == "OVERCHARGE" and variance > threshold_pct:
            flag = "FAIL"
        else:
            flag = "PASS"

        # Honest extra signal: under-billing, and over-billing that's within tolerance.
        if direction == "UNDERCHARGE":
            notes.append(f"Invoiced below contract by {abs(_q2(variance))}% (under-billing).")
        elif direction == "OVERCHARGE" and flag == "PASS":
            notes.append(f"Invoiced above contract by {_q2(variance)}%, within the {threshold_pct}% tolerance.")

        # Line-total reconciliation: does unit price x qty match the stated total?
        if line.line_total is not None:
            calc = line.unit_price * line.qty
            if abs(calc - line.line_total) > PENNY:
                notes.append(
                    f"Line-total mismatch: stated GBP {line.line_total}, "
                    f"computed GBP {_q2(calc)} ({line.unit_price} x {line.qty})."
                )

        results.append(Result(
            item_code=line.code, item_name=item.description, unit=item.unit,
            qty=line.qty, contracted_price=contracted, invoiced_price=line.unit_price,
            variance_pct=variance, direction=direction, flag=flag, notes=notes,
        ))
    return results


# --------------------------------------------------------------------------- #
# Optional LLM cross-check (second opinion, never authoritative)
# --------------------------------------------------------------------------- #

def llm_crosscheck(contract_text: str, deterministic_prices: dict[str, Decimal], model: str) -> dict:
    """Re-extract contract prices with an LLM and compare to the deterministic parse.

    The model never overrides anything. We only report agreement vs. disagreement
    so a human can investigate mismatches. Failure to run (no key, no network,
    bad JSON) degrades gracefully — the core result is unaffected.
    """
    import urllib.error
    import urllib.request

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"performed": False, "reason": "GROQ_API_KEY not set."}

    system = (
        "You extract contracted unit prices from a supply-agreement text. "
        "If a footnote corrects or overrides a price, the footnote's corrected "
        "figure is authoritative. Respond with ONLY a JSON array, no markdown and "
        'no prose. Each element: {"item_code": "FRH-XXX", "contracted_unit_price": number}.'
    )
    payload = json.dumps({
        "model": model, "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": contract_text},
        ],
    }).encode()

    req = urllib.request.Request(
        GROQ_URL, data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            return {"performed": False, "reason": "Malformed LLM response structure"}
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
        return {"performed": False, "reason": f"API call failed: {exc}"}

    cleaned = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
    try:
        extracted = json.loads(cleaned)
        llm_prices = {
            str(row["item_code"]).strip(): Decimal(str(row["contracted_unit_price"]))
            for row in extracted
        }
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        return {"performed": False, "reason": f"Could not parse model output: {exc}"}

    mismatches, agreements = [], 0
    for code, det_price in deterministic_prices.items():
        llm_price = llm_prices.get(code)
        if llm_price is None:
            mismatches.append({"item_code": code, "deterministic": float(det_price), "llm": None})
        elif abs(llm_price - det_price) > PENNY:
            mismatches.append({"item_code": code, "deterministic": float(det_price), "llm": float(llm_price)})
        else:
            agreements += 1

    return {
        "performed": True, "model": model, "items_checked": len(deterministic_prices),
        "agreements": agreements, "mismatches": mismatches,
        "verdict": (
            "Model agrees with the deterministic parse on all items."
            if not mismatches else
            f"{len(mismatches)} item(s) disagree — flagged for human review. "
            "Deterministic values were used regardless."
        ),
    }


# --------------------------------------------------------------------------- #
# Output assembly
# --------------------------------------------------------------------------- #

def build_output(
    contract_meta: dict[str, Optional[str]],
    invoice_meta: dict[str, str],
    contract: dict[str, ContractItem],
    invoice_lines: list[InvoiceLine],
    results: list[Result],
    invoice_date: Optional[date],
    threshold_pct: Decimal,
    crosscheck: Optional[dict],
) -> dict:
    qty_by_code = {l.code: l.qty for l in invoice_lines}

    total_overcharge = total_undercharge = Decimal(0)
    for r in results:
        if r.contracted_price is None:
            continue
        qty = qty_by_code.get(r.item_code, Decimal(0))
        diff = (r.invoiced_price - r.contracted_price) * qty
        if r.direction == "OVERCHARGE":
            total_overcharge += diff
        elif r.direction == "UNDERCHARGE":
            total_undercharge += -diff

    line_items = []
    for r in results:
        line_items.append({
            "item_code": r.item_code,
            "item_name": r.item_name,
            "unit": r.unit,
            "qty": float(r.qty),
            "contracted_price": float(_q2(r.contracted_price)) if r.contracted_price is not None else None,
            "invoiced_price": float(_q2(r.invoiced_price)),
            "variance_pct": float(_q2(r.variance_pct)) if r.variance_pct is not None else None,
            "direction": r.direction,
            "flag": r.flag,
            "notes": r.notes or None,
        })

    # Coverage + party consistency (honest cross-checks, not pass/fail).
    invoiced_codes = {l.code for l in invoice_lines}
    contract_codes = set(contract)
    consistency: list[str] = []
    inv_sup, con_sup = invoice_meta.get("Supplier"), contract_meta.get("supplier")
    inv_buy, con_buy = invoice_meta.get("Buyer"), contract_meta.get("buyer")
    if con_sup and inv_sup and con_sup != inv_sup:
        consistency.append(f"Supplier mismatch: contract '{con_sup}' vs invoice '{inv_sup}'.")
    if con_buy and inv_buy and con_buy != inv_buy:
        consistency.append(f"Buyer mismatch: contract '{con_buy}' vs invoice '{inv_buy}'.")

    return {
        "metadata": {
            "contract_reference": contract_meta.get("contract_reference"),
            "supplier": con_sup or inv_sup,
            "buyer": con_buy or inv_buy,
            "invoice_number": invoice_meta.get("Invoice Number"),
            "invoice_date": invoice_date.isoformat() if invoice_date else None,
            "variance_threshold_pct": float(threshold_pct),
            "flag_rule": "FAIL = invoiced price exceeds contracted price by more than the threshold (overcharge only).",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "summary": {
            "line_items": len(results),
            "passed": sum(1 for r in results if r.flag == "PASS"),
            "failed": sum(1 for r in results if r.flag == "FAIL"),
            "review": sum(1 for r in results if r.flag == "REVIEW"),
            "overcharged_lines": sum(1 for r in results if r.direction == "OVERCHARGE"),
            "undercharged_lines": sum(1 for r in results if r.direction == "UNDERCHARGE"),
            "exact_match_lines": sum(1 for r in results if r.direction == "MATCH"),
            "total_overcharge_gbp_ex_vat": float(_q2(total_overcharge)),
            "total_undercharge_gbp_ex_vat": float(_q2(total_undercharge)),
            "net_price_difference_gbp_ex_vat": float(_q2(total_overcharge - total_undercharge)),
        },
        "consistency_checks": {
            "contract_items_not_on_invoice": sorted(contract_codes - invoiced_codes),
            "invoice_items_not_in_contract": sorted(invoiced_codes - contract_codes),
            "party_warnings": consistency or None,
        },
        "line_items": line_items,
        **({"llm_crosscheck": crosscheck} if crosscheck is not None else {}),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--contract", default=None)
    parser.add_argument("--invoice", default=None)

    parser.add_argument("--output", default="discrepancies.json")
    parser.add_argument(
        "--threshold",
        type=Decimal,
        default=DEFAULT_THRESHOLD_PCT,
        help="Percent threshold. Default is 0.5 (meaning 0.5 percent).",
    )
    parser.add_argument("--llm-crosscheck", action="store_true")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)

    args = parser.parse_args(argv)

    # ---------------- AUTO-DETECT INPUT FILES ---------------- #
    if args.contract is None or args.invoice is None:
        files = os.listdir(".")

        pdfs = [f for f in files if f.lower().endswith(".pdf")]
        csvs = [f for f in files if f.lower().endswith(".csv")]

        if len(pdfs) == 1:
            args.contract = pdfs[0]
        if len(csvs) == 1:
            args.invoice = csvs[0]

    if not args.contract or not args.invoice:
        log.error("Missing input files.")
        log.error(f"PDFs found: {pdfs}")
        log.error(f"CSVs found: {csvs}")
        return 2

    # ---------------- SAFE FILE CHECK ---------------- #
    for path in [args.contract, args.invoice]:
        if not os.path.isfile(path):
            log.error("File not found: %s", path)
            log.error("Tip: run from folder containing files or pass full path")
            return 2
        

    lines = extract_contract_lines(args.contract)
    contract_meta = parse_contract_metadata(lines)
    contract = parse_contract_table(lines)
    overrides = parse_footnote_overrides(lines)

    invoice_meta, invoice_date, invoice_lines = parse_invoice(args.invoice)

    results = compare(contract, overrides, invoice_lines, invoice_date, args.threshold)

    crosscheck = None
    if args.llm_crosscheck:
        det_prices = {
            code: (overrides[code].price if code in overrides else item.price)
            for code, item in contract.items()
        }
        crosscheck = llm_crosscheck("\n".join(lines), det_prices, args.llm_model)
        log.info("Cross-check: %s", crosscheck.get("verdict") or crosscheck.get("reason"))

    output = build_output(
        contract_meta, invoice_meta, contract, invoice_lines, results,
        invoice_date, args.threshold, crosscheck,
    )

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    s = output["summary"]
    log.info(
        "Done: %d items | %d FAIL, %d PASS, %d REVIEW | over %d / under %d / match %d | "
        "overcharge GBP %.2f, undercharge GBP %.2f. Wrote %s",
        s["line_items"], s["failed"], s["passed"], s["review"],
        s["overcharged_lines"], s["undercharged_lines"], s["exact_match_lines"],
        s["total_overcharge_gbp_ex_vat"], s["total_undercharge_gbp_ex_vat"], args.output,
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
