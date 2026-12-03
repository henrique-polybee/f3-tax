# F3-Tax Technical Architecture

## End-to-End Neuro-Symbolic Dataflow

```text
NF-e XML Files
   │
   ▼
[1. src/nfe_ingestion.py]
   Streaming lxml.etree.iterparse + backward sibling DOM pruning
   Dual profiling: Python Heap (tracemalloc) + Native Process RSS (psutil)
   │  NFeBatchItem (strict Pydantic v2, Decimal qCom/vProd)
   ▼
[2. src/symbolic_engine.py — NcmLookupService]
   SQLite tipi_official_v2026.sqlite (curated 81-NCM / 21-chapter subset)
   ├─ Exact NCM hit    ──► Subset description + selective FTS5/BM25 candidates
   └─ Absent in subset ──► SQLite FTS5 (BM25) lexical fallback over xProd
   │  Grounded RAG context (top-3 candidates injected into prompt)
   ▼
[3. src/neuro_router.py — NeuroTaxRouter + Deterministic Guardrails]
   Qwen2.5-3B-Instruct-Q4_K_M (CPU-only, T=0.0, optional GBNF)
   Hardened deterministic post-processing (evaluate_raw_output_with_guards):
     - Insufficient input / inference crash / truncation / invalid JSON -> *_ERROR
     - is_ncm_coherent=False & corrected_ncm=None -> mandatory ABSTAINED_HUMAN_REVIEW
     - Identical-to-original NCM correction -> blocked -> ABSTAINED_HUMAN_REVIEW
     - Catalog membership check (81-NCM experimental subset) -> unverifiable -> ABSTAINED_HUMAN_REVIEW
   │  COHERENT | CORRECTED (UNVALIDATED_PROPOSAL) | ABSTAINED_HUMAN_REVIEW | *_ERROR
   ▼
[4. src/symbolic_engine.py — CbsIbsCalculator]
   Complementary illustrative Dual VAT simulation (TaxSimulationProfile)
   100% decimal.Decimal + ROUND_HALF_UP + anti-float TypeError guard
   Withheld (None) on ABSTAINED_HUMAN_REVIEW and *_ERROR states
   (Authoritative tax liability delegates to the official RFB Calculadora de Tributos)
   │
   ▼
FinalTaxDatabaseRecord (JSON)
```

## Key Architectural Invariants

1. **No IEEE 754 `float` in Monetary Paths:** All quantities, unit values, tax rates, and tax amounts are strictly `decimal.Decimal`. Passing any `float` raises `TypeError`.
2. **Configurable Illustrative Tax Profiles:** Tax rates (such as the illustrative 8.8% CBS / 17.7% IBS reference profile) are injected via `TaxSimulationProfile` rather than hardcoded as statutory law.
3. **Hardened Audit State Invariants:**
   - `is_ncm_coherent=False` with `corrected_ncm=None` always implies `needs_human_review=True` (unless an explicit error state applies).
   - No record can receive `audit_status="CORRECTED"` without a valid, non-identical, catalog-verified `proposed_ncm`.
   - `catalog_verification_status` explicitly separates presence in the curated 81-NCM experimental subset (`IN_EXPERIMENTAL_CATALOG`) from confirmation against the full official RFB TIPI nomenclature (~10,400+ codes).
   - `legal_validation_status` never marks proposed or abstained codes as legally validated (`UNVALIDATED_PROPOSAL`, `REQUIRES_HUMAN_ACCOUNTANT_REVIEW`, `ERROR_UNVERIFIED`).
4. **Explicit Error Handling:** Inference exceptions, empty responses, token truncation (`finish_reason="length"` or incomplete JSON), invalid JSON/schema violations, and insufficient inputs map to explicit error states (`INFERENCE_ERROR`, `INVALID_OUTPUT_ERROR`, `INSUFFICIENT_INPUT_ERROR`) with `needs_human_review=True`.
5. **Transparent Memory Accounting:** Bounded $O(1)$ memory applies specifically to streaming `lxml` XML ingestion under tested conditions; end-to-end process RSS during neural inference is measured and reported separately via `psutil`.
