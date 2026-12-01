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
   SQLite tipi_official_v2026.sqlite (WITHOUT ROWID + vigencia metadata)
   ├─ Exact NCM hit  ──► Official TIPI description + top-K FTS5/BM25 candidates
   └─ Missing NCM    ──► SQLite FTS5 (BM25) lexical fallback over xProd
   │  Grounded RAG context
   ▼
[3. src/neuro_router.py — NeuroTaxRouter]
   Qwen2.5-3B-Instruct-Q4_K_M (CPU-only, T=0.0)
   Grammar-Constrained Decoding (GBNF) -> TaxSemanticOutput:
     - clean_description: str
     - is_ncm_coherent: bool
     - needs_human_review: bool   (forces abstention on ambiguous/blocked items)
     - corrected_ncm: Optional[str] (strict ^[0-9]{8}$, blocked if == original_ncm)
     - reasoning: str (<= 150 chars)
   │  Validated audit verdict or ABSTAINED_HUMAN_REVIEW
   ▼
[4. src/symbolic_engine.py — CbsIbsCalculator]
   Complementary illustrative Dual VAT simulation (TaxSimulationProfile)
   100% decimal.Decimal + ROUND_HALF_UP + anti-float TypeError guard
   (Production statutory liability delegates to the official RFB Calculadora de Tributos)
   │
   ▼
FinalTaxDatabaseRecord (JSON)
```

## Key Architectural Invariants

1. **No IEEE 754 `float` in Monetary Paths:** All quantities, unit values, tax rates, and tax amounts are strictly `decimal.Decimal`. Passing any `float` raises `TypeError`.
2. **Configurable Illustrative Tax Profiles:** Tax rates (such as the illustrative 8.8% CBS / 17.7% IBS reference profile) are injected via `TaxSimulationProfile` rather than hardcoded as statutory law.
3. **Abstention-First Safety:** Whenever `needs_human_review=True` or a model attempts an invalid/identical NCM correction, the pipeline withholds automated reclassification and flags the record for human fiscal review.
4. **Transparent Memory Accounting:** Native `libxml2` C allocations are tracked via `psutil` RSS alongside `tracemalloc` Python heap peaks.
