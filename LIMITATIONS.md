# Scientific Scope, Regulatory Disclaimers, and Limitations — F3-Tax

This document states the architectural boundaries, legal disclaimers, and empirical
limitations of **F3-Tax** in accordance with open-science transparency standards.

## 1. Complementary Audit Layer — Not a Statutory Tax Engine

F3-Tax is designed strictly as a **complementary pre-filing semantic auditing and
illustrative simulation layer**. It does **not** replace, supersede, or constitute an
official implementation of the **Calculadora de Tributos oficial da Receita Federal do
Brasil (RFB)** (the official open-source Dual VAT calculation engine maintained for the
Brazilian Tax Reform under Constitutional Amendment **EC 132/2023** and Complementary Law
**LC 214/2025**).

- **Illustrative Tax Rates Only:** The reference rates commonly cited in public policy
  studies (e.g., 8.8% CBS and 17.7% IBS, totaling 26.5%) are implemented exclusively as
  configurable parameters inside an illustrative `TaxSimulationProfile` object—never as
  hardcoded universal statutory law.
- **Omitted Statutory Complexity:** Real-world Brazilian Dual VAT computation under
  LC 214/2025 depends on dynamic tax classification codes (`cClassTrib`), differentiated
  regimes (e.g., *Cesta Básica Nacional* 0% rate, 60% and 30% reductions for health,
  education, and agricultural inputs), Selective Tax (*Imposto Seletivo*, IS), municipal
  and state destination rules, credit accumulation rules, and multi-year transition
  schedules (2026–2033). Production tax determination **must** delegate final tax
  calculation to the official RFB engine and certified fiscal ERP modules.

## 2. No Guarantee of 100% Classification or Semantic Accuracy

Although Grammar-Constrained Decoding (GBNF) enforces **100% syntactic adherence** to the
JSON output schema (`TaxSemanticOutput`), **syntactic validity does not imply semantic
truth or legal correctness**:

- **100% fiscal accuracy is NOT guaranteed.** A 4-bit quantized 3-billion-parameter Small
  Language Model (`Qwen2.5-3B-Instruct-Q4_K_M`) remains susceptible to fine-grained
  classification errors (e.g., distinguishing closely related NCM subheadings within the
  same TIPI chapter), incomplete ERP descriptions, and lexical mismatches.
- **Reduced Parametric Reliance, Not Zero Error:** Local SQLite TIPI RAG reduces reliance
  on parametric regulatory recall by grounding the prompt in official TIPI text and
  FTS5/BM25 lexical candidates, but cannot eliminate semantic misinterpretation or
  retrieval misses when ERP strings use non-standard jargon.
- **Mandatory Human-in-the-Loop Governance:** F3-Tax enforces an explicit abstention
  channel (`needs_human_review: bool`) to route underspecified, ambiguous, or blocked
  cases (such as attempted self-corrections identical to the original NCM) to qualified
  tax accountants. All automated NCM correction suggestions must undergo human validation
  before modifying ERP master catalogs or issuing NF-e documents.

## 3. TIPI Database Coverage and Temporal Vigency

- The bundled `data/tipi_official_v2026.sqlite` catalog contains a curated, versioned
  subset of real Brazilian NCM codes with temporal vigency metadata (`vigencia_inicio`,
  `vigencia_fim`, `ato_legal`, `tipi_version`) designed for controlled, reproducible
  benchmarking.
- Production deployments must ingest and periodically synchronize the complete official
  TIPI/NCM schedule (~10,400+ active codes) published by the Receita Federal do Brasil and
  CAMEX/GECEX resolutions, honoring start/end effective dates (`vigencia_inicio` /
  `vigencia_fim`) relative to each invoice's emission timestamp (`dhEmi`).

## 4. Synthetic Benchmark Limitations

- The 300-case evaluation suite (`data/benchmark_300_cases.json`) is synthetically
  constructed to rigorously probe five controlled regimes (coherent items, gross errors,
  fine-grained intra-chapter errors, ambiguous descriptions, and non-existent TIPI NCMs)
  without exposing confidential taxpayer invoices protected under Brazil's LGPD.
- Synthetic ERP noise cannot capture the full long-tail distribution of real SME
  catalogs, multi-item fiscal kits, or sector-specific technical nomenclature.

## 5. Memory Profiling and Native Allocation Transparency

- Python's `tracemalloc` measures **only Python heap allocations** and does not observe
  native C allocations made inside `libxml2` (`lxml`), `sqlite3`, or `llama.cpp`
  (GGUF weights and KV cache).
- Accordingly, F3-Tax explicitly reports **low-memory overhead** rather than
  "zero-RAM-overhead", and `src/nfe_ingestion.py` jointly profiles both `tracemalloc`
  (Python heap) and `psutil` process Resident Set Size (native RSS) to avoid misleading
  memory claims.

## 6. CPU-Only Edge Throughput Bounds

- Running 3B-parameter quantized inference strictly on CPU (`n_gpu_layers=0`) yields
  multi-second per-item latency. F3-Tax is intended for **asynchronous batch auditing**,
  pre-filing overnight reconciliation, and SKU master-catalog deduplication rather than
  sub-100ms synchronous point-of-sale checkout.
