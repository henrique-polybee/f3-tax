# F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)

Official open-science repository for the arXiv preprint:  
**"F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices"**  
*(Polybee AI Research Laboratory)*

> **Regulatory & Experimental Scope Notice:** F3-Tax is a **complementary semantic auditing and illustrative simulation layer** designed to operate upstream of—never replace—the official open-source **Calculadora de Tributos da Receita Federal do Brasil** (EC 132/2023, LC 214/2025, LC 227/2026). The bundled SQLite catalog (`data/tipi_official_v2026.sqlite`) is a **manually curated experimental subset of 81 NCMs across 21 chapters** (~0.78% of Brazil's ~10,400+ active TIPI codes), not a full automated import of the official TIPI. **100% classification accuracy is not guaranteed**, and neither proposed nor abstained NCM codes are legally validated. See [LIMITATIONS.md](LIMITATIONS.md) for full details.

## Architecture Overview

F3-Tax decouples semantic NCM auditing from catalog lookup and base-10 arithmetic across four CPU-only stages tailored to commodity 16 GB edge workstations:

1. **Bounded-Memory Streaming XML Ingestion (`src/nfe_ingestion.py`):** Streaming parser over `lxml.etree.iterparse` with immediate backward sibling DOM pruning, dynamic XML namespace resolution, and dual memory profiling (`tracemalloc` Python heap + `psutil` native process RSS). Under the tested 50–1,000 synthetic XML benchmark (25 items/NF-e, `batch_size=64`), peak Python heap stabilizes at 636.9 KiB (1.0002×) and native RSS at 67.25 MiB (1.0018×), ingesting 25,000 items in 20.9006 s (1,196.14 items/s, 836.02 µs/item).
2. **Local Symbolic TIPI Subset & FTS5/BM25 Retriever (`src/symbolic_engine.py`):**
   - Versioned SQLite catalog (`data/tipi_official_v2026.sqlite`, 81 curated NCMs across 21 chapters) with `WITHOUT ROWID` exact lookup (`~6.9 µs` median) and SQLite FTS5/BM25 lexical fallback (`~71.5 µs` isolated median; `253.5 µs` in-situ Config D RAG median).
   - Explicitly separates presence in the experimental subset (`IN_EXPERIMENTAL_CATALOG` / `NOT_IN_EXPERIMENTAL_CATALOG`) from confirmation against the full official RFB TIPI schedule.
   - Configurable illustrative `TaxSimulationProfile` (`decimal.Decimal` + `ROUND_HALF_UP` + anti-`float` runtime `TypeError` guard), withheld (`None`) on abstained or error states.
3. **CPU-Only Neural Auditor & Hardened Guardrails (`src/neuro_router.py`):**
   - Runs `Qwen2.5-3B-Instruct-Q4_K_M` (`Qwen/Qwen2.5-3B-Instruct-GGUF`, immutable revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, peak process RSS `3.311 GB` / OS peak working set `3.326 GB` during 10-item live profiling).
   - Hardened deterministic guardrails (`evaluate_raw_output_with_guards`): enforces `is_ncm_coherent=False & corrected_ncm=None => needs_human_review=True`, blocks `CORRECTED` without a valid non-identical catalog-verified `proposed_ncm`, routes unverifiable codes to human review, and maps inference failures, truncation, invalid JSON, and insufficient inputs to explicit error states (`INFERENCE_ERROR`, `INVALID_OUTPUT_ERROR`, `INSUFFICIENT_INPUT_ERROR`).
   - **Negative/Nuanced GBNF & Lexical Findings Preserved:** Runtime auditing confirms GBNF was active in Configs C/D, yet yielded zero incremental accuracy gain over unconstrained JSON prompting (91.25% exact NCM in both B and D; 299/300 identical raw outputs) while adding +1.33 s median latency. Furthermore, a standalone ERP-expanded FTS5/BM25 baseline achieves 90.62% top-1 (99.38% Recall@3) on the 160 error cases in 76.5 µs (non-equivalent task: retrieval only, without coherence verification or ambiguity abstention).

## Repository Layout

```text
├── src/
│   ├── nfe_ingestion.py             # Streaming NF-e parser & dual memory benchmark
│   ├── symbolic_engine.py           # Curated TIPI subset SQLite RAG, Decimal engine & DB contract
│   └── neuro_router.py              # CPU-only SLM router, GBNF, hardened guardrails & error states
├── data/
│   ├── build_datasets.py            # Deterministic builder for 81-NCM SQLite & 300-case dataset
│   ├── tipi_official_v2026.sqlite   # Preserved 81-NCM / 21-chapter curated experimental subset
│   └── benchmark_300_cases.json     # Preserved 300 stratified NF-e audit cases (100/60/80/40/20)
├── benchmarks/
│   ├── run_semantic_ablation.py     # Original 4-config ablation runner (A, B, C, D)
│   ├── reprocess_and_evaluate_v2.py # Deterministic v2 guardrail reprocessing, matrices, CIs & paired tests
│   ├── run_lexical_baseline.py      # Independent non-neural SQLite FTS5/BM25 baseline (R@1/3/5)
│   ├── audit_gbnf_runtime.py        # GBNF grammar compilation & live runtime enforcement audit
│   ├── audit_catalog_and_labels.py  # 81-NCM provenance, coverage & dubious label audit
│   └── profile_stages_and_rss.py    # Separated stage latency (mean/med/p95) & full neural RSS profiler
├── results/
│   ├── ablation_predictions.jsonl   # PRESERVED original 1,200 raw records (commit 8ecb33a)
│   ├── ablation_metrics.csv         # PRESERVED original summary (commit 8ecb33a)
│   ├── lxml_benchmark_results.json  # PRESERVED dual Heap + RSS ingestion log (commit 8ecb33a)
│   ├── v2_reprocessed_predictions.jsonl # Versioned deterministic v2 reprocessed predictions
│   ├── v2_reprocessed_metrics.json  # Versioned full matrices, CIs (cluster-boot/Wilson) & paired tests
│   ├── v2_reprocessed_metrics.csv   # Compact side-by-side original vs v2 summary table
│   ├── v2_lexical_baseline_metrics.json # Standalone FTS5/BM25 raw & ERP-expanded baseline results
│   ├── v2_gbnf_runtime_audit.json   # Compiled GBNF text, SHA-256 & live enforcement probes
│   ├── v2_catalog_provenance_audit.json # 81-NCM coverage & 22 flagged simplified/dubious labels
│   ├── v2_latency_memory_profile.json   # Separated stage timings & live neural process RSS
│   └── hashes_manifest.json         # Cryptographic SHA-256 manifest of original & v2 artifacts
├── tests/
│   └── test_f3_tax.py               # Automated unit, guardrail, error-state & preservation tests
├── paper/
│   ├── archive_8ecb33a/             # Preserved original .tex snapshot (commit 8ecb33a)
│   ├── F3-Tax arXiv Preprint.pdf    # Preserved original PDF snapshot (commit 8ecb33a)
│   ├── f3_tax_arxiv_manuscript.tex  # Revised arXiv release-candidate LaTeX manuscript
│   └── f3_tax_arxiv_manuscript.pdf  # Compiled & visually inspected release-candidate PDF
├── requirements-lock.txt            # Exact pinned dependency versions
├── LICENSE / CITATION.cff / LIMITATIONS.md / REPRODUCIBILITY.md
```

## Quick Start

```bash
pip install -r requirements-lock.txt

# 1. Run all automated invariant, guardrail, error-state & preservation tests
python -m pytest -v tests/

# 2. Deterministically reprocess the preserved 1,200 records & compute CIs / paired tests
python benchmarks/reprocess_and_evaluate_v2.py

# 3. Run standalone SQLite FTS5/BM25 lexical baseline & catalog provenance audit
python benchmarks/run_lexical_baseline.py
python benchmarks/audit_catalog_and_labels.py

# 4. Run GBNF runtime audit & separated latency + live neural RSS profiling
python benchmarks/audit_gbnf_runtime.py
python benchmarks/profile_stages_and_rss.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full reproduction commands, pinned model revision/SHA-256, and hardware caveats.
