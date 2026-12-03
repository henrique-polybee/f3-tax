# F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices

[![Release: v1.0.0](https://img.shields.io/badge/release-v1.0.0-brightgreen.svg)](https://github.com/henrique-polybee/f3-tax/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24798344.svg)](https://doi.org/10.5281/zenodo.24798344)

Official open-science repository (**Release `v1.0.0`**, 2026-12-03) for the preprint:  
**"F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices"**  
*(Polybee AI Research Laboratory)*

> **Regulatory & Experimental Scope Notice:** F3-Tax is a **complementary asynchronous batch semantic auditing and illustrative simulation layer** designed to operate upstream of—never replace—the official open-source **Calculadora de Tributos da Receita Federal do Brasil** (EC 132/2023, LC 214/2025, LC 227/2026; official portal [piloto-cbs.tributos.gov.br](https://piloto-cbs.tributos.gov.br/), GitHub repository [ReceitaFederal/calculadora-rtc-regime-regular](https://github.com/ReceitaFederal/calculadora-rtc-regime-regular)). The bundled SQLite catalog (`data/tipi_official_v2026.sqlite`, tagged `TIPI_2026.1` / `vigencia_inicio=2026-01-01`) is an earlier **manually curated SH-2022 experimental subset of 81 NCMs across 21 chapters** (~0.77% of the 10,516 active codes in the official RFB TIPI consolidated through November 2026 / ADE RFB nº 5/2026; 81/81 codes verified active on 2026-12-01), not a full automated import of the official TIPI. **100% classification accuracy is not guaranteed**, and neither proposed nor abstained NCM codes are legally validated. See [LIMITATIONS.md](LIMITATIONS.md) for full details.

## Architecture Overview

F3-Tax decouples semantic NCM auditing from catalog lookup and base-10 arithmetic across four CPU-only stages tailored to commodity 16 GiB edge workstations (all reported accuracy, precision, and recall metrics measure agreement strictly against the benchmark's synthetic labels, not legal NCM validation):

1. **Bounded-Memory Streaming XML Ingestion (`src/nfe_ingestion.py`):** Streaming parser over `lxml.etree.iterparse` with immediate backward sibling DOM pruning, dynamic XML namespace resolution, and dual memory profiling (`tracemalloc` Python heap + `psutil` native process RSS). Under the tested 50–1,000 synthetic XML benchmark (25 items/NF-e, `batch_size=64`), peak Python heap stabilizes at 636.9 KiB (1.0002×) and native RSS at 67.25 MiB (1.0018×), ingesting 25,000 items in 20.9006 s (1,196.14 items/s, 836.02 µs/item).
2. **Local Symbolic TIPI Subset & FTS5/BM25 Retriever (`src/symbolic_engine.py`):**
   - Versioned SQLite catalog (`data/tipi_official_v2026.sqlite`, 81 curated NCMs across 21 chapters) with `WITHOUT ROWID` exact lookup (`~6.9 µs` median) and SQLite FTS5/BM25 lexical fallback (`~71.5 µs` isolated median; `253.5 µs` in-situ Config D RAG median).
   - Explicitly separates presence in the experimental subset (`IN_EXPERIMENTAL_CATALOG` / `NOT_IN_EXPERIMENTAL_CATALOG`) from confirmation against the full official RFB TIPI schedule.
   - Configurable illustrative `TaxSimulationProfile` (`decimal.Decimal` + `ROUND_HALF_UP` + anti-`float` runtime `TypeError` guard), withheld (`None`) on abstained or error states.
3. **CPU-Only Neural Auditor & Hardened Guardrails (`src/neuro_router.py`):**
   - Runs `Qwen2.5-3B-Instruct-Q4_K_M` (`Qwen/Qwen2.5-3B-Instruct-GGUF`, immutable revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, peaking at `3,390.80 MiB` / `3.311 GiB` sampled RSS and `3,406.03 MiB` / `3.326 GiB` OS peak working set during a live 10-item stratified execution).
   - Hardened deterministic guardrails (`evaluate_raw_output_with_guards`): enforces `is_ncm_coherent=False & corrected_ncm=None => needs_human_review=True`, blocks `CORRECTED` without a valid non-identical catalog-verified `proposed_ncm`, routes unverifiable codes to human review, and maps inference failures, truncation, invalid JSON, and insufficient inputs to explicit error states (`INFERENCE_ERROR`, `INVALID_OUTPUT_ERROR`, `INSUFFICIENT_INPUT_ERROR`).
   - **Negative/Nuanced GBNF, Lexical & Sensitivity Findings Preserved:** Runtime auditing confirms GBNF was active in Configs C/D, yet yielded zero incremental accuracy gain over unconstrained JSON prompting (91.25% exact NCM in both B and D; 299/300 identical raw outputs) while adding +1.33 s median latency. A standalone ERP-expanded FTS5/BM25 baseline achieves 90.62% top-1 (99.38% Recall@3) on the 160 error cases in 76.5 µs (no statistically significant difference detected vs. B/D on top-1 error lookup, McNemar $p=1.000$; non-equivalent retrieval-only task). A post-hoc sensitivity analysis excluding the 22 flagged cases (`results/v2_sensitivity_excluding_22.json`, $n=278$) preserves all directional conclusions (`134/147 = 91.16%`).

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
│   ├── run_sensitivity_analysis_v2.py # Post-hoc sensitivity analysis excluding 22 flagged cases
│   ├── profile_stages_and_rss.py    # Separated stage latency (mean/med/p95) & live 10-item RSS profiler
│   └── build_manifest_and_arxiv_pkg.py # Cryptographic SHA-256 manifest & self-contained arXiv tarball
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
│   ├── v2_sensitivity_excluding_22.json # Post-hoc sensitivity analysis (n=278, excluding 22 flagged cases)
│   ├── v2_latency_memory_profile.json   # Separated stage timings & live 10-item neural process RSS
│   └── hashes_manifest.json         # Canonical LF SHA-256 manifest (+ preserved historical CRLF hashes)
├── tests/
│   └── test_f3_tax.py               # Automated unit, guardrail, error-state & cross-platform hash tests
├── paper/
│   ├── archive_8ecb33a/             # Preserved original .tex snapshot (commit 8ecb33a)
│   ├── f3_tax_arxiv_manuscript.tex  # Official v1.0.0 self-contained LaTeX manuscript
│   ├── f3_tax_arxiv_manuscript.pdf  # Compiled & visually verified 10-page v1.0.0 preprint PDF
│   └── f3_tax_arxiv_rc.tar.gz       # Self-contained arXiv source package (main.tex + README_ARXIV.txt)
├── .gitattributes                   # Canonical LF enforcement for cross-platform SHA-256 portability
├── requirements-lock.txt            # Exact pinned dependency versions
├── LICENSE / CITATION.cff / CHANGELOG.md / LIMITATIONS.md / REPRODUCIBILITY.md
```

## Quick Start

```bash
git clone https://github.com/henrique-polybee/f3-tax.git
cd f3-tax
git checkout v1.0.0

pip install -r requirements-lock.txt

# 1. Run all automated invariant, guardrail, error-state & cross-platform hash portability tests
python -m pytest -v tests/

# 2. Deterministically reprocess the preserved 1,200 records & compute CIs / paired tests
python benchmarks/reprocess_and_evaluate_v2.py

# 3. Run standalone SQLite FTS5/BM25 baseline, catalog audit & post-hoc sensitivity (excl. 22)
python benchmarks/run_lexical_baseline.py
python benchmarks/audit_catalog_and_labels.py
python benchmarks/run_sensitivity_analysis_v2.py

# 4. Run GBNF runtime audit & separated latency + live 10-item neural RSS profiling
python benchmarks/audit_gbnf_runtime.py
python benchmarks/profile_stages_and_rss.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full reproduction commands from tag `v1.0.0`, canonical LF vs. historical CRLF hash verification, pinned model revision/SHA-256, and hardware caveats. See [CHANGELOG.md](CHANGELOG.md) for release history.

## Cite the Software

Cite the [Zenodo record for v1.0.0](https://zenodo.org/records/24798345) using the DOI for that version, [10.5281/zenodo.24798345](https://doi.org/10.5281/zenodo.24798345).

Oliveira, H. (2026). *F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24798345
