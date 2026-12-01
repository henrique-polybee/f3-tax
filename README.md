# F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

Official open-science repository for the arXiv preprint:  
**"F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian Fiscal Invoice Auditing on CPU-Only Edge Devices"**  
*(Polybee AI Research Laboratory)*

> **Regulatory Scope Notice:** F3-Tax is a **complementary semantic auditing and illustrative simulation layer** designed to operate alongside—never replace—the official open-source **Calculadora de Tributos da Receita Federal do Brasil** (EC 132/2023, LC 214/2025). **100% classification accuracy is not guaranteed**; human-in-the-loop review (`needs_human_review`) is mandatory for production fiscal compliance. See [LIMITATIONS.md](LIMITATIONS.md) for full details.

## Architecture Overview

F3-Tax decouples semantic NCM auditing from regulatory lookup and base-10 financial arithmetic across three CPU-only stages tailored to commodity 16 GB edge workstations:

1. **Streaming XML Ingestion (`src/nfe_ingestion.py`):** Low-memory $O(1)$ streaming parser over `lxml.etree.iterparse` with immediate backward sibling DOM pruning, dynamic XML namespace resolution, and dual memory profiling (`tracemalloc` Python heap + `psutil` native process RSS to account for `libxml2` allocations).
2. **Local Symbolic TIPI RAG & Illustrative Arithmetic (`src/symbolic_engine.py`):**
   - Versioned SQLite catalog (`data/tipi_official_v2026.sqlite`) storing official TIPI descriptions with temporal vigency metadata (`vigencia_inicio`, `vigencia_fim`, `ato_legal`) in a `WITHOUT ROWID` covering index.
   - Automatic **SQLite FTS5 (BM25)** lexical fallback to retrieve candidate NCMs whenever an invoice declares an invalid/non-existent NCM (and to ground candidate correction choices).
   - Configurable, explicitly illustrative `TaxSimulationProfile` (`decimal.Decimal` + `ROUND_HALF_UP` + anti-`float` runtime `TypeError` guard), cleanly decoupled from statutory RFB tax determination.
3. **Grammar-Constrained Neural Auditor (`src/neuro_router.py`):** CPU-only `Qwen2.5-3B-Instruct-Q4_K_M` via `llama-cpp-python` using **Grammar-Constrained Decoding (GBNF)** compiled from Pydantic v2 (`TaxSemanticOutput`), enforcing:
   - explicit abstention via `needs_human_review: bool`,
   - strict `^[0-9]{8}$` validation on `corrected_ncm`, and
   - hard blocking of self-referential corrections identical to the invoice's original NCM.

## Repository Layout

```text
├── src/
│   ├── nfe_ingestion.py           # Streaming NF-e parser & dual memory benchmark
│   ├── symbolic_engine.py         # TIPI v2026 SQLite RAG (exact + FTS5/BM25) & Decimal engine
│   └── neuro_router.py            # CPU-only SLM router with GBNF & abstention guards
├── data/
│   ├── build_datasets.py          # Deterministic builder for TIPI SQLite & 300-case dataset
│   ├── tipi_official_v2026.sqlite # Versioned TIPI table + FTS5 virtual index
│   └── benchmark_300_cases.json   # 300 stratified NF-e audit cases (100/60/80/40/20)
├── benchmarks/
│   └── run_semantic_ablation.py   # 4-config ablation study (A, B, C, D) over 300 cases
├── results/
│   ├── ablation_metrics.csv       # Ablation summary table
│   └── lxml_benchmark_results.json# Dual tracemalloc + psutil RSS benchmark log
├── tests/
│   └── test_f3_tax.py             # Unit and architectural invariant tests
├── paper/
│   └── f3_tax_arxiv_manuscript.tex# arXiv LaTeX manuscript
├── docs/
│   └── ARCHITECTURE.md            # Component contracts and dataflow documentation
├── LICENSE                        # MIT License
├── CITATION.cff                   # Citation File Format metadata
├── LIMITATIONS.md                 # Regulatory disclaimers & scientific limitations
└── REPRODUCIBILITY.md             # Exact reproduction instructions
```

## Quick Start

```bash
pip install lxml pydantic psutil huggingface-hub pytest
pip install llama-cpp-python \
  --only-binary=llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 1. Run unit & invariant tests
pytest -v tests/

# 2. Run streaming lxml dual-memory benchmark (Python Heap + Native RSS)
python src/nfe_ingestion.py

# 3. Run symbolic SQLite TIPI + FTS5/BM25 + Decimal arithmetic benchmark
python src/symbolic_engine.py

# 4. Run 300-case 4-configuration ablation study (A/B/C/D)
python benchmarks/run_semantic_ablation.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full reproduction details and [CITATION.cff](CITATION.cff) for citation metadata.
