# Reproducibility Guide — F3-Tax

This document specifies the exact software environment, data generation procedure,
and execution commands required to reproduce all empirical results reported in the
F3-Tax manuscript (`paper/f3_tax_arxiv_manuscript.tex`).

## 1. Reference Hardware & Runtime Environment

All baseline and ablation benchmarks were executed on a commodity CPU-only edge workstation:

- **CPU:** Intel Core i7 (11th Generation), 4 physical cores / 8 logical threads (`n_gpu_layers=0`)
- **System RAM:** 16 GB (15.79 GB usable)
- **OS:** Windows 11 (x86_64) — all scripts are cross-platform (Linux / macOS / Windows)
- **Python:** 3.10+ (tested on Python 3.12/3.13)
- **Quantized SLM:** `Qwen2.5-3B-Instruct-Q4_K_M.gguf` (`Qwen/Qwen2.5-3B-Instruct-GGUF`, ~2.10 GB on disk)
- **Decoding Parameters:** `temperature=0.0`, `top_p=1.0`, `n_ctx=1536`, `n_batch=256`, `max_tokens=160`, `use_mmap=True`, `n_gpu_layers=0`

## 2. Environment Setup

```bash
git clone https://github.com/henrique-polybee/f3-tax.git
cd f3-tax

pip install lxml pydantic psutil huggingface-hub pytest
pip install llama-cpp-python \
  --only-binary=llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

## 3. Repository Structure

```text
F3-Tax/
├── src/
│   ├── __init__.py
│   ├── nfe_ingestion.py          # Streaming lxml.iterparse + tracemalloc & psutil RSS profiling
│   ├── symbolic_engine.py        # SQLite TIPI v2026 (exact + FTS5/BM25) + TaxSimulationProfile Decimal engine
│   └── neuro_router.py           # CPU-only Qwen2.5-3B router with Grammar-Constrained Decoding (GBNF)
├── data/
│   ├── build_datasets.py         # Deterministic builder for TIPI SQLite DB and 300-case benchmark
│   ├── tipi_official_v2026.sqlite# Versioned SQLite TIPI catalog (WITHOUT ROWID + FTS5/BM25)
│   └── benchmark_300_cases.json  # 300-case stratified NF-e audit benchmark
├── benchmarks/
│   └── run_semantic_ablation.py  # 4-configuration ablation runner (A, B, C, D) over 300 cases
├── results/
│   ├── ablation_metrics.csv      # Aggregate metrics for configurations A/B/C/D
│   └── lxml_benchmark_results.json # Dual Python Heap + Native RSS ingestion profile
├── tests/
│   └── test_f3_tax.py            # Automated unit and invariant tests (pytest)
├── paper/
│   └── f3_tax_arxiv_manuscript.tex # arXiv LaTeX manuscript
├── docs/
│   └── ARCHITECTURE.md           # Technical architecture and data contracts
├── LICENSE
├── CITATION.cff
├── LIMITATIONS.md
├── REPRODUCIBILITY.md
└── README.md
```

## 4. Step-by-Step Verification & Benchmark Execution

### Step 4.1: Verify Deterministic Artifacts (TIPI SQLite + 300-Case Dataset)

The pre-generated artifacts live in `data/tipi_official_v2026.sqlite` and
`data/benchmark_300_cases.json`. To regenerate them deterministically from scratch:

```bash
python data/build_datasets.py
```

### Step 4.2: Run Unit & Invariant Tests

Validates XML pruning, TIPI vigencia metadata, FTS5/BM25 fallback on unknown NCMs,
anti-float `TypeError` guards, `TaxSimulationProfile` parameterization, strict
`^[0-9]{8}$` NCM regex validation, identical-NCM correction blocking, and abstention
enforcement (`needs_human_review=True`):

```bash
pytest -v tests/
```

### Step 4.3: Run Ingestion Dual-Memory Benchmark (`tracemalloc` + `psutil` RSS)

Profiles both Python heap allocations (`tracemalloc`) and native OS process memory
(`psutil` RSS, capturing `libxml2` C allocations) across 50, 250, and 1,000 synthetic
NF-e XML files (1,250 to 25,000 items):

```bash
python src/nfe_ingestion.py
```

### Step 4.4: Run Symbolic Latency & Exact Decimal Arithmetic Benchmark

Profiles 10,000 indexed SQLite lookups, FTS5/BM25 fallback queries, and 10,000 exact
`decimal.Decimal` calculations under `ILLUSTRATIVE_IVA_DUAL_PROFILE`:

```bash
python src/symbolic_engine.py
```

### Step 4.5: Run the 300-Case Semantic Ablation Study (Configs A, B, C, D)

Executes all 300 stratified benchmark cases across:
- **Config A:** Qwen2.5-3B baseline (no RAG, no GBNF)
- **Config B:** Qwen2.5-3B + SQLite TIPI RAG (exact + FTS5/BM25 fallback, no GBNF)
- **Config C:** Qwen2.5-3B + Grammar-Constrained Decoding (GBNF, no RAG)
- **Config D:** Full F3-Tax (Qwen2.5-3B + SQLite TIPI RAG + GBNF + abstention guards)

```bash
python benchmarks/run_semantic_ablation.py
```

Outputs are written atomically to `results/ablation_metrics.csv` (summary table) and
`results/ablation_predictions.jsonl` (per-case audit logs with resumable checkpointing).

## 5. Determinism & Reporting Integrity

- Greedy decoding (`temperature=0.0`, `top_p=1.0`, fixed `seed=42`) is enforced across all
  ablation runs.
- Raw LLM strings are logged prior to any post-processing so that both **raw** and
  **post-processed** JSON schema validity rates are transparently audited.
- No benchmark result is modified retrospectively; any discrepancy caused by CPU
  architecture, BLAS/AVX instruction sets, or `llama-cpp-python` version should be
  documented alongside hardware metadata.
