# Reproducibility Guide — F3-Tax (Official Release v1.0.0)

This document specifies the exact software dependencies, immutable release tag (`v1.0.0`,
released `2026-12-03`), immutable model revision and SHA-256 digest, cross-platform
cryptographic artifact manifest, runtime configuration, and commands required to reproduce
every empirical table and audit claim in `paper/f3_tax_arxiv_manuscript.tex`.
Scientific acceptance was granted on commit `0a100cdf94b25c762e20d5438c325b07c581eece`
(branch `review/major-revision`, merged into `main` and tagged `v1.0.0` with `.gitattributes`
canonical LF hash portability and release metadata).

## 1. Experimental Hardware & Software Environment

All benchmarks, runtime audits, and live RSS measurements were executed on a commodity
CPU-only workstation:

- **CPU:** Intel Core i7 (11th Gen, `Intel64 Family 6 Model 140 Stepping 1`), 4 physical cores / 8 logical threads (`n_gpu_layers=0`)
- **System RAM:** 16 GiB (15.79 GiB usable)
- **OS:** Windows 11 (`Windows-11-10.0.26200-SP0`, x86_64)
- **Python:** `3.14.0`
- **SQLite:** `3.50.4` (with FTS5 enabled)
- **Exact Dependencies:** Pinned in [`requirements-lock.txt`](requirements-lock.txt):
  - `llama_cpp_python==0.3.38`
  - `lxml==6.2.1`
  - `pydantic==2.12.4` (`pydantic_core==2.41.5`)
  - `psutil==7.2.2`
  - `huggingface_hub==1.11.0`
  - `numpy==2.3.5`
  - `pytest==9.0.1`
  - `pypdf==6.4.1`

## 2. Immutable Model Artifact & Runtime Configuration

- **HuggingFace Repository:** `Qwen/Qwen2.5-3B-Instruct-GGUF`
- **Immutable Commit Revision:** `7dabda4d13d513e3e842b20f0d435c732f172cbe`
- **GGUF File:** `qwen2.5-3b-instruct-q4_k_m.gguf` (`2,104,932,768` bytes; `2,007.42 MiB` / `1.96 GiB`)
- **GGUF SHA-256:** `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`
- **llama.cpp Runtime Configuration:**
  - `n_gpu_layers=0` (strictly CPU-only)
  - `n_ctx=1536`, `n_batch=256`, `max_tokens=160`
  - `n_threads=4`, `n_threads_batch=8`
  - `temperature=0.0`, `top_p=1.0`, `seed=42`
  - `use_mmap=True`, `use_mlock=False`
- **GBNF Compilation:** `LlamaGrammar.from_json_schema(...)` over `TaxSemanticOutput`
  (compiled GBNF SHA-256: `5e4f70dffafb027b048b1820c51ce6556fe287b1707bcc1bc7952d4d69a1dae9`,
  logged verbatim in `results/v2_gbnf_runtime_audit.json`).
- **Retrieval `top_k` Alignment Note:** `benchmarks/run_semantic_ablation.py` queried
  `lookup_with_fts5_fallback(..., top_k=3)`, whereas `src/neuro_router.py:process_nfe_batch`
  queries `top_k=5`; in both cases `build_rag_validation_prompt` injects at most
  `candidates[:3]` into the prompt. Both `top_k=3` and `top_k=5` latencies are profiled
  separately in `results/v2_latency_memory_profile.json`.

## 3. Environment Setup

```bash
git clone https://github.com/henrique-polybee/f3-tax.git
cd f3-tax
git checkout v1.0.0

# Install exact pinned CPU dependencies
pip install lxml==6.2.1 pydantic==2.12.4 psutil==7.2.2 huggingface_hub==1.11.0 numpy==2.3.5 pytest==9.0.1 pypdf==6.4.1
pip install llama-cpp-python==0.3.38 \
  --only-binary=llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

*(For historical provenance, the pre-release scientific audit branch `review/major-revision`
and approved scientific commit `0a100cdf94b25c762e20d5438c325b07c581eece` remain preserved
in Git history; all external reproduction should check out the immutable tag `v1.0.0`.)*

## 4. Exact Reproduction Commands

### Step 4.1: Verify Original Artifact Integrity & Run Automated Test Suite

Verifies SHA-256 integrity of all preserved `8ecb33a` artifacts and tests all hardened
guardrails, catalog-membership checks, error states, and anti-float invariants:

```bash
python -m pytest -v tests/
```

### Step 4.2: Reproduce v2 Deterministic Reprocessing, Decision Matrices, CIs & Paired Tests

Deterministically reprocesses the preserved 1,200 raw model outputs in
`results/ablation_predictions.jsonl` (canonical Git LF SHA-256
`9ac5e61efa56712b3202ba219cd80ccfcc3e542ec92d218da09a10b16b758749`; preserved historical
Windows CRLF SHA-256 `e84925008731430996f2eee1a8ee3211aa0d4e5434a7a5075ef96d64fd193186`,
100% logically identical under `\r\n -> \n`) without modifying prompts, retrieval, or weights:

```bash
python benchmarks/reprocess_and_evaluate_v2.py
```

Outputs: `results/v2_reprocessed_predictions.jsonl`, `results/v2_reprocessed_metrics.json`,
`results/v2_reprocessed_metrics.csv`.

### Step 4.3: Reproduce Independent SQLite FTS5/BM25 Lexical Baseline, Catalog Audit & Post-Hoc Sensitivity Analysis

```bash
python benchmarks/run_lexical_baseline.py
python benchmarks/audit_catalog_and_labels.py
python benchmarks/run_sensitivity_analysis_v2.py
```

Outputs: `results/v2_lexical_baseline_metrics.json`,
`results/v2_lexical_baseline_predictions.jsonl`, `results/v2_catalog_provenance_audit.json`,
`results/v2_sensitivity_excluding_22.json` (post-hoc sensitivity analysis excluding the 22 flagged cases over the preserved raw outputs; does not alter labels or replace the primary 300-case evaluation).

### Step 4.4: Reproduce GBNF Compilation & Live Runtime Enforcement Audit

```bash
python benchmarks/audit_gbnf_runtime.py
```

Output: `results/v2_gbnf_runtime_audit.json`.

### Step 4.5: Reproduce Separated Stage Latency & Live 10-Item Neural Execution RSS Profile

```bash
python benchmarks/profile_stages_and_rss.py
```

Output: `results/v2_latency_memory_profile.json` (reports directly measured per-stage medians, means, and p95 latencies separately from aggregated stage-sum estimates, plus the live 10-item neural RSS trace in MiB/GiB).

### Step 4.6: Rebuild Cryptographic Hash Manifest & Self-Contained arXiv Package

```bash
python benchmarks/build_manifest_and_arxiv_pkg.py
```

Outputs: `results/hashes_manifest.json`, `paper/arxiv_release_candidate/`, and `paper/f3_tax_arxiv_rc.tar.gz`.

### Step 4.7: Optional Full Re-Run of the 1,200-Inference Ablation or Ingestion Benchmark

The preserved artifacts from commit `8ecb33a` (`results/ablation_predictions.jsonl`,
`results/ablation_metrics.csv`, `results/lxml_benchmark_results.json`) are kept intact
for auditability. To execute a fresh controlled run into separate paths:

```bash
python src/nfe_ingestion.py
python benchmarks/run_semantic_ablation.py --no-resume
```

## 5. Artifact Hash Manifest, Cross-Platform LF Portability & Determinism Caveat

- **Canonical LF Standardization (`.gitattributes`):** Release `v1.0.0` enforces canonical
  LF (`\n`) line endings for all textual files across Linux, macOS, and Windows via
  [`.gitattributes`](.gitattributes), while marking binary artifacts (`*.sqlite`, `*.pdf`,
  `*.tar.gz`, `*.gguf`) as `binary`.
- **Historical CRLF vs. Canonical LF Reconciliation:** During the pre-release Windows audits
  (commits `8ecb33a` and `0a100cd`), Python file writes on Windows produced CRLF (`\r\n`)
  bytes in the local working tree while Git stored LF (`\n`) blobs in repository history.
  [`results/hashes_manifest.json`](results/hashes_manifest.json) records the **canonical Git
  LF SHA-256** as the primary portable digest (`sha256`)—matching clean clones on Linux,
  macOS, and Windows—while preserving all original Windows CRLF digests under
  `historical_windows_crlf_sha256` with automated round-trip equivalence checks in
  `tests/test_f3_tax.py`. Not a single character of logical experimental content was altered.
- **No Universal Hardware Determinism Guarantee:** Although greedy decoding
  (`temperature=0.0`, `top_p=1.0`, `seed=42`) yields deterministic outputs on a fixed
  machine and binary build, floating-point accumulation order differences across CPU
  architectures (x86_64 AVX2/AVX-512 vs. ARM64 NEON), BLAS/OpenMP backends, and
  `llama-cpp-python` versions can cause minor token-level divergence on different hardware.
  Accordingly, deterministic reprocessing (`reprocess_and_evaluate_v2.py`) is fully
  bit-for-bit reproducible everywhere, whereas live neural re-execution is reproducible
  only up to hardware/kernel numerical tolerance.
