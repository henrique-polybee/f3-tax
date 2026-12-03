# Changelog

All notable changes to **F3-Tax** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-03

First stable public release of **F3-Tax: A Frugal Neuro-Symbolic Architecture for Brazilian
Fiscal Invoice Auditing on CPU-Only Edge Devices** (Polybee AI Research Laboratory),
published under the MIT License following Chief Scientific Reviewer `GO — SCIENTIFIC ACCEPTANCE`
of commit `0a100cdf94b25c762e20d5438c325b07c581eece`.

### Scientific Architecture & Preserved Empirical Artifacts
- **Bounded-Memory XML Streaming Ingestion (`src/nfe_ingestion.py`):** Streaming
  `lxml.etree.iterparse` with backward sibling DOM pruning and dual memory profiling
  (`tracemalloc` Python heap + `psutil` native RSS; 25,000 synthetic items in 20.9006 s,
  836.02 µs/item, 1.0018x RSS growth over 20x volume).
- **Curated Experimental SQLite TIPI Subset & FTS5/BM25 Retriever (`src/symbolic_engine.py`):**
  81 curated NCM codes across 21 chapters (~0.77% of the 10,516 active official RFB TIPI
  codes consolidated through November 2026; 81/81 codes verified active on 2026-12-01),
  explicitly separating experimental-subset membership from legal TIPI confirmation.
- **CPU-Only Neural Auditor & Hardened Guardrails (`src/neuro_router.py`):**
  `Qwen2.5-3B-Instruct-Q4_K_M` pinned to immutable HuggingFace commit
  `7dabda4d13d513e3e842b20f0d435c732f172cbe` (peaking at 3,390.80 MiB / 3.311 GiB sampled
  RSS and 3,406.03 MiB / 3.326 GiB OS peak working set during a live 10-item stratified
  execution), paired with deterministic guardrails eliminating all inconsistent
  `(incoherent, no-review, null)` states and out-of-catalog proposals, explicit error states,
  and illustrative base-10 `decimal.Decimal` Dual VAT simulation.
- **Preserved 1,200-Inference Ablation & Transparent Negative Findings (`results/`):**
  Preserves all 1,200 original raw records from commit `8ecb33a` alongside deterministic v2
  guardrail reprocessing, standalone SQLite FTS5/BM25 lexical baselines, GBNF live runtime
  audit (documenting zero incremental accuracy gain and +1.33 s median CPU latency penalty),
  catalog provenance audit (22 flagged simplified/divergent labels), and post-hoc sensitivity
  analysis (`n=278`).

### Release Engineering & Portability (v1.0.0)
- **Cross-Platform SHA-256 Hash Portability (`.gitattributes` & `results/hashes_manifest.json`):**
  - Standardized all textual repository files to canonical LF (`\n`) via `.gitattributes` and
    marked binary artifacts (`*.sqlite`, `*.pdf`, `*.tar.gz`, `*.gguf`) as `binary`.
  - Generated canonical Git-compatible LF SHA-256 digests in `results/hashes_manifest.json`
    so integrity verification succeeds identically on clean clones across Linux, macOS, and
    Windows without modifying any logical experimental content.
  - Preserved all original Windows CRLF SHA-256 digests (`historical_windows_crlf_sha256`)
    with automated LF<->CRLF round-trip equivalence tests in `tests/test_f3_tax.py`.
  - Updated `benchmarks/reprocess_and_evaluate_v2.py` hash verification and writers for
    cross-platform LF compatibility.
- **Manuscript Latency Clarification (`paper/f3_tax_arxiv_manuscript.tex`):**
  - Expressed aggregated non-neural overhead consistently as an estimate on the order of
    `0.01%` (~0.010%–0.015%), preserving explicit separation between warm isolated and
    in-situ interleaved measurements and between stage-sum estimates and directly measured
    per-stage latencies.
  - Updated reproduction commands to check out the immutable release tag `v1.0.0`.
- **Publication Metadata:**
  - Updated `CITATION.cff` (`version: "1.0.0"`, `date-released: "2026-12-03"`, `license: MIT`),
    `README.md`, and `REPRODUCIBILITY.md` without placeholder DOIs or arXiv identifiers.
  - Rebuilt self-contained LaTeX preprint PDF (`paper/f3_tax_arxiv_manuscript.pdf`) and
    deterministic arXiv source package (`paper/f3_tax_arxiv_rc.tar.gz`).
