# Polybee F3-Tax — Point-by-Point Scientific Remediation Report (v2 Release Candidate)

- **Baseline Reviewed Commit:** `8ecb33a5325356854995bacdb2770a9a3bc4dec6` (`review/major-revision`)
- **Decision Addressed:** Targeted Revision -> arXiv Release Candidate
- **Scope Discipline:** Architecture preserved; no artificial re-runs or target-seeking; all negative findings preserved transparently; no merge to `main` and no external publication performed.

---

## 1. Preservation & Artifact Integrity

- **Untouched Original Evidence (Byte-Identical to `8ecb33a`):**
  - `results/ablation_predictions.jsonl` (1,200 raw records) — SHA-256 `e84925008731430996f2eee1a8ee3211aa0d4e5434a7a5075ef96d64fd193186`
  - `results/ablation_metrics.csv` — SHA-256 `9df17d96422d32810cd7dd8b7bf2856ce4d3bc5ceb8febea5824aa765e0667d7`
  - `results/lxml_benchmark_results.json` — SHA-256 `0e16e233095135e8a8f3b73f2c3f66f732183d0d85b553eaf848e936c37ae1b6`
  - `data/benchmark_300_cases.json` — SHA-256 `ff2b9ec3aa2adf7a86e69c036a4ca42fe0fb0c8571d5f700550ffad0a1c9b0c7`
  - `data/tipi_official_v2026.sqlite` — SHA-256 `4ab176683cac6e515401fdaff3b66a46b6b82094d6b914739c8116772c763abc`
  - `paper/F3-Tax arXiv Preprint.pdf` (local untracked pre-remediation PDF snapshot recorded at v2 audit) — SHA-256 `2a07c6c9ec87bfe3c35207a4f5eac36fb6a26763f7d73ca3e80fe7db08c0961f`
  - `paper/archive_8ecb33a/f3_tax_arxiv_manuscript.tex` — SHA-256 `3056a91cd43ed5d2ddc6b3f88f3d02dfd66fbad6b4d94a8188137ca506cb398` (preserved snapshot of original `.tex`)
- **Automated Preservation Guard:** `tests/test_f3_tax.py::test_original_8ecb33a_artifacts_preserved_intact` verifies all five core hashes on every pytest run.
- **Versioned Remediated Artifacts:** All corrected outputs live in `results/v2_*` and `results/hashes_manifest.json`.

---

## 2. Corrected Metrics, Decision Matrices, CIs & Paired Comparisons

- **Independent Audit Numbers Confirmed (`results/v2_reprocessed_metrics.json`):**
  - Original `8ecb33a` Config D: Exact NCM `146/160` (`91.25%`); Coherence Precision `39/39` (`100%`); Coherence Recall `39/100` (`39.0%`); Coherent breakdown = `39` accepted + `46` abstained + `15` flagged incoherent (`12` wrong code + `3` invalid null state); Ambiguous abstention = `26/40` (`65.0%`); Inconsistent `(incoh=false, rev=false, ncm=null)` states = `18` (`3` coherent, `8` invalid_ncm, `7` ambiguous); Out-of-catalog proposals = `3` (`F3T-006`: `51021000`, `F3T-083`: `49241000`, `F3T-268`: `41111000`).
- **Precision Interpretation Fixed:** Manuscript explicitly clarifies that 100% coherence precision (`39/39`) means zero error cases were accepted as coherent—NOT zero false alarms on coherent items.
- **v2 Deterministic Guardrail Reprocessing (Same 1,200 Raw Outputs, Zero Prompt/Model Change):**
  - Inconsistent states drop `18 -> 0` (B/D) and `136 -> 0` (A/C).
  - Out-of-catalog proposed codes drop `3 -> 0` (D) and `2 -> 0` (B), making Config B and Config D 100% identical on every decision metric.
  - v2 B/D: Coherence Precision `39/39` (`100%`), Coherence Recall `39/100` (`39.0%`, 95% cluster-boot CI `[27.4%, 50.5%]`), Coherent false flags reduced `15 -> 10`, Error Detection P/R/F1 = `93.7% / 93.1% / 0.934`, Exact NCM `146/160` (`91.25%`, 95% cluster-boot CI `[86.23%, 95.60%]`, selective exact `146/149 = 97.99%`), Ambiguous Abstention Recall `34/40` (`85.0%`, 95% cluster-boot CI `[72.5%, 95.0%]`), Global Coverage `204/300` (`68.0%`).
- **Dependence-Aware Statistical Tests:** 300 cases span 79 unique NCM product clusters (160 error cases span 77 clusters). Cluster-bootstrap 95% CIs ($B=10{,}000$, seed `2026`) + Wilson 95% i.i.d. references + exact McNemar and Wilcoxon signed-rank paired tests computed:
  - RAG effect (B vs A, D vs C) on Exact NCM: 144 vs 0 discordant pairs, McNemar $p = 8.97 \times 10^{-44}$, $\Delta = +90.00\,\text{pp}$ `[+84.66, +94.81]`.
  - GBNF effect (D vs B) on Exact NCM: 0 vs 0 discordant pairs, McNemar $p = 1.000$; Latency paired median diff `+1,610.6 ms`, Wilcoxon $p = 1.42 \times 10^{-40}$.

---

## 3. Hardened Guardrails, States & Automated Tests

- Implemented in `src/neuro_router.py` and `src/symbolic_engine.py`:
  1. `is_ncm_coherent=False` & `corrected_ncm=None` forces `needs_human_review=True` (enforced in `TaxSemanticOutput`, `enforce_abstention_and_ncm_guards_detailed`, `CbsIbsCalculator`, and `FinalTaxDatabaseRecord`).
  2. `audit_status="CORRECTED"` strictly requires non-null, non-identical, `^[0-9]{8}$`, catalog-verified `proposed_ncm`.
  3. Identical-to-original corrections blocked and routed to `ABSTAINED_HUMAN_REVIEW`.
  4. Deterministic catalog membership check (`NcmLookupService.contains_ncm` / `verify_ncm_in_experimental_catalog`) separating `IN_EXPERIMENTAL_CATALOG` from `NOT_IN_EXPERIMENTAL_CATALOG` and `NOT_VERIFIABLE` (never conflating subset absence with official TIPI non-existence).
  5. Unverifiable codes routed to `ABSTAINED_HUMAN_REVIEW`.
  6. Explicit error states: `INSUFFICIENT_INPUT_ERROR`, `INFERENCE_ERROR` (runtime crash / empty response), and `INVALID_OUTPUT_ERROR` (`OUTPUT_TRUNCATED`, `INVALID_JSON`, `SCHEMA_VIOLATION`).
  7. Legacy `validated_ncm` retired in favor of `proposed_ncm` + `effective_simulation_ncm` + `legal_validation_status` (`UNVALIDATED_PROPOSAL`, `REQUIRES_HUMAN_ACCOUNTANT_REVIEW`, `ERROR_UNVERIFIED`); illustrative tax simulation withheld (`None`) on abstention/error.
- **Automated Tests (`tests/test_f3_tax.py`):** 13/13 tests passing (`python -m pytest -v tests/`), covering unit invariants, guardrails, error states, original-artifact preservation, post-hoc sensitivity artifact integrity, and manifest/lockfile/GGUF SHA-256 verification.

---

## 4. GBNF Runtime Audit (`results/v2_gbnf_runtime_audit.json`)

- Confirmed `llama-cpp-python==0.3.38` compiled `TaxSemanticOutput` via `LlamaGrammar.from_json_schema` (compiled GBNF SHA-256 `5e4f70dffafb027b048b1820c51ce6556fe287b1707bcc1bc7952d4d69a1dae9`) and forwarded `grammar` to `create_chat_completion`.
- Live adversarial non-JSON probe proved token-level grammar enforcement at runtime.
- Live reproduction confirmed `F3T-006` (`"5102"` without GBNF vs `"51021000"` with GBNF): regex-only GBNF padded a 4-digit CFOP hallucination into an out-of-catalog 8-digit code.
- **Negative Result Preserved:** 300/300 identical raw outputs (A vs C), 299/300 identical (B vs D), 100% raw JSON syntax validity across all 4 configs, 0.0 pp accuracy gain, and +1.33 s median CPU latency penalty (partially driven by 150 nested optional `char` rules from `maxLength=150`). Prior claims of GBNF superiority and GBNF causing 100% final validity were removed.

---

## 5. Independent Lexical Baseline & Catalog Provenance

- **Standalone SQLite FTS5/BM25 Baseline (`results/v2_lexical_baseline_metrics.json`):**
  - **Raw FTS5/BM25 (no ERP lexicon):** R@1 `138/160` (`86.25%`, cluster-boot 95% CI `[77.38%, 94.08%]`), R@3 `97.50%`, R@5 `98.12%`, MRR@5 `0.9172`, median latency `68.2 µs` (vs B/D: McNemar $p=0.1686$).
  - **ERP-Expanded FTS5/BM25:** R@1 `145/160` (`90.62%`, cluster-boot 95% CI `[83.54%, 96.64%]`), R@3 `99.38%`, R@5 `100.00%`, MRR@5 `0.9484`, median latency `76.5 µs` (vs B/D: McNemar $p=1.000$).
  - Explicitly documented **task non-equivalence**: BM25 is retrieval-only (cannot judge coherence, returned spurious matches on 9/40 ambiguous items, and cannot normalize descriptions/write justifications).
- **Catalog Provenance & Label Audit (`results/v2_catalog_provenance_audit.json`):**
  - Confirmed **81 active NCMs across 21 chapters** (~0.78% of ~10,400+ official TIPI codes), manually curated with explanatory retail synonyms.
  - Flagged **22 unique benchmark cases** with simplified/divergent official TIPI labels (`8443.32.31` inkjet vs laser [8 cases]; `3004.20.99` amoxicillin vs `3004.10.12` [3 cases]; `3004.90.99` paracetamol/dipyrone [5 cases]; `8471.30.12` 15.6" screen area > 560 cm² [4 cases]; `3004.50.90` Vitamin C borderline [2 cases]).

---

## 6. Reconciled Latencies & Live Neural RSS (`results/v2_latency_memory_profile.json`)

- Reconciled 25,000-item ingestion: `20.9006 s` = `1,196.14 items/s` = `836.02 µs/item` (corrected from stale `629.60 µs/item`).
- Retired misleading `3.86 µs` / `<0.00005%` conflation; separated all 9 stages with mean/median/p95:
  - Exact lookup (`6.80 / 6.90 / 7.10 µs`), FTS5 `top_k=3` (`72.72 / 71.50 / 108.20 µs`), FTS5 `top_k=5` (`72.37 / 71.10 / 109.50 µs`), Combined RAG warm (`92.95 / 91.80 / 129.70 µs`) vs in-situ Config D (`258.78 / 253.50 / 346.05 µs`), Prompt assembly (`1.52 / 1.50 / 2.10 µs`), Neural inference Config B (`7,927.9 / 7,851.4 / 10,363.7 ms`) & Config D (`9,230.9 / 9,177.7 / 11,803.9 ms`), Guardrails (`17.56 / 14.50 / 26.20 µs`), Decimal math (`4.90 / 2.10 / 2.20 µs`), DB+JSON serialization (`18.11 / 16.90 / 18.40 µs`). Aggregated non-neural stage-sum estimate (Stage 1 mean + sum of per-stage medians, explicitly distinguished from directly measured medians) ≈ `962.8 µs` (`1,124.5 µs` with in-situ RAG), ≈ `0.01%` of reconciled E2E latency.
- Documented `top_k=3` (benchmark) vs `top_k=5` (pipeline, prompt capped at `candidates[:3]`).
- Measured live 10-item stratified neural execution RSS: start `98.05 MiB` -> GGUF loaded `2,740.23 MiB` (`2.68 GiB`) -> sampled peak **`3,390.80 MiB` (`3.311 GiB`)** / OS peak working set **`3,406.03 MiB` (`3.326 GiB`)** -> post-close `105.89 MiB` on `16 GiB` RAM. Restricted $O(1)$ memory claim strictly to streaming XML ingestion under tested conditions.

---

## 7. Reproducibility & Cryptographic Manifest

- Exact lockfile: `requirements-lock.txt` (`Python 3.14.0`, `SQLite 3.50.4`, `llama_cpp_python==0.3.38`, `lxml==6.2.1`, `pydantic==2.12.4`, `psutil==7.2.2`, `huggingface_hub==1.11.0`, `numpy==2.3.5`, `pytest==9.0.1`, `pypdf==6.4.1`).
- Immutable GGUF revision pinned in code and docs: `Qwen/Qwen2.5-3B-Instruct-GGUF` @ `7dabda4d13d513e3e842b20f0d435c732f172cbe`, SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
- Complete SHA-256 manifest: `results/hashes_manifest.json`.
- Universal cross-hardware determinism guarantee removed and replaced with explicit ISA/BLAS caveat.

---

## 8. Manuscript, Official References & arXiv Package

- Imported verified official bibliographic metadata for `arXiv:2509.18400` (Yuvraj & Devarakonda, 2025), `arXiv:2606.16987` (Nguyen et al., 2026 / RTD 2026), `ACL Anthology 2026.acl-long.2072` (Xia et al., ACL 2026, pp. 44761–44773), IDB-WP-1494 (Marra de Artiñano et al., 2023), Qwen2.5 (`arXiv:2412.15115`), and Brazilian Complementary Law **LC 227/2026**.
- Removed placeholder Zenodo DOI (`10.5281/zenodo.XXXXXXX`).
- Preserved revised title and complementary RFB positioning.
- Compiled `paper/f3_tax_arxiv_manuscript.tex` -> `paper/f3_tax_arxiv_manuscript.pdf` (10 balanced pages, visually inspected page by page) and generated + standalone-compiled the self-contained arXiv package `paper/f3_tax_arxiv_rc.tar.gz` (`paper/arxiv_release_candidate/`).

---

## 9. Final Publication Gate (Third Scientific Review — Commit `9fa8183` -> Final RC)

Following approval of scientific merit as a controlled feasibility study on commit `9fa8183a26308fd741e70ba1ff8df98053bad53b`, all four final publication-gate checks were completed without altering the architecture, labels, or preserved 1,200 inferences:

1. **Post-Hoc Sensitivity Analysis (`benchmarks/run_sensitivity_analysis_v2.py` -> `results/v2_sensitivity_excluding_22.json`):**
   - Excluded exclusively the 22 flagged cases from `results/v2_catalog_provenance_audit.json` (8 coherent, 5 gross error, 7 fine error, 1 ambiguous, 1 invalid NCM), retaining **278 cases** (`92` coherent, `55` gross, `73` fine, `19` invalid [`147` expected-correction total], `39` ambiguous; `76` NCM clusters total, `73` error clusters, `69` coherent clusters).
   - Documented explicitly as a **post-hoc sensitivity analysis** (not a new independent benchmark), preserving the full 300-case evaluation intact and reporting minor unfavorable shifts transparently:
     - **v2 B/D (278 cases):** Exact NCM `134/147` (**`91.16%`**, 95% cluster-boot CI `[86.45%, 95.52%]`; selective `134/136 = 98.53%`; Gross `52/55 = 94.55%`, Fine `71/73 = 97.26%`, Invalid `11/19 = 57.89%`); Coherence Precision `35/35` (`100.0%`), Recall `35/92` (`38.04%`, CI `[26.97%, 49.45%]`); Ambiguous Abstention Recall `33/39` (`84.62%`, CI `[71.79%, 94.87%]`); Coverage `186/278` (`66.91%`); Invalid states `0`, Out-of-catalog `0`.
     - **v2 A/C (278 cases):** Exact NCM `2/147` (`1.36%`, CI `[0.0%, 4.26%]`); Coherence Recall `10/92` (`10.87%`); Ambiguous Recall `39/39` (`100.0%`). Paired RAG effect B/D vs A/C: 132 vs 0 discordant pairs, McNemar $p = 3.67 \times 10^{-40}$, $\Delta = +89.80\,\text{pp}$ (95% cluster CI `[+84.62, +94.70]`). Paired GBNF effect D vs B: 0 vs 0 discordant pairs, McNemar $p = 1.000$; latency paired median diff `+1,654.6 ms`, Wilcoxon $p = 4.55 \times 10^{-38}$.
     - **Lexical Baselines (278 cases, $n=147$ retrieval-only):** Raw FTS5/BM25 R@1 `128/147` (`87.07%`, CI `[78.71%, 94.67%]`), R@3/R@5 `98.64%` (vs v2 B/D McNemar $p=0.3075$, no statistically significant difference detected); ERP-expanded FTS5/BM25 R@1 `133/147` (`90.48%`, CI `[83.22%, 96.86%]`), R@3/R@5 `100.0%` (vs v2 B/D McNemar $p=1.000$, no statistically significant difference detected).
   - Added compact **Table 6** and **Section V-F** to `paper/f3_tax_arxiv_manuscript.tex` plus abstract summary.
2. **Final Editorial Review:**
   - Qualified all metrics as agreement against the benchmark's **synthetic labels** (never legal NCM validation).
   - Replaced all occurrences of `"statistically indistinguishable"` with `"no statistically significant difference was detected"`.
   - Prioritized **95% cluster-bootstrap CIs** as primary uncertainty estimates throughout manuscript and docs.
   - Explicitly separated per-stage medians from **aggregated stage-sum estimates** in Table 2 and Section V-B.
   - Identified the neural RSS measurement explicitly as a **live 10-item stratified execution** throughout Abstract, Introduction, Section V-A, Conclusion, and docs.
   - Standardized all binary memory, RAM, RSS, and disk figures to **`KiB` / `MiB` / `GiB`** across manuscript, Table 1 (`Disk (MiB)`), and repository documentation.
3. **Reproducibility Gate:**
   - Re-ran full `pytest` suite (13/13 tests passing, including automated manifest SHA-256 verification, `requirements-lock.txt` validation, GGUF revision & SHA-256 verification, and sensitivity artifact checks).
   - Recompiled 10-page PDF (`paper/f3_tax_arxiv_manuscript.pdf`), visually inspected all 10 pages, rebuilt `paper/f3_tax_arxiv_rc.tar.gz`, and verified standalone compilation of `main.tex` extracted from the tarball.
4. **Remote Audit Push:**
   - Committed and pushed exclusively to `review/major-revision` (no merge to `main`, no GitHub Release, no Zenodo deposit, no arXiv submission).

---

## 10. Final Editorial & Provenance Patch (Commit `b45a02a` -> Final arXiv RC)

Following final scientific approval on commit `b45a02afd04d23fd959131ef64f18ee3ee367f4b`, five targeted editorial, mathematical, and provenance adjustments were applied without modifying the architecture, prompts, weights, SQLite catalog, benchmark labels, or preserved 1,200 inferences:

1. **Latency Proportion Reconciliation (Section V-B):** Corrected the aggregated deterministic-to-E2E latency ratio to pair each configuration consistently — Config B: `962.8 µs / 7.8514 s ≈ 0.0123%`; Config D: `1,124.5 µs / 9.1777 s ≈ 0.0123%` (approximately `0.0123%` in both configurations).
2. **Table 4 Statistical Definitions:** Added explicit table notes defining `Coh. Prec.` (coherence acceptance precision over the 260 non-ambiguous cases), `Err. Det. P/R/F1` (binary evaluation over the 160 error and 100 coherent cases excluding the 40 ambiguous cases, where corrections and invalid states count as detections and abstentions count as undetected errors), and `Raw Ctr.` (raw output schema/contract validity prior to deterministic post-processing, distinct from raw JSON syntactic validity), without altering any metric values.
3. **TIPI Temporal Provenance Verification (`results/v2_catalog_provenance_audit.json`, Section IV-B, Ref. `[2]`):** Explicitly declared `data/tipi_official_v2026.sqlite` (`TIPI_2026.1`, `vigencia_inicio=2026-01-01`, built `2026-11-30`) as an earlier manually curated SH-2022 baseline rather than an automated parse of the November 2026 RFB consolidation. Direct cross-check against the official RFB `tipi.docx` consolidated through November 2026 (Decreto nº 11.158/2022 through Decreto nº 12.549/2025, Decreto nº 12.665/2025, ADE RFB nº 1/2026, and ADE RFB nº 5/2026; internal DOCX timestamp `2026-11-16T19:25:00Z`, verified `2026-12-01`, SHA-256 `f8fae1c780c163889ea81ee4516ff98378bd36f7cf7dd318c44d7be47dd94d70`, `10,516` active 8-digit NCMs) confirmed **81/81 active code correspondence** and **0/20** presence of the synthetic `invalid_ncm` codes in the full schedule.
4. **Official RFB Calculator Reference (`[6]`):** Updated Reference `[6]` preserving `https://piloto-cbs.tributos.gov.br/` and adding the official open-source repository (`https://github.com/ReceitaFederal/calculadora-rtc-regime-regular`, Portaria Cotec nº 342/2026, MIT License) and the official institutional RFB announcement.
5. **Acronym Expansion Refinement (Section I):** Refined the F3-Tax expansion from *Frugal, Fast, and Faithful* to *Frugal, Fail-Safe, and Faithful*, avoiding any implication of synchronous or real-time processing while preserving the asynchronous batch auditing delimitation.
