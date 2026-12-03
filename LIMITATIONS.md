# Scientific Scope, Regulatory Disclaimers, and Limitations — F3-Tax

This document states the architectural boundaries, legal disclaimers, negative findings,
and empirical limitations of **F3-Tax** in accordance with Polybee open-science standards.

## 1. Complementary Audit Layer — Not a Statutory Tax Engine

F3-Tax is designed strictly as a **complementary pre-filing semantic auditing and
illustrative simulation layer**. It does **not** replace, supersede, or constitute an
official implementation of the **Calculadora de Tributos oficial da Receita Federal do
Brasil (RFB)** (the official open-source Dual VAT calculation engine maintained for the
Brazilian Tax Reform under Constitutional Amendment **EC 132/2023**, Complementary Law
**LC 214/2025**, and Complementary Law **LC 227/2026**, which establishes the IBS
Management Committee — *Comitê Gestor do IBS*, CGIBS — and administrative tax litigation
rules).

- **Illustrative Tax Rates Only:** Reference rates (e.g., 8.8% CBS and 17.7% IBS, totaling
  26.5%) are injected exclusively via a configurable, illustrative `TaxSimulationProfile`
  object—never as hardcoded statutory law.
- **No Legal Validation of NCM Codes:** Neither proposed corrections (`proposed_ncm`) nor
  accepted/abstained records are legally validated by F3-Tax (`legal_validation_status` is
  strictly `UNVALIDATED_PROPOSAL`, `REQUIRES_HUMAN_ACCOUNTANT_REVIEW`, or `ERROR_UNVERIFIED`).
  Binding tax determination (`cClassTrib`, 0% Basic Food Basket, 60%/30% reductions,
  Selective Tax, transition schedules 2026–2033) **must** delegate to the official RFB
  engine and certified fiscal accountants.

## 2. Curated Experimental TIPI Subset (81 NCMs / 21 Chapters) vs. Full Official TIPI

- The bundled `data/tipi_official_v2026.sqlite` database is **not** a full automated
  import of the official Brazilian TIPI (`10,516` active 8-digit codes in the official
  RFB `tipi.docx` consolidated through November 2026, incorporating Decreto nº 11.158/2022,
  Decreto nº 12.549/2025, Decreto nº 12.665/2025, ADE RFB nº 1/2026, and ADE RFB nº 5/2026;
  internal DOCX timestamp `2026-11-16T19:25:00Z`, verified `2026-12-01`, SHA-256
  `f8fae1c780c163889ea81ee4516ff98378bd36f7cf7dd318c44d7be47dd94d70`). It is an earlier
  **manually curated SH-2022 experimental baseline of 81 NCM codes across 21 chapters**
  (`tipi_version="TIPI_2026.1"`, `vigencia_inicio="2026-01-01"`, built `2026-11-30`;
  ~0.77% of the 10,516 official codes / ~0.78% vs. the ~10,400+ estimate), derived from
  Decreto nº 11.158/2022 and prior GECEX updates with explanatory commercial synonyms
  added in parentheses. Direct cross-checking against the official November 2026 RFB TIPI
  confirms **81/81 active code correspondence** (zero suppressed or renumbered codes under
  ADE RFB nº 5/2026) and **0/20** presence of the synthetic `invalid_ncm` codes in the
  full schedule, while keeping the SQLite catalog, labels, and experimental records untouched.
- **Absence from Subset != Non-Existence in Official TIPI:** `catalog_verification_status`
  explicitly distinguishes `IN_EXPERIMENTAL_CATALOG` from `NOT_IN_EXPERIMENTAL_CATALOG`
  and `NOT_VERIFIABLE`. Any code absent from the 81-code experimental subset is routed to
  human review and is **never** equated with legal non-existence in the official RFB TIPI.
- **Audited Label Simplifications & Post-Hoc Sensitivity Analysis:** Our provenance audit (`results/v2_catalog_provenance_audit.json`)
  identifies 22 benchmark cases with simplified or officially divergent labels relative to
  the full TIPI schedule (notably `8443.32.31` denoting liquid inkjet rather than laser
  printers in official TIPI; `3004.20.99` used for amoxicillin instead of penicillin
  subitem `3004.10.12`; `3004.90.99` aggregating paracetamol [`3004.90.45`] and dipyrone
  [`3004.90.69`]; and 15.6-inch laptops exceeding the 560 cm² screen threshold of
  `8471.30.12`). All reported accuracy, precision, recall, and F1 metrics evaluate agreement
  **strictly against the benchmark's synthetic labels**—never legal NCM validation. A
  post-hoc sensitivity analysis excluding all 22 cases over the preserved raw outputs
  (`results/v2_sensitivity_excluding_22.json`, $n=278$: 92 coherent, 147 errors, 39
  ambiguous) preserves all directional conclusions (v2 B/D exact NCM `134/147 = 91.16%`,
  95% cluster-bootstrap CI `[86.45%, 95.52%]`; coherence recall `35/92 = 38.04%`;
  ambiguous abstention recall `33/39 = 84.62%`).

## 3. Empirical Negative and Nuanced Findings Preserved Transparently

1. **No Incremental Benefit of GBNF in This Benchmark:** Independent auditing and live
   runtime probes (`results/v2_gbnf_runtime_audit.json`) confirm that GBNF grammar
   constraints were genuinely active in Configs C/D, yet `Qwen2.5-3B-Instruct` already
   produced 100% syntactically valid JSON without GBNF. Raw outputs were identical in
   300/300 cases (A vs. C) and 299/300 cases (B vs. D), exact NCM accuracy was identical
   (91.25%), and GBNF added +1.33 s median latency (D: 9.18 s vs. B: 7.85 s; paired median
   difference +1.61 s, Wilcoxon $p = 1.42 \times 10^{-40}$). In the sole divergent case
   (`F3T-006`), regex-only GBNF padded a 4-digit CFOP hallucination (`"5102"`) into an
   out-of-catalog 8-digit code (`"51021000"`).
2. **Strength of the Non-Neural FTS5/BM25 Baseline:** On the 160 error cases over the
   81-NCM catalog, pure FTS5/BM25 achieves 86.25% top-1 accuracy (97.50% Recall@3) in
   68.2 µs, and ERP-expanded FTS5/BM25 reaches 90.62% top-1 (99.38% Recall@3, 100%
   Recall@5) in 76.5 µs—**no statistically significant difference was detected** relative to
   Config B/D's 91.25% on pure top-1 retrieval (McNemar $p = 1.000$; 278-case sensitivity
   subset: 90.48% vs. 91.16%, McNemar $p = 1.000$). While tasks are not equivalent (BM25
   cannot perform coherence verification, ambiguity abstention, or text normalization), this
   proves that lexical retrieval drives the majority of exact-code accuracy on this
   compact catalog.
3. **Low Coherence Recall and Conservative Abstention:** Although coherence precision
   reaches 100% (39/39 accepted items are truly coherent), coherence recall is only 39.0%
   (39/100; 35/92 = 38.04% excluding the 22 flagged cases). In original `8ecb33a` Config D,
   46 coherent items were abstained and 15 were incorrectly flagged incoherent; after
   deterministic v2 guardrails (`results/v2_reprocessed_metrics.json`), invalid states drop
   from 18 to 0, ambiguous abstention recall rises from 65.0% (26/40) to 85.0% (34/40), and
   false flags on coherent items drop from 15 to 10, while overall abstention reaches 32.0%
   (96/300).

## 4. Synthetic Dataset, Variant Dependence, and Hardware Scope

- The 300-case dataset is synthetically constructed to preserve taxpayer privacy (LGPD)
  and contains repeated product variants across 79 NCM clusters (up to 9 cases/cluster; 76
  clusters in the 278-case sensitivity subset). Accordingly, primary 95% confidence
  intervals are computed via cluster-bootstrap over NCM families rather than assuming i.i.d.
  independence.
- Constant-memory $O(1)$ behavior is demonstrated **only** for the `lxml.iterparse`
  streaming XML ingestion stage under the tested conditions (50–1,000 synthetic XMLs,
  25 items/NF-e, `batch_size=64`). End-to-end neural execution RSS—measured during a live
  10-item stratified execution at `3,390.80 MiB` (`3.311 GiB`) sampled peak and
  `3,406.03 MiB` (`3.326 GiB`) OS peak working set on 16 GiB RAM—is dominated by the
  memory-mapped GGUF model and `llama.cpp` runtime buffers.
- Exact bit-for-bit determinism across arbitrary CPUs, BLAS/AVX instruction sets, or
  `llama-cpp-python` versions is **not** guaranteed universally even at `temperature=0.0`.
