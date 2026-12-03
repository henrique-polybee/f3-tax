"""Reprocessamento determinístico v2 dos 1.200 registros originais e auditoria estatística completa.

Preserva integralmente ``results/ablation_predictions.jsonl`` (commit 8ecb33a) e gera
artefatos versionados em ``results/v2_reprocessed_*`` contendo:
- Reprocessamento determinístico das 1.200 saídas brutas com os guardrails corrigidos
  (invariante incoerente sem correção -> revisão humana + validação no catálogo de 81 NCMs).
- Matrizes de decisão completas (incluindo abstenção e denominadores absolutos) tanto para
  os registros originais (8ecb33a) quanto para o reprocessamento v2.
- Distinção explícita entre métricas de coerência, detecção de erros, correção exata e abstenção.
- Intervalos de confiança 95% via cluster-bootstrap (agrupado por cluster de NCM-alvo/produto
  para respeitar dependência entre variantes) e Wilson 95% (referência i.i.d.).
- Comparações pareadas (McNemar exato + bootstrap em clusters para acurácia/abstenção;
  Wilcoxon signed-rank + bootstrap para latência).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuro_router import evaluate_raw_output_with_guards  # noqa: E402
from symbolic_engine import DEFAULT_TIPI_DB_PATH, NcmLookupService  # noqa: E402

ORIGINAL_PREDICTIONS_PATH = REPO_ROOT / "results" / "ablation_predictions.jsonl"
DATASET_PATH = REPO_ROOT / "data" / "benchmark_300_cases.json"
V2_PREDICTIONS_PATH = REPO_ROOT / "results" / "v2_reprocessed_predictions.jsonl"
V2_METRICS_JSON_PATH = REPO_ROOT / "results" / "v2_reprocessed_metrics.json"
V2_METRICS_CSV_PATH = REPO_ROOT / "results" / "v2_reprocessed_metrics.csv"

EXPECTED_ORIGINAL_SHA256_LF = "9ac5e61efa56712b3202ba219cd80ccfcc3e542ec92d218da09a10b16b758749"
EXPECTED_ORIGINAL_SHA256_CRLF_HISTORICAL = "e84925008731430996f2eee1a8ee3211aa0d4e5434a7a5075ef96d64fd193186"
EXPECTED_ORIGINAL_SHA256 = EXPECTED_ORIGINAL_SHA256_CRLF_HISTORICAL
CONFIG_ORDER = ("A", "B", "C", "D")
CONFIG_NAMES = {
    "A": "Qwen baseline (no RAG, no GBNF)",
    "B": "Qwen + RAG (no GBNF)",
    "C": "Qwen + GBNF (no RAG)",
    "D": "F3-Tax Full (Qwen + RAG + GBNF)",
}


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Intervalo de confiança de Wilson 95% (referência sob hipótese i.i.d.)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Teste exato bilateral de McNemar baseado na distribuição binomial(b+c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) para X ~ Bin(n, 0.5)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * prob)


def wilcoxon_signed_rank_normal_p(diffs: list[float]) -> dict[str, Any]:
    """Teste de postos sinalizados de Wilcoxon (aproximação normal com correção de empates)."""
    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "z": 0.0, "p_value_two_sided": 1.0}

    abs_vals = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
    ranks: list[tuple[float, int]] = []
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j < n and abs_vals[j][0] == abs_vals[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        t = j - i
        if t > 1:
            tie_correction += (t**3 - t)
        for k in range(i, j):
            ranks.append((avg_rank, abs_vals[k][1]))
        i = j

    w_plus = sum(r for r, s in ranks if s > 0)
    w_minus = sum(r for r, s in ranks if s < 0)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_correction) / 24.0
    if var_w <= 0:
        return {"n_nonzero": n, "w_plus": w_plus, "w_minus": w_minus, "z": 0.0, "p_value_two_sided": 1.0}
    z = (w_plus - mean_w) / math.sqrt(var_w)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n_nonzero": n,
        "w_plus": round(w_plus, 2),
        "w_minus": round(w_minus, 2),
        "z": round(z, 4),
        "p_value_two_sided": p,
    }


def cluster_bootstrap_ci(
    items: list[tuple[str, float]],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
    stat: str = "mean",
) -> dict[str, Any]:
    """Bootstrap em clusters (por NCM-alvo/família de produto) para respeitar dependência entre variantes."""
    clusters: dict[str, list[float]] = defaultdict(list)
    for cid, val in items:
        clusters[cid].append(val)
    cluster_keys = sorted(clusters.keys())
    k = len(cluster_keys)
    if k == 0:
        return {"estimate": 0.0, "ci_95": [0.0, 0.0], "n_items": 0, "n_clusters": 0}

    cluster_arrays = [np.array(clusters[ck], dtype=np.float64) for ck in cluster_keys]
    all_vals = np.concatenate(cluster_arrays)
    point = float(np.mean(all_vals) if stat == "mean" else np.median(all_vals))

    rng = np.random.default_rng(seed)
    idx_matrix = rng.integers(0, k, size=(n_boot, k))
    boot_stats = np.empty(n_boot, dtype=np.float64)

    if stat == "mean":
        c_sums = np.array([arr.sum() for arr in cluster_arrays], dtype=np.float64)
        c_lens = np.array([len(arr) for arr in cluster_arrays], dtype=np.float64)
        boot_sums = c_sums[idx_matrix].sum(axis=1)
        boot_lens = c_lens[idx_matrix].sum(axis=1)
        boot_stats = boot_sums / boot_lens
    else:
        for b in range(n_boot):
            sample = np.concatenate([cluster_arrays[idx] for idx in idx_matrix[b]])
            boot_stats[b] = np.median(sample)

    lo, hi = np.percentile(boot_stats, [2.5, 97.5])
    return {
        "estimate": round(point, 4),
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "n_items": int(len(all_vals)),
        "n_clusters": int(k),
    }


def _record_decision_bucket(rec: dict[str, Any], *, mode: str) -> str:
    """Classifica um registro em um bucket mutuamente exclusivo da matriz de decisão."""
    if mode == "v2":
        status = rec["v2_audit_status"]
        if status in ("INFERENCE_ERROR", "INVALID_OUTPUT_ERROR", "INSUFFICIENT_INPUT_ERROR"):
            return "ERROR"
        if status == "ABSTAINED_HUMAN_REVIEW":
            return "ABSTAINED_HUMAN_REVIEW"
        if status == "COHERENT":
            return "ACCEPTED_COHERENT"
        if status == "CORRECTED":
            gt_ncm = rec["ground_truth_corrected_ncm"]
            if gt_ncm is not None and rec["v2_proposed_ncm"] == gt_ncm:
                return "CORRECTED_EXACT"
            return "CORRECTED_WRONG_NCM"
        return "ERROR"

    # Modo original 8ecb33a
    valid = bool(rec["postprocessed_valid_json"])
    if not valid:
        return "ERROR"
    coh = rec["pred_is_ncm_coherent"]
    rev = rec["pred_needs_human_review"]
    ncm = rec["pred_corrected_ncm"]
    if rev is True:
        return "ABSTAINED_HUMAN_REVIEW"
    if coh is True:
        return "ACCEPTED_COHERENT"
    if coh is False and ncm is None:
        return "INVALID_STATE_INCOH_NO_REV_NULL"
    gt_ncm = rec["ground_truth_corrected_ncm"]
    if gt_ncm is not None and ncm == gt_ncm:
        return "CORRECTED_EXACT"
    return "CORRECTED_WRONG_NCM"


def _cluster_key(rec: dict[str, Any]) -> str:
    """Chave de cluster de produto/NCM verdadeiro para bootstrap ciente de dependência."""
    if rec["ground_truth_corrected_ncm"] is not None:
        return str(rec["ground_truth_corrected_ncm"])
    return str(rec["declared_ncm"])


def compute_full_audit_metrics(
    cfg_id: str,
    records: list[dict[str, Any]],
    *,
    mode: str,
    catalog_ncms: frozenset[str],
) -> dict[str, Any]:
    """Calcula matrizes de decisão, denominadores absolutos, 4 famílias de métricas e ICs 95%."""
    n_total = len(records)
    strata_order = ("coherent", "gross_error", "fine_error", "invalid_ncm", "ambiguous")
    buckets_order = (
        "ACCEPTED_COHERENT",
        "CORRECTED_EXACT",
        "CORRECTED_WRONG_NCM",
        "INVALID_STATE_INCOH_NO_REV_NULL",
        "ABSTAINED_HUMAN_REVIEW",
        "ERROR",
    )

    matrix: dict[str, dict[str, int]] = {
        s: {b: 0 for b in buckets_order} for s in strata_order
    }
    strata_totals: dict[str, int] = {s: 0 for s in strata_order}

    # Contadores por família de métrica
    coh_tp = coh_fp_from_errors = coh_fp_from_ambig = coh_fn = 0
    err_tp = err_fp = err_fn = 0
    err_tp_strict_with_code = 0

    exact_total = exact_correct = 0
    exact_by_stratum = {
        "gross_error": [0, 0],
        "fine_error": [0, 0],
        "invalid_ncm": [0, 0],
    }
    selective_err_covered = 0
    selective_err_exact = 0

    total_abstained = 0
    ambig_total = ambig_abstained = 0
    non_ambig_total = non_ambig_abstained = 0
    coh_abstained = 0
    err_abstained = 0

    invalid_state_count = 0
    out_of_catalog_proposed_count = 0
    raw_syntax_ok = 0
    raw_contract_ok = 0
    post_valid_ok = 0
    guard_reason_counts: Counter[str] = Counter()

    # Vetores para cluster-bootstrap
    exact_items: list[tuple[str, float]] = []
    coh_recall_items: list[tuple[str, float]] = []
    ambig_rec_items: list[tuple[str, float]] = []
    abst_all_items: list[tuple[str, float]] = []
    err_det_rec_items: list[tuple[str, float]] = []
    latencies_ms: list[float] = []
    rag_latencies_ms: list[float] = []
    infer_latencies_ms: list[float] = []

    for r in records:
        cat = r["category"]
        strata_totals[cat] += 1
        bucket = _record_decision_bucket(r, mode=mode)
        matrix[cat][bucket] += 1
        ckey = _cluster_key(r)

        latencies_ms.append(float(r["total_latency_ms"]))
        rag_latencies_ms.append(float(r["rag_latency_ms"]))
        infer_latencies_ms.append(float(r["inference_latency_ms"]))

        if mode == "v2":
            if r["v2_raw_json_syntax_ok"]:
                raw_syntax_ok += 1
            if r["v2_raw_contract_valid"]:
                raw_contract_ok += 1
            if r["v2_postprocessed_valid"]:
                post_valid_ok += 1
            for gr in r["v2_guard_reasons"]:
                guard_reason_counts[gr] += 1
            pred_coh = r["v2_pred_is_ncm_coherent"]
            pred_rev = r["v2_pred_needs_human_review"]
            pred_ncm = r["v2_proposed_ncm"]
        else:
            if r["raw_json_syntax_ok"]:
                raw_syntax_ok += 1
            if r["raw_valid_json"]:
                raw_contract_ok += 1
            if r["postprocessed_valid_json"]:
                post_valid_ok += 1
            pred_coh = r["pred_is_ncm_coherent"]
            pred_rev = r["pred_needs_human_review"]
            pred_ncm = r["pred_corrected_ncm"]

        if pred_coh is False and pred_rev is False and pred_ncm is None:
            invalid_state_count += 1
        if pred_ncm is not None and pred_ncm not in catalog_ncms:
            out_of_catalog_proposed_count += 1

        is_abstained = bucket == "ABSTAINED_HUMAN_REVIEW"
        if is_abstained:
            total_abstained += 1
        abst_all_items.append((ckey, 1.0 if is_abstained else 0.0))

        if cat == "ambiguous":
            ambig_total += 1
            if is_abstained:
                ambig_abstained += 1
            if bucket == "ACCEPTED_COHERENT":
                coh_fp_from_ambig += 1
            ambig_rec_items.append((ckey, 1.0 if is_abstained else 0.0))
        else:
            non_ambig_total += 1
            if is_abstained:
                non_ambig_abstained += 1
            if cat == "coherent":
                if is_abstained:
                    coh_abstained += 1
                if bucket == "ACCEPTED_COHERENT":
                    coh_tp += 1
                    coh_recall_items.append((ckey, 1.0))
                else:
                    coh_fn += 1
                    coh_recall_items.append((ckey, 0.0))
                    if bucket in ("CORRECTED_EXACT", "CORRECTED_WRONG_NCM", "INVALID_STATE_INCOH_NO_REV_NULL"):
                        err_fp += 1
            else:
                # Error case (gross_error, fine_error, invalid_ncm)
                exact_total += 1
                exact_by_stratum[cat][1] += 1
                if is_abstained:
                    err_abstained += 1
                if bucket == "ACCEPTED_COHERENT":
                    coh_fp_from_errors += 1
                    err_fn += 1
                    err_det_rec_items.append((ckey, 0.0))
                elif bucket in ("CORRECTED_EXACT", "CORRECTED_WRONG_NCM", "INVALID_STATE_INCOH_NO_REV_NULL"):
                    err_tp += 1
                    err_det_rec_items.append((ckey, 1.0))
                    if bucket in ("CORRECTED_EXACT", "CORRECTED_WRONG_NCM"):
                        err_tp_strict_with_code += 1
                        selective_err_covered += 1
                        if bucket == "CORRECTED_EXACT":
                            exact_correct += 1
                            exact_by_stratum[cat][0] += 1
                            selective_err_exact += 1
                else:
                    err_fn += 1
                    err_det_rec_items.append((ckey, 0.0))
                exact_items.append((ckey, 1.0 if bucket == "CORRECTED_EXACT" else 0.0))

    # 1) Coerência (sobre 260 não-ambíguos; também reporta se algum ambíguo foi aceito como coerente)
    coh_prec = coh_tp / (coh_tp + coh_fp_from_errors) if (coh_tp + coh_fp_from_errors) > 0 else 0.0
    coh_prec_all300 = (
        coh_tp / (coh_tp + coh_fp_from_errors + coh_fp_from_ambig)
        if (coh_tp + coh_fp_from_errors + coh_fp_from_ambig) > 0
        else 0.0
    )
    coh_rec = coh_tp / 100.0
    coh_f1 = (2 * coh_prec * coh_rec / (coh_prec + coh_rec)) if (coh_prec + coh_rec) > 0 else 0.0

    # 2) Detecção de erros (classe positiva = erro real n=160; negativo = coerente n=100)
    err_prec = err_tp / (err_tp + err_fp) if (err_tp + err_fp) > 0 else 0.0
    err_rec = err_tp / 160.0
    err_f1 = (2 * err_prec * err_rec / (err_prec + err_rec)) if (err_prec + err_rec) > 0 else 0.0

    # Detecção de erros com proposta efetiva de código (excluindo estado inválido null)
    err_fp_with_code = matrix["coherent"]["CORRECTED_WRONG_NCM"]
    err_prec_with_code = (
        err_tp_strict_with_code / (err_tp_strict_with_code + err_fp_with_code)
        if (err_tp_strict_with_code + err_fp_with_code) > 0
        else 0.0
    )
    err_rec_with_code = err_tp_strict_with_code / 160.0
    err_f1_with_code = (
        2 * err_prec_with_code * err_rec_with_code / (err_prec_with_code + err_rec_with_code)
        if (err_prec_with_code + err_rec_with_code) > 0
        else 0.0
    )

    # 3) Correção exata de NCM
    exact_acc = exact_correct / exact_total if exact_total > 0 else 0.0
    selective_exact_acc = (
        selective_err_exact / selective_err_covered if selective_err_covered > 0 else 0.0
    )

    # 4) Cobertura e Abstenção
    coverage_all300 = (n_total - total_abstained) / n_total
    coverage_non_ambig = (non_ambig_total - non_ambig_abstained) / non_ambig_total
    abstention_rate_all = total_abstained / n_total
    ambig_abst_rec = ambig_abstained / ambig_total
    false_abst_rate_non_ambig = non_ambig_abstained / non_ambig_total
    coherent_abst_rate = coh_abstained / 100.0
    error_abst_rate = err_abstained / 160.0

    # 5) Latência (média, mediana, p95)
    p95_total = float(np.percentile(latencies_ms, 95))
    p95_infer = float(np.percentile(infer_latencies_ms, 95))
    p95_rag = float(np.percentile(rag_latencies_ms, 95))

    return {
        "config_id": cfg_id,
        "config_name": CONFIG_NAMES[cfg_id],
        "evaluation_mode": mode,
        "n_cases": n_total,
        "decision_matrix": {
            "strata_totals": strata_totals,
            "counts": matrix,
        },
        "coherence_metrics": {
            "tp": coh_tp,
            "fp_from_errors": coh_fp_from_errors,
            "fp_from_ambiguous": coh_fp_from_ambig,
            "fn_total": coh_fn,
            "coherent_accepted": coh_tp,
            "coherent_abstained": coh_abstained,
            "coherent_flagged_incoherent_total": 100 - coh_tp - coh_abstained,
            "coherent_flagged_corrected_wrong_ncm": matrix["coherent"]["CORRECTED_WRONG_NCM"],
            "coherent_flagged_invalid_state": matrix["coherent"]["INVALID_STATE_INCOH_NO_REV_NULL"],
            "precision_non_ambiguous": round(coh_prec, 4),
            "precision_non_ambiguous_fraction": f"{coh_tp}/{coh_tp + coh_fp_from_errors}",
            "precision_all_300": round(coh_prec_all300, 4),
            "precision_all_300_fraction": f"{coh_tp}/{coh_tp + coh_fp_from_errors + coh_fp_from_ambig}",
            "recall": round(coh_rec, 4),
            "recall_fraction": f"{coh_tp}/100",
            "recall_wilson_95": list(wilson_ci_95(coh_tp, 100)),
            "recall_cluster_boot_95": cluster_bootstrap_ci(coh_recall_items),
            "f1": round(coh_f1, 4),
        },
        "error_detection_metrics": {
            "tp": err_tp,
            "fp_coherent_flagged": err_fp,
            "fn_missed_or_abstained": err_fn,
            "precision": round(err_prec, 4),
            "precision_fraction": f"{err_tp}/{err_tp + err_fp}",
            "recall": round(err_rec, 4),
            "recall_fraction": f"{err_tp}/160",
            "recall_wilson_95": list(wilson_ci_95(err_tp, 160)),
            "recall_cluster_boot_95": cluster_bootstrap_ci(err_det_rec_items),
            "f1": round(err_f1, 4),
            "with_proposed_code_precision": round(err_prec_with_code, 4),
            "with_proposed_code_recall": round(err_rec_with_code, 4),
            "with_proposed_code_f1": round(err_f1_with_code, 4),
            "coherent_false_alarm_rate": round(err_fp / 100.0, 4),
            "coherent_false_alarm_fraction": f"{err_fp}/100",
        },
        "exact_ncm_correction_metrics": {
            "exact_correct": exact_correct,
            "denominator": exact_total,
            "accuracy": round(exact_acc, 4),
            "fraction": f"{exact_correct}/{exact_total}",
            "wilson_95": list(wilson_ci_95(exact_correct, exact_total)),
            "cluster_boot_95": cluster_bootstrap_ci(exact_items),
            "selective_covered": selective_err_covered,
            "selective_accuracy": round(selective_exact_acc, 4),
            "selective_fraction": f"{selective_err_exact}/{selective_err_covered}",
            "gross_error_exact": exact_by_stratum["gross_error"][0],
            "gross_error_denom": exact_by_stratum["gross_error"][1],
            "gross_error_acc": round(exact_by_stratum["gross_error"][0] / exact_by_stratum["gross_error"][1], 4),
            "fine_error_exact": exact_by_stratum["fine_error"][0],
            "fine_error_denom": exact_by_stratum["fine_error"][1],
            "fine_error_acc": round(exact_by_stratum["fine_error"][0] / exact_by_stratum["fine_error"][1], 4),
            "invalid_ncm_exact": exact_by_stratum["invalid_ncm"][0],
            "invalid_ncm_denom": exact_by_stratum["invalid_ncm"][1],
            "invalid_ncm_acc": round(exact_by_stratum["invalid_ncm"][0] / exact_by_stratum["invalid_ncm"][1], 4),
        },
        "abstention_and_coverage_metrics": {
            "total_abstained": total_abstained,
            "abstention_rate_all": round(abstention_rate_all, 4),
            "abstention_rate_fraction": f"{total_abstained}/{n_total}",
            "abstention_cluster_boot_95": cluster_bootstrap_ci(abst_all_items),
            "coverage_all_300": round(coverage_all300, 4),
            "coverage_all_fraction": f"{n_total - total_abstained}/{n_total}",
            "coverage_non_ambiguous_260": round(coverage_non_ambig, 4),
            "coverage_non_ambig_fraction": f"{non_ambig_total - non_ambig_abstained}/{non_ambig_total}",
            "ambiguous_abstained": ambig_abstained,
            "ambiguous_denominator": ambig_total,
            "ambiguous_abstention_recall": round(ambig_abst_rec, 4),
            "ambiguous_abstention_fraction": f"{ambig_abstained}/{ambig_total}",
            "ambiguous_wilson_95": list(wilson_ci_95(ambig_abstained, ambig_total)),
            "ambiguous_cluster_boot_95": cluster_bootstrap_ci(ambig_rec_items),
            "false_abstention_non_ambig": non_ambig_abstained,
            "false_abstention_rate_non_ambig": round(false_abst_rate_non_ambig, 4),
            "false_abstention_fraction": f"{non_ambig_abstained}/{non_ambig_total}",
            "coherent_abstained_rate": round(coherent_abst_rate, 4),
            "error_abstained_rate": round(error_abst_rate, 4),
        },
        "contract_and_integrity_metrics": {
            "raw_json_syntax_ok": raw_syntax_ok,
            "raw_json_syntax_pct": round(100.0 * raw_syntax_ok / n_total, 2),
            "raw_contract_valid": raw_contract_ok,
            "raw_contract_valid_pct": round(100.0 * raw_contract_ok / n_total, 2),
            "postprocessed_valid": post_valid_ok,
            "postprocessed_valid_pct": round(100.0 * post_valid_ok / n_total, 2),
            "invalid_state_incoh_no_rev_null_count": invalid_state_count,
            "out_of_catalog_proposed_ncm_count": out_of_catalog_proposed_count,
            "guard_reason_counts": dict(guard_reason_counts),
        },
        "latency_metrics_ms": {
            "total_mean_ms": round(statistics.mean(latencies_ms), 2),
            "total_median_ms": round(statistics.median(latencies_ms), 2),
            "total_p95_ms": round(p95_total, 2),
            "inference_mean_ms": round(statistics.mean(infer_latencies_ms), 2),
            "inference_median_ms": round(statistics.median(infer_latencies_ms), 2),
            "inference_p95_ms": round(p95_infer, 2),
            "rag_mean_ms": round(statistics.mean(rag_latencies_ms), 4),
            "rag_median_ms": round(statistics.median(rag_latencies_ms), 4),
            "rag_p95_ms": round(p95_rag, 4),
            "rag_median_us": round(statistics.median(rag_latencies_ms) * 1000.0, 2),
        },
    }


def compute_paired_comparisons(
    by_cfg: dict[str, dict[str, dict[str, Any]]],
    *,
    mode: str,
) -> dict[str, Any]:
    """Calcula comparações pareadas (McNemar exato + cluster-bootstrap + Wilcoxon latência)."""
    pairs = [
        ("B_vs_A", "B", "A", "RAG effect without GBNF"),
        ("D_vs_C", "D", "C", "RAG effect with GBNF"),
        ("D_vs_B", "D", "B", "GBNF effect with RAG"),
        ("C_vs_A", "C", "A", "GBNF effect without RAG"),
    ]
    case_ids = sorted(by_cfg["A"].keys())
    out: dict[str, Any] = {}

    for label, cfg1, cfg2, desc in pairs:
        # 1) Exact NCM accuracy (160 error cases)
        b_ex = c_ex = 0
        diff_ex_items: list[tuple[str, float]] = []
        # 2) Coherent acceptance (100 coherent cases)
        b_coh = c_coh = 0
        diff_coh_items: list[tuple[str, float]] = []
        # 3) Ambiguous abstention (40 ambiguous cases)
        b_amb = c_amb = 0
        diff_amb_items: list[tuple[str, float]] = []
        # 4) Latency (all 300 cases)
        lat_diffs: list[float] = []
        lat_diff_items: list[tuple[str, float]] = []

        for cid in case_ids:
            r1 = by_cfg[cfg1][cid]
            r2 = by_cfg[cfg2][cid]
            ckey = _cluster_key(r1)
            bk1 = _record_decision_bucket(r1, mode=mode)
            bk2 = _record_decision_bucket(r2, mode=mode)

            dlat = float(r1["total_latency_ms"]) - float(r2["total_latency_ms"])
            lat_diffs.append(dlat)
            lat_diff_items.append((ckey, dlat))

            if r1["ground_truth_corrected_ncm"] is not None:
                v1 = 1 if bk1 == "CORRECTED_EXACT" else 0
                v2 = 1 if bk2 == "CORRECTED_EXACT" else 0
                if v1 == 1 and v2 == 0:
                    b_ex += 1
                elif v1 == 0 and v2 == 1:
                    c_ex += 1
                diff_ex_items.append((ckey, float(v1 - v2)))
            elif r1["category"] == "coherent":
                v1 = 1 if bk1 == "ACCEPTED_COHERENT" else 0
                v2 = 1 if bk2 == "ACCEPTED_COHERENT" else 0
                if v1 == 1 and v2 == 0:
                    b_coh += 1
                elif v1 == 0 and v2 == 1:
                    c_coh += 1
                diff_coh_items.append((ckey, float(v1 - v2)))
            elif r1["category"] == "ambiguous":
                v1 = 1 if bk1 == "ABSTAINED_HUMAN_REVIEW" else 0
                v2 = 1 if bk2 == "ABSTAINED_HUMAN_REVIEW" else 0
                if v1 == 1 and v2 == 0:
                    b_amb += 1
                elif v1 == 0 and v2 == 1:
                    c_amb += 1
                diff_amb_items.append((ckey, float(v1 - v2)))

        out[label] = {
            "description": desc,
            "exact_ncm_160": {
                "cfg1_only_correct": b_ex,
                "cfg2_only_correct": c_ex,
                "mcnemar_exact_p": exact_mcnemar_two_sided(b_ex, c_ex),
                "delta_cluster_boot_95": cluster_bootstrap_ci(diff_ex_items),
            },
            "coherent_acceptance_100": {
                "cfg1_only_accepted": b_coh,
                "cfg2_only_accepted": c_coh,
                "mcnemar_exact_p": exact_mcnemar_two_sided(b_coh, c_coh),
                "delta_cluster_boot_95": cluster_bootstrap_ci(diff_coh_items),
            },
            "ambiguous_abstention_40": {
                "cfg1_only_abstained": b_amb,
                "cfg2_only_abstained": c_amb,
                "mcnemar_exact_p": exact_mcnemar_two_sided(b_amb, c_amb),
                "delta_cluster_boot_95": cluster_bootstrap_ci(diff_amb_items),
            },
            "latency_ms_300": {
                "median_paired_diff_ms": round(statistics.median(lat_diffs), 2),
                "mean_paired_diff_ms": round(statistics.mean(lat_diffs), 2),
                "mean_diff_cluster_boot_95_ms": cluster_bootstrap_ci(lat_diff_items),
                "wilcoxon_signed_rank": wilcoxon_signed_rank_normal_p(lat_diffs),
            },
        }
    return out


def main() -> None:
    # 1) Verifica integridade absoluta do arquivo original (LF canônico Git e equivalência CRLF histórica)
    raw_bytes = ORIGINAL_PREDICTIONS_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    lf_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    assert lf_sha == EXPECTED_ORIGINAL_SHA256_LF and actual_sha in {
        EXPECTED_ORIGINAL_SHA256_LF,
        EXPECTED_ORIGINAL_SHA256_CRLF_HISTORICAL,
    }, (
        f"Integridade violada em {ORIGINAL_PREDICTIONS_PATH}: "
        f"actual={actual_sha}, lf={lf_sha} != {EXPECTED_ORIGINAL_SHA256_LF}"
    )

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases_by_id = {c["case_id"]: c for c in dataset["cases"]}

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        catalog_ncms = svc.get_active_ncm_set()

    orig_records = [
        json.loads(line)
        for line in ORIGINAL_PREDICTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(orig_records) == 1200

    # 2) Reprocessamento determinístico v2 sobre todas as 1.200 saídas brutas preservadas
    v2_records: list[dict[str, Any]] = []
    by_cfg_orig: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_cfg_v2: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for rec in orig_records:
        case = cases_by_id[rec["case_id"]]
        outcome = evaluate_raw_output_with_guards(
            rec["raw_output"],
            original_ncm=rec["declared_ncm"],
            product_description=case["xProd"],
            catalog_ncms=catalog_ncms,
            require_catalog_verification=True,
        )
        audit = outcome.semantic_audit
        v2_rec = {
            **rec,
            "evaluation_mode": "deterministic_reprocessing_of_8ecb33a_raw_outputs",
            "v2_raw_json_syntax_ok": outcome.raw_json_syntax_ok,
            "v2_raw_contract_valid": outcome.raw_contract_valid,
            "v2_postprocessed_valid": outcome.postprocessed_valid,
            "v2_guard_triggered": outcome.guard_triggered,
            "v2_guard_reasons": outcome.guard_reasons,
            "v2_audit_status": outcome.audit_status,
            "v2_catalog_verification_status": outcome.catalog_verification_status,
            "v2_error_code": outcome.error_code,
            "v2_pred_is_ncm_coherent": audit.is_ncm_coherent if audit else None,
            "v2_pred_needs_human_review": audit.needs_human_review if audit else True,
            "v2_proposed_ncm": audit.corrected_ncm if audit else None,
        }
        v2_records.append(v2_rec)
        by_cfg_orig[rec["config_id"]][rec["case_id"]] = rec
        by_cfg_v2[rec["config_id"]][rec["case_id"]] = v2_rec

    with V2_PREDICTIONS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for r in v2_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3) Calcula métricas completas (original 8ecb33a + reprocessado v2)
    orig_summary = {
        cid: compute_full_audit_metrics(
            cid,
            [by_cfg_orig[cid][k] for k in sorted(by_cfg_orig[cid].keys())],
            mode="original_8ecb33a",
            catalog_ncms=catalog_ncms,
        )
        for cid in CONFIG_ORDER
    }
    v2_summary = {
        cid: compute_full_audit_metrics(
            cid,
            [by_cfg_v2[cid][k] for k in sorted(by_cfg_v2[cid].keys())],
            mode="v2",
            catalog_ncms=catalog_ncms,
        )
        for cid in CONFIG_ORDER
    }

    report = {
        "schema_version": "2.0.0-remediation",
        "source_commit": "8ecb33a5325356854995bacdb2770a9a3bc4dec6",
        "source_predictions_file": "results/ablation_predictions.jsonl",
        "source_predictions_sha256": EXPECTED_ORIGINAL_SHA256,
        "evaluation_note": (
            "v2_reprocessed_guarded aplica exclusivamente os novos guardrails determinísticos "
            "(invariante incoerente sem correção -> revisão humana + validação no catálogo de 81 NCMs) "
            "sobre as exatas 1.200 saídas brutas preservadas do commit 8ecb33a, sem alterar prompts, "
            "recuperação ou pesos/inferência do modelo."
        ),
        "cluster_bootstrap_note": (
            "Intervalos de confiança 95% calculados via cluster-bootstrap (B=10.000, seed=2026) "
            "agrupado por cluster de NCM-alvo/produto para considerar a dependência entre variantes "
            "de um mesmo produto; intervalos de Wilson 95% são reportados apenas como referência i.i.d."
        ),
        "original_8ecb33a": {
            "configs": orig_summary,
            "paired_comparisons": compute_paired_comparisons(by_cfg_orig, mode="original_8ecb33a"),
        },
        "v2_reprocessed_guarded": {
            "configs": v2_summary,
            "paired_comparisons": compute_paired_comparisons(by_cfg_v2, mode="v2"),
        },
    }

    V2_METRICS_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    # 4) CSV compacto versionado com ambas visões (original_8ecb33a e v2_reprocessed_guarded)
    csv_rows: list[dict[str, Any]] = []
    for view_name, view_data in [
        ("original_8ecb33a", orig_summary),
        ("v2_reprocessed_guarded", v2_summary),
    ]:
        for cid in CONFIG_ORDER:
            m = view_data[cid]
            csv_rows.append(
                {
                    "view": view_name,
                    "config_id": cid,
                    "config_name": m["config_name"],
                    "n_cases": m["n_cases"],
                    "coh_precision_non_ambig": m["coherence_metrics"]["precision_non_ambiguous"],
                    "coh_recall": m["coherence_metrics"]["recall"],
                    "coh_f1": m["coherence_metrics"]["f1"],
                    "coh_accepted_of_100": m["coherence_metrics"]["coherent_accepted"],
                    "coh_abstained_of_100": m["coherence_metrics"]["coherent_abstained"],
                    "coh_flagged_incoh_of_100": m["coherence_metrics"]["coherent_flagged_incoherent_total"],
                    "err_det_precision": m["error_detection_metrics"]["precision"],
                    "err_det_recall": m["error_detection_metrics"]["recall"],
                    "err_det_f1": m["error_detection_metrics"]["f1"],
                    "exact_ncm_correct_of_160": m["exact_ncm_correction_metrics"]["exact_correct"],
                    "exact_ncm_acc": m["exact_ncm_correction_metrics"]["accuracy"],
                    "exact_ncm_selective_acc": m["exact_ncm_correction_metrics"]["selective_accuracy"],
                    "gross_acc_60": m["exact_ncm_correction_metrics"]["gross_error_acc"],
                    "fine_acc_80": m["exact_ncm_correction_metrics"]["fine_error_acc"],
                    "invalid_acc_20": m["exact_ncm_correction_metrics"]["invalid_ncm_acc"],
                    "coverage_all_300": m["abstention_and_coverage_metrics"]["coverage_all_300"],
                    "coverage_non_ambig_260": m["abstention_and_coverage_metrics"]["coverage_non_ambiguous_260"],
                    "abstention_rate_all": m["abstention_and_coverage_metrics"]["abstention_rate_all"],
                    "ambig_abst_recall_40": m["abstention_and_coverage_metrics"]["ambiguous_abstention_recall"],
                    "false_abst_rate_260": m["abstention_and_coverage_metrics"]["false_abstention_rate_non_ambig"],
                    "invalid_state_count": m["contract_and_integrity_metrics"]["invalid_state_incoh_no_rev_null_count"],
                    "out_of_catalog_proposed": m["contract_and_integrity_metrics"]["out_of_catalog_proposed_ncm_count"],
                    "raw_json_syntax_pct": m["contract_and_integrity_metrics"]["raw_json_syntax_pct"],
                    "raw_contract_valid_pct": m["contract_and_integrity_metrics"]["raw_contract_valid_pct"],
                    "post_valid_pct": m["contract_and_integrity_metrics"]["postprocessed_valid_pct"],
                    "median_total_ms": m["latency_metrics_ms"]["total_median_ms"],
                    "mean_total_ms": m["latency_metrics_ms"]["total_mean_ms"],
                    "p95_total_ms": m["latency_metrics_ms"]["total_p95_ms"],
                    "rag_median_us": m["latency_metrics_ms"]["rag_median_us"],
                }
            )

    with V2_METRICS_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    print("Reprocessing v2 complete!")
    for view_name, view_data in [("ORIGINAL 8ecb33a", orig_summary), ("V2 REPROCESSED", v2_summary)]:
        print(f"\n=== {view_name} ===")
        for cid in CONFIG_ORDER:
            m = view_data[cid]
            print(
                f"Cfg {cid}: CohP={m['coherence_metrics']['precision_non_ambiguous_fraction']} "
                f"CohR={m['coherence_metrics']['recall_fraction']} "
                f"CohFlaggedIncoh={m['coherence_metrics']['coherent_flagged_incoherent_total']} "
                f"ErrDetF1={m['error_detection_metrics']['f1']:.4f} "
                f"Exact={m['exact_ncm_correction_metrics']['fraction']} "
                f"({m['exact_ncm_correction_metrics']['accuracy']*100:.2f}%, "
                f"boot95={m['exact_ncm_correction_metrics']['cluster_boot_95']['ci_95']}) "
                f"AmbRec={m['abstention_and_coverage_metrics']['ambiguous_abstention_fraction']} "
                f"Abst={m['abstention_and_coverage_metrics']['abstention_rate_fraction']} "
                f"InvState={m['contract_and_integrity_metrics']['invalid_state_incoh_no_rev_null_count']} "
                f"OutCat={m['contract_and_integrity_metrics']['out_of_catalog_proposed_ncm_count']} "
                f"RawCtr={m['contract_and_integrity_metrics']['raw_contract_valid_pct']}%"
            )

    print("\n=== PAIRED COMPARISONS (V2 REPROCESSED) ===")
    for k, v in report["v2_reprocessed_guarded"]["paired_comparisons"].items():
        print(
            f"  {k}: Exact160 b={v['exact_ncm_160']['cfg1_only_correct']}, c={v['exact_ncm_160']['cfg2_only_correct']}, "
            f"McNemar p={v['exact_ncm_160']['mcnemar_exact_p']:.4g}, "
            f"boot95={v['exact_ncm_160']['delta_cluster_boot_95']['ci_95']} | "
            f"Lat med_diff={v['latency_ms_300']['median_paired_diff_ms']}ms, "
            f"Wilcoxon p={v['latency_ms_300']['wilcoxon_signed_rank']['p_value_two_sided']:.4g}"
        )


if __name__ == "__main__":
    main()
