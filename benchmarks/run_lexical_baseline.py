"""Baseline lexical não-neural independente baseado em SQLite FTS5/BM25.

Avalia duas variantes puramente determinísticas sobre ``data/tipi_official_v2026.sqlite``
(subconjunto experimental curado de 81 NCMs em 21 capítulos):
1. ``fts5_bm25_raw``: consulta FTS5/BM25 direta sobre os tokens normalizados de ``xProd``
   (sem dicionário manual de expansão de abreviações de ERP).
2. ``fts5_bm25_erp_expanded``: consulta FTS5/BM25 usando a mesma expansão lexical de
   abreviações de ERP (``_build_fts5_match_query``) empregada pelo retriever RAG do pipeline.

Métricas reportadas:
- Recall@1 (= acurácia top-1 de recuperação), Recall@3, Recall@5 e MRR nos 160 casos com
  correção esperada (global + estratos: 60 gross_error, 80 fine_error, 20 invalid_ncm).
- Intervalos de confiança 95% por cluster-bootstrap (agrupado por NCM-alvo) e Wilson 95%.
- Comparação pareada (McNemar exato + cluster-bootstrap) contra Config B/D nos 160 erros,
  explicitando a NÃO-equivalência de tarefas: o baseline lexical executa apenas ranqueamento
  por similaridade de texto (não audita coerência, não abstém em casos ambíguos e não gera
  descrições normalizadas/justificativas).
- Comportamento diagnóstico nos 100 casos coerentes e 40 casos ambíguos + latências (média,
  mediana, p95 em µs).
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from symbolic_engine import (  # noqa: E402
    DEFAULT_TIPI_DB_PATH,
    NcmLookupService,
    _FTS_STOPWORDS,
    _strip_accents,
)

DATASET_PATH = REPO_ROOT / "data" / "benchmark_300_cases.json"
V2_PREDICTIONS_PATH = REPO_ROOT / "results" / "v2_reprocessed_predictions.jsonl"
OUT_METRICS_PATH = REPO_ROOT / "results" / "v2_lexical_baseline_metrics.json"
OUT_PREDS_PATH = REPO_ROOT / "results" / "v2_lexical_baseline_predictions.jsonl"


def build_raw_fts5_query(product_description: str) -> str:
    """Constrói consulta FTS5/BM25 puramente lexical (sem dicionário manual de abreviações ERP)."""
    ascii_lower = _strip_accents(product_description).lower()
    raw_tokens = re.findall(r"[a-z]{2,}[0-9]*", ascii_lower)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        alpha_tok = re.sub(r"[0-9]+$", "", tok)
        if not alpha_tok or len(alpha_tok) < 3 or alpha_tok in _FTS_STOPWORDS:
            continue
        if alpha_tok not in seen:
            seen.add(alpha_tok)
            terms.append(f"{alpha_tok}*")
    if not terms:
        return ""
    return " OR ".join(terms[:16])


def search_raw_fts5(svc: NcmLookupService, xprod: str, top_k: int = 5) -> list[dict[str, Any]]:
    query = build_raw_fts5_query(xprod)
    if not query:
        return []
    rows = svc._cursor.execute(svc._FTS5_SEARCH_SQL, (query, top_k)).fetchall()
    return [{"ncm": str(r[0]), "score": round(float(r[2]), 4)} for r in rows]


def search_expanded_fts5(svc: NcmLookupService, xprod: str, top_k: int = 5) -> list[dict[str, Any]]:
    cands = svc.search_ncm_candidates(xprod, top_k=top_k)
    return [{"ncm": c.ncm, "score": c.bm25_score} for c in cands]


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def cluster_bootstrap_ci(items: list[tuple[str, float]], n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for cid, v in items:
        clusters[cid].append(v)
    keys = sorted(clusters.keys())
    k = len(keys)
    arrs = [np.array(clusters[ck], dtype=np.float64) for ck in keys]
    all_vals = np.concatenate(arrs)
    c_sums = np.array([a.sum() for a in arrs], dtype=np.float64)
    c_lens = np.array([len(a) for a in arrs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot = c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "estimate": round(float(all_vals.mean()), 4),
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "n_items": int(len(all_vals)),
        "n_clusters": int(k),
    }


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n))


def evaluate_variant(
    name: str,
    search_fn: Any,
    svc: NcmLookupService,
    cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Warm-up fora da cronometragem
    for c in cases[:10]:
        _ = search_fn(svc, c["xProd"], 5)

    preds: list[dict[str, Any]] = []
    latencies_us: list[float] = []

    r1_err = r3_err = r5_err = 0
    mrr_err_sum = 0.0
    err_total = 0
    by_stratum = {
        "gross_error": {"n": 0, "r1": 0, "r3": 0, "r5": 0},
        "fine_error": {"n": 0, "r1": 0, "r3": 0, "r5": 0},
        "invalid_ncm": {"n": 0, "r1": 0, "r3": 0, "r5": 0},
    }
    r1_err_boot: list[tuple[str, float]] = []
    r3_err_boot: list[tuple[str, float]] = []
    r5_err_boot: list[tuple[str, float]] = []

    coh_total = coh_top1 = coh_top3 = coh_top5 = 0
    ambig_total = ambig_empty = ambig_non_empty = 0

    for case in cases:
        t0 = time.perf_counter_ns()
        cands = search_fn(svc, case["xProd"], 5)
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        latencies_us.append(dt_us)

        ranked_ncms = [c["ncm"] for c in cands]
        top1 = ranked_ncms[0] if ranked_ncms else None
        cat = case["category"]
        gt_ncm = case["ground_truth_corrected_ncm"]

        rank_pos: int | None = None
        if gt_ncm is not None:
            err_total += 1
            by_stratum[cat]["n"] += 1
            if gt_ncm in ranked_ncms:
                rank_pos = ranked_ncms.index(gt_ncm) + 1
            hit1 = rank_pos == 1
            hit3 = rank_pos is not None and rank_pos <= 3
            hit5 = rank_pos is not None and rank_pos <= 5
            if hit1:
                r1_err += 1
                by_stratum[cat]["r1"] += 1
            if hit3:
                r3_err += 1
                by_stratum[cat]["r3"] += 1
            if hit5:
                r5_err += 1
                by_stratum[cat]["r5"] += 1
            if rank_pos is not None:
                mrr_err_sum += 1.0 / rank_pos
            r1_err_boot.append((gt_ncm, 1.0 if hit1 else 0.0))
            r3_err_boot.append((gt_ncm, 1.0 if hit3 else 0.0))
            r5_err_boot.append((gt_ncm, 1.0 if hit5 else 0.0))
        elif cat == "coherent":
            coh_total += 1
            target = case["declared_ncm"]
            if target in ranked_ncms:
                rank_pos = ranked_ncms.index(target) + 1
            if rank_pos == 1:
                coh_top1 += 1
            if rank_pos is not None and rank_pos <= 3:
                coh_top3 += 1
            if rank_pos is not None and rank_pos <= 5:
                coh_top5 += 1
        elif cat == "ambiguous":
            ambig_total += 1
            if not ranked_ncms:
                ambig_empty += 1
            else:
                ambig_non_empty += 1

        preds.append(
            {
                "baseline_variant": name,
                "case_id": case["case_id"],
                "category": cat,
                "declared_ncm": case["declared_ncm"],
                "ground_truth_corrected_ncm": gt_ncm,
                "top1_ncm": top1,
                "top5_ncms": ranked_ncms,
                "target_rank": rank_pos,
                "latency_us": round(dt_us, 2),
            }
        )

    strata_metrics = {}
    for s, d in by_stratum.items():
        n = d["n"]
        strata_metrics[s] = {
            "n": n,
            "recall_at_1": round(d["r1"] / n, 4),
            "recall_at_1_fraction": f"{d['r1']}/{n}",
            "recall_at_3": round(d["r3"] / n, 4),
            "recall_at_3_fraction": f"{d['r3']}/{n}",
            "recall_at_5": round(d["r5"] / n, 4),
            "recall_at_5_fraction": f"{d['r5']}/{n}",
        }

    summary = {
        "variant": name,
        "expected_correction_cases_160": {
            "n": err_total,
            "recall_at_1_top1_accuracy": round(r1_err / err_total, 4),
            "recall_at_1_fraction": f"{r1_err}/{err_total}",
            "recall_at_1_wilson_95": wilson_ci_95(r1_err, err_total),
            "recall_at_1_cluster_boot_95": cluster_bootstrap_ci(r1_err_boot),
            "recall_at_3": round(r3_err / err_total, 4),
            "recall_at_3_fraction": f"{r3_err}/{err_total}",
            "recall_at_3_wilson_95": wilson_ci_95(r3_err, err_total),
            "recall_at_3_cluster_boot_95": cluster_bootstrap_ci(r3_err_boot),
            "recall_at_5": round(r5_err / err_total, 4),
            "recall_at_5_fraction": f"{r5_err}/{err_total}",
            "recall_at_5_wilson_95": wilson_ci_95(r5_err, err_total),
            "recall_at_5_cluster_boot_95": cluster_bootstrap_ci(r5_err_boot),
            "mrr_at_5": round(mrr_err_sum / err_total, 4),
            "by_stratum": strata_metrics,
        },
        "diagnostic_coherent_cases_100": {
            "n": coh_total,
            "top1_matches_declared": coh_top1,
            "top3_contains_declared": coh_top3,
            "top5_contains_declared": coh_top5,
            "note": (
                "Diagnóstico de recuperação apenas; um ranker FTS5/BM25 não decide coerência "
                "nem abstém por conta própria sem um limiar calibrado externo."
            ),
        },
        "diagnostic_ambiguous_cases_40": {
            "n": ambig_total,
            "returned_zero_candidates": ambig_empty,
            "returned_spurious_candidates": ambig_non_empty,
            "note": (
                "Descrições genéricas ainda retornam candidatos espúrios quando palavras comuns "
                "aparecem no catálogo, evidenciando que BM25 puro não resolve triagem de ambiguidade."
            ),
        },
        "latency_us_all_300": {
            "mean_us": round(statistics.mean(latencies_us), 2),
            "median_us": round(statistics.median(latencies_us), 2),
            "p95_us": round(float(np.percentile(latencies_us, 95)), 2),
        },
    }
    return summary, preds


def compare_vs_neural_bd(
    variant_preds: list[dict[str, Any]],
    v2_bd_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Comparação pareada nos 160 casos de erro (explicitando não-equivalência de tarefas)."""
    b_lex_only = 0
    c_neural_only = 0
    both_ok = 0
    both_wrong = 0
    diff_items: list[tuple[str, float]] = []

    for p in variant_preds:
        gt = p["ground_truth_corrected_ncm"]
        if gt is None:
            continue
        cid = p["case_id"]
        lex_ok = p["top1_ncm"] == gt
        neu = v2_bd_records[cid]
        neu_ok = (neu["v2_audit_status"] == "CORRECTED") and (neu["v2_proposed_ncm"] == gt)
        if lex_ok and neu_ok:
            both_ok += 1
        elif lex_ok and not neu_ok:
            b_lex_only += 1
        elif not lex_ok and neu_ok:
            c_neural_only += 1
        else:
            both_wrong += 1
        diff_items.append((gt, (1.0 if neu_ok else 0.0) - (1.0 if lex_ok else 0.0)))

    return {
        "task_equivalence_warning": (
            "Tarefas NÃO equivalentes: o baseline FTS5/BM25 executa ranqueamento lexical "
            "condicionado à existência de um alvo de correção (sem decidir coerência, sem "
            "abstenção em ambiguidades e sem gerar normalização/justificativa). Configs B/D "
            "executam auditoria conjunta (coerência + abstenção + proposta de correção)."
        ),
        "n_error_cases": 160,
        "both_correct": both_ok,
        "lexical_top1_only_correct": b_lex_only,
        "neural_bd_only_correct": c_neural_only,
        "both_incorrect": both_wrong,
        "mcnemar_exact_p": exact_mcnemar(b_lex_only, c_neural_only),
        "delta_neural_minus_lexical_cluster_boot_95": cluster_bootstrap_ci(diff_items),
    }


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    v2_recs = [
        json.loads(line)
        for line in V2_PREDICTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v2_d_by_case = {r["case_id"]: r for r in v2_recs if r["config_id"] == "D"}

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        raw_summary, raw_preds = evaluate_variant("fts5_bm25_raw", search_raw_fts5, svc, cases)
        exp_summary, exp_preds = evaluate_variant("fts5_bm25_erp_expanded", search_expanded_fts5, svc, cases)

    all_preds = raw_preds + exp_preds
    with OUT_PREDS_PATH.open("w", encoding="utf-8") as fh:
        for p in all_preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "schema_version": "2.0.0-remediation",
        "catalog_db": "data/tipi_official_v2026.sqlite",
        "catalog_scope": "81 manually curated NCMs across 21 chapters (experimental subset, NOT full official TIPI)",
        "variants": {
            "fts5_bm25_raw": raw_summary,
            "fts5_bm25_erp_expanded": exp_summary,
        },
        "paired_comparison_vs_v2_config_B_and_D": {
            "fts5_bm25_raw_vs_BD": compare_vs_neural_bd(raw_preds, v2_d_by_case),
            "fts5_bm25_erp_expanded_vs_BD": compare_vs_neural_bd(exp_preds, v2_d_by_case),
        },
    }
    OUT_METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for vname in ("fts5_bm25_raw", "fts5_bm25_erp_expanded"):
        v = report["variants"][vname]["expected_correction_cases_160"]
        lat = report["variants"][vname]["latency_us_all_300"]
        cmp = report["paired_comparison_vs_v2_config_B_and_D"][f"{vname}_vs_BD"]
        print(
            f"{vname}: R@1={v['recall_at_1_fraction']} ({v['recall_at_1_top1_accuracy']*100:.2f}%, "
            f"boot95={v['recall_at_1_cluster_boot_95']['ci_95']}) | "
            f"R@3={v['recall_at_3_fraction']} ({v['recall_at_3']*100:.2f}%) | "
            f"R@5={v['recall_at_5_fraction']} ({v['recall_at_5']*100:.2f}%) | "
            f"MRR@5={v['mrr_at_5']:.4f} | med_lat={lat['median_us']} us"
        )
        print(
            f"  Strata R@1: Gross={v['by_stratum']['gross_error']['recall_at_1_fraction']}, "
            f"Fine={v['by_stratum']['fine_error']['recall_at_1_fraction']}, "
            f"Invalid={v['by_stratum']['invalid_ncm']['recall_at_1_fraction']}"
        )
        print(
            f"  vs B/D (160): lex_only={cmp['lexical_top1_only_correct']}, "
            f"neural_only={cmp['neural_bd_only_correct']}, McNemar p={cmp['mcnemar_exact_p']:.4g}, "
            f"delta(B/D - lex)={cmp['delta_neural_minus_lexical_cluster_boot_95']}"
        )


if __name__ == "__main__":
    main()
