"""Post-hoc sensitivity analysis excluding the 22 audited simplified/divergent-label cases.

Utiliza EXCLUSIVAMENTE os resultados preservados (``results/ablation_predictions.jsonl``,
``results/v2_reprocessed_predictions.jsonl``, ``results/v2_lexical_baseline_predictions.jsonl``)
e os exatos 22 casos únicos identificados em ``results/v2_catalog_provenance_audit.json``.

IMPORTANTE:
- Trata-se explicitamente de uma *post-hoc sensitivity analysis*, NÃO de um novo benchmark
  independente.
- Preserva integralmente os resultados originais de 300 casos e não altera nenhum rótulo.
- Reporta todos os denominadores efetivos após a exclusão, intervalos de confiança 95% via
  cluster-bootstrap (B=10.000, seed=2026) e comparações pareadas (McNemar exato).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
SRC_DIR = REPO_ROOT / "src"
for p in (str(BENCH_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from reprocess_and_evaluate_v2 import (  # noqa: E402
    CONFIG_ORDER,
    cluster_bootstrap_ci,
    compute_full_audit_metrics,
    compute_paired_comparisons,
    exact_mcnemar_two_sided,
    wilson_ci_95,
)
from symbolic_engine import DEFAULT_TIPI_DB_PATH, NcmLookupService  # noqa: E402

PROVENANCE_PATH = REPO_ROOT / "results" / "v2_catalog_provenance_audit.json"
V2_PREDS_PATH = REPO_ROOT / "results" / "v2_reprocessed_predictions.jsonl"
LEX_PREDS_PATH = REPO_ROOT / "results" / "v2_lexical_baseline_predictions.jsonl"
DATASET_PATH = REPO_ROOT / "data" / "benchmark_300_cases.json"
OUT_PATH = REPO_ROOT / "results" / "v2_sensitivity_excluding_22.json"


def compute_subset_metrics(
    cfg_id: str,
    records: list[dict[str, Any]],
    *,
    mode: str,
    catalog_ncms: frozenset[str],
) -> dict[str, Any]:
    """Recalcula métricas com denominadores efetivos exatos sobre um subconjunto filtrado."""
    m = compute_full_audit_metrics(cfg_id, records, mode=mode, catalog_ncms=catalog_ncms)

    # Corrigir denominadores fixos de 100/160/40/260/300 de compute_full_audit_metrics
    # para os denominadores efetivos reais do subconjunto filtrado!
    st = m["decision_matrix"]["strata_totals"]
    n_tot = len(records)
    n_coh = st["coherent"]
    n_gross = st["gross_error"]
    n_fine = st["fine_error"]
    n_inv = st["invalid_ncm"]
    n_err = n_gross + n_fine + n_inv
    n_amb = st["ambiguous"]
    n_non_amb = n_coh + n_err

    cm = m["coherence_metrics"]
    coh_tp = cm["tp"]
    coh_fp = cm["fp_from_errors"]
    coh_abst = cm["coherent_abstained"]
    coh_flagged = n_coh - coh_tp - coh_abst
    coh_prec = coh_tp / (coh_tp + coh_fp) if (coh_tp + coh_fp) > 0 else 0.0
    coh_rec = coh_tp / n_coh if n_coh > 0 else 0.0
    coh_f1 = (2 * coh_prec * coh_rec / (coh_prec + coh_rec)) if (coh_prec + coh_rec) > 0 else 0.0

    em = m["error_detection_metrics"]
    err_tp = em["tp"]
    err_fp = em["fp_coherent_flagged"]
    err_prec = err_tp / (err_tp + err_fp) if (err_tp + err_fp) > 0 else 0.0
    err_rec = err_tp / n_err if n_err > 0 else 0.0
    err_f1 = (2 * err_prec * err_rec / (err_prec + err_rec)) if (err_prec + err_rec) > 0 else 0.0

    ex = m["exact_ncm_correction_metrics"]
    ab = m["abstention_and_coverage_metrics"]

    return {
        "config_id": cfg_id,
        "evaluation_mode": mode,
        "effective_denominators": {
            "total": n_tot,
            "coherent": n_coh,
            "error_total": n_err,
            "gross_error": n_gross,
            "fine_error": n_fine,
            "invalid_ncm": n_inv,
            "ambiguous": n_amb,
            "non_ambiguous": n_non_amb,
        },
        "decision_matrix": m["decision_matrix"],
        "coherence": {
            "precision": round(coh_prec, 4),
            "precision_fraction": f"{coh_tp}/{coh_tp + coh_fp}",
            "recall": round(coh_rec, 4),
            "recall_fraction": f"{coh_tp}/{n_coh}",
            "recall_cluster_boot_95": cm["recall_cluster_boot_95"],
            "f1": round(coh_f1, 4),
            "coherent_abstained_fraction": f"{coh_abst}/{n_coh}",
            "coherent_flagged_incoherent_fraction": f"{coh_flagged}/{n_coh}",
        },
        "error_detection": {
            "precision": round(err_prec, 4),
            "precision_fraction": f"{err_tp}/{err_tp + err_fp}",
            "recall": round(err_rec, 4),
            "recall_fraction": f"{err_tp}/{n_err}",
            "recall_cluster_boot_95": em["recall_cluster_boot_95"],
            "f1": round(err_f1, 4),
        },
        "exact_ncm_correction": {
            "accuracy": ex["accuracy"],
            "fraction": ex["fraction"],
            "cluster_boot_95": ex["cluster_boot_95"],
            "wilson_95": list(wilson_ci_95(ex["exact_correct"], n_err)),
            "selective_accuracy": ex["selective_accuracy"],
            "selective_fraction": ex["selective_fraction"],
            "gross_fraction": f"{ex['gross_error_exact']}/{n_gross}",
            "gross_acc": round(ex["gross_error_exact"] / n_gross, 4) if n_gross else 0.0,
            "fine_fraction": f"{ex['fine_error_exact']}/{n_fine}",
            "fine_acc": round(ex["fine_error_exact"] / n_fine, 4) if n_fine else 0.0,
            "invalid_fraction": f"{ex['invalid_ncm_exact']}/{n_inv}",
            "invalid_acc": round(ex["invalid_ncm_exact"] / n_inv, 4) if n_inv else 0.0,
        },
        "abstention_and_coverage": {
            "abstention_rate": ab["abstention_rate_all"],
            "abstention_fraction": ab["abstention_rate_fraction"],
            "abstention_cluster_boot_95": ab["abstention_cluster_boot_95"],
            "coverage_total": ab["coverage_all_300"],
            "coverage_total_fraction": ab["coverage_all_fraction"],
            "coverage_non_ambig": ab["coverage_non_ambiguous_260"],
            "coverage_non_ambig_fraction": ab["coverage_non_ambig_fraction"],
            "ambiguous_abstention_recall": ab["ambiguous_abstention_recall"],
            "ambiguous_abstention_fraction": ab["ambiguous_abstention_fraction"],
            "ambiguous_cluster_boot_95": ab["ambiguous_cluster_boot_95"],
        },
        "integrity": {
            "invalid_state_count": m["contract_and_integrity_metrics"]["invalid_state_incoh_no_rev_null_count"],
            "out_of_catalog_proposed_count": m["contract_and_integrity_metrics"]["out_of_catalog_proposed_ncm_count"],
        },
    }


def compute_lexical_subset(
    lex_preds: list[dict[str, Any]],
    v2_d_by_case: dict[str, dict[str, Any]],
    excluded_ids: set[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_var: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in lex_preds:
        if p["case_id"] not in excluded_ids:
            by_var[p["baseline_variant"]].append(p)

    for vname, preds in by_var.items():
        err_preds = [p for p in preds if p["ground_truth_corrected_ncm"] is not None]
        n_err = len(err_preds)
        r1 = r3 = r5 = 0
        mrr_sum = 0.0
        r1_boot: list[tuple[str, float]] = []
        r3_boot: list[tuple[str, float]] = []
        r5_boot: list[tuple[str, float]] = []
        strata = {
            "gross_error": {"n": 0, "r1": 0, "r3": 0, "r5": 0},
            "fine_error": {"n": 0, "r1": 0, "r3": 0, "r5": 0},
            "invalid_ncm": {"n": 0, "r1": 0, "r3": 0, "r5": 0},
        }

        b_lex_only = c_neu_only = both_ok = both_wrong = 0
        diff_items: list[tuple[str, float]] = []

        for p in err_preds:
            gt = p["ground_truth_corrected_ncm"]
            cat = p["category"]
            rank = p["target_rank"]
            strata[cat]["n"] += 1
            hit1 = rank == 1
            hit3 = rank is not None and rank <= 3
            hit5 = rank is not None and rank <= 5
            if hit1:
                r1 += 1
                strata[cat]["r1"] += 1
            if hit3:
                r3 += 1
                strata[cat]["r3"] += 1
            if hit5:
                r5 += 1
                strata[cat]["r5"] += 1
            if rank is not None:
                mrr_sum += 1.0 / rank
            r1_boot.append((gt, 1.0 if hit1 else 0.0))
            r3_boot.append((gt, 1.0 if hit3 else 0.0))
            r5_boot.append((gt, 1.0 if hit5 else 0.0))

            neu = v2_d_by_case[p["case_id"]]
            neu_ok = (neu["v2_audit_status"] == "CORRECTED") and (neu["v2_proposed_ncm"] == gt)
            if hit1 and neu_ok:
                both_ok += 1
            elif hit1 and not neu_ok:
                b_lex_only += 1
            elif not hit1 and neu_ok:
                c_neu_only += 1
            else:
                both_wrong += 1
            diff_items.append((gt, (1.0 if neu_ok else 0.0) - (1.0 if hit1 else 0.0)))

        coh_preds = [p for p in preds if p["category"] == "coherent"]
        amb_preds = [p for p in preds if p["category"] == "ambiguous"]

        out[vname] = {
            "effective_error_denominator": n_err,
            "recall_at_1": round(r1 / n_err, 4),
            "recall_at_1_fraction": f"{r1}/{n_err}",
            "recall_at_1_cluster_boot_95": cluster_bootstrap_ci(r1_boot),
            "recall_at_3": round(r3 / n_err, 4),
            "recall_at_3_fraction": f"{r3}/{n_err}",
            "recall_at_3_cluster_boot_95": cluster_bootstrap_ci(r3_boot),
            "recall_at_5": round(r5 / n_err, 4),
            "recall_at_5_fraction": f"{r5}/{n_err}",
            "recall_at_5_cluster_boot_95": cluster_bootstrap_ci(r5_boot),
            "mrr_at_5": round(mrr_sum / n_err, 4),
            "by_stratum": {
                s: {
                    "n": d["n"],
                    "r1_fraction": f"{d['r1']}/{d['n']}",
                    "r1": round(d["r1"] / d["n"], 4),
                    "r3_fraction": f"{d['r3']}/{d['n']}",
                    "r5_fraction": f"{d['r5']}/{d['n']}",
                }
                for s, d in strata.items()
            },
            "diagnostic_coherent": {
                "n": len(coh_preds),
                "top1_matches_declared": sum(1 for p in coh_preds if p["target_rank"] == 1),
            },
            "diagnostic_ambiguous": {
                "n": len(amb_preds),
                "returned_spurious_candidates": sum(1 for p in amb_preds if len(p["top5_ncms"]) > 0),
            },
            "paired_vs_v2_BD": {
                "n_error_cases": n_err,
                "both_correct": both_ok,
                "lexical_only": b_lex_only,
                "neural_bd_only": c_neu_only,
                "both_incorrect": both_wrong,
                "mcnemar_exact_p": exact_mcnemar_two_sided(b_lex_only, c_neu_only),
                "delta_neural_minus_lexical_cluster_boot_95": cluster_bootstrap_ci(diff_items),
            },
        }
    return out


def main() -> None:
    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    excluded_ids = sorted(
        {
            cid
            for item in prov["dubious_or_simplified_labels_audit"]
            if item["issue_type"] != "subset_absence_vs_official_nonexistence"
            for cid in item["affected_case_ids"]
        }
    )
    excluded_set = set(excluded_ids)
    assert len(excluded_set) == 22, f"Expected 22 excluded cases, got {len(excluded_set)}"

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    excluded_by_stratum = Counter(
        c["category"] for c in dataset["cases"] if c["case_id"] in excluded_set
    )
    retained_by_stratum = Counter(
        c["category"] for c in dataset["cases"] if c["case_id"] not in excluded_set
    )

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        catalog_ncms = svc.get_active_ncm_set()

    v2_recs = [
        json.loads(line)
        for line in V2_PREDS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lex_preds = [
        json.loads(line)
        for line in LEX_PREDS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    by_cfg_retained: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in v2_recs:
        if r["case_id"] not in excluded_set:
            by_cfg_retained[r["config_id"]][r["case_id"]] = r

    orig_subset = {
        cid: compute_subset_metrics(
            cid,
            [by_cfg_retained[cid][k] for k in sorted(by_cfg_retained[cid].keys())],
            mode="original_8ecb33a",
            catalog_ncms=catalog_ncms,
        )
        for cid in CONFIG_ORDER
    }
    v2_subset = {
        cid: compute_subset_metrics(
            cid,
            [by_cfg_retained[cid][k] for k in sorted(by_cfg_retained[cid].keys())],
            mode="v2",
            catalog_ncms=catalog_ncms,
        )
        for cid in CONFIG_ORDER
    }

    lexical_subset = compute_lexical_subset(
        lex_preds,
        by_cfg_retained["D"],
        excluded_set,
    )

    def _relabel_paired(pc: dict[str, Any]) -> dict[str, Any]:
        renamed: dict[str, Any] = {}
        key_map = {
            "exact_ncm_160": "exact_ncm_147",
            "coherent_acceptance_100": "coherent_acceptance_92",
            "ambiguous_abstention_40": "ambiguous_abstention_39",
            "latency_ms_300": "latency_ms_278",
        }
        for pair_name, pdata in pc.items():
            renamed[pair_name] = {key_map.get(k, k): v for k, v in pdata.items()}
        return renamed

    report = {
        "schema_version": "2.1.0-publication-gate",
        "analysis_type": "post_hoc_sensitivity_analysis",
        "methodological_disclaimer": (
            "Análise de sensibilidade post-hoc conduzida exclusivamente sobre os 1.200 registros "
            "brutos preservados (commit 8ecb33a) e baselines lexicais já executados, excluindo os "
            "22 casos identificados em results/v2_catalog_provenance_audit.json. NÃO constitui um "
            "novo benchmark independente; a avaliação primária de 300 casos permanece integralmente "
            "preservada e nenhum rótulo foi alterado."
        ),
        "excluded_cases_count": len(excluded_ids),
        "excluded_case_ids": excluded_ids,
        "excluded_by_stratum": dict(excluded_by_stratum),
        "retained_cases_count": 300 - len(excluded_ids),
        "retained_by_stratum": dict(retained_by_stratum),
        "original_8ecb33a_excluding_22": {
            "configs": orig_subset,
            "paired_comparisons": _relabel_paired(
                compute_paired_comparisons(by_cfg_retained, mode="original_8ecb33a")
            ),
        },
        "v2_reprocessed_excluding_22": {
            "configs": v2_subset,
            "paired_comparisons": _relabel_paired(
                compute_paired_comparisons(by_cfg_retained, mode="v2")
            ),
        },
        "lexical_baselines_excluding_22": lexical_subset,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Post-hoc sensitivity analysis written to {OUT_PATH}")
    print(f"Excluded 22 cases by stratum: {dict(excluded_by_stratum)}")
    print(f"Retained 278 cases by stratum: {dict(retained_by_stratum)}")
    print("\n=== V2 REPROCESSED (278-case post-hoc sensitivity) ===")
    for cid in CONFIG_ORDER:
        m = v2_subset[cid]
        print(
            f"Cfg {cid}: CohP={m['coherence']['precision_fraction']} "
            f"CohR={m['coherence']['recall_fraction']} ({m['coherence']['recall']*100:.2f}%, "
            f"CI={m['coherence']['recall_cluster_boot_95']['ci_95']}) | "
            f"ErrDet F1={m['error_detection']['f1']:.4f} | "
            f"Exact={m['exact_ncm_correction']['fraction']} ({m['exact_ncm_correction']['accuracy']*100:.2f}%, "
            f"CI={m['exact_ncm_correction']['cluster_boot_95']['ci_95']}) | "
            f"Sel={m['exact_ncm_correction']['selective_fraction']} | "
            f"AmbRec={m['abstention_and_coverage']['ambiguous_abstention_fraction']} "
            f"({m['abstention_and_coverage']['ambiguous_abstention_recall']*100:.2f}%) | "
            f"Cov={m['abstention_and_coverage']['coverage_total_fraction']}"
        )
    print("\n=== LEXICAL BASELINES (278-case post-hoc sensitivity) ===")
    for vname, lv in lexical_subset.items():
        cmp = lv["paired_vs_v2_BD"]
        print(
            f"{vname}: R@1={lv['recall_at_1_fraction']} ({lv['recall_at_1']*100:.2f}%, "
            f"CI={lv['recall_at_1_cluster_boot_95']['ci_95']}) | "
            f"R@3={lv['recall_at_3_fraction']} ({lv['recall_at_3']*100:.2f}%) | "
            f"R@5={lv['recall_at_5_fraction']} ({lv['recall_at_5']*100:.2f}%) | "
            f"vs B/D: lex_only={cmp['lexical_only']}, neu_only={cmp['neural_bd_only']}, "
            f"McNemar p={cmp['mcnemar_exact_p']:.4g}, "
            f"delta={cmp['delta_neural_minus_lexical_cluster_boot_95']}"
        )


if __name__ == "__main__":
    main()
