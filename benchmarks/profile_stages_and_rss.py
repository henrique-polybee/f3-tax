"""Perfilamento granular de latência por estágio e medição real de RSS durante execução neural.

Reconcilia todos os números de latência e memória do manuscrito:
1. Ingestão XML (preservada de results/lxml_benchmark_results.json: 25.000 itens em 20,9006 s
   = 1.196,14 itens/s = 836,02 µs/item).
2. Estágios simbólicos e de orquestração separados (média, mediana, p95 em µs):
   - Lookup exato SQLite (get_entry)
   - FTS5/BM25 isolado (top_k=3 vs top_k=5)
   - RAG completo lookup_with_fts5_fallback (top_k=3 vs top_k=5) + reconciliação com os
     300 registros brutos de Config B e Config D (mediana D = 253,5 µs)
   - Montagem do prompt (format_item_prompt)
   - Pós-processamento + guardrails determinísticos (evaluate_raw_output_with_guards)
   - Simulação aritmética Decimal (CbsIbsCalculator.calculate)
   - Montagem + serialização JSON do registro final (assemble_final_db_record + to_db_json)
3. Inferência neural (média, mediana, p95 em ms/s sobre os 1.200 registros preservados A/B/C/D).
4. Latência end-to-end reconciliada.
5. Medição real de RSS (psutil) e Peak Working Set durante execução neural completa CPU-only
   (10 casos estratificados de benchmark_300_cases.json com Qwen2.5-3B-Instruct-Q4_K_M).
"""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuro_router import (  # noqa: E402
    DEFAULT_N_CTX,
    NeuroTaxRouter,
    evaluate_raw_output_with_guards,
    format_item_prompt,
    process_nfe_batch,
)
from nfe_ingestion import NFeBatchItem, NFeItem  # noqa: E402
from symbolic_engine import (  # noqa: E402
    CbsIbsCalculator,
    DEFAULT_TIPI_DB_PATH,
    ILLUSTRATIVE_IVA_DUAL_PROFILE,
    NcmLookupService,
    assemble_final_db_record,
)

DATASET_PATH = REPO_ROOT / "data" / "benchmark_300_cases.json"
LXML_RESULTS_PATH = REPO_ROOT / "results" / "lxml_benchmark_results.json"
ORIG_PREDS_PATH = REPO_ROOT / "results" / "ablation_predictions.jsonl"
OUT_PATH = REPO_ROOT / "results" / "v2_latency_memory_profile.json"


def summarize_samples(values: list[float], unit: str) -> dict[str, Any]:
    arr = np.array(values, dtype=np.float64)
    return {
        "unit": unit,
        "n": int(len(values)),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def _case_to_batch_item(case: dict[str, Any], idx: int) -> NFeBatchItem:
    return NFeBatchItem(
        chNFe=f"3526111234567800019955001000000{idx:03d}1000000{idx:03d}9",
        nNF=str(idx),
        emit_uf="SP",
        dest_uf="SP",
        natOp=case.get("natOp", "VENDA DE MERCADORIA"),
        tpNF="1",
        item=NFeItem(
            nItem=idx,
            cProd=case["cProd"],
            xProd=case["xProd"],
            NCM=case["declared_ncm"],
            CFOP=case["cfop"],
            qCom=Decimal(case["qCom"]),
            vProd=Decimal(case["vProd"]),
        ),
        source_file="benchmark_300_cases.json",
    )


def profile_symbolic_and_orchestration_stages(
    cases: list[dict[str, Any]],
    raw_d_by_case: dict[str, str],
    repeats: int = 10,
) -> dict[str, Any]:
    batch_items = [_case_to_batch_item(c, i + 1) for i, c in enumerate(cases)]
    calc = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        catalog_ncms = svc.get_active_ncm_set()

        # Warm-up
        for c, b in zip(cases[:20], batch_items[:20]):
            r = svc.lookup_with_fts5_fallback(c["declared_ncm"], c["xProd"], top_k=3, always_fetch_candidates=True)
            _ = format_item_prompt(b, rag_lookup=r)
            _ = evaluate_raw_output_with_guards(
                raw_d_by_case[c["case_id"]],
                original_ncm=c["declared_ncm"],
                product_description=c["xProd"],
                catalog_ncms=catalog_ncms,
                require_catalog_verification=True,
            )
            _ = calc.calculate("84713012", Decimal(c["vProd"]))

        # 1) Exact SQLite lookup (get_entry)
        exact_us: list[float] = []
        for _ in range(repeats):
            for c in cases:
                t0 = time.perf_counter_ns()
                _ = svc.get_entry(c["declared_ncm"])
                exact_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 2) Isolated FTS5/BM25 (top_k=3 and top_k=5)
        fts3_us: list[float] = []
        fts5_us: list[float] = []
        for _ in range(repeats):
            for c in cases:
                t0 = time.perf_counter_ns()
                _ = svc.search_ncm_candidates(c["xProd"], top_k=3)
                fts3_us.append((time.perf_counter_ns() - t0) / 1000.0)
                t1 = time.perf_counter_ns()
                _ = svc.search_ncm_candidates(c["xProd"], top_k=5)
                fts5_us.append((time.perf_counter_ns() - t1) / 1000.0)

        # 3) Combined RAG lookup_with_fts5_fallback (top_k=3 benchmark vs top_k=5 pipeline)
        rag3_us: list[float] = []
        rag5_us: list[float] = []
        cached_rag3 = []
        for rep in range(repeats):
            for c in cases:
                t0 = time.perf_counter_ns()
                res3 = svc.lookup_with_fts5_fallback(
                    c["declared_ncm"], c["xProd"], top_k=3, always_fetch_candidates=True
                )
                rag3_us.append((time.perf_counter_ns() - t0) / 1000.0)
                if rep == 0:
                    cached_rag3.append(res3)
                t1 = time.perf_counter_ns()
                _ = svc.lookup_with_fts5_fallback(
                    c["declared_ncm"], c["xProd"], top_k=5, always_fetch_candidates=True
                )
                rag5_us.append((time.perf_counter_ns() - t1) / 1000.0)

        # 4) Prompt assembly (format_item_prompt)
        prompt_us: list[float] = []
        for _ in range(repeats):
            for b, r in zip(batch_items, cached_rag3):
                t0 = time.perf_counter_ns()
                _ = format_item_prompt(b, rag_lookup=r)
                prompt_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 5) Post-processing + guardrails (evaluate_raw_output_with_guards)
        post_us: list[float] = []
        cached_outcomes = []
        for rep in range(repeats):
            for c in cases:
                raw_txt = raw_d_by_case[c["case_id"]]
                t0 = time.perf_counter_ns()
                out = evaluate_raw_output_with_guards(
                    raw_txt,
                    original_ncm=c["declared_ncm"],
                    product_description=c["xProd"],
                    catalog_ncms=catalog_ncms,
                    require_catalog_verification=True,
                )
                post_us.append((time.perf_counter_ns() - t0) / 1000.0)
                if rep == 0:
                    cached_outcomes.append(out)

        # 6) Decimal CBS/IBS simulation (only on non-abstained items, plus all 300 directly)
        dec_all_us: list[float] = []
        cached_calcs = []
        for rep in range(repeats):
            for c, out in zip(cases, cached_outcomes):
                ncm_use = (
                    out.semantic_audit.corrected_ncm
                    if (out.semantic_audit and out.semantic_audit.corrected_ncm)
                    else (c["declared_ncm"] if c["declared_ncm_in_tipi"] else "84713012")
                )
                t0 = time.perf_counter_ns()
                cres = calc.calculate(ncm_use, Decimal(c["vProd"]))
                dec_all_us.append((time.perf_counter_ns() - t0) / 1000.0)
                if rep == 0:
                    cached_calcs.append(
                        cres if out.audit_status in ("COHERENT", "CORRECTED") else None
                    )

        # 7) Final record assembly + JSON serialization
        ser_us: list[float] = []
        for _ in range(repeats):
            for b, r, out, cres in zip(batch_items, cached_rag3, cached_outcomes, cached_calcs):
                audit = out.semantic_audit
                assert audit is not None
                t0 = time.perf_counter_ns()
                rec = assemble_final_db_record(
                    b,
                    tipi_official_description=r.official_description,
                    clean_description=audit.clean_description,
                    is_ncm_coherent=audit.is_ncm_coherent,
                    needs_human_review=audit.needs_human_review,
                    corrected_ncm=audit.corrected_ncm,
                    reasoning=audit.reasoning,
                    calculation=cres,
                    tipi_vigencia_inicio=r.vigencia_inicio,
                    tipi_version=r.tipi_version,
                    fts5_fallback_used=r.fts5_fallback_triggered,
                    catalog_verification_status=out.catalog_verification_status,
                    guard_reasons=out.guard_reasons,
                )
                _ = rec.to_db_json()
                ser_us.append((time.perf_counter_ns() - t0) / 1000.0)

    return {
        "exact_sqlite_lookup": summarize_samples(exact_us, "us"),
        "fts5_bm25_top3": summarize_samples(fts3_us, "us"),
        "fts5_bm25_top5": summarize_samples(fts5_us, "us"),
        "combined_rag_top3_benchmark": summarize_samples(rag3_us, "us"),
        "combined_rag_top5_pipeline": summarize_samples(rag5_us, "us"),
        "prompt_assembly": summarize_samples(prompt_us, "us"),
        "postprocessing_and_guardrails": summarize_samples(post_us, "us"),
        "decimal_tax_simulation": summarize_samples(dec_all_us, "us"),
        "db_record_assembly_and_json_serialization": summarize_samples(ser_us, "us"),
    }


def profile_neural_rss_live(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Mede RSS real (psutil) durante execução neural completa CPU-only em 10 casos estratificados."""
    # Seleciona 2 casos de cada um dos 5 estratos (10 casos totais)
    selected_ids = [
        "F3T-001", "F3T-031",  # coherent
        "F3T-101", "F3T-104",  # gross_error
        "F3T-161", "F3T-163",  # fine_error
        "F3T-241", "F3T-246",  # ambiguous
        "F3T-281", "F3T-282",  # invalid_ncm
    ]
    by_id = {c["case_id"]: c for c in cases}
    sample_cases = [by_id[cid] for cid in selected_ids]
    batch_items = [_case_to_batch_item(c, i + 1) for i, c in enumerate(sample_cases)]

    proc = psutil.Process(os.getpid())

    def rss_mib() -> float:
        return round(proc.memory_info().rss / (1024.0 * 1024.0), 2)

    def peak_wset_mib() -> float | None:
        mi = proc.memory_info()
        pw = getattr(mi, "peak_wset", None)
        return round(pw / (1024.0 * 1024.0), 2) if pw is not None else None

    gc.collect()
    rss_start = rss_mib()

    tracemalloc.start()
    tracemalloc.reset_peak()

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as lookup:
        rss_after_sqlite = rss_mib()
        t_load0 = time.perf_counter()
        router = NeuroTaxRouter(n_ctx=DEFAULT_N_CTX)
        model_load_s = round(time.perf_counter() - t_load0, 3)
        rss_after_model_load = rss_mib()

        calc = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
        per_item_trace: list[dict[str, Any]] = []
        peak_rss_during_run = rss_after_model_load

        try:
            for item_rec, case in zip(batch_items, sample_cases):
                t0 = time.perf_counter()
                out_rec = process_nfe_batch(
                    [item_rec],
                    router=router,
                    ncm_lookup=lookup,
                    calculator=calc,
                )[0]
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                cur_rss = rss_mib()
                peak_rss_during_run = max(peak_rss_during_run, cur_rss)
                per_item_trace.append(
                    {
                        "case_id": case["case_id"],
                        "category": case["category"],
                        "audit_status": out_rec.audit_status,
                        "proposed_ncm": out_rec.proposed_ncm,
                        "needs_human_review": out_rec.needs_human_review,
                        "legal_validation_status": out_rec.legal_validation_status,
                        "e2e_latency_ms": dt_ms,
                        "rss_mib": cur_rss,
                    }
                )
        finally:
            router.close()
            gc.collect()

    heap_cur_kib, heap_peak_kib = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_close = rss_mib()
    pw_mib = peak_wset_mib()

    e2e_lats = [x["e2e_latency_ms"] for x in per_item_trace]
    return {
        "n_stratified_items": len(per_item_trace),
        "model_load_seconds": model_load_s,
        "rss_before_model_load_mib": rss_start,
        "rss_after_sqlite_open_mib": rss_after_sqlite,
        "rss_after_gguf_load_mib": rss_after_model_load,
        "rss_peak_sampled_mib": round(peak_rss_during_run, 2),
        "rss_peak_sampled_gb": round(peak_rss_during_run / 1024.0, 3),
        "os_peak_working_set_mib": pw_mib,
        "os_peak_working_set_gb": round(pw_mib / 1024.0, 3) if pw_mib is not None else None,
        "rss_after_router_close_mib": rss_after_close,
        "python_heap_peak_kib": round(heap_peak_kib / 1024.0, 2),
        "python_heap_final_kib": round(heap_cur_kib / 1024.0, 2),
        "live_e2e_latency_ms": summarize_samples(e2e_lats, "ms"),
        "per_item_trace": per_item_trace,
        "constant_memory_scope_note": (
            "A propriedade de memória limitada O(1) aplica-se exclusivamente à camada de ingestão "
            "XML em streaming (lxml.iterparse com poda DOM) nas condições avaliadas (50 a 1.000 "
            "XMLs sintéticos, 25 itens/NF-e, batch_size=64). Durante a execução neural completa, "
            "o RSS nativo do processo é dominado pelos pesos GGUF mapeados (use_mmap=True) e "
            "buffers do KV cache/runtime llama.cpp."
        ),
    }


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    lxml_data = json.loads(LXML_RESULTS_PATH.read_text(encoding="utf-8"))

    orig_recs = [
        json.loads(line)
        for line in ORIG_PREDS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_cfg: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": [], "D": []}
    for r in orig_recs:
        by_cfg[r["config_id"]].append(r)
    raw_d_by_case = {r["case_id"]: r["raw_output"] for r in by_cfg["D"]}

    # Reconciliação de ingestão (1.000 XMLs = 25.000 itens)
    t1000 = lxml_data["trials"][-1]
    ingest_us_per_item = round((t1000["elapsed_seconds"] * 1_000_000.0) / t1000["total_items"], 2)

    # Reconciliação das latências gravadas nos 1.200 registros (A/B/C/D)
    recorded_ablation_latencies: dict[str, Any] = {}
    for cid in ("A", "B", "C", "D"):
        rows = by_cfg[cid]
        recorded_ablation_latencies[cid] = {
            "rag_us": summarize_samples([float(r["rag_latency_ms"]) * 1000.0 for r in rows], "us"),
            "inference_ms": summarize_samples([float(r["inference_latency_ms"]) for r in rows], "ms"),
            "total_ms": summarize_samples([float(r["total_latency_ms"]) for r in rows], "ms"),
        }

    stage_micro = profile_symbolic_and_orchestration_stages(cases, raw_d_by_case, repeats=10)
    neural_rss = profile_neural_rss_live(cases)

    # Soma reconciliada dos estágios determinísticos (usando mediana de cada estágio + ingestão média)
    non_neural_median_us_top3 = round(
        ingest_us_per_item
        + stage_micro["combined_rag_top3_benchmark"]["median"]
        + stage_micro["prompt_assembly"]["median"]
        + stage_micro["postprocessing_and_guardrails"]["median"]
        + stage_micro["decimal_tax_simulation"]["median"]
        + stage_micro["db_record_assembly_and_json_serialization"]["median"],
        2,
    )
    non_neural_median_us_top5 = round(
        ingest_us_per_item
        + stage_micro["combined_rag_top5_pipeline"]["median"]
        + stage_micro["prompt_assembly"]["median"]
        + stage_micro["postprocessing_and_guardrails"]["median"]
        + stage_micro["decimal_tax_simulation"]["median"]
        + stage_micro["db_record_assembly_and_json_serialization"]["median"],
        2,
    )

    d_infer_med_ms = recorded_ablation_latencies["D"]["inference_ms"]["median"]
    b_infer_med_ms = recorded_ablation_latencies["B"]["inference_ms"]["median"]
    non_neural_share_d_pct = round(100.0 * (non_neural_median_us_top3 / 1000.0) / (d_infer_med_ms + non_neural_median_us_top3 / 1000.0), 4)
    non_neural_share_b_pct = round(100.0 * (non_neural_median_us_top3 / 1000.0) / (b_infer_med_ms + non_neural_median_us_top3 / 1000.0), 4)

    report = {
        "schema_version": "2.0.0-remediation",
        "hardware_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_logical_threads": psutil.cpu_count(logical=True),
            "system_ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
        },
        "top_k_alignment_note": (
            "benchmarks/run_semantic_ablation.py invocou lookup_with_fts5_fallback(..., top_k=3), "
            "enquanto src/neuro_router.py:process_nfe_batch invoca top_k=5; contudo, "
            "src/symbolic_engine.py:build_rag_validation_prompt limita a injeção no prompt a "
            "candidates[:3]. Ambos os custos de recuperação (top_k=3 e top_k=5) são perfilados separadamente."
        ),
        "ingestion_25k_reconciled": {
            "source_file": "results/lxml_benchmark_results.json",
            "xml_files": t1000["xml_files"],
            "total_items": t1000["total_items"],
            "elapsed_seconds": t1000["elapsed_seconds"],
            "throughput_items_per_sec": t1000["throughput_items_per_sec"],
            "mean_us_per_item": ingest_us_per_item,
            "python_heap_peak_kib": t1000["python_heap_peak_kib"],
            "native_rss_peak_mib": t1000["native_rss_peak_mib"],
            "python_heap_growth_ratio_20x": lxml_data["python_heap_peak_growth_ratio"],
            "native_rss_growth_ratio_20x": lxml_data["native_rss_peak_growth_ratio"],
        },
        "separated_symbolic_and_orchestration_stages": stage_micro,
        "recorded_ablation_latencies_1200_runs": recorded_ablation_latencies,
        "reconciled_end_to_end_summary": {
            "non_neural_total_median_us_top3": non_neural_median_us_top3,
            "non_neural_total_median_ms_top3": round(non_neural_median_us_top3 / 1000.0, 4),
            "non_neural_total_median_us_top5": non_neural_median_us_top5,
            "non_neural_total_median_ms_top5": round(non_neural_median_us_top5 / 1000.0, 4),
            "config_B_e2e_median_ms_approx": round(b_infer_med_ms + non_neural_median_us_top3 / 1000.0, 2),
            "config_D_e2e_median_ms_approx": round(d_infer_med_ms + non_neural_median_us_top3 / 1000.0, 2),
            "non_neural_share_of_e2e_config_B_pct": non_neural_share_b_pct,
            "non_neural_share_of_e2e_config_D_pct": non_neural_share_d_pct,
        },
        "full_neural_execution_rss_profile": neural_rss,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Latency & RSS profile written to {OUT_PATH}")
    print(f"Ingestion 25k: {t1000['elapsed_seconds']}s | {t1000['throughput_items_per_sec']} items/s | {ingest_us_per_item} us/item")
    for k, v in stage_micro.items():
        print(f"  {k:<42}: mean={v['mean']:>7.2f} us | med={v['median']:>7.2f} us | p95={v['p95']:>7.2f} us")
    print(f"Recorded Config D RAG median: {recorded_ablation_latencies['D']['rag_us']['median']} us (mean={recorded_ablation_latencies['D']['rag_us']['mean']} us, p95={recorded_ablation_latencies['D']['rag_us']['p95']} us)")
    print(f"Recorded Config D Inference: mean={recorded_ablation_latencies['D']['inference_ms']['mean']} ms | med={recorded_ablation_latencies['D']['inference_ms']['median']} ms | p95={recorded_ablation_latencies['D']['inference_ms']['p95']} ms")
    print(f"Non-neural total (top_k=3): {non_neural_median_us_top3} us ({non_neural_share_d_pct}% of Config D E2E)")
    print(
        f"Neural RSS profile: start={neural_rss['rss_before_model_load_mib']} MiB -> "
        f"loaded={neural_rss['rss_after_gguf_load_mib']} MiB -> "
        f"peak_sampled={neural_rss['rss_peak_sampled_mib']} MiB ({neural_rss['rss_peak_sampled_gb']} GB) | "
        f"os_peak_wset={neural_rss['os_peak_working_set_mib']} MiB ({neural_rss['os_peak_working_set_gb']} GB) | "
        f"after_close={neural_rss['rss_after_router_close_mib']} MiB"
    )


if __name__ == "__main__":
    main()
