"""Orquestrador do Benchmark de Ablação Semântica F3-Tax (300 casos x 4 configurações).

Avalia estritamente os 300 casos estratificados de ``data/benchmark_300_cases.json``
(100 coerentes, 60 erros crassos, 80 erros finos, 40 ambíguos, 20 NCMs inexistentes na TIPI)
nas 4 configurações experimentais:

- **A**: Qwen2.5-3B-Instruct-Q4_K_M baseline (sem RAG, sem GBNF)
- **B**: Qwen2.5-3B-Instruct-Q4_K_M + RAG SQLite TIPI v2026 com fallback FTS5/BM25 (sem GBNF)
- **C**: Qwen2.5-3B-Instruct-Q4_K_M + Grammar-Constrained Decoding GBNF (sem RAG)
- **D**: F3-Tax completo (Qwen2.5-3B + RAG SQLite TIPI/FTS5 + Grammar-Constrained Decoding GBNF)

Métricas calculadas e salvas em ``results/ablation_metrics.csv``:
- Precision, Recall e F1-Score da coerência (sobre casos rotulados não-ambíguos)
- Acurácia exata do NCM corrigido (sobre os 160 casos de erro: crassos + finos + inválidos)
- Taxa de Abstenção global (e Recall de abstenção nos 40 casos ambíguos)
- Latência mediana (ms/item)
- % de saídas JSON válidas brutas vs. pós-processadas

Todas as predições individuais são persistidas incrementalmente em
``results/ablation_predictions.jsonl`` (suporte nativo a retomada/checkpointing).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nfe_ingestion import NFeBatchItem, NFeItem  # noqa: E402
from neuro_router import (  # noqa: E402
    DEFAULT_N_CTX,
    NeuroTaxRouter,
    TaxSemanticOutput,
    enforce_abstention_and_ncm_guards,
    format_item_prompt,
)
from symbolic_engine import DEFAULT_TIPI_DB_PATH, NcmLookupService  # noqa: E402

DATASET_PATH = REPO_ROOT / "data" / "benchmark_300_cases.json"
PREDICTIONS_LOG_PATH = REPO_ROOT / "results" / "ablation_predictions.jsonl"
METRICS_CSV_PATH = REPO_ROOT / "results" / "ablation_metrics.csv"

ABLATION_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "config_id": "A",
        "config_name": "Qwen baseline (no RAG, no GBNF)",
        "use_rag": False,
        "use_grammar": False,
    },
    {
        "config_id": "B",
        "config_name": "Qwen + RAG (no GBNF)",
        "use_rag": True,
        "use_grammar": False,
    },
    {
        "config_id": "C",
        "config_name": "Qwen + GBNF (no RAG)",
        "use_rag": False,
        "use_grammar": True,
    },
    {
        "config_id": "D",
        "config_name": "F3-Tax Full (Qwen + RAG + GBNF)",
        "use_rag": True,
        "use_grammar": True,
    },
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _case_to_batch_item(case: dict[str, Any], idx: int) -> NFeBatchItem:
    item = NFeItem(
        nItem=idx,
        cProd=case["cProd"],
        xProd=case["xProd"],
        NCM=case["declared_ncm"],
        CFOP=case["cfop"],
        qCom=Decimal(case["qCom"]),
        vProd=Decimal(case["vProd"]),
    )
    return NFeBatchItem(
        chNFe=f"3526111234567800019955001000000{idx:03d}1000000{idx:03d}9",
        nNF=str(idx),
        emit_uf="SP",
        dest_uf="SP",
        natOp=case.get("natOp", "VENDA DE MERCADORIA"),
        tpNF="1",
        item=item,
        source_file="benchmark_300_cases.json",
    )


def _extract_json_object_text(raw_text: str) -> Optional[str]:
    """Extrai um objeto JSON de texto livre / cercas markdown para avaliação pós-processada."""
    stripped = raw_text.strip()
    if not stripped:
        return None

    fence_match = _CODE_FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else stripped

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return candidate[start : end + 1]


def evaluate_raw_and_postprocessed(
    raw_text: str,
    *,
    original_ncm: str,
) -> dict[str, Any]:
    """Audita validade JSON bruta vs. pós-processada mantendo transparência total."""
    raw_json_syntax_ok = False
    raw_valid_json = False
    postprocessed_valid_json = False
    guard_triggered = False
    parsed_output: Optional[TaxSemanticOutput] = None

    # 1) Verificação BRUTA (zero pré-limpeza, zero regex, validação estrita direta)
    try:
        raw_obj = json.loads(raw_text)
        if isinstance(raw_obj, dict):
            raw_json_syntax_ok = True
    except (json.JSONDecodeError, TypeError):
        raw_obj = None

    if raw_json_syntax_ok:
        try:
            parsed_output = TaxSemanticOutput.model_validate_json(
                raw_text,
                context={"original_ncm": original_ncm},
            )
            raw_valid_json = True
            postprocessed_valid_json = True
        except ValidationError:
            parsed_output = None

    # 2) Verificação PÓS-PROCESSADA (extração de bloco JSON + guardrails determinísticos)
    if not postprocessed_valid_json:
        extracted = _extract_json_object_text(raw_text)
        if extracted is not None:
            try:
                obj = json.loads(extracted)
                if isinstance(obj, dict):
                    try:
                        parsed_output = TaxSemanticOutput.model_validate(
                            obj,
                            context={"original_ncm": original_ncm},
                        )
                        postprocessed_valid_json = True
                    except ValidationError:
                        # Tenta normalização controlada com guardrails de abstenção / NCM idêntico
                        required_keys = {"clean_description", "is_ncm_coherent", "needs_human_review", "reasoning"}
                        if required_keys.issubset(obj.keys()):
                            parsed_output, guard_triggered = enforce_abstention_and_ncm_guards(
                                obj,
                                original_ncm=original_ncm,
                            )
                            postprocessed_valid_json = True
            except (json.JSONDecodeError, ValidationError, ValueError, TypeError):
                parsed_output = None

    return {
        "raw_json_syntax_ok": raw_json_syntax_ok,
        "raw_valid_json": raw_valid_json,
        "postprocessed_valid_json": postprocessed_valid_json,
        "guard_triggered": guard_triggered,
        "pred_is_ncm_coherent": parsed_output.is_ncm_coherent if parsed_output else None,
        "pred_needs_human_review": parsed_output.needs_human_review if parsed_output else None,
        "pred_corrected_ncm": parsed_output.corrected_ncm if parsed_output else None,
        "pred_clean_description": parsed_output.clean_description if parsed_output else None,
        "pred_reasoning": parsed_output.reasoning if parsed_output else None,
    }


def compute_config_metrics(
    config: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calcula todas as métricas científicas de ablação para uma configuração."""
    n_total = len(records)
    assert n_total > 0, f"Nenhum registro encontrado para config {config['config_id']}"

    tp = fp = fn = tn = 0
    err_tp = err_fp = err_fn = 0

    total_error_cases = 0
    exact_ncm_correct = 0
    gross_total = gross_correct = 0
    fine_total = fine_correct = 0
    invalid_total = invalid_correct = 0

    total_abstained = 0
    ambiguous_total = 0
    ambiguous_abstained = 0
    non_ambiguous_total = 0
    non_ambiguous_abstained = 0

    raw_syntax_ok_count = 0
    raw_valid_count = 0
    post_valid_count = 0
    latencies_ms: list[float] = []

    for rec in records:
        latencies_ms.append(float(rec["total_latency_ms"]))
        if rec["raw_json_syntax_ok"]:
            raw_syntax_ok_count += 1
        if rec["raw_valid_json"]:
            raw_valid_count += 1
        if rec["postprocessed_valid_json"]:
            post_valid_count += 1

        valid = bool(rec["postprocessed_valid_json"])
        pred_coh = rec["pred_is_ncm_coherent"]
        pred_rev = rec["pred_needs_human_review"]
        pred_ncm = rec["pred_corrected_ncm"]

        category = rec["category"]
        gt_coh = rec["ground_truth_coherent"]
        gt_rev = bool(rec["ground_truth_needs_human_review"])
        gt_ncm = rec["ground_truth_corrected_ncm"]

        if valid and pred_rev is True:
            total_abstained += 1

        if gt_rev:
            ambiguous_total += 1
            if valid and pred_rev is True:
                ambiguous_abstained += 1
        else:
            non_ambiguous_total += 1
            if valid and pred_rev is True:
                non_ambiguous_abstained += 1

            # Métricas de coerência (classe positiva: is_ncm_coherent == True)
            if gt_coh is True:
                if valid and pred_rev is False and pred_coh is True:
                    tp += 1
                else:
                    fn += 1
                    if valid and pred_rev is False and pred_coh is False:
                        err_fp += 1
            elif gt_coh is False:
                if valid and pred_rev is False and pred_coh is True:
                    fp += 1
                    err_fn += 1
                elif valid and pred_rev is False and pred_coh is False:
                    tn += 1
                    err_tp += 1
                else:
                    err_fn += 1

        if gt_ncm is not None:
            total_error_cases += 1
            is_exact = (
                valid
                and pred_rev is False
                and pred_coh is False
                and pred_ncm == gt_ncm
            )
            if is_exact:
                exact_ncm_correct += 1
            if category == "gross_error":
                gross_total += 1
                if is_exact:
                    gross_correct += 1
            elif category == "fine_error":
                fine_total += 1
                if is_exact:
                    fine_correct += 1
            elif category == "invalid_ncm":
                invalid_total += 1
                if is_exact:
                    invalid_correct += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    err_prec = err_tp / (err_tp + err_fp) if (err_tp + err_fp) > 0 else 0.0
    err_rec = err_tp / (err_tp + err_fn) if (err_tp + err_fn) > 0 else 0.0
    err_f1 = (2 * err_prec * err_rec / (err_prec + err_rec)) if (err_prec + err_rec) > 0 else 0.0

    exact_ncm_acc = (exact_ncm_correct / total_error_cases) if total_error_cases > 0 else 0.0
    abstention_rate = total_abstained / n_total
    ambiguous_abstention_recall = (
        ambiguous_abstained / ambiguous_total if ambiguous_total > 0 else 0.0
    )
    false_abstention_rate = (
        non_ambiguous_abstained / non_ambiguous_total if non_ambiguous_total > 0 else 0.0
    )
    median_latency_ms = statistics.median(latencies_ms)
    raw_syntax_pct = 100.0 * raw_syntax_ok_count / n_total
    raw_valid_pct = 100.0 * raw_valid_count / n_total
    post_valid_pct = 100.0 * post_valid_count / n_total

    return {
        "config_id": config["config_id"],
        "config_name": config["config_name"],
        "n_cases": n_total,
        "coherence_precision": round(precision, 4),
        "coherence_recall": round(recall, 4),
        "coherence_f1": round(f1, 4),
        "error_detection_f1": round(err_f1, 4),
        "exact_ncm_accuracy": round(exact_ncm_acc, 4),
        "gross_error_ncm_acc": round(gross_correct / gross_total, 4) if gross_total else 0.0,
        "fine_error_ncm_acc": round(fine_correct / fine_total, 4) if fine_total else 0.0,
        "invalid_ncm_acc": round(invalid_correct / invalid_total, 4) if invalid_total else 0.0,
        "abstention_rate": round(abstention_rate, 4),
        "ambiguous_abstention_recall": round(ambiguous_abstention_recall, 4),
        "false_abstention_rate": round(false_abstention_rate, 4),
        "median_latency_ms": round(median_latency_ms, 2),
        "raw_json_syntax_pct": round(raw_syntax_pct, 2),
        "raw_valid_json_pct": round(raw_valid_pct, 2),
        "postprocessed_valid_json_pct": round(post_valid_pct, 2),
    }


def load_existing_predictions(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Carrega checkpoint existente para retomada segura sem reexecutar inferências concluídas."""
    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return loaded
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            loaded[(rec["config_id"], rec["case_id"])] = rec
    return loaded


def run_ablation(
    *,
    dataset_path: Path = DATASET_PATH,
    db_path: Path = DEFAULT_TIPI_DB_PATH,
    predictions_path: Path = PREDICTIONS_LOG_PATH,
    metrics_csv_path: Path = METRICS_CSV_PATH,
    limit: Optional[int] = None,
    resume: bool = True,
) -> list[dict[str, Any]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = dataset["cases"]
    if limit is not None:
        cases = cases[:limit]

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_csv_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if resume:
        existing = load_existing_predictions(predictions_path)
    elif predictions_path.exists():
        predictions_path.unlink()

    print(
        f"Iniciando ablação F3-Tax: {len(cases)} casos x {len(ABLATION_CONFIGS)} configs "
        f"({len(cases) * len(ABLATION_CONFIGS)} execuções | checkpoint={len(existing)})",
        flush=True,
    )

    all_records_by_cfg: dict[str, list[dict[str, Any]]] = {
        cfg["config_id"]: [] for cfg in ABLATION_CONFIGS
    }

    with (
        NcmLookupService(db_path=db_path) as lookup_service,
        NeuroTaxRouter(n_ctx=DEFAULT_N_CTX) as router,
        predictions_path.open("a", encoding="utf-8") as log_fh,
    ):
        for cfg in ABLATION_CONFIGS:
            cfg_id = cfg["config_id"]
            use_rag = bool(cfg["use_rag"])
            use_grammar = bool(cfg["use_grammar"])
            t_cfg_start = time.perf_counter()

            for idx, case in enumerate(cases, start=1):
                key = (cfg_id, case["case_id"])
                if key in existing:
                    all_records_by_cfg[cfg_id].append(existing[key])
                    continue

                batch_item = _case_to_batch_item(case, idx)

                t_rag_0 = time.perf_counter()
                rag_result = None
                if use_rag:
                    rag_result = lookup_service.lookup_with_fts5_fallback(
                        case["declared_ncm"],
                        case["xProd"],
                        top_k=3,
                        always_fetch_candidates=True,
                    )
                rag_ms = (time.perf_counter() - t_rag_0) * 1000.0

                prompt = format_item_prompt(batch_item, rag_lookup=rag_result)
                raw_text, infer_ms = router.raw_inference(prompt, use_grammar=use_grammar)
                total_ms = rag_ms + infer_ms

                eval_res = evaluate_raw_and_postprocessed(
                    raw_text,
                    original_ncm=case["declared_ncm"],
                )

                record = {
                    "config_id": cfg_id,
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "declared_ncm": case["declared_ncm"],
                    "ground_truth_coherent": case["ground_truth_coherent"],
                    "ground_truth_needs_human_review": case["ground_truth_needs_human_review"],
                    "ground_truth_corrected_ncm": case["ground_truth_corrected_ncm"],
                    "rag_latency_ms": round(rag_ms, 3),
                    "inference_latency_ms": round(infer_ms, 2),
                    "total_latency_ms": round(total_ms, 2),
                    "fts5_fallback_triggered": bool(rag_result.fts5_fallback_triggered) if rag_result else False,
                    "raw_output": raw_text,
                    **eval_res,
                }
                all_records_by_cfg[cfg_id].append(record)
                existing[key] = record
                log_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                log_fh.flush()

                if idx % 25 == 0 or idx == len(cases):
                    elapsed_min = (time.perf_counter() - t_cfg_start) / 60.0
                    print(
                        f"[Config {cfg_id}] {idx}/{len(cases)} concluídos "
                        f"({elapsed_min:.1f} min decorridos | última latência={total_ms:.0f} ms)",
                        flush=True,
                    )

    summary_rows = [
        compute_config_metrics(cfg, all_records_by_cfg[cfg["config_id"]])
        for cfg in ABLATION_CONFIGS
    ]

    fieldnames = list(summary_rows[0].keys())
    with metrics_csv_path.open("w", encoding="utf-8", newline="") as csv_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nMétricas de ablação salvas em: {metrics_csv_path}", flush=True)
    return summary_rows


def print_metrics_table(summary_rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'Cfg':>3} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | "
        f"{'NCM Acc':>7} | {'Abst%':>6} | {'AmbRec':>6} | "
        f"{'Med(ms)':>8} | {'RawJSON%':>8} | {'PostJSON%':>9}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['config_id']:>3} | "
            f"{r['coherence_precision']:>6.4f} | "
            f"{r['coherence_recall']:>6.4f} | "
            f"{r['coherence_f1']:>6.4f} | "
            f"{r['exact_ncm_accuracy']:>7.4f} | "
            f"{100.0 * r['abstention_rate']:>5.1f}% | "
            f"{100.0 * r['ambiguous_abstention_recall']:>5.1f}% | "
            f"{r['median_latency_ms']:>8.1f} | "
            f"{r['raw_valid_json_pct']:>7.2f}% | "
            f"{r['postprocessed_valid_json_pct']:>8.2f}%"
        )
    print("=" * len(header))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F3-Tax 300-case semantic ablation runner")
    parser.add_argument("--limit", type=int, default=None, help="Executa apenas os primeiros N casos (debug)")
    parser.add_argument("--no-resume", action="store_true", help="Ignora checkpoint existente e reexecuta do zero")
    args = parser.parse_args()

    rows = run_ablation(limit=args.limit, resume=not args.no_resume)
    print_metrics_table(rows)
