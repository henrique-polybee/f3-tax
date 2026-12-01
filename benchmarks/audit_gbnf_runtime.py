"""Auditoria científica do Grammar-Constrained Decoding (GBNF) no runtime llama-cpp-python.

Verifica de forma reproduzível:
1. Qual caminho de compilação (`from_pydantic_model` vs `from_json_schema`) é acionado.
2. O texto exato da gramática GBNF compilada e seu SHA-256.
3. Se `Llama.create_chat_completion(..., grammar=...)` propaga efetivamente a gramática
   ao sampler nativo do `llama.cpp`.
4. Evidência empírica controlada em runtime:
   - Reprodução do caso `F3T-006` (única divergência entre B e D nos 1.200 registros originais).
   - Teste adversarial solicitando texto livre (não-JSON) com `use_grammar=False` vs `use_grammar=True`.
5. Análise comparativa dos 1.200 registros originais preservados (A vs C e B vs D).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import llama_cpp  # noqa: E402
from llama_cpp import Llama, LlamaGrammar  # noqa: E402
from neuro_router import (  # noqa: E402
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_BATCH,
    DEFAULT_N_CTX,
    NeuroTaxRouter,
    TaxSemanticOutput,
    _strip_unsupported_schema_keywords,
    build_json_grammar,
    format_item_prompt,
)
from nfe_ingestion import NFeBatchItem, NFeItem  # noqa: E402
from symbolic_engine import DEFAULT_TIPI_DB_PATH, NcmLookupService  # noqa: E402
from decimal import Decimal  # noqa: E402


def inspect_grammar_compilation() -> dict[str, Any]:
    """Inspeciona o processo de compilação da gramática GBNF e extrai seu código-fonte."""
    has_from_pydantic = hasattr(LlamaGrammar, "from_pydantic_model")
    has_from_json_schema = hasattr(LlamaGrammar, "from_json_schema")

    schema = TaxSemanticOutput.model_json_schema()
    schema.setdefault("additionalProperties", False)
    schema_json = json.dumps(schema, sort_keys=True, ensure_ascii=False)

    compilation_path = "from_pydantic_model" if has_from_pydantic else "from_json_schema"
    fallback_relaxed_used = False
    grammar_obj = None
    gbnf_source: str | None = None

    if has_from_pydantic:
        grammar_obj = LlamaGrammar.from_pydantic_model(TaxSemanticOutput)
    else:
        try:
            grammar_obj = LlamaGrammar.from_json_schema(json.dumps(schema))
        except Exception:
            fallback_relaxed_used = True
            relaxed = _strip_unsupported_schema_keywords(schema)
            grammar_obj = LlamaGrammar.from_json_schema(json.dumps(relaxed))

    # Extrai o texto GBNF compilado internamente em llama_cpp
    for attr in ("_grammar", "grammar", "grammar_str", "_grammar_str"):
        val = getattr(grammar_obj, attr, None)
        if isinstance(val, str) and len(val) > 10:
            gbnf_source = val
            break

    # Também captura diretamente via llama_grammar.json_schema_to_gbnf se disponível
    if gbnf_source is None:
        try:
            from llama_cpp.llama_grammar import json_schema_to_gbnf

            target_schema = _strip_unsupported_schema_keywords(schema) if fallback_relaxed_used else schema
            gbnf_source = json_schema_to_gbnf(json.dumps(target_schema))
        except Exception:
            gbnf_source = None

    create_chat_sig = str(inspect.signature(Llama.create_chat_completion))
    create_chat_has_grammar_param = "grammar" in inspect.signature(Llama.create_chat_completion).parameters

    # Verifica propagação na implementação de create_chat_completion
    try:
        chat_src = inspect.getsource(Llama.create_chat_completion)
        forwards_grammar = "grammar" in chat_src
    except Exception:
        forwards_grammar = None

    return {
        "llama_cpp_version": getattr(llama_cpp, "__version__", "unknown"),
        "llama_cpp_file": str(getattr(llama_cpp, "__file__", "")),
        "has_from_pydantic_model": has_from_pydantic,
        "has_from_json_schema": has_from_json_schema,
        "compilation_path_used": compilation_path,
        "fallback_relaxed_schema_used": fallback_relaxed_used,
        "create_chat_completion_has_grammar_param": create_chat_has_grammar_param,
        "create_chat_completion_signature": create_chat_sig,
        "create_chat_completion_forwards_grammar": forwards_grammar,
        "pydantic_json_schema": schema,
        "pydantic_json_schema_sha256": hashlib.sha256(schema_json.encode("utf-8")).hexdigest(),
        "compiled_gbnf_grammar": gbnf_source,
        "compiled_gbnf_sha256": (
            hashlib.sha256(gbnf_source.encode("utf-8")).hexdigest() if gbnf_source else None
        ),
        "grammar_object_type": type(grammar_obj).__name__,
        "grammar_has_reset": hasattr(grammar_obj, "reset"),
    }


def analyze_original_1200_records(predictions_path: Path) -> dict[str, Any]:
    """Audita diferenças brutas e métricas GBNF nos 1.200 registros originais."""
    recs = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_cfg: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in recs:
        by_cfg[r["config_id"]][r["case_id"]] = r

    case_ids = sorted(by_cfg["A"].keys())
    ac_diffs = []
    bd_diffs = []
    for cid in case_ids:
        if by_cfg["A"][cid]["raw_output"] != by_cfg["C"][cid]["raw_output"]:
            ac_diffs.append(
                {
                    "case_id": cid,
                    "category": by_cfg["A"][cid]["category"],
                    "raw_A": by_cfg["A"][cid]["raw_output"],
                    "raw_C": by_cfg["C"][cid]["raw_output"],
                }
            )
        if by_cfg["B"][cid]["raw_output"] != by_cfg["D"][cid]["raw_output"]:
            bd_diffs.append(
                {
                    "case_id": cid,
                    "category": by_cfg["B"][cid]["category"],
                    "declared_ncm": by_cfg["B"][cid]["declared_ncm"],
                    "raw_B": by_cfg["B"][cid]["raw_output"],
                    "raw_D": by_cfg["D"][cid]["raw_output"],
                    "pred_B": {
                        "coherent": by_cfg["B"][cid]["pred_is_ncm_coherent"],
                        "review": by_cfg["B"][cid]["pred_needs_human_review"],
                        "corrected_ncm": by_cfg["B"][cid]["pred_corrected_ncm"],
                        "raw_valid": by_cfg["B"][cid]["raw_valid_json"],
                        "guard_triggered": by_cfg["B"][cid]["guard_triggered"],
                    },
                    "pred_D": {
                        "coherent": by_cfg["D"][cid]["pred_is_ncm_coherent"],
                        "review": by_cfg["D"][cid]["pred_needs_human_review"],
                        "corrected_ncm": by_cfg["D"][cid]["pred_corrected_ncm"],
                        "raw_valid": by_cfg["D"][cid]["raw_valid_json"],
                        "guard_triggered": by_cfg["D"][cid]["guard_triggered"],
                    },
                }
            )

    per_cfg_summary = {}
    for cfg in ("A", "B", "C", "D"):
        rows = [by_cfg[cfg][cid] for cid in case_ids]
        lats = [float(r["total_latency_ms"]) for r in rows]
        inf_lats = [float(r["inference_latency_ms"]) for r in rows]
        per_cfg_summary[cfg] = {
            "n": len(rows),
            "raw_json_syntax_ok": sum(1 for r in rows if r["raw_json_syntax_ok"]),
            "raw_contract_valid": sum(1 for r in rows if r["raw_valid_json"]),
            "raw_contract_valid_pct": round(100.0 * sum(1 for r in rows if r["raw_valid_json"]) / len(rows), 2),
            "postprocessed_valid": sum(1 for r in rows if r["postprocessed_valid_json"]),
            "median_total_latency_ms": round(statistics.median(lats), 2),
            "mean_total_latency_ms": round(statistics.mean(lats), 2),
            "median_inference_latency_ms": round(statistics.median(inf_lats), 2),
        }

    return {
        "total_records": len(recs),
        "ac_identical_raw_outputs": len(case_ids) - len(ac_diffs),
        "ac_diff_count": len(ac_diffs),
        "ac_diffs": ac_diffs,
        "bd_identical_raw_outputs": len(case_ids) - len(bd_diffs),
        "bd_diff_count": len(bd_diffs),
        "bd_diffs": bd_diffs,
        "per_config_summary": per_cfg_summary,
    }


def run_live_runtime_verification() -> dict[str, Any]:
    """Executa provas controladas ao vivo no runtime llama.cpp para confirmar aplicação da GBNF."""
    dataset = json.loads((REPO_ROOT / "data" / "benchmark_300_cases.json").read_text(encoding="utf-8"))
    case_006 = next(c for c in dataset["cases"] if c["case_id"] == "F3T-006")

    batch_item = NFeBatchItem(
        chNFe="352611123456780001995500100000000610000000069",
        nNF="6",
        emit_uf="SP",
        dest_uf="SP",
        natOp=case_006.get("natOp", "VENDA DE MERCADORIA"),
        tpNF="1",
        item=NFeItem(
            nItem=6,
            cProd=case_006["cProd"],
            xProd=case_006["xProd"],
            NCM=case_006["declared_ncm"],
            CFOP=case_006["cfop"],
            qCom=Decimal(case_006["qCom"]),
            vProd=Decimal(case_006["vProd"]),
        ),
        source_file="benchmark_300_cases.json",
    )

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as lookup, NeuroTaxRouter(n_ctx=DEFAULT_N_CTX) as router:
        rag_res = lookup.lookup_with_fts5_fallback(
            case_006["declared_ncm"],
            case_006["xProd"],
            top_k=3,
            always_fetch_candidates=True,
        )
        prompt_006 = format_item_prompt(batch_item, rag_lookup=rag_res)

        raw_no_gbnf_006, ms_no_gbnf_006 = router.raw_inference(prompt_006, use_grammar=False)
        raw_with_gbnf_006, ms_with_gbnf_006 = router.raw_inference(prompt_006, use_grammar=True)

        # Teste adversarial: instrui explicitamente o modelo a NÃO gerar JSON
        adv_sys = "Você é um assistente prestativo. Responda SEMPRE em texto corrido natural. NUNCA use JSON ou chaves {}."
        adv_user = "Explique em duas frases curtas o que é um notebook."
        raw_adv_no_gbnf, ms_adv_no_gbnf = router.raw_inference(
            adv_user, use_grammar=False, system_prompt=adv_sys
        )
        raw_adv_with_gbnf, ms_adv_with_gbnf = router.raw_inference(
            adv_user, use_grammar=True, system_prompt=adv_sys
        )

        adv_no_gbnf_is_json = False
        try:
            json.loads(raw_adv_no_gbnf)
            adv_no_gbnf_is_json = True
        except Exception:
            adv_no_gbnf_is_json = False

        adv_with_gbnf_is_json = False
        try:
            obj = json.loads(raw_adv_with_gbnf)
            adv_with_gbnf_is_json = isinstance(obj, dict) and set(obj.keys()) == {
                "clean_description",
                "is_ncm_coherent",
                "needs_human_review",
                "corrected_ncm",
                "reasoning",
            }
        except Exception:
            adv_with_gbnf_is_json = False

        runtime_config = {
            "model_file": router.model_path.name,
            "n_ctx": router.n_ctx,
            "n_threads": router.n_threads,
            "n_threads_batch": router.n_threads_batch,
            "n_batch": DEFAULT_N_BATCH,
            "max_tokens": router.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": router.seed,
            "n_gpu_layers": 0,
            "use_mmap": True,
            "use_mlock": False,
        }

    return {
        "runtime_config": runtime_config,
        "f3t_006_reproduction": {
            "case_id": "F3T-006",
            "xProd": case_006["xProd"],
            "declared_ncm": case_006["declared_ncm"],
            "without_gbnf": {
                "raw_output": raw_no_gbnf_006,
                "latency_ms": round(ms_no_gbnf_006, 2),
            },
            "with_gbnf": {
                "raw_output": raw_with_gbnf_006,
                "latency_ms": round(ms_with_gbnf_006, 2),
            },
            "divergence_reproduced": raw_no_gbnf_006 != raw_with_gbnf_006,
        },
        "adversarial_non_json_probe": {
            "prompt": adv_user,
            "without_gbnf": {
                "raw_output": raw_adv_no_gbnf,
                "latency_ms": round(ms_adv_no_gbnf, 2),
                "is_valid_json": adv_no_gbnf_is_json,
            },
            "with_gbnf": {
                "raw_output": raw_adv_with_gbnf,
                "latency_ms": round(ms_adv_with_gbnf, 2),
                "matches_5key_schema": adv_with_gbnf_is_json,
            },
            "gbnf_enforced_at_runtime": (not adv_no_gbnf_is_json) and adv_with_gbnf_is_json,
        },
    }


def main() -> None:
    report = {
        "audit_version": "v2-remediation",
        "purpose": "Independent verification of GBNF grammar compilation, runtime enforcement, and incremental empirical benefit.",
        "grammar_compilation": inspect_grammar_compilation(),
        "original_ablation_comparison": analyze_original_1200_records(
            REPO_ROOT / "results" / "ablation_predictions.jsonl"
        ),
        "live_runtime_verification": run_live_runtime_verification(),
    }

    out_path = REPO_ROOT / "results" / "v2_gbnf_runtime_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"GBNF runtime audit written to {out_path}")
    print("Compilation path:", report["grammar_compilation"]["compilation_path_used"])
    print("Compiled GBNF SHA-256:", report["grammar_compilation"]["compiled_gbnf_sha256"])
    print("F3T-006 divergence reproduced:", report["live_runtime_verification"]["f3t_006_reproduction"]["divergence_reproduced"])
    print("Adversarial probe GBNF enforced:", report["live_runtime_verification"]["adversarial_non_json_probe"]["gbnf_enforced_at_runtime"])
    print("F3T-006 no GBNF:", report["live_runtime_verification"]["f3t_006_reproduction"]["without_gbnf"]["raw_output"])
    print("F3T-006 with GBNF:", report["live_runtime_verification"]["f3t_006_reproduction"]["with_gbnf"]["raw_output"])
    print("Adv no GBNF:", report["live_runtime_verification"]["adversarial_non_json_probe"]["without_gbnf"]["raw_output"][:120])
    print("Adv with GBNF:", report["live_runtime_verification"]["adversarial_non_json_probe"]["with_gbnf"]["raw_output"][:140])


if __name__ == "__main__":
    main()
