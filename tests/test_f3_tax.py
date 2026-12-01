"""Testes automatizados de unidade, guardrails, estados de erro e invariantes do F3-Tax."""

from __future__ import annotations

import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nfe_ingestion import NFeBatchItem, NFeItem, run_ingestion_memory_benchmark  # noqa: E402
from neuro_router import (  # noqa: E402
    TaxSemanticOutput,
    check_input_sufficiency,
    enforce_abstention_and_ncm_guards,
    enforce_abstention_and_ncm_guards_detailed,
    evaluate_raw_output_with_guards,
)
from symbolic_engine import (  # noqa: E402
    CbsIbsCalculator,
    DEFAULT_TIPI_DB_PATH,
    FinalTaxDatabaseRecord,
    ILLUSTRATIVE_IVA_DUAL_PROFILE,
    ILLUSTRATIVE_TRANSITION_2026_PROFILE,
    NcmLookupService,
    TaxSimulationProfile,
    assemble_final_db_record,
)


def _sample_batch_item(xprod: str = "REFRIG COCA COLA PET 2L", ncm: str = "87083090") -> NFeBatchItem:
    return NFeBatchItem(
        chNFe="352611123456780001995500100000000110000000019",
        nNF="1",
        emit_uf="SP",
        dest_uf="SP",
        natOp="VENDA DE MERCADORIA",
        tpNF="1",
        item=NFeItem(
            nItem=1,
            cProd="SKU-001",
            xProd=xprod,
            NCM=ncm,
            CFOP="5102",
            qCom=Decimal("1.0000"),
            vProd=Decimal("100.00"),
        ),
        source_file="unit_test.xml",
    )


def test_tax_simulation_profile_parameterized_and_anti_float() -> None:
    """Alíquotas não são leis hardcoded e floats disparam TypeError."""
    calc_ref = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
    res_ref = calc_ref.calculate("84713012", Decimal("15.00"))
    assert res_ref.is_illustrative is True
    assert res_ref.ibs_amount == Decimal("2.66")  # 15.00 * 0.177 = 2.655 -> ROUND_HALF_UP

    calc_2026 = CbsIbsCalculator(profile=ILLUSTRATIVE_TRANSITION_2026_PROFILE)
    res_2026 = calc_2026.calculate("84713012", Decimal("1000.00"))
    assert res_2026.cbs_amount == Decimal("9.00")
    assert res_2026.ibs_amount == Decimal("1.00")

    with pytest.raises(TypeError):
        TaxSimulationProfile(
            profile_name="BAD_FLOAT",
            cbs_rate=0.088,  # type: ignore[arg-type]
            ibs_rate=Decimal("0.177"),
            tax_regime="TEST",
            effective_reference="TEST",
        )

    with pytest.raises(TypeError):
        calc_ref.calculate("84713012", 15.00)  # type: ignore[arg-type]


def test_tipi_v2026_vigencia_and_fts5_bm25_fallback() -> None:
    """tipi_official_v2026.sqlite contém 81 NCMs em 21 capítulos, vigência e fallback FTS5/BM25."""
    assert DEFAULT_TIPI_DB_PATH.is_file(), "tipi_official_v2026.sqlite deve existir em data/"

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        assert svc.count() == 81
        active_ncms = svc.get_active_ncm_set()
        assert len(active_ncms) == 81
        chapters = {c[:2] for c in active_ncms}
        assert len(chapters) == 21

        entry = svc.get_entry("84713012")
        assert entry is not None
        assert entry.vigencia_inicio == "2026-01-01"
        assert entry.tipi_version.startswith("TIPI_2026")
        assert entry.is_active is True

        # Diferencia presença no subconjunto experimental de inexistência na TIPI oficial
        assert svc.verify_ncm_in_experimental_catalog("84713012") == "IN_EXPERIMENTAL_CATALOG"
        assert svc.verify_ncm_in_experimental_catalog("51021000") == "NOT_IN_EXPERIMENTAL_CATALOG"
        assert svc.verify_ncm_in_experimental_catalog("5102") == "NOT_VERIFIABLE"
        assert svc.verify_ncm_in_experimental_catalog(None) == "NOT_APPLICABLE"

        # Fallback FTS5 (BM25) em NCM ausente do subconjunto
        fallback = svc.lookup_with_fts5_fallback(
            "22029988",
            "REFRIG COCA COLA PET 2L FD C/6 UN",
            top_k=5,
        )
        assert fallback.found_exact is False
        assert fallback.fts5_fallback_triggered is True
        assert fallback.catalog_scope == "CURATED_EXPERIMENTAL_SUBSET"
        assert fallback.catalog_verification_status == "NOT_IN_EXPERIMENTAL_CATALOG"
        assert any(c["ncm"] == "22021000" for c in fallback.candidates)


def test_tax_semantic_output_strict_regex_abstention_and_identical_ncm_block() -> None:
    """Valida regex ^[0-9]{8}$, abstenção obrigatória, incoerência sem correção e bloqueio idêntico."""
    # Válido: coerente
    ok_coh = TaxSemanticOutput.model_validate(
        {
            "clean_description": "Arroz branco tipo 1 5kg",
            "is_ncm_coherent": True,
            "needs_human_review": False,
            "corrected_ncm": None,
            "reasoning": "Coerente com 10063021.",
        },
        context={"original_ncm": "10063021"},
    )
    assert ok_coh.corrected_ncm is None

    # Bloqueia NCM fora de ^[0-9]{8}$ (ex.: pontos)
    with pytest.raises(ValidationError):
        TaxSemanticOutput.model_validate(
            {
                "clean_description": "Refrigerante 2L",
                "is_ncm_coherent": False,
                "needs_human_review": False,
                "corrected_ncm": "2202.10.00",
                "reasoning": "Formato inválido com pontos.",
            },
            context={"original_ncm": "87083090"},
        )

    # Bloqueia correção idêntica ao NCM original
    with pytest.raises(ValidationError):
        TaxSemanticOutput.model_validate(
            {
                "clean_description": "Refrigerante 2L",
                "is_ncm_coherent": False,
                "needs_human_review": False,
                "corrected_ncm": "22021000",
                "reasoning": "Tentativa de correção idêntica.",
            },
            context={"original_ncm": "22021000"},
        )

    # Bloqueia abstenção com corrected_ncm preenchido
    with pytest.raises(ValidationError):
        TaxSemanticOutput.model_validate(
            {
                "clean_description": "Item diverso",
                "is_ncm_coherent": False,
                "needs_human_review": True,
                "corrected_ncm": "22021000",
                "reasoning": "Ambíguo mas tentou corrigir.",
            },
            context={"original_ncm": "87083090"},
        )

    # Invariante obrigatória: is_ncm_coherent=False e corrected_ncm=None exige needs_human_review=True
    with pytest.raises(ValidationError):
        TaxSemanticOutput.model_validate(
            {
                "clean_description": "Macarrão espaguete 500g",
                "is_ncm_coherent": False,
                "needs_human_review": False,
                "corrected_ncm": None,
                "reasoning": "Incoerente sem código substituto.",
            },
            context={"original_ncm": "19021900"},
        )

    # Guardrail runtime converte correção idêntica em abstenção segura
    safe_out, triggered = enforce_abstention_and_ncm_guards(
        {
            "clean_description": "Refrigerante 2L",
            "is_ncm_coherent": False,
            "needs_human_review": False,
            "corrected_ncm": "22021000",
            "reasoning": "Mesmo código.",
        },
        original_ncm="22021000",
    )
    assert triggered is True
    assert safe_out.needs_human_review is True
    assert safe_out.corrected_ncm is None


def test_incoherent_without_correction_forced_to_human_review_and_blocks_corrected_status() -> None:
    """Incoerente com corrected_ncm=None nunca recebe CORRECTED e sempre implica revisão humana."""
    payload = {
        "clean_description": "Dipirona 500mg",
        "is_ncm_coherent": False,
        "needs_human_review": False,
        "corrected_ncm": None,
        "reasoning": "Sem código alternativo.",
    }
    guarded, triggered, reasons, _ = enforce_abstention_and_ncm_guards_detailed(
        payload,
        original_ncm="30049099",
        catalog_ncms={"30049099"},
    )
    assert triggered is True
    assert guarded.needs_human_review is True
    assert guarded.corrected_ncm is None
    assert "INCOHERENT_WITHOUT_CORRECTION_FORCED_REVIEW" in reasons

    # CbsIbsCalculator rejeita estado incoerente sem código corrigido quando needs_human_review=False
    calc = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
    with pytest.raises(ValueError):
        calc.calculate_from_slm_output(
            original_ncm="30049099",
            is_ncm_coherent=False,
            needs_human_review=False,
            corrected_ncm=None,
            product_value=Decimal("100.00"),
        )

    # assemble_final_db_record jamais produz CORRECTED sem corrected_ncm
    batch_item = _sample_batch_item(xprod="DIPIRONA 500MG", ncm="30049099")
    with pytest.raises(ValueError):
        assemble_final_db_record(
            batch_item,
            tipi_official_description="Outros medicamentos",
            clean_description="Dipirona 500mg",
            is_ncm_coherent=False,
            needs_human_review=False,
            corrected_ncm=None,
            reasoning="Sem código.",
            calculation=None,
            catalog_verification_status="IN_EXPERIMENTAL_CATALOG",
        )


def test_catalog_membership_validation_routes_unverifiable_codes_to_review() -> None:
    """Códigos fora do subconjunto experimental ou não verificáveis vão para revisão humana."""
    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        catalog_ncms = svc.get_active_ncm_set()

    # Caso F3T-006 (GBNF gerou '51021000', ausente do catálogo experimental de 81 NCMs)
    raw_f3t006 = json.dumps(
        {
            "clean_description": "Mouse gamer com fio HYPERX Pulsefire 6200dpi",
            "is_ncm_coherent": False,
            "needs_human_review": False,
            "corrected_ncm": "51021000",
            "reasoning": "Mouse gamer não corresponde ao NCM 84716053.",
        }
    )
    outcome = evaluate_raw_output_with_guards(
        raw_f3t006,
        original_ncm="84716053",
        product_description="MOUSE GAMER COM FIO HYPERX PULSEFIRE 6200DPI",
        catalog_ncms=catalog_ncms,
        require_catalog_verification=True,
    )
    assert outcome.raw_contract_valid is False
    assert outcome.postprocessed_valid is True
    assert outcome.guard_triggered is True
    assert outcome.audit_status == "ABSTAINED_HUMAN_REVIEW"
    assert outcome.catalog_verification_status == "NOT_IN_EXPERIMENTAL_CATALOG"
    assert "PROPOSED_NCM_NOT_IN_EXPERIMENTAL_CATALOG" in outcome.guard_reasons
    assert outcome.semantic_audit is not None
    assert outcome.semantic_audit.needs_human_review is True
    assert outcome.semantic_audit.corrected_ncm is None

    # Sem catálogo disponível e verificação exigida -> não verificável -> revisão humana
    raw_valid_code = json.dumps(
        {
            "clean_description": "Refrigerante Coca-Cola PET 2L",
            "is_ncm_coherent": False,
            "needs_human_review": False,
            "corrected_ncm": "22021000",
            "reasoning": "Refrigerante corresponde a 22021000.",
        }
    )
    unverifiable = evaluate_raw_output_with_guards(
        raw_valid_code,
        original_ncm="87083090",
        product_description="REFRIG COCA COLA PET 2L",
        catalog_ncms=None,
        require_catalog_verification=True,
    )
    assert unverifiable.audit_status == "ABSTAINED_HUMAN_REVIEW"
    assert unverifiable.catalog_verification_status == "NOT_VERIFIABLE"
    assert "PROPOSED_NCM_UNVERIFIABLE_NO_CATALOG" in unverifiable.guard_reasons

    # Com catálogo disponível e código presente -> CORRECTED (mas ainda UNVALIDATED_PROPOSAL)
    verified = evaluate_raw_output_with_guards(
        raw_valid_code,
        original_ncm="87083090",
        product_description="REFRIG COCA COLA PET 2L",
        catalog_ncms=catalog_ncms,
        require_catalog_verification=True,
    )
    assert verified.raw_contract_valid is True
    assert verified.audit_status == "CORRECTED"
    assert verified.catalog_verification_status == "IN_EXPERIMENTAL_CATALOG"
    assert verified.semantic_audit is not None
    assert verified.semantic_audit.corrected_ncm == "22021000"


def test_error_states_inference_truncation_invalid_json_and_insufficient_input() -> None:
    """Trata explicitamente falhas de inferência, truncamento, JSON inválido e entradas insuficientes."""
    catalog = {"22021000", "87083090"}

    # 1) Entrada insuficiente
    assert check_input_sufficiency("   ", "87083090") is not None
    assert check_input_sufficiency("12", "87083090") is not None
    assert check_input_sufficiency("REFRIGERANTE 2L", "") is not None
    out_insuff = evaluate_raw_output_with_guards(
        "{}",
        original_ncm="87083090",
        product_description="99",
        catalog_ncms=catalog,
    )
    assert out_insuff.audit_status == "INSUFFICIENT_INPUT_ERROR"
    assert out_insuff.error_code == "INSUFFICIENT_INPUT"
    assert out_insuff.semantic_audit is None

    # 2) Falha de inferência (exceção do runtime)
    out_inf_exc = evaluate_raw_output_with_guards(
        None,
        original_ncm="87083090",
        product_description="REFRIG COCA COLA 2L",
        catalog_ncms=catalog,
        inference_exception=RuntimeError("llama.cpp crash"),
    )
    assert out_inf_exc.audit_status == "INFERENCE_ERROR"
    assert out_inf_exc.error_code == "INFERENCE_FAILURE"

    # 3) Resposta vazia
    out_empty = evaluate_raw_output_with_guards(
        "   ",
        original_ncm="87083090",
        product_description="REFRIG COCA COLA 2L",
        catalog_ncms=catalog,
    )
    assert out_empty.audit_status == "INFERENCE_ERROR"
    assert out_empty.error_code == "EMPTY_RESPONSE"

    # 4) Truncamento (finish_reason='length' ou JSON inacabado)
    out_trunc = evaluate_raw_output_with_guards(
        '{"clean_description":"Refrigerante","is_ncm_coherent":false,"reasoning":"Cortad',
        original_ncm="87083090",
        product_description="REFRIG COCA COLA 2L",
        catalog_ncms=catalog,
        finish_reason="length",
    )
    assert out_trunc.audit_status == "INVALID_OUTPUT_ERROR"
    assert out_trunc.error_code == "OUTPUT_TRUNCATED"

    # 5) JSON inválido (texto livre sem objeto JSON)
    out_bad_json = evaluate_raw_output_with_guards(
        "Não consegui classificar este produto.",
        original_ncm="87083090",
        product_description="REFRIG COCA COLA 2L",
        catalog_ncms=catalog,
    )
    assert out_bad_json.audit_status == "INVALID_OUTPUT_ERROR"
    assert out_bad_json.error_code == "INVALID_JSON"

    # 6) JSON sintaticamente válido, mas faltando chaves obrigatórias
    out_missing_keys = evaluate_raw_output_with_guards(
        '{"clean_description": "Refri"}',
        original_ncm="87083090",
        product_description="REFRIG COCA COLA 2L",
        catalog_ncms=catalog,
    )
    assert out_missing_keys.audit_status == "INVALID_OUTPUT_ERROR"
    assert out_missing_keys.error_code == "SCHEMA_VIOLATION"


def test_final_db_record_never_claims_legal_validation_and_withholds_abstained_simulation() -> None:
    """Códigos propostos, abstidos ou em erro jamais são marcados como juridicamente validados."""
    calc = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
    item = _sample_batch_item()

    # 1) Proposta de correção (CORRECTED)
    tax_res = calc.calculate_from_slm_output(
        original_ncm=item.item.NCM,
        is_ncm_coherent=False,
        needs_human_review=False,
        corrected_ncm="22021000",
        product_value=item.item.vProd,
    )
    assert tax_res is not None
    rec_corr = assemble_final_db_record(
        item,
        tipi_official_description="Freios automotivos",
        clean_description="Refrigerante Coca-Cola PET 2L",
        is_ncm_coherent=False,
        needs_human_review=False,
        corrected_ncm="22021000",
        reasoning="Produto é refrigerante (22021000).",
        calculation=tax_res,
        catalog_verification_status="IN_EXPERIMENTAL_CATALOG",
    )
    assert rec_corr.audit_status == "CORRECTED"
    assert rec_corr.proposed_ncm == "22021000"
    assert rec_corr.legal_validation_status == "UNVALIDATED_PROPOSAL"
    assert not hasattr(rec_corr, "validated_ncm")

    # 2) Abstenção (ABSTAINED_HUMAN_REVIEW) retém simulação e zera proposed_ncm
    tax_abst = calc.calculate_from_slm_output(
        original_ncm=item.item.NCM,
        is_ncm_coherent=False,
        needs_human_review=True,
        corrected_ncm=None,
        product_value=item.item.vProd,
    )
    assert tax_abst is None
    rec_abst = assemble_final_db_record(
        item,
        tipi_official_description="Freios automotivos",
        clean_description="Item genérico",
        is_ncm_coherent=False,
        needs_human_review=True,
        corrected_ncm=None,
        reasoning="Descrição insuficiente; revisão humana.",
        calculation=tax_abst,
        catalog_verification_status="IN_EXPERIMENTAL_CATALOG",
    )
    assert rec_abst.audit_status == "ABSTAINED_HUMAN_REVIEW"
    assert rec_abst.proposed_ncm is None
    assert rec_abst.effective_simulation_ncm is None
    assert rec_abst.cbs_amount is None
    assert rec_abst.legal_validation_status == "REQUIRES_HUMAN_ACCOUNTANT_REVIEW"

    # 3) Estado de erro explícito
    rec_err = assemble_final_db_record(
        item,
        tipi_official_description="Freios automotivos",
        clean_description=item.item.xProd,
        is_ncm_coherent=None,
        needs_human_review=True,
        corrected_ncm=None,
        reasoning="Resposta truncada pelo runtime.",
        calculation=None,
        catalog_verification_status="NOT_APPLICABLE",
        error_status="INVALID_OUTPUT_ERROR",
        error_code="OUTPUT_TRUNCATED",
        guard_reasons=["OUTPUT_TRUNCATED"],
    )
    assert rec_err.audit_status == "INVALID_OUTPUT_ERROR"
    assert rec_err.error_code == "OUTPUT_TRUNCATED"
    assert rec_err.needs_human_review is True
    assert rec_err.proposed_ncm is None
    assert rec_err.legal_validation_status == "ERROR_UNVERIFIED"

    # 4) Validador do modelo bloqueia criação direta de CORRECTED sem proposed_ncm
    with pytest.raises(ValidationError):
        FinalTaxDatabaseRecord(
            chNFe=item.chNFe,
            nNF=item.nNF,
            nItem=1,
            cProd="SKU-001",
            cfop="5102",
            emit_uf="SP",
            dest_uf="SP",
            quantity=Decimal("1"),
            original_description="REFRIG",
            clean_description="Refrigerante",
            original_ncm="87083090",
            tipi_official_description="Freios",
            is_ncm_coherent=False,
            needs_human_review=False,
            audit_status="CORRECTED",
            proposed_ncm=None,
            effective_simulation_ncm=None,
            catalog_verification_status="IN_EXPERIMENTAL_CATALOG",
            legal_validation_status="UNVALIDATED_PROPOSAL",
            reasoning="Inválido.",
            base_value=Decimal("100.00"),
        )


def test_no_metaplasticity_terminology_in_source() -> None:
    """Garante remoção completa do termo Metaplasticity em src/."""
    for py_file in SRC_DIR.glob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        assert "metaplastic" not in content, f"Termo proibido encontrado em {py_file.name}"


def test_benchmark_300_cases_exact_distribution() -> None:
    """Valida a distribuição exata 100/60/80/40/20 no dataset de 300 casos."""
    dataset_path = REPO_ROOT / "data" / "benchmark_300_cases.json"
    assert dataset_path.is_file()
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 300

    counts: dict[str, int] = {}
    for c in cases:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    assert counts == {
        "coherent": 100,
        "gross_error": 60,
        "fine_error": 80,
        "ambiguous": 40,
        "invalid_ncm": 20,
    }


def test_nfe_ingestion_dual_memory_measurement() -> None:
    """Garante captura simultânea de Python Heap (tracemalloc) e Native RSS (psutil)."""
    summary = run_ingestion_memory_benchmark(
        trial_sizes=(5, 15),
        items_per_nfe=5,
        batch_size=16,
        verbose=False,
    )
    assert len(summary["trials"]) == 2
    for t in summary["trials"]:
        assert t["python_heap_peak_kib"] > 0
        assert t["native_rss_peak_mib"] > 0
        assert "native_rss_delta_peak_mib" in t


def test_original_8ecb33a_artifacts_preserved_intact() -> None:
    """Garante que os artefatos originais do commit 8ecb33a não foram sobrescritos."""
    expected_hashes = {
        "results/ablation_predictions.jsonl": "e84925008731430996f2eee1a8ee3211aa0d4e5434a7a5075ef96d64fd193186",
        "results/ablation_metrics.csv": "9df17d96422d32810cd7dd8b7bf2856ce4d3bc5ceb8febea5824aa765e0667d7",
        "results/lxml_benchmark_results.json": "0e16e233095135e8a8f3b73f2c3f66f732183d0d85b553eaf848e936c37ae1b6",
        "data/benchmark_300_cases.json": "ff2b9ec3aa2adf7a86e69c036a4ca42fe0fb0c8571d5f700550ffad0a1c9b0c7",
        "data/tipi_official_v2026.sqlite": "4ab176683cac6e515401fdaff3b66a46b6b82094d6b914739c8116772c763abc",
    }
    for rel, expected_sha in expected_hashes.items():
        path = REPO_ROOT / rel
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Artefato original alterado: {rel}"


def test_post_hoc_sensitivity_artifact_integrity() -> None:
    """Valida denominadores e invariantes da análise de sensibilidade post-hoc (excluindo 22 casos)."""
    sens_path = REPO_ROOT / "results" / "v2_sensitivity_excluding_22.json"
    assert sens_path.is_file(), "results/v2_sensitivity_excluding_22.json deve existir"
    data = json.loads(sens_path.read_text(encoding="utf-8"))

    assert data["analysis_type"] == "post_hoc_sensitivity_analysis"
    assert data["excluded_cases_count"] == 22
    assert len(data["excluded_case_ids"]) == 22
    assert data["retained_cases_count"] == 278
    assert data["retained_by_stratum"] == {
        "coherent": 92,
        "gross_error": 55,
        "fine_error": 73,
        "ambiguous": 39,
        "invalid_ncm": 19,
    }

    v2_d = data["v2_reprocessed_excluding_22"]["configs"]["D"]
    assert v2_d["effective_denominators"]["error_total"] == 147
    assert v2_d["exact_ncm_correction"]["fraction"] == "134/147"
    assert v2_d["coherence"]["recall_fraction"] == "35/92"
    assert v2_d["abstention_and_coverage"]["ambiguous_abstention_fraction"] == "33/39"
    assert v2_d["integrity"]["invalid_state_count"] == 0
    assert v2_d["integrity"]["out_of_catalog_proposed_count"] == 0

    lex_exp = data["lexical_baselines_excluding_22"]["fts5_bm25_erp_expanded"]
    assert lex_exp["effective_error_denominator"] == 147
    assert lex_exp["recall_at_1_fraction"] == "133/147"
    assert lex_exp["recall_at_3_fraction"] == "147/147"


def test_hashes_manifest_lockfile_and_gguf_integrity() -> None:
    """Valida manifesto SHA-256, lockfile pinado e revisão/SHA-256 imutáveis do GGUF."""
    import importlib.metadata

    manifest_path = REPO_ROOT / "results" / "hashes_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Valida revisão imutável e SHA-256 do GGUF
    model_info = manifest["immutable_model_artifact"]
    assert model_info["hf_repo_id"] == "Qwen/Qwen2.5-3B-Instruct-GGUF"
    assert model_info["hf_immutable_revision"] == "7dabda4d13d513e3e842b20f0d435c732f172cbe"
    expected_gguf_sha = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
    assert model_info["sha256"] == expected_gguf_sha
    gguf_path = REPO_ROOT / model_info["path"]
    if gguf_path.is_file():
        h = hashlib.sha256()
        with gguf_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        assert h.hexdigest() == expected_gguf_sha

    # 2. Valida SHA-256 de todos os artefatos preservados e v2 listados no manifesto
    for group in ("preserved_original_8ecb33a_artifacts", "v2_remediation_artifacts"):
        for entry in manifest[group]:
            assert entry["exists"] is True, f"Artefato ausente no manifesto: {entry['path']}"
            p = REPO_ROOT / entry["path"]
            assert p.is_file(), f"Arquivo não encontrado no disco: {entry['path']}"
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            assert actual_sha == entry["sha256"], f"Divergência SHA-256 em {entry['path']}"

    # 3. Valida lockfile pinado frente às dependências core instaladas
    lock_path = REPO_ROOT / "requirements-lock.txt"
    assert lock_path.is_file()
    pinned: dict[str, str] = {}
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        pkg, ver = line.split("==", 1)
        pinned[pkg.lower().replace("-", "_")] = ver.strip()

    for core_pkg in ("lxml", "pydantic", "psutil", "numpy", "pytest", "huggingface_hub", "llama_cpp_python"):
        assert core_pkg in pinned, f"Pacote core ausente no lockfile: {core_pkg}"
        installed_ver = importlib.metadata.version(core_pkg.replace("_", "-"))
        assert installed_ver == pinned[core_pkg], (
            f"Versão divergente para {core_pkg}: instalado={installed_ver}, lock={pinned[core_pkg]}"
        )
