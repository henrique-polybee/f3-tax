"""Testes automatizados de unidade e invariantes arquiteturais do F3-Tax."""

from __future__ import annotations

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

from nfe_ingestion import run_ingestion_memory_benchmark  # noqa: E402
from neuro_router import (  # noqa: E402
    TaxSemanticOutput,
    enforce_abstention_and_ncm_guards,
)
from symbolic_engine import (  # noqa: E402
    CbsIbsCalculator,
    DEFAULT_TIPI_DB_PATH,
    ILLUSTRATIVE_IVA_DUAL_PROFILE,
    ILLUSTRATIVE_TRANSITION_2026_PROFILE,
    NcmLookupService,
    TaxSimulationProfile,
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
    """tipi_official_v2026.sqlite contém vigência e aciona fallback FTS5/BM25 em NCM inexistente."""
    assert DEFAULT_TIPI_DB_PATH.is_file(), "tipi_official_v2026.sqlite deve existir em data/"

    with NcmLookupService(db_path=DEFAULT_TIPI_DB_PATH) as svc:
        assert svc.count() >= 70
        entry = svc.get_entry("84713012")
        assert entry is not None
        assert entry.vigencia_inicio == "2026-01-01"
        assert entry.tipi_version.startswith("TIPI_2026")
        assert entry.is_active is True

        # Fallback FTS5 (BM25) em NCM inventado
        fallback = svc.lookup_with_fts5_fallback(
            "22029988",
            "REFRIG COCA COLA PET 2L FD C/6 UN",
            top_k=5,
        )
        assert fallback.found_exact is False
        assert fallback.fts5_fallback_triggered is True
        assert any(c["ncm"] == "22021000" for c in fallback.candidates)


def test_tax_semantic_output_strict_regex_abstention_and_identical_ncm_block() -> None:
    """Valida regex ^[0-9]{8}$, abstenção obrigatória e bloqueio de correção idêntica."""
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

    # Bloqueia NCM fora de ^[0-9]{8}$ (ex.: 10 dígitos ou pontos)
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
