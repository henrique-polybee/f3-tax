"""Roteador neuro-simbólico frugal (CPU-only) usando llama-cpp-python e Grammar-Constrained Decoding.

Integra o pipeline completo F3-Tax:
``XML -> src/nfe_ingestion.py -> NcmLookupService (Simbólico + FTS5/BM25)
-> src/neuro_router.py (Neural + Grammar-Constrained Decoding)
-> CbsIbsCalculator (Simulação Complementar Decimal) -> JSON Final do BD``.

A camada neural atua exclusivamente na compreensão semântica da descrição do item
ancorada na descrição oficial da TIPI recuperada via RAG local (SQLite), ficando
totalmente isolada de cálculos financeiros e reduzindo a dependência de memorização
paramétrica regulatória:
- descrição normalizada (``clean_description``),
- verificação semântica de coerência do NCM (``is_ncm_coherent``),
- sinalização explícita de abstenção para revisão humana (``needs_human_review``),
- sugestão de NCM corrigido estritamente ``^[0-9]{8}$`` diferente do original (``corrected_ncm``),
- justificativa curta limitada a 150 caracteres (``reasoning``).

Garantias arquiteturais:
- Execução CPU-only (``n_gpu_layers=0``, ``n_ctx=1024``, ``n_threads`` dinâmico
  derivado de ``os.cpu_count()``).
- Download automático sob demanda do modelo ``Qwen2.5-3B-Instruct-Q4_K_M.gguf``
  via ``huggingface_hub``.
- **Grammar-Constrained Decoding** via gramática GBNF (``LlamaGrammar``) derivada do
  modelo Pydantic ``TaxSemanticOutput``, impondo aderência sintática JSON e bloqueando
  correções inválidas ou idênticas ao NCM original.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import psutil
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator

# Suporte a execução direta (python src/neuro_router.py) e importação como pacote (src.*)
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nfe_ingestion import NFeBatchItem, batch_nfe_items  # noqa: E402
from symbolic_engine import (  # noqa: E402
    CbsIbsCalculator,
    FinalTaxDatabaseRecord,
    ILLUSTRATIVE_IVA_DUAL_PROFILE,
    NcmLookupResult,
    NcmLookupService,
    assemble_final_db_record,
    build_rag_validation_prompt,
    normalize_ncm,
)

try:
    from llama_cpp import Llama, LlamaGrammar
except ImportError:  # pragma: no cover - erro amigável em runtime sem dependência
    Llama = None  # type: ignore[assignment]
    LlamaGrammar = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Repositório oficial Qwen2.5-3B-Instruct GGUF (~2.10 GB em Q4_K_M)
DEFAULT_HF_REPO_ID = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_GGUF_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

DEFAULT_N_CTX = 1536
DEFAULT_N_BATCH = 256
DEFAULT_MAX_TOKENS = 160
NCM_REGEX = re.compile(r"^[0-9]{8}$")

_SYSTEM_PROMPT = (
    "Você é um auditor fiscal brasileiro especialista em classificação NCM/TIPI (8 dígitos ^[0-9]{8}$).\n"
    "Analise o item de NF-e e responda EXCLUSIVAMENTE em JSON válido com 5 chaves:\n"
    '- clean_description: nome comercial claro em português (expanda abreviações: NTBK=Notebook, REFRIG=Refrigerante, IMPR=Impressora, CEL=Celular, FD=Fardo, PCT=Pacote).\n'
    '- is_ncm_coherent: true se o produto pertence ao NCM da nota; false se pertence a outro NCM ou se o NCM não existe na TIPI.\n'
    '- needs_human_review: true SOMENTE se xProd for genérico/vago sem nomear um produto real (ex.: "ITEM DIVERSO", "PECA REF", "KIT GERAL", "MERCADORIA CONFORME PEDIDO"); false quando o produto é identificável (mesmo se o NCM estiver errado!).\n'
    '- corrected_ncm: string de 8 dígitos DIFERENTE do NCM original quando is_ncm_coherent=false e needs_human_review=false; null quando is_ncm_coherent=true ou needs_human_review=true.\n'
    '- reasoning: justificativa curta em português (máx. 150 chars).\n'
    "Exemplos:\n"
    'Entrada: NCM 10063021 ("Arroz semibranqueado ou branqueado"). xProd: "ARROZ TIPO 1 PCT 5KG".\n'
    'Saída: {"clean_description":"Arroz branco tipo 1 pacote 5kg","is_ncm_coherent":true,"needs_human_review":false,"corrected_ncm":null,"reasoning":"Arroz tipo 1 pertence à descrição oficial do NCM 10063021."}\n'
    'Entrada: NCM 09012100 ("Café torrado"). xProd: "PNEU ARO 15 195/65R15". Candidato: 40111000 (Pneumáticos novos de automóveis).\n'
    'Saída: {"clean_description":"Pneu automotivo aro 15 195/65R15","is_ncm_coherent":false,"needs_human_review":false,"corrected_ncm":"40111000","reasoning":"09012100 é café; pneu de automóvel corresponde ao NCM 40111000."}\n'
    'Entrada: NCM 84713012 ("Notebooks portáteis"). xProd: "ITEM DIVERSO COD 9981".\n'
    'Saída: {"clean_description":"Item diverso código 9981","is_ncm_coherent":false,"needs_human_review":true,"corrected_ncm":null,"reasoning":"Descrição genérica não identifica a mercadoria; requer revisão humana."}'
)


# ---------------------------------------------------------------------------
# Modelos Pydantic (Grammar-Constrained Decoding / Saída Enriquecida)
# ---------------------------------------------------------------------------


class TaxSemanticOutput(BaseModel):
    """Contrato estruturado estrito para Grammar-Constrained Decoding do SLM fiscal."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    clean_description: str = Field(
        ...,
        min_length=1,
        description="Descrição normalizada do produto sem abreviações crípticas de ERP.",
    )
    is_ncm_coherent: bool = Field(
        ...,
        description="Indica se o NCM informado é semanticamente coerente com o produto.",
    )
    needs_human_review: bool = Field(
        ...,
        description="True em casos ambíguos/dúbios, forçando abstenção e revisão humana.",
    )
    corrected_ncm: Optional[str] = Field(
        ...,
        pattern=r"^[0-9]{8}$",
        description="NCM brasileiro estrito (^[0-9]{8}$), diferente do original, somente se incoerente e sem abstenção; senão null.",
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        max_length=150,
        description="Justificativa curta e objetiva em português (máximo 150 caracteres).",
    )

    @model_validator(mode="before")
    @classmethod
    def _clean_text_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        if isinstance(normalized.get("clean_description"), str):
            normalized["clean_description"] = " ".join(normalized["clean_description"].split())
        if isinstance(normalized.get("reasoning"), str):
            reason = " ".join(normalized["reasoning"].split())
            if len(reason) > 150:
                reason = reason[:147].rstrip() + "..."
            normalized["reasoning"] = reason
        return normalized

    @model_validator(mode="after")
    def _enforce_strict_ncm_and_abstention_invariants(
        self, info: ValidationInfo
    ) -> TaxSemanticOutput:
        # 1) Regex estrita ^[0-9]{8}$ já aplicada no Field; reforça explicitamente aqui
        if self.corrected_ncm is not None and not NCM_REGEX.fullmatch(self.corrected_ncm):
            raise ValueError(
                f"corrected_ncm deve obedecer estritamente à regex ^[0-9]{{8}}$: {self.corrected_ncm!r}"
            )

        # 2) Abstenção obrigatória não permite correção automática
        if self.needs_human_review and self.corrected_ncm is not None:
            raise ValueError(
                "Abstenção violada: quando needs_human_review=True, corrected_ncm deve ser null."
            )

        # 3) Item coerente não pode carregar corrected_ncm
        if self.is_ncm_coherent and self.corrected_ncm is not None:
            raise ValueError(
                "Invariante violada: quando is_ncm_coherent=True, corrected_ncm deve ser null."
            )

        # 4) Bloqueio estrito de correções idênticas ao NCM original
        ctx = info.context or {}
        raw_orig = ctx.get("original_ncm")
        if isinstance(raw_orig, str) and self.corrected_ncm is not None:
            try:
                norm_orig = normalize_ncm(raw_orig)
            except ValueError:
                norm_orig = raw_orig.strip()
            if self.corrected_ncm == norm_orig:
                raise ValueError(
                    f"Correção idêntica bloqueada: corrected_ncm ({self.corrected_ncm}) "
                    f"não pode ser igual ao NCM original ({norm_orig})."
                )

        return self


def enforce_abstention_and_ncm_guards(
    raw_payload: dict[str, Any],
    *,
    original_ncm: str,
) -> tuple[TaxSemanticOutput, bool]:
    """Aplica guardrails determinísticos de abstenção e bloqueio de NCM idêntico no pipeline.

    Retorna ``(TaxSemanticOutput, guard_triggered)``. Caso o SLM emita uma correção
    idêntica ao NCM original, ou emita ``corrected_ncm`` em item marcado para revisão
    humana, ou gere NCM fora da regex ``^[0-9]{8}$``, o guardrail bloqueia a correção
    e força abstenção (``needs_human_review=True``, ``corrected_ncm=None``).
    """
    payload = dict(raw_payload)
    guard_triggered = False

    try:
        norm_orig = normalize_ncm(original_ncm)
    except ValueError:
        norm_orig = original_ncm.strip()

    is_coherent = payload.get("is_ncm_coherent")
    needs_review = payload.get("needs_human_review")
    corrected = payload.get("corrected_ncm")

    # Normaliza texto básico
    clean_desc = str(payload.get("clean_description") or "").strip() or "Descrição indisponível"
    reasoning = " ".join(str(payload.get("reasoning") or "").split()) or "Auditoria fiscal executada."

    # Guard 1: abstenção exige corrected_ncm=None
    if needs_review is True and corrected is not None:
        corrected = None
        guard_triggered = True

    # Guard 2: item coerente exige corrected_ncm=None
    if is_coherent is True and corrected is not None:
        if corrected == norm_orig:
            corrected = None
            guard_triggered = True
        else:
            # Conflito semântico: disse coerente mas propôs NCM diferente -> força abstenção
            is_coherent = False
            needs_review = True
            corrected = None
            reasoning = "Conflito semântico (coerente com correção divergente); abstenção forçada."
            guard_triggered = True

    # Guard 3: bloqueia correção idêntica ao NCM original quando incoerente
    if corrected is not None:
        if not isinstance(corrected, str) or not NCM_REGEX.fullmatch(corrected):
            needs_review = True
            corrected = None
            reasoning = "NCM sugerido violou regex ^[0-9]{8}$; correção bloqueada para revisão humana."
            guard_triggered = True
        elif corrected == norm_orig:
            needs_review = True
            corrected = None
            reasoning = (
                f"Correção idêntica ao NCM original ({norm_orig}) bloqueada; revisão humana obrigatória."
            )
            guard_triggered = True

    # Guard 4: incoerente sem correção válida -> força abstenção explícita
    if is_coherent is False and corrected is None and needs_review is not True:
        needs_review = True
        guard_triggered = True

    validated = TaxSemanticOutput.model_validate(
        {
            "clean_description": clean_desc,
            "is_ncm_coherent": bool(is_coherent),
            "needs_human_review": bool(needs_review),
            "corrected_ncm": corrected,
            "reasoning": reasoning,
        },
        context={"original_ncm": norm_orig},
    )
    return validated, guard_triggered


class EnrichedNFeItem(BaseModel):
    """Item de NF-e enriquecido pelo SLM pronto para a camada simbólica complementar."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    source: NFeBatchItem
    semantic_audit: TaxSemanticOutput
    tipi_official_description: Optional[str] = Field(
        default=None,
        description="Descrição oficial da TIPI injetada via RAG local pré-inferência.",
    )
    fts5_fallback_used: bool = Field(
        default=False,
        description="Indica se o fallback FTS5/BM25 foi acionado por NCM inexistente.",
    )
    guard_triggered: bool = Field(
        default=False,
        description="Indica se algum guardrail de abstenção/NCM idêntico foi acionado.",
    )
    inference_ms: float = Field(..., ge=0.0, description="Latência de inferência em ms")

    def to_lean_json(self) -> str:
        """Serializa o item enriquecido em JSON compacto preservando null explícitos."""
        return self.model_dump_json()


# ---------------------------------------------------------------------------
# Utilitários de Modelo, CPU e Gramática GBNF (Grammar-Constrained Decoding)
# ---------------------------------------------------------------------------


def ensure_model_downloaded(
    repo_id: str = DEFAULT_HF_REPO_ID,
    filename: str = DEFAULT_GGUF_FILENAME,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Garante que o modelo GGUF exista localmente, baixando do HuggingFace se preciso."""
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    local_path = target_dir / filename

    if local_path.is_file() and local_path.stat().st_size > 0:
        logger.info("Modelo GGUF encontrado localmente: %s", local_path)
        return local_path

    logger.info(
        "Baixando modelo '%s' do repositório '%s' para '%s'...",
        filename,
        repo_id,
        target_dir,
    )
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(target_dir),
    )
    return Path(downloaded)


def resolve_cpu_threads(n_threads: Optional[int] = None) -> tuple[int, int]:
    """Calcula ``(n_threads, n_threads_batch)`` dinamicamente a partir de ``os.cpu_count()``."""
    logical = max(1, os.cpu_count() or 4)
    if n_threads is not None:
        if n_threads < 1:
            raise ValueError(f"n_threads deve ser >= 1, recebido: {n_threads}")
        return n_threads, max(n_threads, logical)

    physical = psutil.cpu_count(logical=False)
    if physical is not None and 1 <= physical <= logical:
        gen_threads = physical
    else:
        gen_threads = max(1, logical // 2)
    return gen_threads, logical


def _strip_unsupported_schema_keywords(schema: dict[str, Any]) -> dict[str, Any]:
    """Remove restrições opcionais de comprimento caso o compilador GBNF rejeite maxLength."""
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("maxLength", "minLength"):
            continue
        if isinstance(value, dict):
            cleaned[key] = _strip_unsupported_schema_keywords(value)
        elif isinstance(value, list):
            cleaned[key] = [
                _strip_unsupported_schema_keywords(v) if isinstance(v, dict) else v
                for v in value
            ]
        else:
            cleaned[key] = value
    return cleaned


def build_json_grammar(model_cls: type[BaseModel] = TaxSemanticOutput) -> Any:
    """Compila ``LlamaGrammar`` para Grammar-Constrained Decoding aderente ao esquema Pydantic."""
    if LlamaGrammar is None:
        raise ImportError(
            "A biblioteca 'llama-cpp-python' não está instalada. Instale a wheel CPU com:\n"
            "  pip install llama-cpp-python --only-binary=llama-cpp-python "
            "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
        )

    if hasattr(LlamaGrammar, "from_pydantic_model"):
        return LlamaGrammar.from_pydantic_model(model_cls)

    schema = model_cls.model_json_schema()
    schema.setdefault("additionalProperties", False)

    try:
        return LlamaGrammar.from_json_schema(json.dumps(schema))
    except Exception as exc:  # pragma: no cover - fallback para versões antigas de GBNF
        logger.warning(
            "Fallback GBNF sem maxLength/minLength devido a limitação do compilador: %s",
            exc,
        )
        relaxed = _strip_unsupported_schema_keywords(schema)
        return LlamaGrammar.from_json_schema(json.dumps(relaxed))


def format_item_prompt(
    record: NFeBatchItem,
    *,
    rag_lookup: Optional[NcmLookupResult] = None,
    official_tipi_description: Optional[str] = None,
) -> str:
    """Formata o prompt do item com ou sem ancoragem RAG pré-inferência (TIPI + FTS5/BM25)."""
    item = record.item

    if rag_lookup is not None:
        rag_question = build_rag_validation_prompt(
            ncm=item.NCM,
            official_tipi_description=rag_lookup.official_description,
            product_description=item.xProd,
            found_exact=rag_lookup.found_exact,
            vigencia_inicio=rag_lookup.vigencia_inicio,
            candidates=rag_lookup.candidates,
        )
        return (
            f"{rag_question}\n"
            f"- CFOP: {item.CFOP} | Natureza: {record.natOp or 'N/A'}\n"
            "Retorne exclusivamente o JSON de auditoria fiscal."
        )

    if official_tipi_description:
        rag_question = build_rag_validation_prompt(
            ncm=item.NCM,
            official_tipi_description=official_tipi_description,
            product_description=item.xProd,
        )
        return (
            f"{rag_question}\n"
            f"- CFOP: {item.CFOP} | Natureza: {record.natOp or 'N/A'}\n"
            "Retorne exclusivamente o JSON de auditoria fiscal."
        )

    return (
        "Audite o item de NF-e abaixo (sem consulta externa à tabela TIPI):\n"
        f"- Descrição original (xProd): {item.xProd}\n"
        f"- NCM informado: {item.NCM}\n"
        f"- CFOP: {item.CFOP} | Natureza: {record.natOp or 'N/A'}\n"
        "Retorne exclusivamente o JSON de auditoria fiscal."
    )


# ---------------------------------------------------------------------------
# Roteador CPU-Only com llama-cpp-python + Grammar-Constrained Decoding
# ---------------------------------------------------------------------------


class NeuroTaxRouter:
    """Wrapper CPU-only sobre ``llama_cpp.Llama`` com Grammar-Constrained Decoding (GBNF)."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        n_threads: Optional[int] = None,
        n_batch: int = DEFAULT_N_BATCH,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        repo_id: str = DEFAULT_HF_REPO_ID,
        filename: str = DEFAULT_GGUF_FILENAME,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        if Llama is None:
            raise ImportError(
                "A biblioteca 'llama-cpp-python' não está instalada. Instale a wheel CPU com:\n"
                "  pip install llama-cpp-python --only-binary=llama-cpp-python "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
            )

        resolved_path = (
            Path(model_path)
            if model_path is not None
            else ensure_model_downloaded(
                repo_id=repo_id,
                filename=filename,
                models_dir=models_dir,
            )
        )
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Arquivo GGUF não encontrado: {resolved_path}")

        gen_threads, batch_threads = resolve_cpu_threads(n_threads)
        self.model_path = resolved_path
        self.n_ctx = n_ctx
        self.n_threads = gen_threads
        self.n_threads_batch = batch_threads
        self.max_tokens = max_tokens
        self.seed = seed

        logger.info(
            "Inicializando Llama CPU-only: model=%s | n_ctx=%d | n_threads=%d "
            "| n_threads_batch=%d | n_gpu_layers=0",
            resolved_path.name,
            n_ctx,
            gen_threads,
            batch_threads,
        )

        self.llm = Llama(
            model_path=str(resolved_path),
            n_ctx=n_ctx,
            n_threads=gen_threads,
            n_threads_batch=batch_threads,
            n_gpu_layers=0,  # Estritamente CPU-only
            n_batch=n_batch,
            seed=seed,
            use_mmap=True,
            use_mlock=False,
            verbose=verbose,
        )
        self.grammar = build_json_grammar(TaxSemanticOutput)

    def raw_inference(
        self,
        user_prompt: str,
        *,
        use_grammar: bool = True,
        system_prompt: str = _SYSTEM_PROMPT,
    ) -> tuple[str, float]:
        """Executa inferência determinística (T=0) com ou sem Grammar-Constrained Decoding (GBNF)."""
        active_grammar = None
        if use_grammar:
            if hasattr(self.grammar, "reset"):
                self.grammar.reset()
            active_grammar = self.grammar

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        t0 = time.perf_counter()
        response = self.llm.create_chat_completion(
            messages=messages,
            grammar=active_grammar,
            temperature=0.0,
            top_p=1.0,
            seed=self.seed,
            max_tokens=self.max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_content = response["choices"][0]["message"]["content"] or ""
        return raw_content, latency_ms

    def analyze_item(
        self,
        record: NFeBatchItem,
        *,
        rag_lookup: Optional[NcmLookupResult] = None,
        official_tipi_description: Optional[str] = None,
        use_grammar: bool = True,
    ) -> EnrichedNFeItem:
        """Executa auditoria semântica com Grammar-Constrained Decoding e guardrails de abstenção."""
        user_prompt = format_item_prompt(
            record,
            rag_lookup=rag_lookup,
            official_tipi_description=official_tipi_description,
        )
        raw_content, latency_ms = self.raw_inference(user_prompt, use_grammar=use_grammar)
        if not raw_content.strip():
            raise RuntimeError("O modelo retornou resposta vazia durante a inferência.")

        guard_triggered = False
        try:
            audit = TaxSemanticOutput.model_validate_json(
                raw_content,
                context={"original_ncm": record.item.NCM},
            )
        except ValidationError:
            parsed_dict = json.loads(raw_content)
            audit, guard_triggered = enforce_abstention_and_ncm_guards(
                parsed_dict,
                original_ncm=record.item.NCM,
            )

        tipi_desc = (
            rag_lookup.official_description
            if rag_lookup is not None
            else official_tipi_description
        )
        return EnrichedNFeItem(
            source=record,
            semantic_audit=audit,
            tipi_official_description=tipi_desc,
            fts5_fallback_used=bool(rag_lookup.fts5_fallback_triggered) if rag_lookup else False,
            guard_triggered=guard_triggered,
            inference_ms=round(latency_ms, 2),
        )

    def close(self) -> None:
        """Libera explicitamente os buffers nativos do llama.cpp."""
        if hasattr(self, "llm") and self.llm is not None:
            close_fn = getattr(self.llm, "close", None)
            if callable(close_fn):
                close_fn()
            self.llm = None  # type: ignore[assignment]

    def __enter__(self) -> NeuroTaxRouter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Pipeline de Integração Neuro-Simbólica Completo (F3-Tax)
# ---------------------------------------------------------------------------


def process_nfe_batch(
    batch: list[NFeBatchItem],
    *,
    router: Optional[NeuroTaxRouter] = None,
    ncm_lookup: Optional[NcmLookupService] = None,
    calculator: Optional[CbsIbsCalculator] = None,
    model_path: Optional[str | Path] = None,
) -> list[FinalTaxDatabaseRecord]:
    """Executa o fluxo neuro-simbólico completo sobre um lote vindo do ``src/nfe_ingestion.py``."""
    if not batch:
        return []

    owns_router = router is None
    owns_lookup = ncm_lookup is None
    active_lookup = ncm_lookup if ncm_lookup is not None else NcmLookupService()
    active_calc = (
        calculator
        if calculator is not None
        else CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
    )
    active_router = (
        router if router is not None else NeuroTaxRouter(model_path=model_path)
    )

    try:
        results: list[FinalTaxDatabaseRecord] = []
        for record in batch:
            # Etapa 1 (Simbólico - RAG Pré-Inferência + Fallback FTS5 BM25)
            rag_result = active_lookup.lookup_with_fts5_fallback(
                record.item.NCM,
                record.item.xProd,
                top_k=5,
                always_fetch_candidates=True,
            )

            # Etapa 2 (Neural - Grammar-Constrained Decoding + Abstenção)
            enriched = active_router.analyze_item(
                record,
                rag_lookup=rag_result,
                use_grammar=True,
            )
            audit = enriched.semantic_audit

            # Etapa 3 (Simbólico - Camada Aritmética Complementar Ilustrativa em Decimal)
            tax_calc = active_calc.calculate_from_slm_output(
                original_ncm=record.item.NCM,
                is_ncm_coherent=audit.is_ncm_coherent,
                needs_human_review=audit.needs_human_review,
                corrected_ncm=audit.corrected_ncm,
                product_value=record.item.vProd,
            )

            # Etapa 4 (Consolidação para persistência em BD)
            results.append(
                assemble_final_db_record(
                    record,
                    tipi_official_description=rag_result.official_description,
                    clean_description=audit.clean_description,
                    is_ncm_coherent=audit.is_ncm_coherent,
                    needs_human_review=audit.needs_human_review,
                    corrected_ncm=audit.corrected_ncm,
                    reasoning=audit.reasoning,
                    calculation=tax_calc,
                    tipi_vigencia_inicio=rag_result.vigencia_inicio,
                    tipi_version=rag_result.tipi_version,
                    fts5_fallback_used=rag_result.fts5_fallback_triggered,
                )
            )
        return results
    finally:
        if owns_router:
            active_router.close()
        if owns_lookup:
            active_lookup.close()


# ---------------------------------------------------------------------------
# Benchmark rápido end-to-end (5 itens + verificação de RSS < 3.5 GB)
# ---------------------------------------------------------------------------


def _build_benchmark_xml() -> bytes:
    """Cria 1 XML de NF-e realista com 5 itens (coerentes, incoerentes e ambíguo)."""
    sample_items = [
        ("NTBK-001", "NTBK DELL LAT 5430 I7 16GB SSD512 W11P", "84713012", "5102", "2.0000", "11400.00"),
        ("BEB-002", "REFRIG COCA COLA PET 2L FD C/6 UN", "87083090", "5405", "10.0000", "480.00"),
        ("CAF-003", "CAFE TORRADO E MOIDO TRADICIONAL PCT 500G", "09012100", "5102", "20.0000", "390.00"),
        ("PER-004", "MOUSE OPTICO SEM FIO LOGITECH M170 USB", "19053100", "5102", "5.0000", "425.00"),
        ("AMB-005", "ITEM DIVERSO REF 9981 CONFORME PEDIDO", "48025610", "5102", "1.0000", "150.00"),
    ]

    det_xml = []
    for idx, (cprod, xprod, ncm, cfop, qcom, vprod) in enumerate(sample_items, start=1):
        det_xml.append(
            f'<det nItem="{idx}"><prod>'
            f"<cProd>{cprod}</cProd><xProd>{xprod}</xProd><NCM>{ncm}</NCM>"
            f"<CFOP>{cfop}</CFOP><qCom>{qcom}</qCom><vProd>{vprod}</vProd>"
            "</prod></det>"
        )

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<nfeProc xmlns="http://www.portalfiscal.inf.br/nfe" versao="4.00"><NFe>'
        '<infNFe Id="NFe35261112345678000199550010000000421000000429" versao="4.00">'
        "<ide><cUF>35</cUF><natOp>VENDA DE MERCADORIA</natOp><mod>55</mod><serie>1</serie>"
        "<nNF>42</nNF><dhEmi>2026-11-30T14:15:00-03:00</dhEmi><tpNF>1</tpNF></ide>"
        "<emit><CNPJ>12345678000199</CNPJ><enderEmit><UF>SP</UF></enderEmit></emit>"
        "<dest><CNPJ>98765432000188</CNPJ><enderDest><UF>SP</UF></enderDest></dest>"
        f'{"".join(det_xml)}'
        "</infNFe></NFe></nfeProc>"
    )
    return xml.encode("utf-8")


def _rss_gb(process: psutil.Process) -> float:
    return process.memory_info().rss / (1024**3)


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    proc = psutil.Process(os.getpid())
    ram_baseline_gb = _rss_gb(proc)

    print("=" * 94)
    print("F3-Tax | Benchmark CPU-Only (Qwen2.5-3B-Instruct-Q4_K_M + Grammar-Constrained Decoding)")
    print(
        f"Hardware: {os.cpu_count()} threads lógicas | "
        f"{psutil.cpu_count(logical=False)} núcleos físicos | "
        f"RAM total: {psutil.virtual_memory().total / (1024**3):.2f} GB"
    )
    print("=" * 94)

    with tempfile.TemporaryDirectory(prefix="f3tax_router_bench_") as tmp_dir:
        xml_file = Path(tmp_dir) / "nfe_benchmark_5_itens.xml"
        xml_file.write_bytes(_build_benchmark_xml())

        batches = list(batch_nfe_items(tmp_dir, batch_size=5, on_error="raise"))
        sample_batch = batches[0]

        with (
            NcmLookupService() as ncm_lookup,
            NeuroTaxRouter(n_ctx=DEFAULT_N_CTX) as router,
        ):
            calculator = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
            peak_ram_gb = _rss_gb(proc)
            latencies_s: list[float] = []

            for idx, item_record in enumerate(sample_batch, start=1):
                t_item = time.perf_counter()
                db_record = process_nfe_batch(
                    [item_record],
                    router=router,
                    ncm_lookup=ncm_lookup,
                    calculator=calculator,
                )[0]
                dt = time.perf_counter() - t_item
                latencies_s.append(dt)
                peak_ram_gb = max(peak_ram_gb, _rss_gb(proc))

                print(
                    f"[{idx}/5] {db_record.cProd} | status={db_record.audit_status} | "
                    f"NCM {db_record.original_ncm} -> {db_record.validated_ncm} | "
                    f"review={db_record.needs_human_review} | {dt:.2f}s"
                )

            print("=" * 94)
            print(
                f"Média: {sum(latencies_s)/len(latencies_s):.2f}s/item | "
                f"Pico RSS: {peak_ram_gb:.3f} GB (< 3.5 GB)"
            )
            assert peak_ram_gb < 3.5
