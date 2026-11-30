"""Roteador neuro-simbólico frugal (CPU-first) usando llama-cpp-python.

Integra o pipeline completo F3-Tax:
``XML -> nfe_ingestion -> NcmLookupService (Simbólico) -> neuro_router (Neural)
-> CbsIbsCalculator (Simbólico) -> JSON Final do BD``.

A camada neural atua exclusivamente na compreensão semântica da descrição do item
ancorada na descrição oficial da TIPI recuperada via RAG local (SQLite), ficando
totalmente isolada de cálculos financeiros ou memorização regulatória:
- descrição normalizada (``clean_description``),
- verificação semântica de coerência do NCM (``is_ncm_coherent``),
- sugestão de NCM corrigido apenas quando incoerente (``corrected_ncm``),
- justificativa curta limitada a 150 caracteres (``reasoning``).

Garantias arquiteturais:
- Execução CPU-first (``n_gpu_layers=0``, ``n_ctx=1024``, ``n_threads`` dinâmico
  derivado de ``os.cpu_count()``).
- Download automático sob demanda do modelo ``Qwen2.5-3B-Instruct-Q4_K_M.gguf``
  via ``huggingface_hub``.
- Metaplastic Preconditioning via gramática GBNF (``LlamaGrammar``) derivada do
  modelo Pydantic ``TaxSemanticOutput``, impedindo texto livre fora do JSON.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import psutil
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nfe_ingestion import NFeBatchItem, batch_nfe_items
from symbolic_engine import (
    CbsIbsCalculator,
    FinalTaxDatabaseRecord,
    NcmLookupService,
    assemble_final_db_record,
    build_rag_validation_prompt,
    lookup_ncm_official_description,
)

try:
    from llama_cpp import Llama, LlamaGrammar
except ImportError:  # pragma: no cover - erro amigável em runtime sem dependência
    Llama = None  # type: ignore[assignment]
    LlamaGrammar = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Repositório oficial Qwen2.5-3B-Instruct GGUF (~2.1-2.2 GB em Q4_K_M)
DEFAULT_HF_REPO_ID = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_GGUF_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"

DEFAULT_N_CTX = 1024
DEFAULT_N_BATCH = 256
DEFAULT_MAX_TOKENS = 220

_SYSTEM_PROMPT = (
    "Você é um auditor fiscal brasileiro especialista em classificação semântica NCM/TIPI "
    "de NF-e. No Brasil, o NCM possui EXATAMENTE 8 dígitos numéricos (nunca 10 dígitos).\n"
    "Você receberá o NCM informado na nota, a descrição oficial da lei (TIPI) recuperada "
    "por um motor simbólico e a descrição do produto (xProd). NÃO faça cálculos tributários.\n"
    "Compare se o produto (Z) pertence à descrição oficial da lei (Y) e responda "
    "EXCLUSIVAMENTE em JSON válido:\n"
    "- clean_description: descrição comercial clara em português (ex.: REFRIG=Refrigerante, "
    "NTBK=Notebook, FD=Fardo, PCT=Pacote, FLS=Folhas).\n"
    "- is_ncm_coherent: true se o produto (Z) pertence à descrição oficial da lei (Y); "
    "false se pertencer a outra categoria de mercadoria.\n"
    "- corrected_ncm: exatamente 8 dígitos numéricos DIFERENTE do NCM original apenas se "
    "is_ncm_coherent=false; obrigatoriamente null se is_ncm_coherent=true.\n"
    "- reasoning: justificativa curta em português (máximo 150 caracteres).\n"
    "Exemplos:\n"
    'Entrada: O NCM na nota é 10063021, cuja descrição oficial na lei é "Arroz semibranqueado '
    'ou branqueado". A descrição do produto na nota é "ARROZ TIPO 1 PCT 5KG".\n'
    'Saída: {"clean_description":"Arroz tipo 1 pacote 5kg","is_ncm_coherent":true,'
    '"corrected_ncm":null,"reasoning":"Arroz tipo 1 pertence à descrição oficial do NCM 10063021."}\n'
    'Entrada: O NCM na nota é 09012100, cuja descrição oficial na lei é "Café torrado, não '
    'descafeinado". A descrição do produto na nota é "PNEU ARO 15 195/65R15".\n'
    'Saída: {"clean_description":"Pneu automotivo aro 15 195/65R15","is_ncm_coherent":false,'
    '"corrected_ncm":"40111000","reasoning":"09012100 é café; pneu de automóvel usa 40111000."}'
)


# ---------------------------------------------------------------------------
# Modelos Pydantic (Metaplastic Preconditioning / Saída Enriquecida)
# ---------------------------------------------------------------------------


class TaxSemanticOutput(BaseModel):
    """Contrato estruturado estrito para a saída do SLM fiscal."""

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
    corrected_ncm: Optional[str] = Field(
        ...,
        pattern=r"^[0-9]{8}$",
        description="NCM brasileiro de exatamente 8 dígitos apenas se incoerente; senão null.",
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        max_length=150,
        description="Justificativa curta e objetiva (máximo 150 caracteres).",
    )

    @model_validator(mode="before")
    @classmethod
    def _enforce_semantic_invariants(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        normalized = dict(data)

        if isinstance(normalized.get("clean_description"), str):
            normalized["clean_description"] = normalized["clean_description"].strip()

        if isinstance(normalized.get("reasoning"), str):
            reason = " ".join(normalized["reasoning"].split())
            if len(reason) > 150:
                reason = reason[:147].rstrip() + "..."
            normalized["reasoning"] = reason

        is_coherent = normalized.get("is_ncm_coherent")
        raw_corrected = normalized.get("corrected_ncm")

        if is_coherent is True:
            normalized["corrected_ncm"] = None
        elif isinstance(raw_corrected, str):
            digits = re.sub(r"\D", "", raw_corrected)
            normalized["corrected_ncm"] = digits if digits else None

        return normalized


class EnrichedNFeItem(BaseModel):
    """Item de NF-e enriquecido pelo SLM pronto para a calculadora tributária."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    source: NFeBatchItem
    semantic_audit: TaxSemanticOutput
    tipi_official_description: Optional[str] = Field(
        default=None,
        description="Descrição oficial da TIPI injetada via RAG local pré-inferência.",
    )
    inference_ms: float = Field(..., ge=0.0, description="Latência de inferência em ms")

    def to_lean_json(self) -> str:
        """Serializa o item enriquecido em JSON compacto preservando null explícitos."""
        return self.model_dump_json()


# ---------------------------------------------------------------------------
# Utilitários de Modelo, CPU e Gramática GBNF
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
    """Calcula ``(n_threads, n_threads_batch)`` dinamicamente a partir de ``os.cpu_count()``.

    Em CPUs com SMT/Hyper-Threading, decodificar tokens usando núcleos físicos
    (``logical // 2`` ou ``psutil.cpu_count(logical=False)``) evita contenção de
    cache L1/L2, enquanto o prefill (``n_threads_batch``) aproveita os núcleos lógicos.
    """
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
    """Constrói ``LlamaGrammar`` para forçar 100% de saída JSON aderente ao modelo Pydantic."""
    if LlamaGrammar is None:
        raise ImportError(
            "A biblioteca 'llama-cpp-python' não está instalada. Instale a wheel CPU com:\n"
            "  pip install llama-cpp-python --only-binary=llama-cpp-python "
            "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
        )

    # Usa from_pydantic_model se disponível na versão instalada do llama-cpp-python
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
    official_tipi_description: Optional[str] = None,
) -> str:
    """Formata um prompt compacto com ancoragem RAG pré-inferência da Tabela TIPI."""
    item = record.item
    if official_tipi_description:
        rag_question = build_rag_validation_prompt(
            ncm=item.NCM,
            official_tipi_description=official_tipi_description,
            product_description=item.xProd,
        )
        return (
            f"{rag_question}\n"
            f"- CFOP: {item.CFOP}\n"
            f"- Natureza da operação: {record.natOp or 'N/A'}\n"
            f"Retorne o JSON de auditoria fiscal."
        )

    return (
        f"Audite o item de NF-e abaixo:\n"
        f"- Descrição original (xProd): {item.xProd}\n"
        f"- NCM informado: {item.NCM}\n"
        f"- CFOP: {item.CFOP}\n"
        f"- Natureza da operação: {record.natOp or 'N/A'}\n"
        f"Retorne o JSON de auditoria fiscal."
    )


# ---------------------------------------------------------------------------
# Roteador CPU-First com llama-cpp-python
# ---------------------------------------------------------------------------


class NeuroTaxRouter:
    """Wrapper CPU-first sobre ``llama_cpp.Llama`` com enforcement de gramática JSON."""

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

        logger.info(
            "Inicializando Llama CPU-first: model=%s | n_ctx=%d | n_threads=%d "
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
            n_gpu_layers=0,  # Estritamente CPU-first
            n_batch=n_batch,
            use_mmap=True,
            use_mlock=False,
            verbose=verbose,
        )
        self.grammar = build_json_grammar(TaxSemanticOutput)

    def analyze_item(
        self,
        record: NFeBatchItem,
        *,
        official_tipi_description: Optional[str] = None,
    ) -> EnrichedNFeItem:
        """Executa inferência determinística com gramática JSON para um único item."""
        if hasattr(self.grammar, "reset"):
            self.grammar.reset()

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_item_prompt(
                    record,
                    official_tipi_description=official_tipi_description,
                ),
            },
        ]

        t0 = time.perf_counter()
        response = self.llm.create_chat_completion(
            messages=messages,
            grammar=self.grammar,
            temperature=0.0,
            top_p=1.0,
            max_tokens=self.max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_content = response["choices"][0]["message"]["content"]
        if not raw_content:
            raise RuntimeError("O modelo retornou resposta vazia durante a inferência.")

        audit = TaxSemanticOutput.model_validate_json(raw_content)
        return EnrichedNFeItem(
            source=record,
            semantic_audit=audit,
            tipi_official_description=official_tipi_description,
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
# XML -> nfe_ingestion -> NcmLookupService -> neuro_router -> CbsIbsCalculator -> JSON BD
# ---------------------------------------------------------------------------


def process_nfe_batch(
    batch: list[NFeBatchItem],
    *,
    router: Optional[NeuroTaxRouter] = None,
    ncm_lookup: Optional[NcmLookupService] = None,
    calculator: Optional[CbsIbsCalculator] = None,
    model_path: Optional[str | Path] = None,
) -> list[FinalTaxDatabaseRecord]:
    """Executa o fluxo neuro-simbólico completo sobre um lote vindo do ``nfe_ingestion.py``.

    Fluxo por item:
    1. ``NcmLookupService`` (Simbólico): recupera descrição oficial da TIPI no SQLite (RAG local).
    2. ``NeuroTaxRouter`` (Neural): audita coerência semântica (``Z pertence a Y?``) com GBNF.
    3. ``CbsIbsCalculator`` (Simbólico): calcula CBS e IBS em ``decimal.Decimal`` exato.
    4. Consolidação em ``FinalTaxDatabaseRecord`` pronto para ``.to_db_json()``.
    """
    if not batch:
        return []

    owns_router = router is None
    owns_lookup = ncm_lookup is None
    active_lookup = ncm_lookup if ncm_lookup is not None else NcmLookupService()
    active_calc = calculator if calculator is not None else CbsIbsCalculator()
    active_router = (
        router if router is not None else NeuroTaxRouter(model_path=model_path)
    )

    try:
        results: list[FinalTaxDatabaseRecord] = []
        for record in batch:
            # Etapa 1 (Simbólico - RAG Pré-Inferência): busca descrição legal na TIPI
            tipi_desc = lookup_ncm_official_description(record.item.NCM, active_lookup)

            # Etapa 2 (Neural): auditoria semântica ancorada na descrição oficial da TIPI
            enriched = active_router.analyze_item(
                record,
                official_tipi_description=tipi_desc,
            )
            audit = enriched.semantic_audit

            # Etapa 3 (Simbólico - Motor Aritmético Decimal): cálculo CBS/IBS sobre vProd
            tax_calc = active_calc.calculate_from_slm_output(
                original_ncm=record.item.NCM,
                is_ncm_coherent=audit.is_ncm_coherent,
                corrected_ncm=audit.corrected_ncm,
                product_value=record.item.vProd,
            )

            # Etapa 4 (Saída consolidada para persistência em BD)
            results.append(
                assemble_final_db_record(
                    record,
                    tipi_official_description=tipi_desc,
                    clean_description=audit.clean_description,
                    is_ncm_coherent=audit.is_ncm_coherent,
                    corrected_ncm=audit.corrected_ncm,
                    reasoning=audit.reasoning,
                    calculation=tax_calc,
                )
            )
        return results
    finally:
        if owns_router:
            active_router.close()
        if owns_lookup:
            active_lookup.close()


# ---------------------------------------------------------------------------
# Benchmark de Latência e Consumo de RAM (psutil)
# ---------------------------------------------------------------------------


def _build_benchmark_xml() -> bytes:
    """Cria 1 XML de NF-e realista com 5 itens (3 NCMs coerentes + 2 incoerentes)."""
    sample_items = [
        # (cProd, xProd, NCM, CFOP, qCom, vProd)
        (
            "NTBK-001",
            "NTBK DELL LAT 5430 I7 16GB SSD512 W11P",
            "84713012",  # Coerente: máquinas automáticas portáteis (notebooks)
            "5102",
            "2.0000",
            "11400.00",
        ),
        (
            "BEB-002",
            "REFRIG COCA COLA PET 2L FD C/6 UN",
            "87083090",  # Incoerente: freios de veículos automotores (deveria ser 22021000)
            "5405",
            "10.0000",
            "480.00",
        ),
        (
            "CAF-003",
            "CAFE TORRADO E MOIDO TRADICIONAL PCT 500G",
            "09012100",  # Coerente: café torrado, não descafeinado
            "5102",
            "20.0000",
            "390.00",
        ),
        (
            "PER-004",
            "MOUSE OPTICO SEM FIO LOGITECH M170 USB",
            "19053100",  # Incoerente: bolachas e biscoitos (deveria ser 84716053)
            "5102",
            "5.0000",
            "425.00",
        ),
        (
            "PAP-005",
            "PAPEL SULFITE A4 75G/M2 RESMA 500 FLS",
            "48025610",  # Coerente: papel e cartão A4 não revestidos
            "5102",
            "15.0000",
            "435.00",
        ),
    ]

    det_xml = []
    for idx, (cprod, xprod, ncm, cfop, qcom, vprod) in enumerate(sample_items, start=1):
        det_xml.append(
            f'<det nItem="{idx}"><prod>'
            f"<cProd>{cprod}</cProd>"
            f"<xProd>{xprod}</xProd>"
            f"<NCM>{ncm}</NCM>"
            f"<CFOP>{cfop}</CFOP>"
            f"<qCom>{qcom}</qCom>"
            f"<vProd>{vprod}</vProd>"
            f"</prod></det>"
        )

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<nfeProc xmlns="http://www.portalfiscal.inf.br/nfe" versao="4.00">'
        "<NFe>"
        '<infNFe Id="NFe35261112345678000199550010000000421000000429" versao="4.00">'
        "<ide>"
        "<cUF>35</cUF>"
        "<natOp>VENDA DE MERCADORIA</natOp>"
        "<mod>55</mod><serie>1</serie><nNF>42</nNF>"
        "<dhEmi>2026-11-30T14:15:00-03:00</dhEmi><tpNF>1</tpNF>"
        "</ide>"
        "<emit><CNPJ>12345678000199</CNPJ><enderEmit><UF>SP</UF></enderEmit></emit>"
        "<dest><CNPJ>98765432000188</CNPJ><enderDest><UF>SP</UF></enderDest></dest>"
        f'{"".join(det_xml)}'
        "</infNFe>"
        "</NFe>"
        "</nfeProc>"
    )
    return xml.encode("utf-8")


def _rss_gb(process: psutil.Process) -> float:
    return process.memory_info().rss / (1024**3)


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    proc = psutil.Process(os.getpid())
    ram_baseline_gb = _rss_gb(proc)

    print("=" * 92)
    print("F3-Tax | Benchmark CPU-First (llama-cpp-python + Qwen2.5-3B-Instruct-Q4_K_M + GBNF)")
    print(
        f"Hardware: {os.cpu_count()} threads lógicas | "
        f"{psutil.cpu_count(logical=False)} núcleos físicos | "
        f"RAM total do sistema: {psutil.virtual_memory().total / (1024**3):.2f} GB"
    )
    print(f"RAM inicial do processo Python: {ram_baseline_gb * 1024:.1f} MB")
    print("=" * 92)

    with tempfile.TemporaryDirectory(prefix="f3tax_router_bench_") as tmp_dir:
        xml_file = Path(tmp_dir) / "nfe_benchmark_5_itens.xml"
        xml_file.write_bytes(_build_benchmark_xml())

        # 1) Ingestão via nfe_ingestion.py (lote de 5 itens)
        batches = list(batch_nfe_items(tmp_dir, batch_size=5, on_error="raise"))
        assert len(batches) == 1 and len(batches[0]) == 5
        sample_batch = batches[0]

        # 2) Carrega motor simbólico (SQLite TIPI + Decimal CBS/IBS) e modelo GGUF
        t_load = time.perf_counter()
        with (
            NcmLookupService(":memory:") as ncm_lookup,
            NeuroTaxRouter(n_ctx=DEFAULT_N_CTX) as router,
        ):
            calculator = CbsIbsCalculator()
            load_elapsed = time.perf_counter() - t_load
            ram_after_load_gb = _rss_gb(proc)
            print(
                f"Modelo carregado em {load_elapsed:.2f}s | "
                f"n_threads={router.n_threads} | n_ctx={router.n_ctx} | "
                f"NCMs TIPI={ncm_lookup.count()} | "
                f"RAM pós-carga: {ram_after_load_gb:.3f} GB"
            )
            print("-" * 92)

            # 3) Executa pipeline completo: XML -> nfe_ingestion -> NcmLookup -> neuro_router -> CbsIbs -> JSON BD
            peak_ram_gb = ram_after_load_gb
            final_records: list[FinalTaxDatabaseRecord] = []
            latencies_s: list[float] = []

            for idx, item_record in enumerate(sample_batch, start=1):
                t_item = time.perf_counter()
                db_record = process_nfe_batch(
                    [item_record],
                    router=router,
                    ncm_lookup=ncm_lookup,
                    calculator=calculator,
                )[0]
                item_elapsed_s = time.perf_counter() - t_item
                latencies_s.append(item_elapsed_s)
                final_records.append(db_record)

                current_ram_gb = _rss_gb(proc)
                peak_ram_gb = max(peak_ram_gb, current_ram_gb)

                print(
                    f"[{idx}/5] {db_record.cProd} | NCM orig={db_record.original_ncm} -> "
                    f"validado={db_record.validated_ncm} | "
                    f"Latência={item_elapsed_s:.2f}s ({item_elapsed_s * 1000:.0f} ms) | "
                    f"RAM={current_ram_gb:.3f} GB"
                )
                print(f"       TIPI (RAG)     : {db_record.tipi_official_description}")
                print(f"       xProd original : {db_record.original_description}")
                print(f"       clean_desc     : {db_record.clean_description}")
                print(
                    f"       coerente?      : {db_record.is_ncm_coherent} | "
                    f"reasoning={db_record.reasoning}"
                )
                print(
                    f"       IVA Dual (R$)  : base={db_record.base_value} | "
                    f"CBS={db_record.cbs_amount} | IBS={db_record.ibs_amount} | "
                    f"total_c_tributos={db_record.total_with_taxes}"
                )

            avg_latency_s = sum(latencies_s) / len(latencies_s)
            total_latency_s = sum(latencies_s)

            print("=" * 92)
            print("Exemplo de JSON Final do BD (item 1):")
            print(final_records[0].to_db_json())
            print("=" * 92)
            print(
                f"Resumo: {len(final_records)} itens em {total_latency_s:.2f}s "
                f"(média: {avg_latency_s:.2f}s/item | {60.0 / avg_latency_s:.1f} itens/min)"
            )
            print(
                f"Consumo de RAM (RSS): base={ram_baseline_gb:.3f} GB | "
                f"pós-carga={ram_after_load_gb:.3f} GB | pico={peak_ram_gb:.3f} GB "
                f"(limite alvo: 3.500 GB)"
            )
            assert peak_ram_gb < 3.5, (
                f"Consumo de RAM ({peak_ram_gb:.3f} GB) ultrapassou o teto de 3.5 GB!"
            )
            print("OK: Pipeline completo validado e RAM total mantida abaixo de 3.5 GB!")
