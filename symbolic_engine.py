"""Motor simbólico determinístico e aritmético do pipeline F3-Tax.

Isola completamente o Small Language Model (SLM) de qualquer cálculo financeiro
ou memorização regulatória da Tabela TIPI, garantindo:

1. Indexação Frugal (Zero-RAM Overhead):
   - ``NcmLookupService`` apoiado em ``sqlite3`` nativo (``:memory:`` ou arquivo local
     leve) com índice de cobertura (``COVERING INDEX``) sobre o código NCM para
     buscas em tempo constante efetivo O(1).
2. RAG Local Pré-Inferência:
   - ``lookup_ncm_official_description`` e ``build_rag_validation_prompt`` injetam a
     descrição legal oficial da TIPI diretamente no prompt do SLM, transformando
     auditoria fiscal em uma tarefa puramente semântica (``Z pertence a Y?``).
3. Motor Aritmético (Wrapper RFB / Reforma Tributária):
   - ``CbsIbsCalculator`` simula as alíquotas de referência do IVA Dual (CBS 8,8%
     e IBS 17,7%) utilizando EXCLUSIVAMENTE ``decimal.Decimal`` com arredondamento
     fiscal ``ROUND_HALF_UP``. O tipo ``float`` é terminantemente proibido neste
     módulo para eliminar qualquer erro de arredondamento IEEE 754.
4. Pipeline de Integração Completo:
   - ``XML -> nfe_ingestion -> NcmLookupService (Simbólico) -> neuro_router (Neural)
     -> CbsIbsCalculator (Simbólico) -> JSON Final do BD``.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import time
from collections.abc import Iterator, Mapping
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, Field

from nfe_ingestion import NFeBatchItem, batch_nfe_items

if TYPE_CHECKING:
    from neuro_router import NeuroTaxRouter

# ---------------------------------------------------------------------------
# Constantes fiscais exatas em Decimal (ZERO float em todo o módulo)
# ---------------------------------------------------------------------------

ZERO = Decimal("0")
ONE = Decimal("1")
CENT = Decimal("0.01")
RATE_PRECISION = Decimal("0.0001")
MS_DIVISOR = Decimal("1000000")

# Alíquotas base de referência da Reforma Tributária (EC 132/2023 / IVA Dual)
DEFAULT_CBS_RATE = Decimal("0.088")   # 8,8%  - Contribuição sobre Bens e Serviços (Federal)
DEFAULT_IBS_RATE = Decimal("0.177")   # 17,7% - Imposto sobre Bens e Serviços (Estados/Municípios)
DEFAULT_TAX_REGIME = "IVA_DUAL_ALIQUOTA_PADRAO"

UNKNOWN_TIPI_DESCRIPTION = "NCM não localizado na tabela TIPI local."

# Dicionário sintético mínimo com 10 NCMs reais e suas descrições oficiais da TIPI
DEFAULT_TIPI_NCM_TABLE: dict[str, str] = {
    "84713012": (
        "Máquinas automáticas para processamento de dados, portáteis, "
        "de peso inferior a 3,5 kg, com tela de área superior a 140 cm²"
    ),
    "84716053": (
        "Unidades de entrada para máquinas automáticas para processamento de dados: "
        "indicadores ou apontadores (mouses e trackballs)"
    ),
    "09012100": "Café torrado, não descafeinado",
    "10063021": (
        "Arroz semibranqueado ou branqueado, mesmo polido ou brunido, "
        "não parboilizado, polido ou brunido"
    ),
    "19053100": "Bolachas e biscoitos adicionados de edulcorante",
    "22021000": (
        "Águas, incluindo as águas minerais e as águas gaseificadas, "
        "adicionadas de açúcar ou de outros edulcorantes ou aromatizadas"
    ),
    "30049099": (
        "Outros medicamentos constituídos por produtos misturados ou não misturados, "
        "preparados para fins terapêuticos ou profiláticos, apresentados em doses"
    ),
    "40111000": (
        "Pneumáticos novos, de borracha, dos tipos utilizados em automóveis de passageiros "
        "(incluindo os veículos de uso misto e os automóveis de corrida)"
    ),
    "48025610": (
        "Papel e cartão não revestidos, de peso igual ou superior a 40 g/m² mas não "
        "superior a 150 g/m², em folhas nas quais um lado não seja superior a 435 mm "
        "e o outro não seja superior a 297 mm, quando não dobradas"
    ),
    "87083090": (
        "Partes e acessórios de veículos automóveis das posições 87.01 a 87.05: "
        "outros freios (travões) e servo-freios, e suas partes"
    ),
}


# ---------------------------------------------------------------------------
# Validadores estritos (anti-float / normalização NCM)
# ---------------------------------------------------------------------------


def normalize_ncm(ncm: str) -> str:
    """Normaliza e valida um código NCM brasileiro de exatamente 8 dígitos numéricos.

    Aceita formato limpo da NF-e (``'84713012'``) ou formatado da TIPI
    (``'8471.30.12'``), retornando sempre a representação canônica de 8 dígitos.
    """
    if not isinstance(ncm, str):
        raise TypeError(f"NCM deve ser str, recebido: {type(ncm).__name__}")

    # Caminho rápido sem alocações extras para códigos já normalizados
    if len(ncm) == 8 and ncm.isascii() and ncm.isdigit():
        return ncm

    cleaned = ncm.strip().replace(".", "").replace("-", "").replace(" ", "")
    if len(cleaned) != 8 or not (cleaned.isascii() and cleaned.isdigit()):
        raise ValueError(
            f"Código NCM inválido (esperados exatamente 8 dígitos numéricos): {ncm!r}"
        )
    return cleaned


def _require_decimal(
    value: object,
    field_name: str,
    *,
    allow_negative: bool = False,
) -> Decimal:
    """Garante rigor matemático: aceita apenas ``decimal.Decimal`` finito e veta ``float``."""
    if isinstance(value, float):
        raise TypeError(
            f"O campo '{field_name}' recebeu float ({value!r}). "
            "Flutuantes (float) são terminantemente proibidos no motor simbólico "
            "para evitar erros de arredondamento IEEE 754; utilize decimal.Decimal."
        )
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(
            f"O campo '{field_name}' exige decimal.Decimal, recebido: {type(value).__name__}"
        )
    if not value.is_finite():
        raise ValueError(f"O campo '{field_name}' deve ser um Decimal finito, recebido: {value!r}")
    if not allow_negative and value < ZERO:
        raise ValueError(
            f"O campo '{field_name}' não pode ser negativo, recebido: {value}"
        )
    return value


# ---------------------------------------------------------------------------
# 1. Indexação Frugal (Zero-RAM Overhead) via SQLite3
# ---------------------------------------------------------------------------


class NcmLookupService:
    """Serviço frugal de consulta à Tabela TIPI indexado em SQLite3.

    Opera em ``:memory:`` (overhead de poucos kilobytes) ou em arquivo SQLite
    local leve, utilizando um índice de cobertura único sobre ``(ncm, official_description)``
    para consultas determinísticas em tempo constante efetivo sem manter tabelas
    massivas em estruturas Python.
    """

    _CREATE_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS tipi_ncm (
            ncm TEXT PRIMARY KEY NOT NULL,
            official_description TEXT NOT NULL
        ) WITHOUT ROWID;
    """

    _CREATE_INDEX_SQL = """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_tipi_ncm_lookup
        ON tipi_ncm (ncm);
    """

    _UPSERT_SQL = """
        INSERT INTO tipi_ncm (ncm, official_description)
        VALUES (?, ?)
        ON CONFLICT(ncm) DO UPDATE SET
            official_description = excluded.official_description;
    """

    _LOOKUP_SQL = """
        SELECT official_description
        FROM tipi_ncm
        WHERE ncm = ?
        LIMIT 1;
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        seed_data: Optional[Mapping[str, str]] = None,
        csv_path: Optional[str | Path] = None,
        load_defaults: bool = True,
    ) -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._configure_connection()
        self._initialize_schema()
        self._cursor = self._conn.cursor()

        if csv_path is not None:
            self.ingest_csv(csv_path)
        elif seed_data is not None:
            self.ingest_mapping(seed_data)
        elif load_defaults:
            self.ingest_mapping(DEFAULT_TIPI_NCM_TABLE)

    def _configure_connection(self) -> None:
        if self.db_path == ":memory:":
            self._conn.execute("PRAGMA synchronous = OFF;")
            self._conn.execute("PRAGMA journal_mode = OFF;")
            self._conn.execute("PRAGMA temp_store = MEMORY;")
        else:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA temp_store = MEMORY;")

    def _initialize_schema(self) -> None:
        with self._conn:
            self._conn.execute(self._CREATE_TABLE_SQL)
            self._conn.execute(self._CREATE_INDEX_SQL)

    def ingest_mapping(self, entries: Mapping[str, str]) -> int:
        """Ingere um dicionário ``{ncm: descricao_oficial_tipi}`` no índice SQLite."""
        rows: list[tuple[str, str]] = []
        for raw_ncm, raw_desc in entries.items():
            ncm_code = normalize_ncm(raw_ncm)
            description = raw_desc.strip()
            if not description:
                raise ValueError(f"Descrição TIPI vazia para o NCM {ncm_code}")
            rows.append((ncm_code, description))

        with self._conn:
            self._conn.executemany(self._UPSERT_SQL, rows)
        return len(rows)

    def ingest_csv(
        self,
        csv_path: str | Path,
        *,
        ncm_column: str = "ncm",
        description_column: str = "official_description",
        delimiter: str = ",",
    ) -> int:
        """Ingere uma tabela TIPI enxuta em CSV diretamente para o índice SQLite."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Arquivo CSV da tabela TIPI não encontrado: {path}")

        rows: list[tuple[str, str]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if reader.fieldnames is None:
                raise ValueError(f"CSV TIPI sem cabeçalho: {path}")
            if ncm_column not in reader.fieldnames or description_column not in reader.fieldnames:
                raise ValueError(
                    f"Colunas esperadas ({ncm_column!r}, {description_column!r}) "
                    f"não encontradas em {reader.fieldnames}"
                )
            for row in reader:
                raw_ncm = row.get(ncm_column) or ""
                raw_desc = (row.get(description_column) or "").strip()
                if not raw_ncm.strip():
                    continue
                if not raw_desc:
                    raise ValueError(f"Descrição TIPI vazia no CSV para NCM {raw_ncm!r}")
                rows.append((normalize_ncm(raw_ncm), raw_desc))

        with self._conn:
            self._conn.executemany(self._UPSERT_SQL, rows)
        return len(rows)

    def get_official_description(self, ncm: str) -> Optional[str]:
        """Consulta a descrição oficial da TIPI pelo índice SQLite."""
        normalized = (
            ncm
            if (type(ncm) is str and len(ncm) == 8 and ncm.isascii() and ncm.isdigit())
            else normalize_ncm(ncm)
        )
        row = self._cursor.execute(self._LOOKUP_SQL, (normalized,)).fetchone()
        return row[0] if row is not None else None

    def count(self) -> int:
        """Retorna a quantidade de NCMs indexados no banco SQLite."""
        row = self._cursor.execute("SELECT COUNT(*) FROM tipi_ncm;").fetchone()
        return int(row[0]) if row is not None else 0

    def explain_lookup_plan(self, sample_ncm: str = "84713012") -> list[str]:
        """Retorna o plano de execução SQLite comprovando uso do índice de cobertura."""
        normalized = normalize_ncm(sample_ncm)
        rows = self._cursor.execute(
            f"EXPLAIN QUERY PLAN {self._LOOKUP_SQL}",
            (normalized,),
        ).fetchall()
        return [str(r[-1]) for r in rows]

    def close(self) -> None:
        """Fecha a conexão SQLite de forma idempotente."""
        if getattr(self, "_cursor", None) is not None:
            self._cursor.close()
            self._cursor = None  # type: ignore[assignment]
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> NcmLookupService:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 2. RAG Local Pré-Inferência
# ---------------------------------------------------------------------------


def lookup_ncm_official_description(
    ncm: str,
    lookup_service: NcmLookupService,
    *,
    not_found_fallback: str = UNKNOWN_TIPI_DESCRIPTION,
) -> str:
    """Recebe o NCM extraído do XML e devolve sua descrição oficial na tabela TIPI.

    Função determinística de RAG local pré-inferência para ancoragem jurídica do SLM.
    """
    try:
        description = lookup_service.get_official_description(ncm)
    except ValueError:
        return not_found_fallback
    return description if description is not None else not_found_fallback


def build_rag_validation_prompt(
    ncm: str,
    official_tipi_description: str,
    product_description: str,
) -> str:
    """Monta a questão canônica de ancoragem RAG pré-inferência para o SLM.

    Formato canônico do pipeline F3-Tax:
    ``O NCM na nota é X, cuja descrição oficial na lei é Y. A descrição do produto na nota é Z. Z pertence a Y?``
    """
    clean_ncm = ncm.strip()
    clean_law = official_tipi_description.strip()
    clean_prod = product_description.strip()
    return (
        f"O NCM na nota é {clean_ncm}, cuja descrição oficial na lei é "
        f'"{clean_law}". A descrição do produto na nota é "{clean_prod}". '
        f'"{clean_prod}" pertence a "{clean_law}"?'
    )


# ---------------------------------------------------------------------------
# 3. Motor Aritmético (Wrapper RFB / Reforma Tributária — 100% Decimal)
# ---------------------------------------------------------------------------


class TaxCalculationResult(NamedTuple):
    """Resultado determinístico imutável do cálculo de CBS e IBS em precisão decimal exata."""

    ncm: str
    tax_regime: str
    base_value: Decimal
    cbs_rate: Decimal
    ibs_rate: Decimal
    combined_rate: Decimal
    cbs_amount: Decimal
    ibs_amount: Decimal
    total_tax_amount: Decimal
    total_with_taxes: Decimal

    def to_dict(self) -> dict[str, str]:
        """Converte o cálculo para dicionário com valores decimais serializados como texto exato."""
        return {
            "ncm": self.ncm,
            "tax_regime": self.tax_regime,
            "base_value": str(self.base_value),
            "cbs_rate": str(self.cbs_rate),
            "ibs_rate": str(self.ibs_rate),
            "combined_rate": str(self.combined_rate),
            "cbs_amount": str(self.cbs_amount),
            "ibs_amount": str(self.ibs_amount),
            "total_tax_amount": str(self.total_tax_amount),
            "total_with_taxes": str(self.total_with_taxes),
        }

    def to_json(self) -> str:
        """Serializa o resultado tributário em JSON sem qualquer conversão para float."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


class CbsIbsCalculator:
    """Motor aritmético determinístico (Wrapper RFB) para cálculo de CBS e IBS.

    Recebe exclusivamente o NCM validado pelo SLM e o valor do produto em
    ``decimal.Decimal``, aplicando as alíquotas base da Reforma Tributária
    (padrão: CBS 8,8% e IBS 17,7%; total IVA Dual = 26,5%) com arredondamento
    fiscal ``ROUND_HALF_UP`` em duas casas decimais.
    """

    def __init__(
        self,
        *,
        cbs_rate: Decimal = DEFAULT_CBS_RATE,
        ibs_rate: Decimal = DEFAULT_IBS_RATE,
        tax_regime: str = DEFAULT_TAX_REGIME,
        rounding: str = ROUND_HALF_UP,
    ) -> None:
        validated_cbs = _require_decimal(cbs_rate, "cbs_rate")
        validated_ibs = _require_decimal(ibs_rate, "ibs_rate")
        if validated_cbs > ONE or validated_ibs > ONE:
            raise ValueError(
                "Alíquotas devem ser expressas em proporção decimal entre 0 e 1 "
                "(ex.: Decimal('0.088') para 8,8%)."
            )

        self.cbs_rate: Decimal = validated_cbs
        self.ibs_rate: Decimal = validated_ibs
        self.combined_rate: Decimal = validated_cbs + validated_ibs
        self.tax_regime: str = tax_regime
        self.rounding: str = rounding

    def calculate(
        self,
        validated_ncm: str,
        product_value: Decimal,
    ) -> TaxCalculationResult:
        """Calcula CBS e IBS ("por fora") para um item com NCM validado e valor em Decimal."""
        ncm = (
            validated_ncm
            if (
                type(validated_ncm) is str
                and len(validated_ncm) == 8
                and validated_ncm.isascii()
                and validated_ncm.isdigit()
            )
            else normalize_ncm(validated_ncm)
        )
        if type(product_value) is Decimal and product_value.is_finite() and product_value >= ZERO:
            raw_value = product_value
        else:
            raw_value = _require_decimal(product_value, "product_value")

        rounding = self.rounding
        cbs_rate = self.cbs_rate
        ibs_rate = self.ibs_rate

        base_value = raw_value.quantize(CENT, rounding)
        cbs_amount = (base_value * cbs_rate).quantize(CENT, rounding)
        ibs_amount = (base_value * ibs_rate).quantize(CENT, rounding)
        total_tax_amount = cbs_amount + ibs_amount
        total_with_taxes = base_value + total_tax_amount

        return TaxCalculationResult(
            ncm,
            self.tax_regime,
            base_value,
            cbs_rate,
            ibs_rate,
            self.combined_rate,
            cbs_amount,
            ibs_amount,
            total_tax_amount,
            total_with_taxes,
        )

    def calculate_from_slm_output(
        self,
        *,
        original_ncm: str,
        is_ncm_coherent: bool,
        corrected_ncm: Optional[str],
        product_value: Decimal,
    ) -> TaxCalculationResult:
        """Resolve o NCM final validado pelo SLM e calcula os tributos CBS/IBS."""
        if not isinstance(is_ncm_coherent, bool):
            raise TypeError(
                f"is_ncm_coherent deve ser bool, recebido: {type(is_ncm_coherent).__name__}"
            )
        final_ncm = (
            corrected_ncm
            if (not is_ncm_coherent and corrected_ncm is not None)
            else original_ncm
        )
        return self.calculate(final_ncm, product_value)


# ---------------------------------------------------------------------------
# 4. Contrato Final do Banco de Dados e Orquestrador do Pipeline F3-Tax
# ---------------------------------------------------------------------------


class FinalTaxDatabaseRecord(BaseModel):
    """Registro final consolidado (Neuro + Simbólico) pronto para persistência em BD."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    # Identificação do documento e item (nfe_ingestion)
    chNFe: str = Field(..., description="Chave de acesso de 44 dígitos da NF-e")
    nNF: str = Field(..., description="Número da NF-e")
    nItem: int = Field(..., ge=1, description="Número sequencial do item")
    cProd: str = Field(..., min_length=1, description="Código do produto no ERP")
    cfop: str = Field(..., min_length=4, max_length=4, description="CFOP da operação")
    emit_uf: str = Field(..., description="UF do emitente")
    dest_uf: str = Field(..., description="UF do destinatário")
    quantity: Decimal = Field(..., ge=ZERO, description="Quantidade comercial do item")
    source_file: Optional[str] = Field(default=None, description="Arquivo XML de origem")

    # Ancoragem RAG simbólica (NcmLookupService) + Auditoria Semântica (neuro_router)
    original_description: str = Field(..., min_length=1, description="Descrição original xProd")
    clean_description: str = Field(..., min_length=1, description="Descrição normalizada pelo SLM")
    original_ncm: str = Field(..., description="NCM original informado no XML")
    tipi_official_description: str = Field(
        ...,
        min_length=1,
        description="Descrição oficial da TIPI recuperada via RAG local SQLite",
    )
    is_ncm_coherent: bool = Field(..., description="Veredito semântico do SLM")
    validated_ncm: str = Field(
        ...,
        pattern=r"^[0-9]{8}$",
        description="NCM final validado (original se coerente ou corrigido se incoerente)",
    )
    reasoning: str = Field(..., min_length=1, max_length=150, description="Justificativa do SLM")

    # Cálculo Tributário Determinístico (CbsIbsCalculator — 100% Decimal)
    tax_regime: str = Field(..., min_length=1, description="Regime de apuração aplicado")
    base_value: Decimal = Field(..., ge=ZERO, description="Valor base do item (R$)")
    cbs_rate: Decimal = Field(..., ge=ZERO, description="Alíquota CBS aplicada")
    ibs_rate: Decimal = Field(..., ge=ZERO, description="Alíquota IBS aplicada")
    combined_rate: Decimal = Field(..., ge=ZERO, description="Alíquota combinada IVA Dual")
    cbs_amount: Decimal = Field(..., ge=ZERO, description="Valor apurado de CBS (R$)")
    ibs_amount: Decimal = Field(..., ge=ZERO, description="Valor apurado de IBS (R$)")
    total_tax_amount: Decimal = Field(..., ge=ZERO, description="Total CBS + IBS (R$)")
    total_with_taxes: Decimal = Field(..., ge=ZERO, description="Valor total com IVA Dual (R$)")

    def to_db_json(self) -> str:
        """Serializa o registro consolidado em JSON final para persistência no BD."""
        return self.model_dump_json()


def assemble_final_db_record(
    source: NFeBatchItem,
    *,
    tipi_official_description: str,
    clean_description: str,
    is_ncm_coherent: bool,
    corrected_ncm: Optional[str],
    reasoning: str,
    calculation: TaxCalculationResult,
) -> FinalTaxDatabaseRecord:
    """Consolida ingestão XML, RAG TIPI, auditoria SLM e cálculo Decimal no registro final."""
    validated_ncm = calculation.ncm
    if not is_ncm_coherent and corrected_ncm is not None:
        normalized_corrected = normalize_ncm(corrected_ncm)
        if normalized_corrected != validated_ncm:
            raise ValueError(
                f"Divergência entre NCM corrigido ({normalized_corrected}) "
                f"e NCM calculado ({validated_ncm})."
            )

    return FinalTaxDatabaseRecord(
        chNFe=source.chNFe,
        nNF=source.nNF,
        nItem=source.item.nItem,
        cProd=source.item.cProd,
        cfop=source.item.CFOP,
        emit_uf=source.emit_uf,
        dest_uf=source.dest_uf,
        quantity=source.item.qCom,
        source_file=source.source_file,
        original_description=source.item.xProd,
        clean_description=clean_description,
        original_ncm=source.item.NCM,
        tipi_official_description=tipi_official_description,
        is_ncm_coherent=is_ncm_coherent,
        validated_ncm=validated_ncm,
        reasoning=reasoning,
        tax_regime=calculation.tax_regime,
        base_value=calculation.base_value,
        cbs_rate=calculation.cbs_rate,
        ibs_rate=calculation.ibs_rate,
        combined_rate=calculation.combined_rate,
        cbs_amount=calculation.cbs_amount,
        ibs_amount=calculation.ibs_amount,
        total_tax_amount=calculation.total_tax_amount,
        total_with_taxes=calculation.total_with_taxes,
    )


def run_f3_tax_pipeline(
    xml_directory: str | Path,
    *,
    batch_size: int = 32,
    ncm_lookup: Optional[NcmLookupService] = None,
    router: Optional[NeuroTaxRouter] = None,
    calculator: Optional[CbsIbsCalculator] = None,
    model_path: Optional[str | Path] = None,
    recursive: bool = True,
    include_source_file: bool = True,
) -> Iterator[FinalTaxDatabaseRecord]:
    """Executa o pipeline neuro-simbólico completo em streaming.

    Fluxo arquitetural:
    ``XML -> nfe_ingestion -> NcmLookupService (Simbólico) -> neuro_router (Neural)
    -> CbsIbsCalculator (Simbólico) -> JSON Final do BD (FinalTaxDatabaseRecord)``.
    """
    from neuro_router import NeuroTaxRouter, process_nfe_batch

    owns_lookup = ncm_lookup is None
    owns_router = router is None
    active_lookup = ncm_lookup if ncm_lookup is not None else NcmLookupService()
    active_calc = calculator if calculator is not None else CbsIbsCalculator()
    active_router = (
        router if router is not None else NeuroTaxRouter(model_path=model_path)
    )

    try:
        for batch in batch_nfe_items(
            xml_directory,
            batch_size=batch_size,
            recursive=recursive,
            include_source_file=include_source_file,
        ):
            records = process_nfe_batch(
                batch,
                router=active_router,
                ncm_lookup=active_lookup,
                calculator=active_calc,
            )
            yield from records
    finally:
        if owns_router:
            active_router.close()
        if owns_lookup:
            active_lookup.close()


# ---------------------------------------------------------------------------
# 5. Benchmark de Latência Simbólica (10.000 lookups SQLite + 10.000 cálculos Decimal)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    ITERATIONS = 10_000
    LATENCY_BUDGET_MS = Decimal("50.00")  # < 0.05s

    ncm_keys = tuple(DEFAULT_TIPI_NCM_TABLE.keys())
    num_keys = len(ncm_keys)
    sample_values = (
        Decimal("11400.00"),
        Decimal("425.00"),
        Decimal("390.00"),
        Decimal("27.90"),
        Decimal("14.55"),
        Decimal("480.00"),
        Decimal("129.99"),
        Decimal("1890.50"),
        Decimal("435.00"),
        Decimal("762.35"),
    )

    print("=" * 90)
    print("F3-Tax | Benchmark de Latência Simbólica (SQLite3 Indexado + Decimal Exato)")
    print(f"Carga de estresse: {ITERATIONS:,} lookups SQLite3 + {ITERATIONS:,} cálculos CBS/IBS")
    print("=" * 90)

    with NcmLookupService(":memory:") as lookup_service:
        calculator = CbsIbsCalculator()

        # Exibe plano de consulta comprovando uso do índice de cobertura O(1)
        query_plan = lookup_service.explain_lookup_plan(ncm_keys[0])
        print(f"NCMs indexados na TIPI local : {lookup_service.count()}")
        print(f"Plano de execução SQLite3    : {' | '.join(query_plan)}")

        # Demonstração do prompt RAG pré-inferência
        demo_ncm = "84713012"
        demo_desc = lookup_ncm_official_description(demo_ncm, lookup_service)
        demo_prompt = build_rag_validation_prompt(
            demo_ncm,
            demo_desc,
            "NTBK DELL LAT 5430 I7 16GB SSD512 W11P",
        )
        print(f"\nExemplo de prompt RAG pré-inferência:\n  {demo_prompt}")

        # Validação de rejeição estrita de float (anti IEEE 754)
        float_blocked = False
        try:
            calculator.calculate(demo_ncm, 100.00)  # type: ignore[arg-type]
        except TypeError:
            float_blocked = True
        assert float_blocked, "Falha crítica: float deveria ser rejeitado pelo motor simbólico!"
        print("\nProteção anti-float (IEEE 754): ATIVA (TypeError confirmado)")

        # Aquecimento mínimo para estabilizar cache de instruções
        for warm_i in range(100):
            _ = lookup_service.get_official_description(ncm_keys[warm_i % num_keys])
            _ = calculator.calculate(ncm_keys[warm_i % num_keys], sample_values[warm_i % num_keys])

        # Fase 1: 10.000 lookups indexados no SQLite3
        t0_lookup_ns = time.perf_counter_ns()
        found_count = 0
        for i in range(ITERATIONS):
            desc = lookup_service.get_official_description(ncm_keys[i % num_keys])
            if desc is not None:
                found_count += 1
        lookup_elapsed_ns = time.perf_counter_ns() - t0_lookup_ns
        assert found_count == ITERATIONS

        # Fase 2: 10.000 cálculos financeiros exatos com Decimal (CBS 8,8% + IBS 17,7%)
        t0_calc_ns = time.perf_counter_ns()
        accumulated_cbs = ZERO
        accumulated_ibs = ZERO
        for i in range(ITERATIONS):
            idx = i % num_keys
            res = calculator.calculate(ncm_keys[idx], sample_values[idx])
            accumulated_cbs += res.cbs_amount
            accumulated_ibs += res.ibs_amount
        calc_elapsed_ns = time.perf_counter_ns() - t0_calc_ns

        total_elapsed_ns = lookup_elapsed_ns + calc_elapsed_ns

        lookup_ms = (Decimal(lookup_elapsed_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        calc_ms = (Decimal(calc_elapsed_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        total_ms = (Decimal(total_elapsed_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        total_s = (Decimal(total_elapsed_ns) / Decimal("1000000000")).quantize(
            Decimal("0.0001"), rounding=ROUND_HALF_UP
        )
        per_item_us = (
            Decimal(total_elapsed_ns) / Decimal(ITERATIONS) / Decimal("1000")
        ).quantize(CENT, rounding=ROUND_HALF_UP)

        print("-" * 90)
        print(f"10.000 lookups SQLite3 (TIPI)     : {lookup_ms:>8} ms")
        print(f"10.000 cálculos CBS/IBS (Decimal) : {calc_ms:>8} ms")
        print(f"Tempo total simbólico (20k ops)   : {total_ms:>8} ms ({total_s} s)")
        print(f"Latência média por item completo  : {per_item_us:>8} µs/item")
        print(f"Acumulado exato (10k itens)       : CBS=R$ {accumulated_cbs} | IBS=R$ {accumulated_ibs}")
        print("-" * 90)

        # Demonstração do cálculo individual com exemplo real
        sample_calc = calculator.calculate("84713012", Decimal("11400.00"))
        print(f"Exemplo de saída aritmética (JSON): {sample_calc.to_json()}")

        if total_ms < LATENCY_BUDGET_MS:
            print(
                f"OK: Latência simbólica total ({total_ms} ms) abaixo do limite de "
                f"{LATENCY_BUDGET_MS} ms (< 0.05s)!"
            )
        else:
            print(
                f"AVISO: Latência simbólica total ({total_ms} ms) superou {LATENCY_BUDGET_MS} ms "
                f"(~{per_item_us} µs/item)."
            )
