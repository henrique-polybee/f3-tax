"""Motor simbólico determinístico, RAG local TIPI v2026 e camada aritmética ilustrativa do F3-Tax.

Isola completamente o Small Language Model (SLM) de cálculos financeiros e reduz a
dependência de memorização paramétrica da Tabela TIPI, garantindo:

1. Indexação Frugal com Baixo Overhead de Memória (``tipi_official_v2026.sqlite``):
   - ``NcmLookupService`` apoiado em ``sqlite3`` nativo com tabela ``tipi_ncm``
     (``WITHOUT ROWID`` + metadados de vigência: ``vigencia_inicio``, ``vigencia_fim``,
     ``ato_legal``, ``tipi_version``, ``is_active``) e índice de cobertura único sobre
     o código NCM para consultas exatas em tempo constante efetivo O(1).
   - Fallback lexical via **SQLite FTS5 (BM25)** (``tipi_ncm_fts``) para recuperar
     candidatos de NCM a partir da descrição comercial (``xProd``) sempre que o NCM
     declarado na nota não existir na TIPI (ou para ancorar sugestões de correção).
2. RAG Local Pré-Inferência:
   - ``lookup_ncm_with_fallback`` e ``build_rag_validation_prompt`` injetam a descrição
     legal oficial da TIPI (com metadados de vigência) e candidatos FTS5/BM25 no prompt
     do SLM, reduzindo dependência de recuperação paramétrica.
3. Camada Aritmética Complementar Ilustrativa (100% ``decimal.Decimal``):
   - **AVISO REGULATÓRIO EXPLÍCITO (EC 132/2023 e LC 214/2025):** ``CbsIbsCalculator``
     é uma camada complementar de auditoria e simulação aritmética de cenários. Ele
     **NÃO substitui** a **Calculadora de Tributos oficial open-source da Receita Federal
     do Brasil (RFB)**, responsável pela apuração legal definitiva do IVA Dual (CBS/IBS),
     regras de ``cClassTrib``, regimes diferenciados (Cesta Básica 0%, reduções de 60%/30%),
     Imposto Seletivo (IS) e cronograma de transição (2026–2033).
   - As alíquotas de referência (ex.: 8,8% CBS e 17,7% IBS) NÃO são codificadas como leis
     universais imutáveis; são recebidas explicitamente como parâmetros configuráveis de
     um objeto ilustrativo ``TaxSimulationProfile``.
   - O tipo ``float`` é terminantemente proibido neste módulo (``TypeError`` imediato)
     para eliminar erros de arredondamento IEEE 754.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
import time
import unicodedata
from collections.abc import Iterator, Mapping
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Suporte a execução direta (python src/symbolic_engine.py) e importação como pacote (src.*)
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nfe_ingestion import NFeBatchItem, batch_nfe_items  # noqa: E402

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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TIPI_DB_PATH = REPO_ROOT / "data" / "tipi_official_v2026.sqlite"

DEFAULT_TIPI_VERSION = "TIPI_2026.1"
DEFAULT_VIGENCIA_INICIO = "2026-01-01"
DEFAULT_ATO_LEGAL = (
    "Decreto nº 11.158/2022 e atualizações GECEX/RFB vigentes em 2026 "
    "(referência complementar à Calculadora de Tributos oficial da RFB — EC 132/2023, LC 214/2025)"
)

UNKNOWN_TIPI_DESCRIPTION = "NCM INEXISTENTE na tabela TIPI oficial vigente (tipi_official_v2026.sqlite)."

# Subconjunto mínimo embutido para testes in-memory (:memory:) quando o SQLite em disco não é passado
DEFAULT_TIPI_NCM_TABLE: dict[str, str] = {
    "84713012": (
        "Máquinas automáticas para processamento de dados, portáteis, "
        "de peso inferior a 3,5 kg, com tela de área superior a 140 cm² (notebooks e laptops)"
    ),
    "84716053": (
        "Unidades de entrada para máquinas automáticas para processamento de dados: "
        "indicadores ou apontadores (mouses e trackballs)"
    ),
    "09012100": "Café torrado, não descafeinado, em grão ou moído",
    "10063021": (
        "Arroz semibranqueado ou branqueado, mesmo polido ou brunido, "
        "não parboilizado, polido ou brunido"
    ),
    "19053100": "Bolachas e biscoitos adicionados de edulcorante (doces)",
    "22021000": (
        "Águas, incluindo as águas minerais e as águas gaseificadas, "
        "adicionadas de açúcar ou de outros edulcorantes ou aromatizadas (refrigerantes)"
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
        "e o outro não seja superior a 297 mm, quando não dobradas (papel sulfite A4)"
    ),
    "87083090": (
        "Partes e acessórios de veículos automóveis das posições 87.01 a 87.05: "
        "outros freios (travões) e servo-freios, e suas partes (pastilhas e discos de freio)"
    ),
}

# Expansão lexical leve de abreviações recorrentes em strings xProd de ERPs brasileiros
# utilizada exclusivamente para consulta no fallback SQLite FTS5 (BM25).
_ERP_ABBREVIATION_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "ntbk": ("notebook", "portatil", "processamento", "dados"),
    "nb": ("notebook", "portatil"),
    "laptop": ("notebook", "portatil", "processamento", "dados"),
    "refrig": ("refrigerante", "agua", "acucar", "gaseificada", "aromatizada"),
    "refri": ("refrigerante", "agua", "acucar", "gaseificada"),
    "coca": ("refrigerante", "agua", "acucar", "gaseificada"),
    "guarana": ("refrigerante", "agua", "acucar", "gaseificada"),
    "pepsi": ("refrigerante", "agua", "acucar", "gaseificada"),
    "cerv": ("cerveja", "malte"),
    "pneu": ("pneumatico", "borracha"),
    "pneus": ("pneumatico", "borracha"),
    "mouse": ("mouse", "apontador", "entrada", "processamento"),
    "tecl": ("teclado", "entrada", "processamento"),
    "teclado": ("teclado", "entrada", "processamento"),
    "monit": ("monitor", "tela", "video"),
    "impr": ("impressora", "impressao"),
    "cel": ("telefone", "celular", "smartphone"),
    "smartph": ("smartphone", "telefone", "celular"),
    "smartphone": ("smartphone", "telefone", "celular"),
    "ssd": ("armazenamento", "semicondutor", "memoria", "ssd"),
    "hdd": ("disco", "rigido", "magnetico", "armazenamento"),
    "roteador": ("roteador", "comutacao", "transmissao", "rede"),
    "switch": ("comutacao", "roteamento", "rede"),
    "sulf": ("papel", "folhas", "nao", "revestidos"),
    "sulfite": ("papel", "folhas", "nao", "revestidos"),
    "resma": ("papel", "folhas"),
    "caderno": ("caderno", "papel"),
    "caneta": ("caneta", "esferografica"),
    "cafe": ("cafe", "torrado"),
    "arroz": ("arroz", "branqueado"),
    "feijao": ("feijao", "legume", "vagem"),
    "acucar": ("acucar", "cana", "sacarose"),
    "leite": ("leite", "laticinio"),
    "mant": ("manteiga",),
    "queij": ("queijo",),
    "biscoit": ("biscoito", "bolacha"),
    "bolach": ("bolacha", "biscoito"),
    "macarr": ("massa", "alimenticia", "macarrao"),
    "chocol": ("chocolate", "cacau"),
    "med": ("medicamento", "terapeutico", "doses"),
    "compr": ("medicamento", "comprimido", "doses"),
    "paraf": ("parafuso", "roscado", "aco"),
    "porca": ("porca", "roscada", "aco"),
    "arruela": ("arruela", "aco"),
    "amort": ("amortecedor", "suspensao", "veiculo"),
    "embreag": ("embreagem", "veiculo"),
    "pastilha": ("freio", "travao", "veiculo"),
    "bat": ("bateria", "acumulador", "eletrico"),
    "bater": ("bateria", "acumulador", "eletrico"),
    "sab": ("sabonete", "sabao", "toucador"),
    "det": ("detergente", "limpeza", "tensoativo"),
    "shamp": ("xampu", "shampoo", "capilar"),
    "xampu": ("xampu", "shampoo", "capilar"),
    "camis": ("camiseta", "camisa", "malha", "algodao"),
    "calca": ("calca", "vestuario", "algodao"),
    "tenis": ("calcado", "esporte", "sola"),
    "sapato": ("calcado", "couro", "sola"),
    "bota": ("calcado", "bota", "impermeavel"),
    "ciment": ("cimento", "portland"),
    "tinta": ("tinta", "verniz", "pintura"),
    "tubo": ("tubo", "plastico", "pvc", "aco"),
    "cabo": ("cabo", "fio", "condutor", "eletrico"),
    "lamp": ("lampada", "led", "iluminacao"),
    "gelad": ("refrigerador", "geladeira", "domestico"),
    "microond": ("forno", "microondas", "eletrotermico"),
    "arcond": ("condicionado", "ar", "climatizador"),
    "furad": ("furadeira", "ferramenta", "motor", "eletrico"),
    "serra": ("serra", "ferramenta"),
}

_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "de", "da", "do", "das", "dos", "em", "na", "no", "nas", "nos", "para",
        "por", "com", "sem", "ou", "e", "a", "o", "as", "os", "um", "uma",
        "un", "und", "unid", "unidade", "cx", "pct", "pacote", "fd", "fardo",
        "kg", "gr", "g", "mg", "ml", "l", "lt", "cm", "mm", "m", "mt", "mts",
        "cod", "ref", "lote", "mod", "modelo", "tipo", "marca", "cor", "tam",
        "item", "prod", "produto", "mercadoria", "diverso", "diversos", "geral",
        "padrao", "conforme", "pedido", "kit", "conjunto", "c", "p", "n",
    }
)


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


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _build_fts5_match_query(product_description: str) -> str:
    """Converte uma descrição comercial ``xProd`` em consulta FTS5 (BM25) segura com expansão ERP."""
    ascii_lower = _strip_accents(product_description).lower()
    raw_tokens = re.findall(r"[a-z]{2,}[0-9]*", ascii_lower)

    expanded_terms: list[str] = []
    seen: set[str] = set()

    for tok in raw_tokens:
        # Remove dígitos colados no fim de unidades (ex.: 500g já foi excluído; ssd512 -> ssd)
        alpha_tok = re.sub(r"[0-9]+$", "", tok)
        if not alpha_tok or len(alpha_tok) < 2 or alpha_tok in _FTS_STOPWORDS:
            continue

        if alpha_tok in _ERP_ABBREVIATION_EXPANSIONS:
            for exp in _ERP_ABBREVIATION_EXPANSIONS[alpha_tok]:
                if exp not in seen:
                    seen.add(exp)
                    expanded_terms.append(f"{exp}*")
        if len(alpha_tok) >= 3 and alpha_tok not in seen:
            seen.add(alpha_tok)
            expanded_terms.append(f"{alpha_tok}*")

    # Limita quantidade de termos para manter latência sub-milissegundo no FTS5
    if not expanded_terms:
        return ""
    return " OR ".join(expanded_terms[:16])


# ---------------------------------------------------------------------------
# 1. Indexação Frugal (Baixo Overhead de Memória) via SQLite3 + FTS5 (BM25)
# ---------------------------------------------------------------------------


class TipiEntry(NamedTuple):
    """Registro versionado da tabela TIPI com metadados de vigência."""

    ncm: str
    official_description: str
    chapter: str
    vigencia_inicio: str
    vigencia_fim: Optional[str]
    ato_legal: str
    tipi_version: str
    is_active: bool


class NcmCandidate(NamedTuple):
    """Candidato NCM recuperado via fallback lexical SQLite FTS5 (BM25)."""

    ncm: str
    official_description: str
    bm25_score: float
    vigencia_inicio: str
    tipi_version: str


CatalogVerificationStatus = Literal[
    "IN_EXPERIMENTAL_CATALOG",
    "NOT_IN_EXPERIMENTAL_CATALOG",
    "NOT_VERIFIABLE",
    "NOT_APPLICABLE",
]

LegalValidationStatus = Literal[
    "UNVALIDATED_PROPOSAL",
    "REQUIRES_HUMAN_ACCOUNTANT_REVIEW",
    "ERROR_UNVERIFIED",
]


class NcmLookupResult(BaseModel):
    """Resultado completo de ancoragem RAG (consulta exata + fallback FTS5 BM25)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    queried_ncm: str
    found_exact: bool
    official_description: str
    vigencia_inicio: Optional[str] = None
    vigencia_fim: Optional[str] = None
    ato_legal: Optional[str] = None
    tipi_version: Optional[str] = None
    fts5_fallback_triggered: bool = False
    catalog_scope: str = Field(
        default="CURATED_EXPERIMENTAL_SUBSET",
        description=(
            "Escopo real do catálogo consultado (subconjunto experimental curado; "
            "ausência no subconjunto não implica inexistência na TIPI oficial vigente)."
        ),
    )
    catalog_verification_status: CatalogVerificationStatus = Field(
        default="NOT_VERIFIABLE",
        description="Diferencia existência no subconjunto experimental de confirmação na TIPI oficial.",
    )
    candidates: list[dict[str, str]] = Field(default_factory=list)


class NcmLookupService:
    """Serviço frugal de consulta à Tabela TIPI (``tipi_official_v2026.sqlite``) com FTS5 BM25.

    Mantém baixo overhead de memória combinando:
    - Tabela clustered ``tipi_ncm`` (``WITHOUT ROWID``) com metadados de vigência legal
      e índice único de cobertura sobre ``ncm`` para lookups exatos O(1).
    - Índice virtual ``tipi_ncm_fts`` (SQLite FTS5 com ``unicode61 remove_diacritics 2``
      e ranking ``bm25``) para fallback de recuperação de candidatos quando o NCM da nota
      não existe na TIPI ou para ancorar sugestões de reclassificação.
    """

    _CREATE_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS tipi_ncm (
            ncm TEXT PRIMARY KEY NOT NULL,
            official_description TEXT NOT NULL,
            chapter TEXT NOT NULL,
            vigencia_inicio TEXT NOT NULL,
            vigencia_fim TEXT,
            ato_legal TEXT NOT NULL,
            tipi_version TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1
        ) WITHOUT ROWID;
    """

    _CREATE_INDEX_SQL = """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_tipi_ncm_lookup
        ON tipi_ncm (ncm);
    """

    _CREATE_METADATA_SQL = """
        CREATE TABLE IF NOT EXISTS tipi_metadata (
            key TEXT PRIMARY KEY NOT NULL,
            value TEXT NOT NULL
        ) WITHOUT ROWID;
    """

    _CREATE_FTS5_SQL = """
        CREATE VIRTUAL TABLE IF NOT EXISTS tipi_ncm_fts USING fts5(
            ncm UNINDEXED,
            official_description,
            tokenize = 'unicode61 remove_diacritics 2'
        );
    """

    _UPSERT_SQL = """
        INSERT INTO tipi_ncm (
            ncm, official_description, chapter,
            vigencia_inicio, vigencia_fim, ato_legal, tipi_version, is_active
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ncm) DO UPDATE SET
            official_description = excluded.official_description,
            chapter = excluded.chapter,
            vigencia_inicio = excluded.vigencia_inicio,
            vigencia_fim = excluded.vigencia_fim,
            ato_legal = excluded.ato_legal,
            tipi_version = excluded.tipi_version,
            is_active = excluded.is_active;
    """

    _LOOKUP_DESC_SQL = """
        SELECT official_description
        FROM tipi_ncm
        WHERE ncm = ?
        LIMIT 1;
    """

    _LOOKUP_ENTRY_SQL = """
        SELECT ncm, official_description, chapter, vigencia_inicio,
               vigencia_fim, ato_legal, tipi_version, is_active
        FROM tipi_ncm
        WHERE ncm = ?
        LIMIT 1;
    """

    _FTS5_SEARCH_SQL = """
        SELECT f.ncm, t.official_description, bm25(tipi_ncm_fts) AS score,
               t.vigencia_inicio, t.tipi_version
        FROM tipi_ncm_fts AS f
        INNER JOIN tipi_ncm AS t ON t.ncm = f.ncm
        WHERE tipi_ncm_fts MATCH ? AND t.is_active = 1
        ORDER BY score ASC
        LIMIT ?;
    """

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        seed_data: Optional[Mapping[str, str]] = None,
        csv_path: Optional[str | Path] = None,
        load_defaults: bool = True,
        vigencia_inicio: str = DEFAULT_VIGENCIA_INICIO,
        vigencia_fim: Optional[str] = None,
        ato_legal: str = DEFAULT_ATO_LEGAL,
        tipi_version: str = DEFAULT_TIPI_VERSION,
    ) -> None:
        if db_path is None:
            resolved_db = (
                str(DEFAULT_TIPI_DB_PATH)
                if DEFAULT_TIPI_DB_PATH.is_file()
                else ":memory:"
            )
        else:
            resolved_db = str(db_path)

        self.db_path = resolved_db
        self._conn = sqlite3.connect(self.db_path)
        self._configure_connection()
        self._initialize_schema()
        self._cursor = self._conn.cursor()

        if csv_path is not None:
            self.ingest_csv(
                csv_path,
                vigencia_inicio=vigencia_inicio,
                vigencia_fim=vigencia_fim,
                ato_legal=ato_legal,
                tipi_version=tipi_version,
            )
        elif seed_data is not None:
            self.ingest_mapping(
                seed_data,
                vigencia_inicio=vigencia_inicio,
                vigencia_fim=vigencia_fim,
                ato_legal=ato_legal,
                tipi_version=tipi_version,
            )
        elif load_defaults and self.count() == 0:
            self.ingest_mapping(
                DEFAULT_TIPI_NCM_TABLE,
                vigencia_inicio=vigencia_inicio,
                vigencia_fim=vigencia_fim,
                ato_legal=ato_legal,
                tipi_version=tipi_version,
            )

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
            self._conn.execute(self._CREATE_METADATA_SQL)
            self._conn.execute(self._CREATE_FTS5_SQL)

    def _sync_fts5_index(self) -> None:
        """Reconstrói o índice FTS5 a partir da tabela canônica ``tipi_ncm``."""
        with self._conn:
            self._conn.execute("DELETE FROM tipi_ncm_fts;")
            self._conn.execute(
                "INSERT INTO tipi_ncm_fts (ncm, official_description) "
                "SELECT ncm, official_description FROM tipi_ncm WHERE is_active = 1;"
            )

    def set_catalog_metadata(self, metadata: Mapping[str, str]) -> None:
        """Grava metadados globais de vigência e proveniência da base TIPI."""
        with self._conn:
            self._conn.executemany(
                "INSERT INTO tipi_metadata (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
                [(str(k), str(v)) for k, v in metadata.items()],
            )

    def get_catalog_metadata(self) -> dict[str, str]:
        """Lê metadados globais de vigência da base TIPI."""
        rows = self._cursor.execute("SELECT key, value FROM tipi_metadata;").fetchall()
        return {str(k): str(v) for k, v in rows}

    def ingest_mapping(
        self,
        entries: Mapping[str, str],
        *,
        vigencia_inicio: str = DEFAULT_VIGENCIA_INICIO,
        vigencia_fim: Optional[str] = None,
        ato_legal: str = DEFAULT_ATO_LEGAL,
        tipi_version: str = DEFAULT_TIPI_VERSION,
        is_active: bool = True,
    ) -> int:
        """Ingere um dicionário ``{ncm: descricao_oficial_tipi}`` com metadados de vigência e FTS5."""
        rows: list[tuple[str, str, str, str, Optional[str], str, str, int]] = []
        active_flag = 1 if is_active else 0
        for raw_ncm, raw_desc in entries.items():
            ncm_code = normalize_ncm(raw_ncm)
            description = raw_desc.strip()
            if not description:
                raise ValueError(f"Descrição TIPI vazia para o NCM {ncm_code}")
            rows.append(
                (
                    ncm_code,
                    description,
                    ncm_code[:2],
                    vigencia_inicio,
                    vigencia_fim,
                    ato_legal,
                    tipi_version,
                    active_flag,
                )
            )

        with self._conn:
            self._conn.executemany(self._UPSERT_SQL, rows)
        self._sync_fts5_index()
        self.set_catalog_metadata(
            {
                "tipi_version": tipi_version,
                "vigencia_inicio": vigencia_inicio,
                "vigencia_fim": vigencia_fim or "VIGENTE",
                "ato_legal": ato_legal,
            }
        )
        return len(rows)

    def ingest_csv(
        self,
        csv_path: str | Path,
        *,
        ncm_column: str = "ncm",
        description_column: str = "official_description",
        delimiter: str = ",",
        vigencia_inicio: str = DEFAULT_VIGENCIA_INICIO,
        vigencia_fim: Optional[str] = None,
        ato_legal: str = DEFAULT_ATO_LEGAL,
        tipi_version: str = DEFAULT_TIPI_VERSION,
    ) -> int:
        """Ingere uma tabela TIPI em CSV diretamente para ``tipi_ncm`` e índice FTS5."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Arquivo CSV da tabela TIPI não encontrado: {path}")

        rows: list[tuple[str, str, str, str, Optional[str], str, str, int]] = []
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
                ncm_code = normalize_ncm(raw_ncm)
                row_vig_ini = (row.get("vigencia_inicio") or vigencia_inicio).strip()
                row_vig_fim = (row.get("vigencia_fim") or "").strip() or vigencia_fim
                row_ato = (row.get("ato_legal") or ato_legal).strip()
                row_ver = (row.get("tipi_version") or tipi_version).strip()
                rows.append(
                    (
                        ncm_code,
                        raw_desc,
                        ncm_code[:2],
                        row_vig_ini,
                        row_vig_fim,
                        row_ato,
                        row_ver,
                        1,
                    )
                )

        with self._conn:
            self._conn.executemany(self._UPSERT_SQL, rows)
        self._sync_fts5_index()
        return len(rows)

    def get_entry(self, ncm: str) -> Optional[TipiEntry]:
        """Retorna o registro completo (descrição + vigência) para um NCM exato."""
        normalized = (
            ncm
            if (type(ncm) is str and len(ncm) == 8 and ncm.isascii() and ncm.isdigit())
            else normalize_ncm(ncm)
        )
        row = self._cursor.execute(self._LOOKUP_ENTRY_SQL, (normalized,)).fetchone()
        if row is None:
            return None
        return TipiEntry(
            ncm=row[0],
            official_description=row[1],
            chapter=row[2],
            vigencia_inicio=row[3],
            vigencia_fim=row[4],
            ato_legal=row[5],
            tipi_version=row[6],
            is_active=bool(row[7]),
        )

    def get_official_description(self, ncm: str) -> Optional[str]:
        """Consulta rápida da descrição oficial da TIPI pelo índice SQLite."""
        normalized = (
            ncm
            if (type(ncm) is str and len(ncm) == 8 and ncm.isascii() and ncm.isdigit())
            else normalize_ncm(ncm)
        )
        row = self._cursor.execute(self._LOOKUP_DESC_SQL, (normalized,)).fetchone()
        return row[0] if row is not None else None

    def search_ncm_candidates(
        self,
        product_description: str,
        *,
        top_k: int = 5,
        exclude_ncm: Optional[str] = None,
    ) -> list[NcmCandidate]:
        """Fallback lexical SQLite FTS5 (BM25) para recuperar candidatos de NCM via ``xProd``."""
        if top_k <= 0:
            return []

        fts_query = _build_fts5_match_query(product_description)
        if not fts_query:
            return []

        fetch_limit = top_k + (1 if exclude_ncm else 0)
        try:
            rows = self._cursor.execute(
                self._FTS5_SEARCH_SQL,
                (fts_query, fetch_limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        candidates: list[NcmCandidate] = []
        for ncm_code, desc, score, vig_ini, tipi_ver in rows:
            if exclude_ncm and ncm_code == exclude_ncm:
                continue
            candidates.append(
                NcmCandidate(
                    ncm=str(ncm_code),
                    official_description=str(desc),
                    bm25_score=round(float(score), 4),
                    vigencia_inicio=str(vig_ini),
                    tipi_version=str(tipi_ver),
                )
            )
            if len(candidates) >= top_k:
                break
        return candidates

    def lookup_with_fts5_fallback(
        self,
        ncm: str,
        product_description: str,
        *,
        top_k: int = 5,
        always_fetch_candidates: bool = True,
    ) -> NcmLookupResult:
        """Executa consulta exata na TIPI e aciona fallback FTS5 (BM25) se NCM não existir.

        Quando ``always_fetch_candidates=True``, recupera também os candidatos BM25 mais
        próximos da descrição ``xProd`` para ancorar correções de NCM sem depender de
        memorização paramétrica.
        """
        entry: Optional[TipiEntry] = None
        normalized_ncm = ncm.strip()
        try:
            normalized_ncm = normalize_ncm(ncm)
            entry = self.get_entry(normalized_ncm)
        except (ValueError, TypeError):
            entry = None

        found_exact = entry is not None and entry.is_active
        fallback_triggered = not found_exact

        raw_candidates: list[NcmCandidate] = []
        if fallback_triggered:
            raw_candidates = self.search_ncm_candidates(
                product_description,
                top_k=top_k,
            )
        elif always_fetch_candidates:
            # Selective RAG: só injeta candidatos alternativos quando o top-1 BM25
            # diverge do NCM declarado, evitando ruído distrator em itens coerentes.
            probe = self.search_ncm_candidates(
                product_description,
                top_k=top_k + 1,
            )
            if probe and probe[0].ncm != normalized_ncm:
                raw_candidates = [c for c in probe if c.ncm != normalized_ncm][:top_k]

        serialized_candidates = [
            {
                "ncm": c.ncm,
                "official_description": c.official_description,
                "bm25_score": f"{c.bm25_score:.4f}",
                "vigencia_inicio": c.vigencia_inicio,
            }
            for c in raw_candidates
        ]

        if found_exact and entry is not None:
            return NcmLookupResult(
                queried_ncm=normalized_ncm,
                found_exact=True,
                official_description=entry.official_description,
                vigencia_inicio=entry.vigencia_inicio,
                vigencia_fim=entry.vigencia_fim,
                ato_legal=entry.ato_legal,
                tipi_version=entry.tipi_version,
                fts5_fallback_triggered=False,
                catalog_scope="CURATED_EXPERIMENTAL_SUBSET",
                catalog_verification_status="IN_EXPERIMENTAL_CATALOG",
                candidates=serialized_candidates,
            )

        return NcmLookupResult(
            queried_ncm=normalized_ncm,
            found_exact=False,
            official_description=UNKNOWN_TIPI_DESCRIPTION,
            vigencia_inicio=None,
            vigencia_fim=None,
            ato_legal=None,
            tipi_version=None,
            fts5_fallback_triggered=True,
            catalog_scope="CURATED_EXPERIMENTAL_SUBSET",
            catalog_verification_status="NOT_IN_EXPERIMENTAL_CATALOG",
            candidates=serialized_candidates,
        )

    def contains_ncm(self, ncm: str) -> bool:
        """Verifica deterministicamente se um NCM ativo existe no subconjunto experimental SQLite."""
        try:
            normalized = normalize_ncm(ncm)
        except (ValueError, TypeError):
            return False
        entry = self.get_entry(normalized)
        return entry is not None and entry.is_active

    def get_active_ncm_set(self) -> frozenset[str]:
        """Retorna o conjunto imutável de todos os NCMs ativos do subconjunto experimental."""
        rows = self._cursor.execute(
            "SELECT ncm FROM tipi_ncm WHERE is_active = 1;"
        ).fetchall()
        return frozenset(str(r[0]) for r in rows)

    def verify_ncm_in_experimental_catalog(
        self,
        ncm: Optional[str],
    ) -> CatalogVerificationStatus:
        """Classifica a verificabilidade de um NCM frente ao subconjunto experimental curado.

        Diferencia explicitamente presença no subconjunto experimental
        (``IN_EXPERIMENTAL_CATALOG``) de confirmação jurídica na TIPI oficial vigente
        (~10.400+ códigos). Ausência aqui retorna ``NOT_IN_EXPERIMENTAL_CATALOG`` e nunca
        deve ser interpretada automaticamente como inexistência na nomenclatura oficial.
        """
        if ncm is None:
            return "NOT_APPLICABLE"
        try:
            normalized = normalize_ncm(ncm)
        except (ValueError, TypeError):
            return "NOT_VERIFIABLE"
        return (
            "IN_EXPERIMENTAL_CATALOG"
            if self.contains_ncm(normalized)
            else "NOT_IN_EXPERIMENTAL_CATALOG"
        )

    def count(self) -> int:
        """Retorna a quantidade de NCMs indexados no banco SQLite."""
        row = self._cursor.execute("SELECT COUNT(*) FROM tipi_ncm;").fetchone()
        return int(row[0]) if row is not None else 0

    def explain_lookup_plan(self, sample_ncm: str = "84713012") -> list[str]:
        """Retorna o plano de execução SQLite comprovando uso do índice de cobertura."""
        normalized = normalize_ncm(sample_ncm)
        rows = self._cursor.execute(
            f"EXPLAIN QUERY PLAN {self._LOOKUP_DESC_SQL}",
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
# 2. RAG Local Pré-Inferência (Exact TIPI Lookup + FTS5/BM25 Fallback)
# ---------------------------------------------------------------------------


def lookup_ncm_official_description(
    ncm: str,
    lookup_service: NcmLookupService,
    *,
    not_found_fallback: str = UNKNOWN_TIPI_DESCRIPTION,
) -> str:
    """Recebe o NCM extraído do XML e devolve sua descrição oficial na tabela TIPI."""
    try:
        description = lookup_service.get_official_description(ncm)
    except ValueError:
        return not_found_fallback
    return description if description is not None else not_found_fallback


def build_rag_validation_prompt(
    ncm: str,
    official_tipi_description: str,
    product_description: str,
    *,
    found_exact: bool = True,
    vigencia_inicio: Optional[str] = None,
    candidates: Optional[list[dict[str, str]]] = None,
) -> str:
    """Monta a questão canônica de ancoragem RAG pré-inferência para o SLM.

    Quando o NCM existe na TIPI: injeta a descrição legal oficial (Y) e a vigência,
    além de candidatos FTS5/BM25 opcionais para reduzir dependência de memória paramétrica.
    Quando o NCM NÃO existe na TIPI: informa explicitamente a inexistência e apresenta
    os candidatos recuperados pelo fallback SQLite FTS5 (BM25).
    """
    clean_ncm = ncm.strip()
    clean_law = official_tipi_description.strip()
    clean_prod = product_description.strip()

    lines: list[str] = []
    if found_exact:
        vig_tag = f" [vigência desde {vigencia_inicio}]" if vigencia_inicio else ""
        lines.append(
            f"O NCM na nota é {clean_ncm}{vig_tag}, cuja descrição oficial na TIPI é "
            f'"{clean_law}".'
        )
        lines.append(f'A descrição do produto na nota (xProd) é "{clean_prod}".')
        lines.append(
            f'Pergunta: "{clean_prod}" pertence semanticamente a "{clean_law}"?'
        )
    else:
        lines.append(
            f"ALERTA TIPI: O NCM {clean_ncm} informado na nota NÃO EXISTE na tabela TIPI "
            "oficial vigente (tipi_official_v2026.sqlite). Portanto is_ncm_coherent=false."
        )
        lines.append(f'A descrição do produto na nota (xProd) é "{clean_prod}".')

    if candidates:
        cand_header = (
            "Candidatos TIPI alternativos (FTS5/BM25) caso is_ncm_coherent=false:"
            if found_exact
            else "Candidatos TIPI via fallback FTS5/BM25 (escolha o mais fiel):"
        )
        lines.append(cand_header)
        for cand in candidates[:3]:
            desc_short = cand["official_description"]
            if len(desc_short) > 85:
                desc_short = desc_short[:82].rstrip() + "..."
            lines.append(f"- {cand['ncm']}: {desc_short}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Camada Aritmética Complementar Ilustrativa (100% Decimal — Wrapper RFB)
# ---------------------------------------------------------------------------
# NOTA LEGAL E ARQUITETURAL:
# Este módulo implementa uma camada de simulação e auditoria aritmética complementar
# à Calculadora de Tributos oficial open-source da Receita Federal do Brasil (RFB),
# regulamentada pela EC 132/2023 e pela Lei Complementar nº 214/2025 (LC 214/2025).
# As alíquotas abaixo NÃO são leis universais fixas: cada simulação exige um
# TaxSimulationProfile explícito, parametrizável e marcado como ilustrativo.


class TaxSimulationProfile(BaseModel):
    """Perfil parametrizável e ilustrativo de alíquotas para simulação CBS/IBS.

    Substitui qualquer hardcoding de alíquotas como leis universais. Para apuração
    tributária vinculante em produção (incluindo cClassTrib, Cesta Básica 0%,
    reduções de 60%/30%, Imposto Seletivo e transição 2026–2033), utilize a
    Calculadora de Tributos oficial da Receita Federal do Brasil (EC 132/2023, LC 214/2025).
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    profile_name: str = Field(..., min_length=1, description="Identificador do perfil de simulação")
    cbs_rate: Decimal = Field(..., description="Alíquota ilustrativa de CBS em Decimal (0 a 1)")
    ibs_rate: Decimal = Field(..., description="Alíquota ilustrativa de IBS em Decimal (0 a 1)")
    tax_regime: str = Field(..., min_length=1, description="Rótulo do regime simulado")
    effective_reference: str = Field(
        ...,
        min_length=1,
        description="Referência normativa/estudo de origem das alíquotas ilustrativas",
    )
    is_illustrative: bool = Field(
        default=True,
        description="Sinaliza explicitamente que o perfil é uma simulação complementar não vinculante",
    )
    rfb_calculator_notice: str = Field(
        default=(
            "Camada aritmética complementar ilustrativa. A apuração legal definitiva "
            "deve delegar à Calculadora de Tributos oficial da Receita Federal do Brasil "
            "(EC 132/2023 e LC 214/2025)."
        ),
        description="Aviso explícito de escopo regulatório frente ao motor oficial da RFB",
    )

    @model_validator(mode="before")
    @classmethod
    def _guard_decimal_rates(cls, data: object) -> object:
        if isinstance(data, dict):
            if "cbs_rate" in data:
                cbs = _require_decimal(data["cbs_rate"], "cbs_rate")
                if cbs > ONE:
                    raise ValueError("cbs_rate deve estar entre Decimal('0') e Decimal('1').")
            if "ibs_rate" in data:
                ibs = _require_decimal(data["ibs_rate"], "ibs_rate")
                if ibs > ONE:
                    raise ValueError("ibs_rate deve estar entre Decimal('0') e Decimal('1').")
        return data


# Perfil ilustrativo de referência baseado nas estimativas públicas do Ministério da Fazenda
# para o IVA Dual (EC 132/2023, LC 214/2025): CBS 8,8% + IBS 17,7% = 26,5%.
# NÃO representa alíquota legal universal — pode ser substituído por qualquer outro
# TaxSimulationProfile (ex.: transição 2026: CBS 0,9% / IBS 0,1%, cesta básica 0%, etc.).
ILLUSTRATIVE_IVA_DUAL_PROFILE = TaxSimulationProfile(
    profile_name="IVA_DUAL_REFERENCIA_ILUSTRATIVA",
    cbs_rate=Decimal("0.088"),
    ibs_rate=Decimal("0.177"),
    tax_regime="SIMULACAO_ILUSTRATIVA_IVA_DUAL",
    effective_reference=(
        "Parâmetros ilustrativos de referência (EC 132/2023; LC 214/2025) — "
        "complementares à Calculadora de Tributos oficial da Receita Federal"
    ),
    is_illustrative=True,
)

ILLUSTRATIVE_TRANSITION_2026_PROFILE = TaxSimulationProfile(
    profile_name="IVA_DUAL_TRANSICAO_2026_TESTE",
    cbs_rate=Decimal("0.009"),
    ibs_rate=Decimal("0.001"),
    tax_regime="SIMULACAO_TRANSICAO_2026_LC214",
    effective_reference=(
        "Alíquotas-teste de transição 2026 previstas na LC 214/2025 (0,9% CBS + 0,1% IBS) — "
        "simulação complementar à Calculadora de Tributos oficial da RFB"
    ),
    is_illustrative=True,
)


class TaxCalculationResult(NamedTuple):
    """Resultado determinístico imutável da simulação de CBS e IBS em precisão decimal exata."""

    ncm: str
    profile_name: str
    tax_regime: str
    is_illustrative: bool
    base_value: Decimal
    cbs_rate: Decimal
    ibs_rate: Decimal
    combined_rate: Decimal
    cbs_amount: Decimal
    ibs_amount: Decimal
    total_tax_amount: Decimal
    total_with_taxes: Decimal

    def to_dict(self) -> dict[str, str | bool]:
        """Converte o cálculo para dicionário com valores decimais serializados como texto exato."""
        return {
            "ncm": self.ncm,
            "profile_name": self.profile_name,
            "tax_regime": self.tax_regime,
            "is_illustrative": self.is_illustrative,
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
    """Camada aritmética complementar determinística (100% Decimal) parametrizada por perfil.

    Referência regulatória: projetada como camada de auditoria e simulação complementar
    à Calculadora de Tributos oficial open-source da Receita Federal do Brasil
    (EC 132/2023, LC 214/2025). Recebe um ``TaxSimulationProfile`` configurável e
    elimina erros de arredondamento IEEE 754 usando exclusivamente ``decimal.Decimal``
    com quantização ``ROUND_HALF_UP``.
    """

    def __init__(
        self,
        *,
        profile: TaxSimulationProfile = ILLUSTRATIVE_IVA_DUAL_PROFILE,
        rounding: str = ROUND_HALF_UP,
    ) -> None:
        if not isinstance(profile, TaxSimulationProfile):
            raise TypeError(
                f"profile deve ser TaxSimulationProfile, recebido: {type(profile).__name__}"
            )
        self.profile: TaxSimulationProfile = profile
        self.cbs_rate: Decimal = _require_decimal(profile.cbs_rate, "cbs_rate")
        self.ibs_rate: Decimal = _require_decimal(profile.ibs_rate, "ibs_rate")
        self.combined_rate: Decimal = self.cbs_rate + self.ibs_rate
        self.tax_regime: str = profile.tax_regime
        self.rounding: str = rounding

    def calculate(
        self,
        validated_ncm: str,
        product_value: Decimal,
    ) -> TaxCalculationResult:
        """Calcula simulação ilustrativa de CBS e IBS ('por fora') em base-10 exata."""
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
            ncm=ncm,
            profile_name=self.profile.profile_name,
            tax_regime=self.tax_regime,
            is_illustrative=self.profile.is_illustrative,
            base_value=base_value,
            cbs_rate=cbs_rate,
            ibs_rate=ibs_rate,
            combined_rate=self.combined_rate,
            cbs_amount=cbs_amount,
            ibs_amount=ibs_amount,
            total_tax_amount=total_tax_amount,
            total_with_taxes=total_with_taxes,
        )

    def calculate_from_slm_output(
        self,
        *,
        original_ncm: str,
        is_ncm_coherent: bool,
        needs_human_review: bool,
        corrected_ncm: Optional[str],
        product_value: Decimal,
        error_code: Optional[str] = None,
    ) -> Optional[TaxCalculationResult]:
        """Resolve o NCM efetivo para simulação ilustrativa respeitando abstenção e erros.

        Quando ``needs_human_review=True`` ou há ``error_code``, a simulação automática é
        explicitamente retida (retorna ``None``) para não apresentar códigos abstidos ou
        não verificáveis como validados.
        """
        if not isinstance(is_ncm_coherent, bool):
            raise TypeError(
                f"is_ncm_coherent deve ser bool, recebido: {type(is_ncm_coherent).__name__}"
            )
        if not isinstance(needs_human_review, bool):
            raise TypeError(
                f"needs_human_review deve ser bool, recebido: {type(needs_human_review).__name__}"
            )

        if error_code is not None or needs_human_review:
            return None

        if not is_ncm_coherent:
            if corrected_ncm is None:
                raise ValueError(
                    "Invariante violada: is_ncm_coherent=False com corrected_ncm=None "
                    "exige needs_human_review=True (ou error_code explícito)."
                )
            final_ncm = normalize_ncm(corrected_ncm)
        else:
            final_ncm = normalize_ncm(original_ncm)

        return self.calculate(final_ncm, product_value)


# ---------------------------------------------------------------------------
# 4. Contrato Final do Banco de Dados e Orquestrador do Pipeline F3-Tax
# ---------------------------------------------------------------------------

AuditStatus = Literal[
    "COHERENT",
    "CORRECTED",
    "ABSTAINED_HUMAN_REVIEW",
    "INFERENCE_ERROR",
    "INVALID_OUTPUT_ERROR",
    "INSUFFICIENT_INPUT_ERROR",
]

_ERROR_AUDIT_STATUSES: frozenset[str] = frozenset(
    {"INFERENCE_ERROR", "INVALID_OUTPUT_ERROR", "INSUFFICIENT_INPUT_ERROR"}
)


class FinalTaxDatabaseRecord(BaseModel):
    """Registro final consolidado (Neuro + Simbólico) pronto para persistência em BD.

    Nenhum código proposto ou abstido é apresentado como juridicamente validado:
    ``legal_validation_status`` e ``catalog_verification_status`` separam explicitamente
    presença no subconjunto experimental curado da confirmação legal na TIPI vigente.
    """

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
        description="Descrição recuperada do subconjunto experimental SQLite TIPI",
    )
    tipi_vigencia_inicio: Optional[str] = Field(
        default=None, description="Data de início de vigência do registro no catálogo"
    )
    tipi_version: Optional[str] = Field(
        default=None, description="Versão do subconjunto TIPI consultado"
    )
    fts5_fallback_used: bool = Field(
        default=False,
        description="Indica se o fallback SQLite FTS5 (BM25) foi acionado por ausência no subconjunto",
    )
    is_ncm_coherent: Optional[bool] = Field(
        ...,
        description="Veredito semântico do SLM (None em estados explícitos de erro)",
    )
    needs_human_review: bool = Field(
        ...,
        description="Indica abstenção obrigatória ou erro com encaminhamento para revisão humana",
    )
    audit_status: AuditStatus = Field(
        ...,
        description=(
            "Estado consolidado da auditoria (COHERENT, CORRECTED, ABSTAINED_HUMAN_REVIEW, "
            "INFERENCE_ERROR, INVALID_OUTPUT_ERROR ou INSUFFICIENT_INPUT_ERROR)"
        ),
    )
    proposed_ncm: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9]{8}$",
        description=(
            "NCM proposto pelo auditor (não validado juridicamente); preenchido APENAS "
            "quando audit_status='CORRECTED' e confirmado no subconjunto experimental"
        ),
    )
    effective_simulation_ncm: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9]{8}$",
        description=(
            "NCM usado na simulação ilustrativa (original se COHERENT, proposed_ncm se CORRECTED, "
            "null se ABSTAINED_HUMAN_REVIEW ou estado de erro)"
        ),
    )
    catalog_verification_status: CatalogVerificationStatus = Field(
        ...,
        description=(
            "Verifica presença no subconjunto experimental curado (81 NCMs), sem confundi-la "
            "com confirmação na nomenclatura TIPI oficial completa (~10.400+ códigos)"
        ),
    )
    legal_validation_status: LegalValidationStatus = Field(
        ...,
        description="Sinaliza explicitamente que F3-Tax nunca emite validação jurídica vinculante",
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Código explícito de erro em falhas de inferência, truncamento, JSON ou entrada",
    )
    guard_reasons: list[str] = Field(
        default_factory=list,
        description="Lista auditável de guardrails determinísticos acionados",
    )
    reasoning: str = Field(..., min_length=1, max_length=150, description="Justificativa do auditor")

    # Simulação Tributária Complementar Ilustrativa (CbsIbsCalculator — 100% Decimal)
    simulation_profile_name: Optional[str] = Field(
        default=None, description="Perfil de simulação ilustrativa aplicado (None se retida)"
    )
    is_illustrative_simulation: bool = Field(
        default=True,
        description="Confirma natureza ilustrativa complementar à Calculadora oficial da RFB",
    )
    tax_regime: Optional[str] = Field(
        default=None, description="Regime de simulação ilustrativa aplicado (None se retida)"
    )
    base_value: Decimal = Field(..., ge=ZERO, description="Valor base do item (R$)")
    cbs_rate: Optional[Decimal] = Field(default=None, ge=ZERO, description="Alíquota ilustrativa de CBS")
    ibs_rate: Optional[Decimal] = Field(default=None, ge=ZERO, description="Alíquota ilustrativa de IBS")
    combined_rate: Optional[Decimal] = Field(default=None, ge=ZERO, description="Alíquota combinada simulada")
    cbs_amount: Optional[Decimal] = Field(default=None, ge=ZERO, description="Valor simulado de CBS (R$)")
    ibs_amount: Optional[Decimal] = Field(default=None, ge=ZERO, description="Valor simulado de IBS (R$)")
    total_tax_amount: Optional[Decimal] = Field(default=None, ge=ZERO, description="Total simulado CBS + IBS (R$)")
    total_with_taxes: Optional[Decimal] = Field(default=None, ge=ZERO, description="Total simulado com tributos (R$)")

    @model_validator(mode="after")
    def _enforce_record_state_invariants(self) -> FinalTaxDatabaseRecord:
        if self.audit_status in _ERROR_AUDIT_STATUSES:
            if not self.error_code:
                raise ValueError(f"Estado de erro {self.audit_status} exige error_code não vazio.")
            if not self.needs_human_review:
                raise ValueError(f"Estado de erro {self.audit_status} exige needs_human_review=True.")
            if self.proposed_ncm is not None or self.effective_simulation_ncm is not None:
                raise ValueError(
                    f"Estado de erro {self.audit_status} exige proposed_ncm=None e effective_simulation_ncm=None."
                )
            if self.legal_validation_status != "ERROR_UNVERIFIED":
                raise ValueError(
                    f"Estado de erro {self.audit_status} exige legal_validation_status='ERROR_UNVERIFIED'."
                )
            return self

        if self.error_code is not None:
            raise ValueError("error_code só pode ser preenchido em estados explícitos de erro.")

        if self.audit_status == "ABSTAINED_HUMAN_REVIEW":
            if not self.needs_human_review:
                raise ValueError("ABSTAINED_HUMAN_REVIEW exige needs_human_review=True.")
            if self.proposed_ncm is not None or self.effective_simulation_ncm is not None:
                raise ValueError(
                    "ABSTAINED_HUMAN_REVIEW exige proposed_ncm=None e effective_simulation_ncm=None."
                )
            if self.legal_validation_status != "REQUIRES_HUMAN_ACCOUNTANT_REVIEW":
                raise ValueError(
                    "ABSTAINED_HUMAN_REVIEW exige legal_validation_status='REQUIRES_HUMAN_ACCOUNTANT_REVIEW'."
                )
            return self

        if self.audit_status == "COHERENT":
            if self.is_ncm_coherent is not True or self.needs_human_review is not False:
                raise ValueError("COHERENT exige is_ncm_coherent=True e needs_human_review=False.")
            if self.proposed_ncm is not None:
                raise ValueError("COHERENT exige proposed_ncm=None.")
            if self.catalog_verification_status != "IN_EXPERIMENTAL_CATALOG":
                raise ValueError("COHERENT exige verificação no catálogo experimental.")
            if self.legal_validation_status != "UNVALIDATED_PROPOSAL":
                raise ValueError("COHERENT não pode reivindicar validação jurídica vinculante.")
            return self

        if self.audit_status == "CORRECTED":
            if self.is_ncm_coherent is not False or self.needs_human_review is not False:
                raise ValueError("CORRECTED exige is_ncm_coherent=False e needs_human_review=False.")
            if self.proposed_ncm is None:
                raise ValueError("Invariante violada: nenhum registro pode receber CORRECTED sem proposed_ncm.")
            try:
                norm_orig = normalize_ncm(self.original_ncm)
            except ValueError:
                norm_orig = self.original_ncm.strip()
            if self.proposed_ncm == norm_orig:
                raise ValueError("Invariante violada: CORRECTED não pode repetir original_ncm.")
            if self.effective_simulation_ncm != self.proposed_ncm:
                raise ValueError("CORRECTED exige effective_simulation_ncm == proposed_ncm.")
            if self.catalog_verification_status != "IN_EXPERIMENTAL_CATALOG":
                raise ValueError(
                    "Invariante violada: CORRECTED exige proposed_ncm confirmado no subconjunto experimental."
                )
            if self.legal_validation_status != "UNVALIDATED_PROPOSAL":
                raise ValueError("CORRECTED não pode apresentar código proposto como juridicamente validado.")
            return self

        return self

    def to_db_json(self) -> str:
        """Serializa o registro consolidado em JSON final para persistência no BD."""
        return self.model_dump_json()


def assemble_final_db_record(
    source: NFeBatchItem,
    *,
    tipi_official_description: str,
    clean_description: str,
    is_ncm_coherent: Optional[bool],
    needs_human_review: bool,
    corrected_ncm: Optional[str],
    reasoning: str,
    calculation: Optional[TaxCalculationResult],
    tipi_vigencia_inicio: Optional[str] = None,
    tipi_version: Optional[str] = None,
    fts5_fallback_used: bool = False,
    catalog_verification_status: CatalogVerificationStatus = "NOT_VERIFIABLE",
    error_status: Optional[Literal["INFERENCE_ERROR", "INVALID_OUTPUT_ERROR", "INSUFFICIENT_INPUT_ERROR"]] = None,
    error_code: Optional[str] = None,
    guard_reasons: Optional[list[str]] = None,
) -> FinalTaxDatabaseRecord:
    """Consolida ingestão XML, RAG TIPI, auditoria SLM (com abstenção/erros) e simulação Decimal."""
    reasons = list(guard_reasons or [])
    base_value = (
        calculation.base_value
        if calculation is not None
        else source.item.vProd.quantize(CENT, rounding=ROUND_HALF_UP)
    )

    if error_status is not None:
        audit_status: AuditStatus = error_status
        proposed_ncm = None
        effective_ncm = None
        final_needs_review = True
        legal_status: LegalValidationStatus = "ERROR_UNVERIFIED"
        final_error_code = error_code or error_status
        final_calc = None
    elif needs_human_review:
        if corrected_ncm is not None:
            raise ValueError(
                "Invariante violada: needs_human_review=True exige corrected_ncm=None."
            )
        audit_status = "ABSTAINED_HUMAN_REVIEW"
        proposed_ncm = None
        effective_ncm = None
        final_needs_review = True
        legal_status = "REQUIRES_HUMAN_ACCOUNTANT_REVIEW"
        final_error_code = None
        final_calc = None
    elif is_ncm_coherent is True:
        if corrected_ncm is not None:
            raise ValueError(
                "Invariante violada: is_ncm_coherent=True exige corrected_ncm=None."
            )
        if catalog_verification_status != "IN_EXPERIMENTAL_CATALOG":
            # Código não verificável no catálogo -> encaminha obrigatoriamente para revisão
            audit_status = "ABSTAINED_HUMAN_REVIEW"
            proposed_ncm = None
            effective_ncm = None
            final_needs_review = True
            legal_status = "REQUIRES_HUMAN_ACCOUNTANT_REVIEW"
            final_error_code = None
            final_calc = None
            reasons.append("DECLARED_NCM_NOT_VERIFIABLE_IN_CATALOG")
        else:
            audit_status = "COHERENT"
            proposed_ncm = None
            effective_ncm = normalize_ncm(source.item.NCM)
            final_needs_review = False
            legal_status = "UNVALIDATED_PROPOSAL"
            final_error_code = None
            final_calc = calculation
    else:
        # is_ncm_coherent is False and needs_human_review is False
        if corrected_ncm is None:
            raise ValueError(
                "Invariante violada: is_ncm_coherent=False com corrected_ncm=None "
                "não pode receber status CORRECTED; exige needs_human_review=True."
            )
        normalized_corrected = normalize_ncm(corrected_ncm)
        try:
            norm_orig = normalize_ncm(source.item.NCM)
        except ValueError:
            norm_orig = source.item.NCM.strip()
        if normalized_corrected == norm_orig:
            raise ValueError(
                f"Invariante violada: correção idêntica ao NCM original ({norm_orig}) bloqueada."
            )
        if catalog_verification_status != "IN_EXPERIMENTAL_CATALOG":
            audit_status = "ABSTAINED_HUMAN_REVIEW"
            proposed_ncm = None
            effective_ncm = None
            final_needs_review = True
            legal_status = "REQUIRES_HUMAN_ACCOUNTANT_REVIEW"
            final_error_code = None
            final_calc = None
            reasons.append("PROPOSED_NCM_NOT_VERIFIABLE_IN_CATALOG")
        else:
            audit_status = "CORRECTED"
            proposed_ncm = normalized_corrected
            effective_ncm = normalized_corrected
            final_needs_review = False
            legal_status = "UNVALIDATED_PROPOSAL"
            final_error_code = None
            final_calc = calculation
            if final_calc is not None and final_calc.ncm != normalized_corrected:
                raise ValueError(
                    f"Divergência entre NCM corrigido ({normalized_corrected}) "
                    f"e NCM calculado ({final_calc.ncm})."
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
        tipi_vigencia_inicio=tipi_vigencia_inicio,
        tipi_version=tipi_version,
        fts5_fallback_used=fts5_fallback_used,
        is_ncm_coherent=is_ncm_coherent,
        needs_human_review=final_needs_review,
        audit_status=audit_status,
        proposed_ncm=proposed_ncm,
        effective_simulation_ncm=effective_ncm,
        catalog_verification_status=catalog_verification_status,
        legal_validation_status=legal_status,
        error_code=final_error_code,
        guard_reasons=reasons,
        reasoning=reasoning,
        simulation_profile_name=final_calc.profile_name if final_calc else None,
        is_illustrative_simulation=final_calc.is_illustrative if final_calc else True,
        tax_regime=final_calc.tax_regime if final_calc else None,
        base_value=base_value,
        cbs_rate=final_calc.cbs_rate if final_calc else None,
        ibs_rate=final_calc.ibs_rate if final_calc else None,
        combined_rate=final_calc.combined_rate if final_calc else None,
        cbs_amount=final_calc.cbs_amount if final_calc else None,
        ibs_amount=final_calc.ibs_amount if final_calc else None,
        total_tax_amount=final_calc.total_tax_amount if final_calc else None,
        total_with_taxes=final_calc.total_with_taxes if final_calc else None,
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
    """Executa o pipeline neuro-simbólico completo em streaming."""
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
# 5. Benchmark de Latência Simbólica (SQLite TIPI + FTS5 BM25 + Decimal)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    ITERATIONS = 10_000
    FTS5_ITERATIONS = 1_000

    print("=" * 94)
    print("F3-Tax | Benchmark de Latência Simbólica (tipi_official_v2026.sqlite + FTS5/BM25 + Decimal)")
    print(
        f"Carga: {ITERATIONS:,} lookups exatos + {FTS5_ITERATIONS:,} fallbacks FTS5/BM25 + "
        f"{ITERATIONS:,} simulações Decimal"
    )
    print("=" * 94)

    with NcmLookupService() as lookup_service:
        calculator = CbsIbsCalculator(profile=ILLUSTRATIVE_IVA_DUAL_PROFILE)
        all_rows = lookup_service._cursor.execute(
            "SELECT ncm FROM tipi_ncm LIMIT 20;"
        ).fetchall()
        ncm_keys = tuple(str(r[0]) for r in all_rows)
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

        query_plan = lookup_service.explain_lookup_plan(ncm_keys[0])
        meta = lookup_service.get_catalog_metadata()
        print(f"Base SQLite ativa            : {lookup_service.db_path}")
        print(f"NCMs indexados na TIPI       : {lookup_service.count()}")
        print(f"Metadados de vigência        : {meta}")
        print(f"Plano de execução (exato)    : {' | '.join(query_plan)}")
        print(
            f"Perfil aritmético ilustrativo: {calculator.profile.profile_name} "
            f"(CBS={calculator.cbs_rate}, IBS={calculator.ibs_rate}, ilustrativo={calculator.profile.is_illustrative})"
        )

        # Demonstração do fallback FTS5/BM25 para NCM inexistente
        missing_result = lookup_service.lookup_with_fts5_fallback(
            "99990001",
            "REFRIG COCA COLA PET 2L FD C/6 UN",
            top_k=3,
        )
        print(
            f"\nTeste Fallback FTS5 (NCM inexistente 99990001): "
            f"fallback_triggered={missing_result.fts5_fallback_triggered} | "
            f"candidatos={[c['ncm'] for c in missing_result.candidates]}"
        )

        # Validação de rejeição estrita de float (anti IEEE 754)
        float_blocked = False
        try:
            calculator.calculate(ncm_keys[0], 100.00)  # type: ignore[arg-type]
        except TypeError:
            float_blocked = True
        assert float_blocked, "Falha crítica: float deveria ser rejeitado pelo motor simbólico!"
        print("Proteção anti-float (IEEE 754): ATIVA (TypeError confirmado)")

        # Aquecimento
        for warm_i in range(100):
            _ = lookup_service.get_official_description(ncm_keys[warm_i % num_keys])
            _ = calculator.calculate(
                ncm_keys[warm_i % num_keys],
                sample_values[warm_i % len(sample_values)],
            )

        # Fase 1: 10.000 lookups indexados
        t0_lookup_ns = time.perf_counter_ns()
        found_count = 0
        for i in range(ITERATIONS):
            desc = lookup_service.get_official_description(ncm_keys[i % num_keys])
            if desc is not None:
                found_count += 1
        lookup_elapsed_ns = time.perf_counter_ns() - t0_lookup_ns
        assert found_count == ITERATIONS

        # Fase 2: 1.000 buscas FTS5 (BM25) fallback
        sample_queries = (
            "NTBK DELL LAT 5430 I7 16GB",
            "REFRIG COCA COLA PET 2L",
            "PNEU ARO 15 195/65R15",
            "CAFE TORRADO E MOIDO 500G",
            "PAPEL SULFITE A4 75G RESMA",
        )
        t0_fts_ns = time.perf_counter_ns()
        fts_hits = 0
        for i in range(FTS5_ITERATIONS):
            cands = lookup_service.search_ncm_candidates(
                sample_queries[i % len(sample_queries)],
                top_k=5,
            )
            if cands:
                fts_hits += 1
        fts_elapsed_ns = time.perf_counter_ns() - t0_fts_ns

        # Fase 3: 10.000 simulações Decimal exatas
        t0_calc_ns = time.perf_counter_ns()
        accumulated_cbs = ZERO
        accumulated_ibs = ZERO
        for i in range(ITERATIONS):
            res = calculator.calculate(
                ncm_keys[i % num_keys],
                sample_values[i % len(sample_values)],
            )
            accumulated_cbs += res.cbs_amount
            accumulated_ibs += res.ibs_amount
        calc_elapsed_ns = time.perf_counter_ns() - t0_calc_ns

        total_exact_ns = lookup_elapsed_ns + calc_elapsed_ns
        lookup_ms = (Decimal(lookup_elapsed_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        fts_ms = (Decimal(fts_elapsed_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        calc_ms = (Decimal(calc_elapsed_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        total_ms = (Decimal(total_exact_ns) / MS_DIVISOR).quantize(CENT, rounding=ROUND_HALF_UP)
        per_item_us = (
            Decimal(total_exact_ns) / Decimal(ITERATIONS) / Decimal("1000")
        ).quantize(CENT, rounding=ROUND_HALF_UP)
        fts_per_query_us = (
            Decimal(fts_elapsed_ns) / Decimal(FTS5_ITERATIONS) / Decimal("1000")
        ).quantize(CENT, rounding=ROUND_HALF_UP)

        print("-" * 94)
        print(f"10.000 lookups SQLite3 (TIPI)     : {lookup_ms:>8} ms")
        print(f"1.000 fallbacks FTS5 (BM25)       : {fts_ms:>8} ms ({fts_per_query_us} µs/consulta | hits={fts_hits})")
        print(f"10.000 cálculos Decimal (perfil)  : {calc_ms:>8} ms")
        print(f"Latência média (lookup + Decimal) : {per_item_us:>8} µs/item (total 10k={total_ms} ms)")
        print(f"Acumulado ilustrativo (10k itens) : CBS=R$ {accumulated_cbs} | IBS=R$ {accumulated_ibs}")
        print("-" * 94)
