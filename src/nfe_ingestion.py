"""Módulo de ingestão frugal de XMLs de NF-e (Nota Fiscal Eletrônica brasileira).

Projetado para pipelines neuro-simbólicos (pré-processamento para inferência CPU-only
com llama.cpp + motor simbólico fiscal) sob restrições estritas de memória
(<= 16 GB RAM total do sistema, baixo overhead de memória com perfilamento dual).

Principais garantias arquiteturais:
- Parsing estritamente em streaming via ``lxml.etree.iterparse`` (eventos ``start`` e ``end``).
- Poda imediata de elementos finalizados e de seus irmãos anteriores na árvore DOM
  (``elem.clear()`` + remoção em ``parent[0]``), mantendo consumo constante O(1).
- Resolução dinâmica de namespaces (``xmlns`` padrão, prefixados, versionados ou ausentes).
- Tipagem estrita via Pydantic v2 com saída JSON enxuta por nota e gerador (``yield``)
  de lotes configuráveis de itens.
- Perfilamento dual de memória: captura simultaneamente o Python Heap (``tracemalloc``)
  e o RSS nativo do processo do SO (``psutil``), mitigando a distorção de visibilidade
  causada pelas alocações nativas em C da ``libxml2``.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import tempfile
import time
import tracemalloc
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, BinaryIO, Literal, Optional

import psutil
from lxml import etree
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

ErrorPolicy = Literal["skip", "raise"]

_TARGET_PROD_TAGS: frozenset[str] = frozenset(
    {"cProd", "xProd", "NCM", "CFOP", "qCom", "vProd"}
)
_HEADER_IDE_TAGS: frozenset[str] = frozenset(
    {"nNF", "serie", "natOp", "tpNF", "dhEmi"}
)
_IGNORED_NAMESPACES: frozenset[str] = frozenset(
    {
        "http://www.w3.org/2000/09/xmldsig#",
    }
)


# ---------------------------------------------------------------------------
# Modelos de saída com tipagem estrita (Pydantic v2)
# ---------------------------------------------------------------------------


class NFeItem(BaseModel):
    """Representação enxuta e estritamente tipada de um item ``<det>/<prod>``."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    nItem: int = Field(..., ge=1, description="Número sequencial do item na NF-e")
    cProd: str = Field(..., min_length=1, description="Código do produto ou serviço")
    xProd: str = Field(..., min_length=1, description="Descrição do produto ou serviço")
    NCM: str = Field(..., min_length=2, description="Código NCM (8 dígitos ou '00')")
    CFOP: str = Field(..., min_length=4, max_length=4, description="Código CFOP (4 dígitos)")
    qCom: Decimal = Field(..., ge=Decimal("0"), description="Quantidade comercial")
    vProd: Decimal = Field(..., ge=Decimal("0"), description="Valor total bruto do item")


class NFeHeader(BaseModel):
    """Cabeçalho fiscal mínimo necessário para contexto neuro-simbólico."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    chNFe: str = Field(default="", description="Chave de acesso de 44 dígitos")
    nNF: str = Field(default="", description="Número da NF-e")
    serie: str = Field(default="", description="Série da NF-e")
    dhEmi: str = Field(default="", description="Data/hora de emissão (dhEmi ou dEmi)")
    natOp: str = Field(default="", description="Natureza da operação")
    tpNF: str = Field(default="", description="Tipo de operação (0=Entrada, 1=Saída)")
    emit_cnpj: str = Field(default="", description="CNPJ/CPF do emitente")
    emit_uf: str = Field(default="", description="UF do emitente")
    dest_uf: str = Field(default="", description="UF do destinatário")
    versao: Optional[str] = Field(default=None, description="Versão do layout infNFe")
    namespace: Optional[str] = Field(
        default=None, description="Namespace XML detectado dinamicamente"
    )


class NFeDocument(BaseModel):
    """Output enxuto por NF-e contendo apenas cabeçalho essencial e itens."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    header: NFeHeader
    items: list[NFeItem]

    def to_lean_json(self) -> str:
        """Serializa a nota em JSON compacto omitindo campos opcionais nulos."""
        return self.model_dump_json(exclude_none=True)


class NFeBatchItem(BaseModel):
    """Unidade atômica entregue nos lotes (batches) para inferência no llama.cpp."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    chNFe: str
    nNF: str
    emit_uf: str
    dest_uf: str
    natOp: str
    tpNF: str
    item: NFeItem
    source_file: Optional[str] = None

    def to_lean_json(self) -> str:
        """Serializa o registro de item em JSON enxuto para prompt/inferência."""
        return self.model_dump_json(exclude_none=True)


# ---------------------------------------------------------------------------
# Utilitários de baixo nível (namespaces dinâmicos e poda de memória)
# ---------------------------------------------------------------------------


def split_tag(tag: object) -> tuple[Optional[str], str]:
    """Extrai dinamicamente ``(namespace_uri, local_name)`` da notação Clark do lxml.

    Suporta tags com namespace padrão (``{uri}NFe``), tags prefixadas (já resolvidas
    pelo libxml2 para ``{uri}NFe``) e tags sem namespace (``NFe``).
    """
    if not isinstance(tag, str):
        return None, ""
    if tag.startswith("{"):
        close_idx = tag.find("}")
        if close_idx != -1:
            return tag[1:close_idx], tag[close_idx + 1 :]
    return None, tag


def _clean_text(text: Optional[str]) -> str:
    return text.strip() if text else ""


def _parse_decimal(raw: str, field_name: str) -> Decimal:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"Campo decimal obrigatório ausente ou vazio: {field_name}")
    try:
        value = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"Valor decimal inválido em {field_name}: {raw!r}") from exc
    if not value.is_finite():
        raise ValueError(f"Valor decimal não finito em {field_name}: {raw!r}")
    return value


def _extract_chave_acesso(inf_nfe_id: Optional[str]) -> str:
    if not inf_nfe_id:
        return ""
    cleaned = inf_nfe_id.strip()
    if cleaned[:3].lower() == "nfe":
        return cleaned[3:]
    return cleaned


def _prune_element(elem: etree._Element) -> None:
    """Libera o elemento finalizado e remove irmãos anteriores do nó pai.

    Sem a remoção dos irmãos anteriores (``del parent[0]``), o lxml mantém referências
    vazias acumuladas na árvore durante ``iterparse``, causando crescimento linear de RAM.
    """
    elem.clear()
    parent = elem.getparent()
    if parent is not None:
        while elem.getprevious() is not None:
            del parent[0]


def _build_header(header_data: dict[str, Optional[str]]) -> NFeHeader:
    return NFeHeader(
        chNFe=header_data.get("chNFe") or "",
        nNF=header_data.get("nNF") or "",
        serie=header_data.get("serie") or "",
        dhEmi=header_data.get("dhEmi") or "",
        natOp=header_data.get("natOp") or "",
        tpNF=header_data.get("tpNF") or "",
        emit_cnpj=header_data.get("emit_cnpj") or "",
        emit_uf=header_data.get("emit_uf") or "",
        dest_uf=header_data.get("dest_uf") or "",
        versao=header_data.get("versao"),
        namespace=header_data.get("namespace"),
    )


def _build_item(n_item: int, item_data: dict[str, str]) -> NFeItem:
    return NFeItem(
        nItem=n_item,
        cProd=item_data.get("cProd", ""),
        xProd=item_data.get("xProd", ""),
        NCM=item_data.get("NCM", ""),
        CFOP=item_data.get("CFOP", ""),
        qCom=_parse_decimal(item_data.get("qCom", ""), "qCom"),
        vProd=_parse_decimal(item_data.get("vProd", ""), "vProd"),
    )


# ---------------------------------------------------------------------------
# Núcleo de parsing frugal com lxml.etree.iterparse ('start' e 'end')
# ---------------------------------------------------------------------------


def _stream_xml_events(
    source: BinaryIO,
) -> Iterator[tuple[Literal["item", "end_nfe"], NFeHeader, Optional[NFeItem]]]:
    """Motor único de streaming XML sobre ``lxml.etree.iterparse``.

    Emite:
    - ``("item", header, item)`` imediatamente ao fechar cada ``<det>`` (após poda da RAM).
    - ``("end_nfe", header, None)`` ao fechar cada ``<infNFe>`` (suporta envelopes ``<enviNFe>``
      com múltiplas notas no mesmo arquivo).
    """
    context = etree.iterparse(
        source,
        events=("start", "end"),
        remove_comments=True,
        remove_pis=True,
        resolve_entities=False,
        no_network=True,
        huge_tree=False,
    )

    path: list[str] = []
    in_inf_nfe = False
    header_data: dict[str, Optional[str]] = {}
    built_header: Optional[NFeHeader] = None
    item_data: dict[str, str] = {}
    current_n_item = 0
    item_counter = 0

    try:
        for event, elem in context:
            ns_uri, local = split_tag(elem.tag)

            if event == "start":
                path.append(local)

                if local == "infNFe" and ns_uri not in _IGNORED_NAMESPACES:
                    in_inf_nfe = True
                    detected_ns = ns_uri
                    if detected_ns is None and elem.nsmap:
                        detected_ns = elem.nsmap.get(None)

                    header_data.clear()
                    header_data["chNFe"] = _extract_chave_acesso(elem.get("Id"))
                    header_data["versao"] = elem.get("versao")
                    header_data["namespace"] = detected_ns
                    built_header = None
                    item_data.clear()
                    item_counter = 0

                elif (
                    in_inf_nfe
                    and local == "det"
                    and ns_uri not in _IGNORED_NAMESPACES
                    and len(path) >= 2
                    and path[-2] == "infNFe"
                ):
                    item_counter += 1
                    raw_n_item = elem.get("nItem")
                    if raw_n_item and raw_n_item.strip().isdigit():
                        current_n_item = int(raw_n_item.strip())
                    else:
                        current_n_item = item_counter
                    item_data.clear()
                    if built_header is None:
                        built_header = _build_header(header_data)

            else:  # event == "end"
                parent_local = path[-2] if len(path) >= 2 else None
                grandparent_local = path[-3] if len(path) >= 3 else None

                to_emit: Optional[
                    tuple[Literal["item", "end_nfe"], NFeHeader, Optional[NFeItem]]
                ] = None

                if in_inf_nfe and ns_uri not in _IGNORED_NAMESPACES:
                    # Cabeçalho: <infNFe>/<ide>
                    if parent_local == "ide" and grandparent_local == "infNFe":
                        if local in _HEADER_IDE_TAGS:
                            header_data[local] = _clean_text(elem.text)
                        elif local == "dEmi" and not header_data.get("dhEmi"):
                            header_data["dhEmi"] = _clean_text(elem.text)

                    # Cabeçalho: <infNFe>/<emit>
                    elif parent_local == "emit" and grandparent_local == "infNFe":
                        if local in ("CNPJ", "CPF") and not header_data.get("emit_cnpj"):
                            header_data["emit_cnpj"] = _clean_text(elem.text)
                    elif parent_local == "enderEmit" and grandparent_local == "emit":
                        if local == "UF":
                            header_data["emit_uf"] = _clean_text(elem.text)

                    # Cabeçalho: <infNFe>/<dest>/<enderDest>
                    elif parent_local == "enderDest" and grandparent_local == "dest":
                        if local == "UF":
                            header_data["dest_uf"] = _clean_text(elem.text)

                    # Item: <infNFe>/<det>/<prod>
                    elif parent_local == "prod" and grandparent_local == "det":
                        if local in _TARGET_PROD_TAGS:
                            item_data[local] = _clean_text(elem.text)

                    # Fechamento de <det>: valida e agenda emissão do item
                    elif local == "det" and parent_local == "infNFe":
                        if built_header is None:
                            built_header = _build_header(header_data)
                        item = _build_item(current_n_item, item_data)
                        item_data.clear()
                        to_emit = ("item", built_header, item)

                    # Fechamento de <infNFe>: finaliza documento atual
                    elif local == "infNFe":
                        final_header = (
                            built_header
                            if built_header is not None
                            else _build_header(header_data)
                        )
                        to_emit = ("end_nfe", final_header, None)
                        in_inf_nfe = False
                        header_data.clear()
                        built_header = None
                        item_data.clear()

                if path:
                    path.pop()

                # Poda obrigatória ANTES do yield para garantir memória liberada mesmo se
                # o consumidor pausar (ex.: durante inferência no llama.cpp).
                _prune_element(elem)

                if to_emit is not None:
                    yield to_emit
    finally:
        del context


# ---------------------------------------------------------------------------
# API Pública: descoberta frugal de arquivos, documentos JSON e lotes (yield)
# ---------------------------------------------------------------------------


def iter_xml_files(directory: str | Path, *, recursive: bool = True) -> Iterator[Path]:
    """Itera sobre caminhos ``.xml`` em streaming usando ``os.scandir`` (sem lista em RAM)."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Diretório não encontrado: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"O caminho informado não é um diretório: {root}")

    stack: list[Path] = [root]
    while stack:
        current_dir = stack.pop()
        with os.scandir(current_dir) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if recursive:
                        stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(
                    ".xml"
                ):
                    yield Path(entry.path)


def parse_nfe_file(
    xml_path: str | Path,
    *,
    on_error: ErrorPolicy = "skip",
) -> Iterator[NFeDocument]:
    """Lê um arquivo XML de NF-e em streaming e gera objetos ``NFeDocument`` enxutos."""
    path = Path(xml_path)
    items_buffer: list[NFeItem] = []

    try:
        with path.open("rb") as fh:
            for kind, header, item in _stream_xml_events(fh):
                if kind == "item" and item is not None:
                    items_buffer.append(item)
                elif kind == "end_nfe":
                    doc = NFeDocument(header=header, items=items_buffer)
                    items_buffer = []
                    yield doc
    except (etree.XMLSyntaxError, ValidationError, ValueError, OSError) as exc:
        if on_error == "raise":
            raise
        logger.warning("Ignorando XML inválido '%s': %s", path, exc)


def iter_nfe_documents(
    directory: str | Path,
    *,
    recursive: bool = True,
    on_error: ErrorPolicy = "skip",
) -> Iterator[NFeDocument]:
    """Gera um ``NFeDocument`` enxuto por vez para todos os XMLs de um diretório."""
    for xml_path in iter_xml_files(directory, recursive=recursive):
        yield from parse_nfe_file(xml_path, on_error=on_error)


def iter_nfe_items_from_file(
    xml_path: str | Path,
    *,
    include_source_file: bool = False,
    on_error: ErrorPolicy = "skip",
) -> Iterator[NFeBatchItem]:
    """Gera itens ``NFeBatchItem`` diretamente no evento de fechamento de cada ``<det>``.

    Não acumula sequer os itens de uma mesma nota na memória: cada ``<det>`` é emitido
    e imediatamente descartado da árvore XML.
    """
    path = Path(xml_path)
    source_name = path.name if include_source_file else None

    try:
        with path.open("rb") as fh:
            for kind, header, item in _stream_xml_events(fh):
                if kind == "item" and item is not None:
                    yield NFeBatchItem(
                        chNFe=header.chNFe,
                        nNF=header.nNF,
                        emit_uf=header.emit_uf,
                        dest_uf=header.dest_uf,
                        natOp=header.natOp,
                        tpNF=header.tpNF,
                        item=item,
                        source_file=source_name,
                    )
    except (etree.XMLSyntaxError, ValidationError, ValueError, OSError) as exc:
        if on_error == "raise":
            raise
        logger.warning("Ignorando XML inválido '%s': %s", path, exc)


def batch_nfe_items(
    directory: str | Path,
    batch_size: int = 32,
    *,
    recursive: bool = True,
    include_source_file: bool = False,
    on_error: ErrorPolicy = "skip",
) -> Iterator[list[NFeBatchItem]]:
    """Gerador (``yield``) que entrega lotes configuráveis de itens para inferência.

    Projetado para alimentar filas/lotes de inferência (como ``llama.cpp``) sem jamais
    carregar o diretório inteiro ou os XMLs completos em RAM.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size deve ser >= 1, recebido: {batch_size}")

    batch: list[NFeBatchItem] = []

    for xml_path in iter_xml_files(directory, recursive=recursive):
        for record in iter_nfe_items_from_file(
            xml_path,
            include_source_file=include_source_file,
            on_error=on_error,
        ):
            batch.append(record)
            if len(batch) == batch_size:
                yield batch
                batch = []

    if batch:
        yield batch


# ---------------------------------------------------------------------------
# Benchmark Dual de Memória: Python Heap (tracemalloc) + RSS Nativo (psutil)
# ---------------------------------------------------------------------------


def _generate_synthetic_nfe_xml(index: int, items_per_nfe: int) -> bytes:
    """Gera um XML de NF-e sintético realista variando declarações de ``xmlns``."""
    variant = index % 4
    chave = f"3526111234567800019955001{index:09d}1{index:08d}9"

    if variant == 0:
        root_open = '<nfeProc xmlns="http://www.portalfiscal.inf.br/nfe" versao="4.00"><NFe>'
        root_close = "</NFe></nfeProc>"
        p = ""
    elif variant == 1:
        root_open = (
            '<nfe:nfeProc xmlns:nfe="http://www.portalfiscal.inf.br/nfe" versao="4.00">'
            "<nfe:NFe>"
        )
        root_close = "</nfe:NFe></nfe:nfeProc>"
        p = "nfe:"
    elif variant == 2:
        root_open = '<NFe xmlns="http://www.portalfiscal.inf.br/nfe/v4.00">'
        root_close = "</NFe>"
        p = ""
    else:
        root_open = "<NFe>"
        root_close = "</NFe>"
        p = ""

    det_blocks: list[str] = []
    for item_idx in range(1, items_per_nfe + 1):
        det_blocks.append(
            f'<{p}det nItem="{item_idx}">'
            f"<{p}prod>"
            f"<{p}cProd>SKU-{index:05d}-{item_idx:03d}</{p}cProd>"
            f"<{p}xProd>COMPONENTE INDUSTRIAL MODELO {item_idx} LOTE {index}</{p}xProd>"
            f"<{p}NCM>84713012</{p}NCM>"
            f"<{p}CFOP>5102</{p}CFOP>"
            f"<{p}uCom>UN</{p}uCom>"
            f"<{p}qCom>{item_idx}.5000</{p}qCom>"
            f"<{p}vUnCom>120.0000</{p}vUnCom>"
            f"<{p}vProd>{item_idx * 120 + 60:.2f}</{p}vProd>"
            f"</{p}prod>"
            f"<{p}imposto>"
            f"<{p}ICMS><{p}ICMS00><{p}orig>0</{p}orig><{p}CST>00</{p}CST>"
            f"<{p}vBC>180.00</{p}vBC><{p}pICMS>18.00</{p}pICMS><{p}vICMS>32.40</{p}vICMS>"
            f"</{p}ICMS00></{p}ICMS>"
            f"<{p}PIS><{p}PISAliq><{p}CST>01</{p}CST><{p}vPIS>2.97</{p}vPIS></{p}PISAliq></{p}PIS>"
            f"<{p}COFINS><{p}COFINSAliq><{p}CST>01</{p}CST><{p}vCOFINS>13.68</{p}vCOFINS>"
            f"</{p}COFINSAliq></{p}COFINS>"
            f"</{p}imposto>"
            f"</{p}det>"
        )

    signature_padding = "A" * 1024
    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"{root_open}"
        f'<{p}infNFe Id="NFe{chave}" versao="4.00">'
        f"<{p}ide>"
        f"<{p}cUF>35</{p}cUF>"
        f"<{p}natOp>VENDA DE MERCADORIA ADQUIRIDA OU RECEBIDA DE TERCEIROS</{p}natOp>"
        f"<{p}mod>55</{p}mod>"
        f"<{p}serie>1</{p}serie>"
        f"<{p}nNF>{index}</{p}nNF>"
        f"<{p}dhEmi>2026-11-30T14:00:00-03:00</{p}dhEmi>"
        f"<{p}tpNF>1</{p}tpNF>"
        f"</{p}ide>"
        f"<{p}emit>"
        f"<{p}CNPJ>12345678000199</{p}CNPJ>"
        f"<{p}xNome>EMPRESA EXEMPLO LTDA</{p}xNome>"
        f"<{p}enderEmit><{p}UF>SP</{p}UF></{p}enderEmit>"
        f"</{p}emit>"
        f"<{p}dest>"
        f"<{p}CNPJ>98765432000188</{p}CNPJ>"
        f"<{p}enderDest><{p}UF>RJ</{p}UF></{p}enderDest>"
        f"</{p}dest>"
        f'{"".join(det_blocks)}'
        f"<{p}total><{p}ICMSTot><{p}vNF>9999.99</{p}vNF></{p}ICMSTot></{p}total>"
        f"</{p}infNFe>"
        '<Signature xmlns="http://www.w3.org/2000/09/xmldsig#">'
        f"<SignatureValue>{signature_padding}</SignatureValue>"
        "</Signature>"
        f"{root_close}"
    )
    return xml_str.encode("utf-8")


def _get_process_rss_bytes(proc: psutil.Process) -> int:
    """Retorna o Resident Set Size (RSS) nativo do processo em bytes (inclui libxml2 C)."""
    return int(proc.memory_info().rss)


def run_ingestion_memory_benchmark(
    *,
    trial_sizes: tuple[int, ...] = (50, 250, 1000),
    items_per_nfe: int = 25,
    batch_size: int = 64,
    output_json_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Executa o benchmark de escalabilidade medindo Python Heap (tracemalloc) + RSS Nativo (psutil).

    Nota metodológica: ``tracemalloc`` observa apenas o alocador interno do CPython e não
    contabiliza alocações C nativas feitas pela ``libxml2`` sob o ``lxml``. A medição
    conjunta via ``psutil.Process.memory_info().rss`` captura o consumo real do processo no SO.
    """
    proc = psutil.Process(os.getpid())
    trials: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="f3tax_nfe_bench_") as tmp_root:
        root_path = Path(tmp_root)

        # 1) Validação das 4 variantes de namespace
        sample_dir = root_path / "sample"
        sample_dir.mkdir()
        for variant_idx in range(4):
            (sample_dir / f"sample_ns_{variant_idx}.xml").write_bytes(
                _generate_synthetic_nfe_xml(variant_idx + 1, items_per_nfe=2)
            )

        sample_docs = list(iter_nfe_documents(sample_dir, on_error="raise"))
        assert len(sample_docs) == 4, "Todas as 4 variantes de namespace devem ser parseadas"
        detected_ns = [doc.header.namespace for doc in sample_docs]

        # Aquecimento (warm-up) fora da medição para estabilizar caches do Python/Pydantic/libxml2
        for _ in batch_nfe_items(sample_dir, batch_size=batch_size, on_error="raise"):
            pass

        if verbose:
            print("=" * 124)
            print("F3-Tax | Benchmark Dual de Memória na Ingestão XML (Python Heap tracemalloc + RSS Nativo psutil/libxml2)")
            print(
                f"Configuração: {items_per_nfe} itens/NF-e | batch_size={batch_size} | "
                f"4 variantes de xmlns | PID={proc.pid}"
            )
            print(f"Namespaces detectados: {detected_ns}")
            print("=" * 124)
            header_line = (
                f"{'XMLs':>6} | {'Disco(MB)':>9} | {'Itens':>7} | {'Lotes':>5} | "
                f"{'Heap Fin(KiB)':>13} | {'Heap Pico(KiB)':>14} | "
                f"{'RSS Base(MiB)':>13} | {'RSS Pico(MiB)':>13} | "
                f"{'RSS ΔPico(MiB)':>14} | {'Tempo(s)':>8}"
            )
            print(header_line)
            print("-" * len(header_line))

        for n_files in trial_sizes:
            trial_dir = root_path / f"trial_{n_files}"
            trial_dir.mkdir()

            total_bytes = 0
            for idx in range(1, n_files + 1):
                payload = _generate_synthetic_nfe_xml(idx, items_per_nfe=items_per_nfe)
                (trial_dir / f"nfe_{idx:05d}.xml").write_bytes(payload)
                total_bytes += len(payload)

            gc.collect()
            rss_baseline_bytes = _get_process_rss_bytes(proc)
            rss_peak_bytes = rss_baseline_bytes

            tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()

            total_items = 0
            total_batches = 0
            for batch in batch_nfe_items(
                trial_dir, batch_size=batch_size, on_error="raise"
            ):
                total_batches += 1
                total_items += len(batch)
                _ = batch[0].item.NCM
                current_rss = _get_process_rss_bytes(proc)
                if current_rss > rss_peak_bytes:
                    rss_peak_bytes = current_rss

            elapsed = time.perf_counter() - t0
            current_heap_bytes, peak_heap_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            rss_final_bytes = _get_process_rss_bytes(proc)
            if rss_final_bytes > rss_peak_bytes:
                rss_peak_bytes = rss_final_bytes

            assert total_items == n_files * items_per_nfe

            disk_mb = total_bytes / (1024 * 1024)
            heap_current_kib = current_heap_bytes / 1024.0
            heap_peak_kib = peak_heap_bytes / 1024.0
            rss_baseline_mib = rss_baseline_bytes / (1024.0 * 1024.0)
            rss_peak_mib = rss_peak_bytes / (1024.0 * 1024.0)
            rss_final_mib = rss_final_bytes / (1024.0 * 1024.0)
            rss_delta_peak_mib = (rss_peak_bytes - rss_baseline_bytes) / (1024.0 * 1024.0)
            rss_delta_final_mib = (rss_final_bytes - rss_baseline_bytes) / (1024.0 * 1024.0)
            throughput_items_s = total_items / elapsed if elapsed > 0 else 0.0

            trial_record = {
                "xml_files": n_files,
                "disk_size_mb": round(disk_mb, 3),
                "total_items": total_items,
                "yielded_batches": total_batches,
                "python_heap_final_kib": round(heap_current_kib, 2),
                "python_heap_peak_kib": round(heap_peak_kib, 2),
                "native_rss_baseline_mib": round(rss_baseline_mib, 3),
                "native_rss_peak_mib": round(rss_peak_mib, 3),
                "native_rss_final_mib": round(rss_final_mib, 3),
                "native_rss_delta_peak_mib": round(rss_delta_peak_mib, 3),
                "native_rss_delta_final_mib": round(rss_delta_final_mib, 3),
                "elapsed_seconds": round(elapsed, 4),
                "throughput_items_per_sec": round(throughput_items_s, 2),
            }
            trials.append(trial_record)

            if verbose:
                print(
                    f"{n_files:>6} | {disk_mb:>9.2f} | {total_items:>7} | {total_batches:>5} | "
                    f"{heap_current_kib:>13.1f} | {heap_peak_kib:>14.1f} | "
                    f"{rss_baseline_mib:>13.2f} | {rss_peak_mib:>13.2f} | "
                    f"{rss_delta_peak_mib:>14.2f} | {elapsed:>8.2f}"
                )

    heap_growth_ratio = (
        trials[-1]["python_heap_peak_kib"] / trials[0]["python_heap_peak_kib"]
        if trials[0]["python_heap_peak_kib"] > 0
        else 1.0
    )
    rss_peak_growth_ratio = (
        trials[-1]["native_rss_peak_mib"] / trials[0]["native_rss_peak_mib"]
        if trials[0]["native_rss_peak_mib"] > 0
        else 1.0
    )
    volume_ratio = trial_sizes[-1] / trial_sizes[0]

    summary = {
        "items_per_nfe": items_per_nfe,
        "batch_size": batch_size,
        "volume_scaling_ratio": volume_ratio,
        "python_heap_peak_growth_ratio": round(heap_growth_ratio, 4),
        "native_rss_peak_growth_ratio": round(rss_peak_growth_ratio, 4),
        "max_python_heap_peak_kib": max(t["python_heap_peak_kib"] for t in trials),
        "max_native_rss_peak_mib": max(t["native_rss_peak_mib"] for t in trials),
        "trials": trials,
    }

    if verbose:
        print("-" * 124)
        print(
            f"Escala de volume: {volume_ratio:.0f}x ({trial_sizes[0]} -> {trial_sizes[-1]} XMLs) | "
            f"Crescimento Pico Python Heap: {heap_growth_ratio:.2f}x "
            f"(máx: {summary['max_python_heap_peak_kib']:.1f} KiB) | "
            f"Crescimento Pico RSS Nativo (libxml2+CPython): {rss_peak_growth_ratio:.2f}x "
            f"(máx: {summary['max_native_rss_peak_mib']:.2f} MiB)"
        )

    assert heap_growth_ratio < 1.5, (
        f"Esperado Python Heap O(1), mas o pico cresceu {heap_growth_ratio:.2f}x"
    )
    assert rss_peak_growth_ratio < 1.5, (
        f"Esperado RSS Nativo limitado, mas o pico cresceu {rss_peak_growth_ratio:.2f}x"
    )

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    repo_root = Path(__file__).resolve().parent.parent
    results_file = repo_root / "results" / "lxml_benchmark_results.json"
    run_ingestion_memory_benchmark(
        trial_sizes=(50, 250, 1000),
        items_per_nfe=25,
        batch_size=64,
        output_json_path=results_file,
        verbose=True,
    )
    print(f"OK: Perfilamento dual (tracemalloc + psutil RSS) salvo em {results_file}")
