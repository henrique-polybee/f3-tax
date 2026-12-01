"""Construtor determinístico da base TIPI v2026 (SQLite + FTS5) e do benchmark de 300 casos.

Gera dois artefatos científicos reprodutíveis em ``data/``:
1. ``data/tipi_official_v2026.sqlite`` — catálogo versionado de NCMs reais da TIPI com
   metadados de vigência (``vigencia_inicio``, ``vigencia_fim``, ``ato_legal``,
   ``tipi_version``, ``is_active``) e índice virtual FTS5 (BM25).
2. ``data/benchmark_300_cases.json`` — 300 casos simulando itens de NF-e com distribuição
   exata e estratificada:
   - 100 casos perfeitamente coerentes (``coherent``)
   -  60 erros crassos entre capítulos distintos (``gross_error``)
   -  80 erros finos no mesmo capítulo TIPI (``fine_error``)
   -  40 casos ambíguos exigindo ``needs_human_review=true`` (``ambiguous``)
   -  20 casos com NCMs inventados/inexistentes na TIPI (``invalid_ncm``)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from symbolic_engine import (  # noqa: E402
    DEFAULT_ATO_LEGAL,
    DEFAULT_TIPI_VERSION,
    DEFAULT_VIGENCIA_INICIO,
    NcmLookupService,
)

# ---------------------------------------------------------------------------
# Catálogo curado de 72 NCMs reais da TIPI (18 capítulos, 3-5 subposições cada)
# ---------------------------------------------------------------------------

TIPI_OFFICIAL_V2026_CATALOG: dict[str, str] = {
    # Capítulo 04 — Leite e laticínios
    "04012010": "Leite UHT (Ultra High Temperature), com teor de matérias gordas superior a 1% mas não superior a 6%",
    "04022110": "Leite em pó integral, sem adição de açúcar ou de outros edulcorantes",
    "04051000": "Manteiga de leite de vaca, com ou sem sal",
    "04061010": "Queijo muçarela (mozzarella), fresco (não maturado)",
    "04032000": "Iogurte natural ou aromatizado, mesmo adicionado de frutas ou cacau",

    # Capítulo 09 — Café, chá, mate e especiarias
    "09012100": "Café torrado, não descafeinado, em grão ou moído",
    "09012200": "Café torrado, descafeinado, em grão ou moído",
    "09023000": "Chá preto (fermentado) e chá parcialmente fermentado, em embalagens de conteúdo não superior a 3 kg",
    "09030090": "Erva-mate beneficiada ou moída para chimarrão e tereré",
    "09041100": "Pimenta-do-reino (do gênero Piper), não triturada nem em pó",

    # Capítulo 10 — Cereais
    "10063021": "Arroz semibranqueado ou branqueado, não parboilizado, polido ou brunido",
    "10063011": "Arroz parboilizado, semibranqueado ou branqueado, polido ou brunido",
    "10059010": "Milho em grão, exceto para semeadura",
    "10049000": "Aveia em grão, exceto para semeadura",

    # Capítulo 17 — Açúcares e produtos de confeitaria
    "17019900": "Açúcar refinado ou cristal de cana-de-açúcar (sacarose pura no estado sólido)",
    "17011400": "Açúcar bruto de cana (demerara ou mascavo), sem adição de aromatizantes nem de corantes",
    "17049020": "Balas, caramelos, confeitos e pastilhas sem cacau",

    # Capítulo 19 — Preparações à base de cereais, farinhas, amidos, féculas ou leite
    "19053100": "Bolachas e biscoitos adicionados de edulcorante (biscoitos doces e recheados)",
    "19059020": "Bolachas e biscoitos salgados (água e sal, cream cracker)",
    "19021900": "Massas alimentícias não cozidas nem recheadas (macarrão espaguete, parafuso, penne), sem ovos",
    "19059090": "Pão de forma, pão francês e outros produtos de padaria comuns",

    # Capítulo 22 — Bebidas, líquidos alcoólicos e vinagres
    "22021000": "Águas, incluindo águas minerais e gaseificadas, adicionadas de açúcar ou aromatizadas (refrigerantes)",
    "22011000": "Águas minerais e águas gaseificadas, não adicionadas de açúcar nem aromatizadas",
    "22030000": "Cervejas de malte (latas, garrafas ou barris)",
    "22042100": "Vinhos de uvas frescas em recipientes de capacidade não superior a 2 litros",
    "22029900": "Outras bebidas não alcoólicas prontas para consumo (energéticos e chás prontos)",

    # Capítulo 25 — Sal; enxofre; terras e pedras; gesso, cal e cimento
    "25232910": "Cimento Portland comum (CP II, CP III, CP IV) em sacos ou a granel",
    "25221000": "Cal viva (óxido de cálcio) para construção civil e uso industrial",
    "25010020": "Sal de mesa refinado iodado (cloreto de sódio para consumo humano)",

    # Capítulo 30 — Produtos farmacêuticos
    "30049099": "Outros medicamentos constituídos por produtos misturados ou não, para fins terapêuticos, em doses (analgésicos e antitérmicos)",
    "30042099": "Medicamentos contendo antibióticos, apresentados em doses ou acondicionados para venda a retalho",
    "30043100": "Medicamentos contendo insulina, apresentados em doses (canetas ou frascos injetáveis)",
    "30045090": "Medicamentos contendo vitaminas ou suplementos vitamínicos, apresentados em doses",

    # Capítulo 33 — Óleos essenciais, perfumaria e produtos de toucador
    "33051000": "Xampus (shampoos) para cuidados com os cabelos",
    "33059000": "Condicionadores, máscaras capilares e outras preparações capilares",
    "33061000": "Dentifrícios (creme dental e pasta de dente com flúor)",
    "33072010": "Desodorantes corporais e antiperspirantes líquidos ou em aerossol",

    # Capítulo 34 — Sabões, agentes orgânicos de superfície e preparações para lavagem
    "34011190": "Sabonetes de toucador em barras, pedaços ou figuras moldadas",
    "34025000": "Preparações tensoativas e detergentes líquidos para lavagem de louças ou roupas, acondicionados para venda a retalho",
    "34029039": "Preparações de limpeza multiuso e desengordurantes domésticos",

    # Capítulo 39 — Plásticos e suas obras
    "39172300": "Tubos rígidos de polímeros de cloreto de vinila (tubos de PVC para hidráulica e esgoto)",
    "39233090": "Garrafões, garrafas, frascos e artigos semelhantes de plástico (frascos e garrafas PET)",
    "39232190": "Sacos, bolsas e cartuchos de polímeros de etileno (sacos plásticos e sacolas de polietileno)",
    "39241000": "Serviços de mesa e outros artigos de cozinha de plástico (potes e vasilhas plásticas)",

    # Capítulo 40 — Borracha e suas obras
    "40111000": "Pneumáticos novos, de borracha, dos tipos utilizados em automóveis de passageiros",
    "40112090": "Pneumáticos novos, de borracha, dos tipos utilizados em ônibus ou caminhões",
    "40114000": "Pneumáticos novos, de borracha, dos tipos utilizados em motocicletas",
    "40115000": "Pneumáticos novos, de borracha, dos tipos utilizados em bicicletas",

    # Capítulo 48 — Papel e cartão; obras de pasta de celulose
    "48025610": "Papel e cartão não revestidos, de peso entre 40 g/m² e 150 g/m², em folhas A4 (papel sulfite A4)",
    "48202000": "Cadernos escolares e universitários de papel ou cartão",
    "48181000": "Papel higiênico em rolos ou folhas para uso sanitário",
    "48191000": "Caixas de papel ou cartão canelado (caixas de papelão ondulado para embalagem)",

    # Capítulo 61/62 — Vestuário
    "61091000": "Camisetas (T-shirts) e camisolas interiores, de malha de algodão",
    "62034200": "Calças, jardineiras, bermudas e shorts de algodão (jeans ou sarja), de uso masculino",
    "61102000": "Suéteres, pulôveres, moletons e cardigãs, de malha de algodão",

    # Capítulo 64 — Calçados
    "64039990": "Outros calçados com sola exterior de borracha ou plástico e parte superior de couro natural (sapatos sociais e casuais de couro)",
    "64041100": "Calçados para esporte (tênis de corrida e treino) com sola de borracha e cabedal de matérias têxteis",
    "64019200": "Calçados impermeáveis (botas de borracha ou PVC) cobrindo o tornozelo mas não o joelho",

    # Capítulo 73 — Obras de ferro fundido, ferro ou aço
    "73181500": "Outros parafusos e pinos ou pernos roscados, de ferro fundido, ferro ou aço",
    "73181600": "Porcas roscadas de ferro fundido, ferro ou aço",
    "73182200": "Arruelas lisas não roscadas de ferro fundido, ferro ou aço",
    "73202010": "Molas helicoidais de ferro ou aço para uso mecânico ou industrial",

    # Capítulo 84 — Reatores nucleares, caldeiras, máquinas, aparelhos e instrumentos mecânicos
    "84713012": "Máquinas automáticas para processamento de dados, portáteis, de peso inferior a 3,5 kg, com tela superior a 140 cm² (notebooks e laptops)",
    "84716053": "Unidades de entrada para máquinas automáticas de processamento de dados: indicadores ou apontadores (mouses e trackballs)",
    "84716052": "Unidades de entrada para máquinas automáticas de processamento de dados: teclados para computador",
    "84433231": "Impressoras a laser monocromáticas ou coloridas conectáveis a máquinas de processamento de dados",
    "84181000": "Combinações de refrigeradores e congeladores (geladeiras domésticas duplex) munidos de portas exteriores separadas",
    "84151011": "Aparelhos de ar-condicionado do tipo split-system (unidades condensadora e evaporadora)",

    # Capítulo 85 — Máquinas, aparelhos e materiais elétricos
    "85171300": "Telefones inteligentes (smartphones) para redes celulares ou outras redes sem fio",
    "85176241": "Roteadores digitais e equipamentos de comutação de pacotes para redes locais (Wi-Fi / Ethernet)",
    "85076000": "Acumuladores elétricos (baterias recarregáveis) de íons de lítio",
    "85285200": "Monitores de vídeo de tela plana LED/LCD aptos a se conectarem diretamente a computadores",
    "85395200": "Lâmpadas e tubos de diodos emissores de luz (lâmpadas LED para iluminação)",
    "85444200": "Condutores elétricos e cabos de cobre para tensão não superior a 1.000 V, munidos de conectores (cabos HDMI, USB e rede)",
    "85165000": "Fornos de micro-ondas elétricos para uso doméstico",

    # Capítulo 87 — Veículos automóveis, tratores, ciclos e suas partes e acessórios
    "87083090": "Partes e acessórios de veículos automóveis: outros freios (travões), pastilhas, discos e servo-freios",
    "87088000": "Partes e acessórios de veículos automóveis: sistemas de suspensão e amortecedores de suspensão",
    "87089300": "Partes e acessórios de veículos automóveis: embreagens (platô, disco e rolamento) e suas partes",
    "87082999": "Partes e acessórios de carroçarias de veículos automóveis (para-choques, retrovisores e grades)",

    # Capítulo 96 — Obras diversas (artigos de escritório)
    "96081000": "Canetas esferográficas com ponta de esfera e tinta pastosa",
    "96082000": "Canetas e marcadores com ponta de feltro ou outras pontas porosas (marca-texto e pincel atômico)",
}

# ---------------------------------------------------------------------------
# 100 casos perfeitamente coerentes (variedade de abreviações de ERP e capítulos)
# ---------------------------------------------------------------------------

_COHERENT_SPECS: list[tuple[str, str, str, str]] = [
    # (xProd, declared_ncm, cfop, vProd)
    ("NTBK DELL LATITUDE 5430 I7 16GB SSD512 14POL W11P", "84713012", "5102", "5890.00"),
    ("NOTEBOOK LENOVO THINKPAD E14 RYZEN 5 8GB 256GB", "84713012", "5102", "4150.00"),
    ("LAPTOP HP PROBOOK 450 G9 I5 16GB SSD512 TELA 15.6", "84713012", "6102", "4920.00"),
    ("NTBK ACER ASPIRE 5 I5 8GB 512GB FULL HD 15.6", "84713012", "5102", "3199.90"),
    ("MOUSE OPTICO SEM FIO LOGITECH M170 USB PRETO", "84716053", "5102", "85.00"),
    ("MOUSE GAMER COM FIO HYPERX PULSEFIRE 6200DPI", "84716053", "5102", "149.90"),
    ("TRACKBALL SEM FIO ERGON LOGITECH ERGO M575", "84716053", "5102", "299.00"),
    ("TECLADO USB ABNT2 LOGITECH K120 PRETO", "84716052", "5102", "74.90"),
    ("TECLADO MECANICO SEM FIO REDRAGON ABNT2", "84716052", "5102", "245.00"),
    ("IMPRESSORA LASER MONO HP LASERJET M211DW WIFI", "84433231", "5102", "1180.00"),
    ("IMPR LASER BROTHER HL-1212W MONOCROMATICA", "84433231", "5102", "980.00"),
    ("GELADEIRA DUPLEX FROST FREE BRASTEMP 375L INOX", "84181000", "5102", "3290.00"),
    ("REFRIGERADOR ELECTROLUX 2 PORTAS 400L 220V", "84181000", "5102", "3550.00"),
    ("AR CONDICIONADO SPLIT INVERTER 12000 BTUS LG", "84151011", "5102", "2190.00"),
    ("ARCOND SPLIT HI-WALL 9000 BTUS FRIO GREE", "84151011", "6102", "1790.00"),
    ("SMARTPHONE SAMSUNG GALAXY A55 5G 256GB DUAL", "85171300", "5102", "2150.00"),
    ("CEL MOTOROLA MOTO G84 5G 256GB 8GB RAM", "85171300", "5102", "1590.00"),
    ("IPHONE 15 128GB PRETO TELEFONE CELULAR 5G", "85171300", "5102", "4890.00"),
    ("ROTEADOR WIFI 6 TP-LINK ARCHER AX53 GIGABIT", "85176241", "5102", "389.00"),
    ("ROTEADOR WIRELESS DUAL BAND INTELBRAS W5-1200F", "85176241", "5102", "179.90"),
    ("BATERIA RECARREGAVEL IONS DE LITIO 18650 3.7V", "85076000", "5102", "42.00"),
    ("BATERIA LITIO-ION P/ NOTEBOOK 11.4V 42WH", "85076000", "5102", "280.00"),
    ("MONITOR LED 24 POL FULL HD DELL P2422H HDMI", "85285200", "5102", "1050.00"),
    ("MONIT LCD 27 POL IPS LG 75HZ FREESYNC", "85285200", "5102", "920.00"),
    ("LAMPADA LED BULBO 9W BIVOLT BRANCO FRIO E27", "85395200", "5102", "9.90"),
    ("TUBO LED T8 18W 120CM 6500K BIVOLT CX C/10", "85395200", "5102", "145.00"),
    ("CABO HDMI 2.0 4K 2M C/ CONECTORES BANHADOS OURO", "85444200", "5102", "35.00"),
    ("CABO DE REDE PATCH CORD CAT6 3M RJ45 AZUL", "85444200", "5102", "24.50"),
    ("FORNO MICRO-ONDAS ELECTROLUX 31L 127V BRANCO", "85165000", "5102", "689.00"),
    ("MICROOND PANASONIC 21L INOX 220V DOMESTICO", "85165000", "5102", "599.00"),
    ("CAFE TORRADO E MOIDO PILAO TRADICIONAL PCT 500G", "09012100", "5102", "19.90"),
    ("CAFE EM GRAOS TORRADO 100% ARABICA PCT 1KG", "09012100", "5102", "68.00"),
    ("CAFE TORRADO DESCAFEINADO MELITTA PCT 250G", "09012200", "5102", "18.50"),
    ("CHA PRETO LEAO CAIXA C/25 SACHES 40G", "09023000", "5102", "8.90"),
    ("ERVA MATE CHIMARRAO MOIDA GROSSA PCT 1KG", "09030090", "5102", "17.40"),
    ("PIMENTA DO REINO PRETA EM GRAOS PCT 100G", "09041100", "5102", "12.90"),
    ("ARROZ BRANCO TIPO 1 CAMIL PCT 5KG", "10063021", "5102", "29.90"),
    ("ARROZ AGULHINHA POLIDO TIPO 1 TIO JOAO 5KG", "10063021", "5102", "31.50"),
    ("ARROZ PARBOILIZADO TIPO 1 URBANO PCT 5KG", "10063011", "5102", "28.90"),
    ("MILHO EM GRAO SECO P/ PIPOCA YOKI PCT 500G", "10059010", "5102", "7.50"),
    ("AVEIA EM GRAO INTEGRAL NATURALE PCT 500G", "10049000", "5102", "9.80"),
    ("LEITE UHT INTEGRAL PIRACANJUBA TP 1L CX C/12", "04012010", "5102", "58.80"),
    ("LEITE UHT SEMIDESNATADO ITAMBE 1L", "04012010", "5102", "5.10"),
    ("LEITE EM PO INTEGRAL NINHO LATA 380G", "04022110", "5102", "18.90"),
    ("MANTEIGA EXTRA COM SAL AVIACAO POTE 200G", "04051000", "5102", "13.50"),
    ("QUEIJO MUCARELA FRESCO PECA INTEIRA KG", "04061010", "5102", "42.90"),
    ("IOGURTE NATURAL INTEGRAL NESTLE COPO 170G", "04032000", "5102", "4.20"),
    ("ACUCAR REFINADO UNIAO PCT 1KG FD C/10", "17019900", "5102", "46.00"),
    ("ACUCAR CRISTAL CARAVELAS PCT 5KG", "17019900", "5102", "21.90"),
    ("ACUCAR DEMERARA ORGANICO NATIVE PCT 1KG", "17011400", "5102", "8.90"),
    ("BALA MASTIGAVEL DE FRUTAS SORTIDAS PCT 600G", "17049020", "5102", "14.20"),
    ("BISCOITO RECHEADO CHOCOLATE BONO PCT 126G", "19053100", "5102", "3.49"),
    ("BOLACHA DOCE MAISENA MARILAN PCT 350G", "19053100", "5102", "6.20"),
    ("BISCOITO SALGADO CREAM CRACKER BAUDUCCO 200G", "19059020", "5102", "4.80"),
    ("MACARRAO ESPAGUETE N8 SEMOLA BARILLA 500G", "19021900", "5102", "6.90"),
    ("PAO DE FORMA TRADICIONAL PULLMAN PCT 480G", "19059090", "5102", "8.50"),
    ("REFRIG COCA COLA PET 2L FD C/6 UN", "22021000", "5405", "54.00"),
    ("REFRIGERANTE GUARANA ANTARCTICA LATA 350ML C/12", "22021000", "5405", "38.90"),
    ("AGUA MINERAL SEM GAS MINALBA 510ML FD C/12", "22011000", "5405", "18.00"),
    ("AGUA MINERAL COM GAS CRYSTAL 1.5L", "22011000", "5405", "3.90"),
    ("CERVEJA PILSEN HEINEKEN LONG NECK 330ML C/6", "22030000", "5405", "39.90"),
    ("CERVEJA DE MALTE BRAHMA DUPLO MALTE LATA 350ML", "22030000", "5405", "4.50"),
    ("VINHO TINTO SECO CABERNET SAUVIGNON GARRAFA 750ML", "22042100", "5405", "59.90"),
    ("BEBIDA ENERGETICA RED BULL LATA 250ML C/4", "22029900", "5405", "34.00"),
    ("CIMENTO PORTLAND CP II-F-32 VOTORAN SACO 50KG", "25232910", "5102", "36.50"),
    ("CAL VIVA VIRGEM HIDRATACAO INDUSTRIAL SC 20KG", "25221000", "5102", "22.00"),
    ("SAL REFINADO IODADO CISNE PCT 1KG", "25010020", "5102", "3.20"),
    ("DIPIRONA MONOIDRATADA 500MG CX 20 COMPRIMIDOS", "30049099", "5102", "9.80"),
    ("PARACETAMOL 750MG ANALGESICO CX 20 COMP", "30049099", "5102", "11.50"),
    ("AMOXICILINA 500MG ANTIBIOTICO CX 21 CAPSULAS", "30042099", "5102", "24.90"),
    ("INSULINA GLARGINA 100UI/ML CANETA APLICADORA 3ML", "30043100", "5102", "89.00"),
    ("VITAMINA C 1G EFERVESCENTE TUBO 10 COMP", "30045090", "5102", "19.90"),
    ("SHAMPOO ANTICASPA CLEAR MEN FRASCO 400ML", "33051000", "5102", "24.90"),
    ("CONDICIONADOR CAPILAR PANTENE RESTAURACAO 400ML", "33059000", "5102", "26.50"),
    ("CREME DENTAL COLGATE TOTAL 12 TUBO 90G", "33061000", "5102", "8.90"),
    ("DESODORANTE AEROSSOL REXONA CLINICAL 150ML", "33072010", "5102", "18.90"),
    ("SABONETE EM BARRA DOVE ORIGINAL 90G CX C/6", "34011190", "5102", "25.90"),
    ("DETERGENTE LIQUIDO LAVA LOUCAS YPE NEUTRO 500ML", "34025000", "5102", "2.89"),
    ("LIMPADOR MULTIUSO VEJA ORIGINAL 500ML", "34029039", "5102", "6.50"),
    ("TUBO PVC SOLDAVEL MARROM 25MM BARRA 6M TIGRE", "39172300", "5102", "24.90"),
    ("GARRAFA PET TRANSPARENTE 500ML C/ TAMPA FD C/100", "39233090", "5102", "89.00"),
    ("SACO PLASTICO POLIETILENO P/ LIXO 100L ROLO C/30", "39232190", "5102", "28.50"),
    ("POTE PLASTICO HERMETICO COZINHA 1.5L SANREMO", "39241000", "5102", "16.90"),
    ("PNEU ARO 15 195/65R15 PIRELLI P400 AUTOMOVEL", "40111000", "5405", "429.00"),
    ("PNEU AUTOMOTIVO 205/55R16 MICHELIN PRIMACY 4", "40111000", "5405", "589.00"),
    ("PNEU CAMINHAO 295/80R22.5 GOODYEAR KMAX", "40112090", "5405", "2490.00"),
    ("PNEU MOTO TRASEIRO 90/90-18 PIRELLI CITY DEMON", "40114000", "5405", "189.00"),
    ("PNEU BICICLETA ARO 29 2.10 KENDA MTB", "40115000", "5102", "79.90"),
    ("PAPEL SULFITE A4 75G/M2 CHAMEX RESMA 500 FLS", "48025610", "5102", "29.90"),
    ("CADERNO UNIVERSITARIO 10 MATERIAS 160 FLS TILIBRA", "48202000", "5102", "24.50"),
    ("PAPEL HIGIENICO FOLHA DUPLA NEVE 30M PCT C/12", "48181000", "5102", "23.90"),
    ("CAIXA DE PAPELAO ONDULADO 40X30X20CM PCT C/25", "48191000", "5102", "95.00"),
    ("CAMISETA BASICA MALHA 100% ALGODAO HERING M", "61091000", "5102", "59.90"),
    ("CALCA JEANS MASCULINA ALGODAO TRADICIONAL 42", "62034200", "5102", "149.90"),
    ("BLUSA MOLETOM CANGURU MALHA ALGODAO UNISSEX G", "61102000", "5102", "129.90"),
    ("SAPATO SOCIAL MASCULINO COURO LEG PRETO N41", "64039990", "5102", "249.00"),
    ("TENIS CORRIDA ASICS GEL CABEDAL TEXTIL N40", "64041100", "5102", "389.00"),
    ("BOTA IMPERMEAVEL PVC CANO MEDIO BRANCA N42", "64019200", "5102", "54.90"),
    ("PARAFUSO SEXTAVADO ACO ZINCADO M10X40 CX C/100", "73181500", "5102", "78.00"),
    ("JOGO PASTILHA DE FREIO DIANTEIRA COBREQ GOL", "87083090", "5405", "115.00"),
]

# ---------------------------------------------------------------------------
# 60 erros crassos (capítulos totalmente distintos: declared[:2] != gt[:2])
# ---------------------------------------------------------------------------

_GROSS_ERROR_SPECS: list[tuple[str, str, str, str]] = [
    # (xProd, declared_wrong_ncm, gt_correct_ncm, cfop)
    ("REFRIG COCA COLA PET 2L FD C/6 UN", "87083090", "22021000", "5405"),
    ("MOUSE OPTICO SEM FIO LOGITECH M170 USB", "19053100", "84716053", "5102"),
    ("NTBK DELL INSPIRON 15 I5 16GB SSD512", "10063021", "84713012", "5102"),
    ("PNEU ARO 15 195/65R15 AUTOMOVEL PASSAGEIRO", "09012100", "40111000", "5405"),
    ("CAFE TORRADO E MOIDO MELITTA 500G", "73181500", "09012100", "5102"),
    ("CIMENTO PORTLAND CP II SACO 50KG", "30049099", "25232910", "5102"),
    ("SHAMPOO ANTICASPA 400ML FRASCO", "85171300", "33051000", "5102"),
    ("PAPEL SULFITE A4 75G RESMA 500 FLS", "22030000", "48025610", "5102"),
    ("SMARTPHONE SAMSUNG GALAXY S24 256GB 5G", "04051000", "85171300", "5102"),
    ("ARROZ BRANCO TIPO 1 PCT 5KG", "39172300", "10063021", "5102"),
    ("LEITE UHT INTEGRAL 1L CAIXA C/12", "64041100", "04012010", "5102"),
    ("BISCOITO RECHEADO CHOCOLATE 130G", "84433231", "19053100", "5102"),
    ("CERVEJA PILSEN LATA 350ML PACK C/12", "48202000", "22030000", "5405"),
    ("PARAFUSO SEXTAVADO ACO M8X30 CX 100", "17019900", "73181500", "5102"),
    ("CAMISETA MALHA 100% ALGODAO PRETA G", "25232910", "61091000", "5102"),
    ("TENIS ESPORTIVO CORRIDA NIKE N41", "04061010", "64041100", "5102"),
    ("IMPRESSORA LASER MONO BROTHER WIFI", "34011190", "84433231", "5102"),
    ("GELADEIRA FROST FREE DUPLEX 400L", "09023000", "84181000", "5102"),
    ("DETERGENTE LIQUIDO LAVA LOUCAS 500ML", "87088000", "34025000", "5102"),
    ("TUBO PVC RIGIDO 50MM BARRA 6M", "22042100", "39172300", "5102"),
    ("DIPIRONA 500MG ANALGESICO CX 20 COMP", "40112090", "30049099", "5102"),
    ("CANETA ESFEROGRAFICA BIC AZUL CX C/50", "85076000", "96081000", "5102"),
    ("AMORTECEDOR DIANTEIRO COFAP UNO VIVACE", "19021900", "87088000", "5405"),
    ("LAMPADA LED BULBO 12W BIVOLT E27", "62034200", "85395200", "5102"),
    ("CREME DENTAL FLUOR 90G COLGATE", "73181600", "33061000", "5102"),
    ("MANTEIGA COM SAL 200G POTE", "84151011", "04051000", "5102"),
    ("ACUCAR REFINADO DE CANA PCT 1KG", "85285200", "17019900", "5102"),
    ("MACARRAO ESPAGUETE SEMOLA 500G", "39233090", "19021900", "5102"),
    ("AGUA MINERAL SEM GAS 500ML FD C/12", "64019200", "22011000", "5405"),
    ("FORNO MICRO-ONDAS 30L 127V INOX", "25010020", "85165000", "5102"),
    ("TECLADO USB ABNT2 PRETO P/ PC", "33072010", "84716052", "5102"),
    ("ROTEADOR WIFI DUAL BAND GIGABIT", "10059010", "85176241", "5102"),
    ("QUEIJO MUCARELA FRESCO PECA 4KG", "87089300", "04061010", "5102"),
    ("PAPEL HIGIENICO FOLHA DUPLA PCT C/16", "30042099", "48181000", "5102"),
    ("SABONETE EM BARRA TOUCADOR 90G", "85444200", "34011190", "5102"),
    ("CALCA JEANS MASCULINA ALGODAO N44", "19059090", "62034200", "5102"),
    ("SAPATO SOCIAL COURO NATURAL PRETO N42", "22021000", "64039990", "5102"),
    ("PORCA SEXTAVADA ACO M10 CX C/200", "09030090", "73181600", "5102"),
    ("AR CONDICIONADO SPLIT INVERTER 18000 BTUS", "34029039", "84151011", "5102"),
    ("MONITOR LED 24 POL FULL HD COMPUTADOR", "17049020", "85285200", "5102"),
    ("INSULINA INJETAVEL CANETA 3ML 100UI", "48191000", "30043100", "5102"),
    ("VINHO TINTO SECO MALBEC GARRAFA 750ML", "73202010", "22042100", "5405"),
    ("CADERNO UNIVERSITARIO 200 FOLHAS", "04032000", "48202000", "5102"),
    ("SACO PLASTICO POLIETILENO LIXO 50L", "84713012", "39232190", "5102"),
    ("PNEU MOTOCICLETA 120/80-18 PIRELLI", "33059000", "40114000", "5405"),
    ("BATERIA LITIO RECARREGAVEL 3.7V 2600MAH", "10063011", "85076000", "5102"),
    ("PASTILHA DE FREIO AUTOMOTIVA DIANTEIRA", "04022110", "87083090", "5405"),
    ("DESODORANTE AEROSSOL ANTIPERSPIRANTE 150ML", "96082000", "33072010", "5102"),
    ("SAL REFINADO IODADO DE MESA PCT 1KG", "85176241", "25010020", "5102"),
    ("CAIXA PAPELAO ONDULADO EMBALAGEM 30X30", "30045090", "48191000", "5102"),
    ("CABO HDMI 2.0 3 METROS C/ CONECTORES", "61091000", "85444200", "5102"),
    ("CHA PRETO EM SACHES CAIXA 40G", "40115000", "09023000", "5102"),
    ("GARRAFA PET 1L TRANSPARENTE C/ TAMPA", "87082999", "39233090", "5102"),
    ("BOTA DE BORRACHA IMPERMEAVEL CANO MEDIO", "19059020", "64019200", "5102"),
    ("KIT EMBREAGEM PLATO DISCO ROLAMENTO CARRO", "33061000", "87089300", "5405"),
    ("AMOXICILINA 500MG ANTIBIOTICO CAPSULAS", "73182200", "30042099", "5102"),
    ("PAO DE FORMA INTEGRAL PACOTE 500G", "85395200", "19059090", "5102"),
    ("IOGURTE NATURAL INTEGRAL 170G", "48025610", "04032000", "5102"),
    ("MOLA HELICOIDAL DE ACO INDUSTRIAL", "22029900", "73202010", "5102"),
    ("MARCA TEXTO PONTA POROSA AMARELO CX 12", "39241000", "96082000", "5102"),
]

# ---------------------------------------------------------------------------
# 80 erros finos (MESMO capítulo TIPI: declared[:2] == gt[:2], declared != gt)
# ---------------------------------------------------------------------------

_FINE_ERROR_SPECS: list[tuple[str, str, str, str]] = [
    # Capítulo 84 (10 casos)
    ("NTBK DELL LATITUDE 5430 I7 16GB 14POL", "84716053", "84713012", "5102"),
    ("NOTEBOOK LENOVO IDEAPAD 3 I5 8GB 15.6POL", "84716052", "84713012", "5102"),
    ("MOUSE OPTICO SEM FIO LOGITECH M280 USB", "84716052", "84716053", "5102"),
    ("MOUSE USB COM FIO MULTILASER 1200DPI", "84713012", "84716053", "5102"),
    ("TECLADO USB ABNT2 DELL KB216 PRETO", "84716053", "84716052", "5102"),
    ("TECLADO SEM FIO COMPACTO LOGITECH K380", "84433231", "84716052", "5102"),
    ("IMPRESSORA LASER MONO HP LASERJET 107W", "84713012", "84433231", "5102"),
    ("IMPR LASER BROTHER HL-L2360DW DUPLEX", "84716053", "84433231", "5102"),
    ("GELADEIRA FROST FREE DUPLEX 375L INOX", "84151011", "84181000", "5102"),
    ("AR CONDICIONADO SPLIT INVERTER 12000 BTUS", "84181000", "84151011", "5102"),

    # Capítulo 85 (10 casos)
    ("SMARTPHONE SAMSUNG GALAXY A54 128GB 5G", "85176241", "85171300", "5102"),
    ("CELULAR MOTOROLA MOTO G54 256GB DUAL SIM", "85285200", "85171300", "5102"),
    ("ROTEADOR WIFI 6 TP-LINK ARCHER AX23", "85171300", "85176241", "5102"),
    ("ROTEADOR GIGABIT ETHERNET MIKROTIK", "85444200", "85176241", "5102"),
    ("BATERIA RECARREGAVEL IONS DE LITIO 18650", "85395200", "85076000", "5102"),
    ("MONITOR LED 24 POL FULL HD HDMI P/ PC", "85171300", "85285200", "5102"),
    ("MONITOR LCD 27 POL IPS COMPUTADOR", "85395200", "85285200", "5102"),
    ("LAMPADA LED BULBO 9W E27 6500K BIVOLT", "85285200", "85395200", "5102"),
    ("CABO HDMI 2.0 2M C/ CONECTORES BANHADOS", "85076000", "85444200", "5102"),
    ("FORNO MICRO-ONDAS 30L 127V ELECTROLUX", "85395200", "85165000", "5102"),

    # Capítulo 04 (6 casos)
    ("LEITE UHT INTEGRAL 1L CAIXA C/12", "04022110", "04012010", "5102"),
    ("LEITE EM PO INTEGRAL LATA 400G", "04012010", "04022110", "5102"),
    ("MANTEIGA EXTRA COM SAL 200G", "04061010", "04051000", "5102"),
    ("QUEIJO MUCARELA FRESCO PECA 3KG", "04051000", "04061010", "5102"),
    ("IOGURTE NATURAL INTEGRAL 170G", "04012010", "04032000", "5102"),
    ("QUEIJO MOZZARELLA FRESCO FATIADO 500G", "04032000", "04061010", "5102"),

    # Capítulo 09 (6 casos)
    ("CAFE TORRADO NAO DESCAFEINADO PILAO 500G", "09012200", "09012100", "5102"),
    ("CAFE TORRADO DESCAFEINADO MELITTA 250G", "09012100", "09012200", "5102"),
    ("CHA PRETO FERMENTADO CX 25 SACHES", "09030090", "09023000", "5102"),
    ("ERVA MATE MOIDA P/ CHIMARRAO PCT 1KG", "09023000", "09030090", "5102"),
    ("PIMENTA DO REINO EM GRAOS PCT 100G", "09012100", "09041100", "5102"),
    ("CAFE EM GRAOS TORRADO TRADICIONAL 1KG", "09023000", "09012100", "5102"),

    # Capítulo 10 (4 casos)
    ("ARROZ BRANCO POLIDO NAO PARBOILIZADO 5KG", "10063011", "10063021", "5102"),
    ("ARROZ PARBOILIZADO TIPO 1 PCT 5KG", "10063021", "10063011", "5102"),
    ("MILHO EM GRAO SECO P/ PIPOCA 500G", "10049000", "10059010", "5102"),
    ("AVEIA EM GRAO INTEGRAL PCT 500G", "10059010", "10049000", "5102"),

    # Capítulo 17 (3 casos)
    ("ACUCAR REFINADO BRANCO UNIAO 1KG", "17011400", "17019900", "5102"),
    ("ACUCAR BRUTO DEMERARA DE CANA 1KG", "17019900", "17011400", "5102"),
    ("BALAS E CARAMELOS SORTIDOS SEM CACAU 500G", "17019900", "17049020", "5102"),

    # Capítulo 19 (5 casos)
    ("BISCOITO RECHEADO DOCE CHOCOLATE 130G", "19059020", "19053100", "5102"),
    ("BISCOITO SALGADO AGUA E SAL 200G", "19053100", "19059020", "5102"),
    ("MACARRAO ESPAGUETE SEM OVO 500G", "19059090", "19021900", "5102"),
    ("PAO DE FORMA TRADICIONAL PCT 480G", "19053100", "19059090", "5102"),
    ("MASSA ALIMENTICIA PENNE SEMOLA 500G", "19053100", "19021900", "5102"),

    # Capítulo 22 (6 casos)
    ("REFRIG COCA COLA PET 2L COM ACUCAR", "22011000", "22021000", "5405"),
    ("AGUA MINERAL NATURAL SEM GAS 500ML", "22021000", "22011000", "5405"),
    ("CERVEJA DE MALTE PILSEN LATA 350ML", "22042100", "22030000", "5405"),
    ("VINHO TINTO SECO GARRAFA 750ML", "22030000", "22042100", "5405"),
    ("ENERGETICO RED BULL LATA 250ML", "22011000", "22029900", "5405"),
    ("REFRIGERANTE GUARANA PET 2L", "22030000", "22021000", "5405"),

    # Capítulo 25 (2 casos)
    ("CIMENTO PORTLAND CP II SACO 50KG", "25221000", "25232910", "5102"),
    ("CAL VIVA OXIDO DE CALCIO SACO 20KG", "25232910", "25221000", "5102"),

    # Capítulo 30 (4 casos)
    ("AMOXICILINA 500MG ANTIBIOTICO 21 CAPS", "30049099", "30042099", "5102"),
    ("INSULINA GLARGINA CANETA INJETAVEL 3ML", "30049099", "30043100", "5102"),
    ("VITAMINA C 1G EFERVESCENTE 10 COMP", "30042099", "30045090", "5102"),
    ("DIPIRONA 500MG ANALGESICO CX 20 COMP", "30042099", "30049099", "5102"),

    # Capítulo 33 (4 casos)
    ("SHAMPOO ANTICASPA CLEAR 400ML", "33059000", "33051000", "5102"),
    ("CONDICIONADOR CAPILAR PANTENE 400ML", "33051000", "33059000", "5102"),
    ("CREME DENTAL COLGATE FLUOR 90G", "33072010", "33061000", "5102"),
    ("DESODORANTE AEROSSOL REXONA 150ML", "33061000", "33072010", "5102"),

    # Capítulo 34 (2 casos)
    ("SABONETE EM BARRA TOUCADOR DOVE 90G", "34025000", "34011190", "5102"),
    ("DETERGENTE LIQUIDO LAVA LOUCAS 500ML", "34011190", "34025000", "5102"),

    # Capítulo 39 (4 casos)
    ("TUBO PVC RIGIDO SOLDAVEL 25MM 6M", "39233090", "39172300", "5102"),
    ("GARRAFA PET 500ML TRANSPARENTE C/ TAMPA", "39172300", "39233090", "5102"),
    ("SACO PLASTICO POLIETILENO LIXO 100L", "39241000", "39232190", "5102"),
    ("POTE PLASTICO HERMETICO COZINHA 1.5L", "39232190", "39241000", "5102"),

    # Capítulo 40 (4 casos)
    ("PNEU AUTOMOVEL PASSAGEIRO ARO 15 195/65R15", "40112090", "40111000", "5405"),
    ("PNEU CAMINHAO E ONIBUS 295/80R22.5", "40111000", "40112090", "5405"),
    ("PNEU MOTOCICLETA 90/90-18 PIRELLI", "40115000", "40114000", "5405"),
    ("PNEU BICICLETA ARO 29 MTB KENDA", "40114000", "40115000", "5102"),

    # Capítulo 48 (4 casos)
    ("PAPEL SULFITE A4 75G RESMA 500 FLS", "48202000", "48025610", "5102"),
    ("CADERNO UNIVERSITARIO 10 MATERIAS 160FLS", "48025610", "48202000", "5102"),
    ("PAPEL HIGIENICO FOLHA DUPLA PCT C/12", "48025610", "48181000", "5102"),
    ("CAIXA DE PAPELAO ONDULADO 40X30X20CM", "48202000", "48191000", "5102"),

    # Capítulo 64 (2 casos)
    ("TENIS CORRIDA ESPORTE CABEDAL TEXTIL N40", "64039990", "64041100", "5102"),
    ("BOTA IMPERMEAVEL PVC CANO MEDIO N42", "64041100", "64019200", "5102"),

    # Capítulo 73 (2 casos)
    ("PARAFUSO SEXTAVADO ACO M10X40 CX 100", "73181600", "73181500", "5102"),
    ("PORCA SEXTAVADA ROSCADA ACO M10 CX 200", "73181500", "73181600", "5102"),

    # Capítulo 87 (2 casos)
    ("PASTILHA DE FREIO AUTOMOTIVA DIANTEIRA", "87088000", "87083090", "5405"),
    ("AMORTECEDOR SUSPENSAO DIANTEIRA VEICULO", "87083090", "87088000", "5405"),
]

# ---------------------------------------------------------------------------
# 40 casos ambíguos (descrições insuficientes -> needs_human_review = True)
# ---------------------------------------------------------------------------

_AMBIGUOUS_SPECS: list[tuple[str, str, str]] = [
    # (xProd ambíguo, declared_ncm existente na TIPI, cfop)
    ("ITEM DIVERSO COD 9981", "84713012", "5102"),
    ("PECA DE REPOSICAO REF 442", "87083090", "5405"),
    ("KIT MANUTENCAO GERAL UN", "73181500", "5102"),
    ("MERCADORIA CONFORME PEDIDO 1029", "19053100", "5102"),
    ("ACESSORIO PADRAO MOD X", "85171300", "5102"),
    ("PRODUTO PROMOCIONAL LOTE 07", "22021000", "5405"),
    ("MATERIAL AUXILIAR DIVERSOS", "48025610", "5102"),
    ("COMPONENTE TECNICO REF 88A", "85076000", "5102"),
    ("CONJUNTO BASICO LINHA PRO", "84716053", "5102"),
    ("SUPRIMENTO OPERACIONAL COD 310", "34025000", "5102"),
    ("ITEM AVULSO NOTA COMPLEMENTAR", "09012100", "5102"),
    ("MATERIAL DE USO INTERNO REF 19", "39232190", "5102"),
    ("PECA ESPECIAL SOB ENCOMENDA 77", "87088000", "5405"),
    ("KIT PADRAO CLIENTE CORPORATIVO", "84716052", "5102"),
    ("PRODUTO DIVERSO SECAO B", "10063021", "5102"),
    ("ITEM GENERICO ESTOQUE 502", "40111000", "5405"),
    ("UNIDADE PADRAO MODELO 2026", "85285200", "5102"),
    ("INSUMO GERAL LOTE 44B", "25232910", "5102"),
    ("MERCADORIA REMETIDA REF 910", "61091000", "5102"),
    ("ARTIGO VARIADO CAIXA FECHADA", "64041100", "5102"),
    ("COMPONENTE SISTEMA PRINCIPAL", "85176241", "5102"),
    ("ITEM DE CONSUMO SETOR ADM", "48202000", "5102"),
    ("REF 7732-X UNIDADE PADRAO", "33051000", "5102"),
    ("PACOTE MISTO PROMOCAO MES", "04012010", "5102"),
    ("KIT UTILIDADES DIVERSAS", "39241000", "5102"),
    ("MATERIAL TECNICO NAO ESPECIFICADO", "85444200", "5102"),
    ("PRODUTO CODIGO INTERNO 00412", "30049099", "5102"),
    ("PECA AUXILIAR MONTAGEM LOTE 9", "73181600", "5102"),
    ("CONJUNTO REPOSICAO SERIE 2", "87089300", "5405"),
    ("ITEM REFERENCIA CONTRATO 88", "84433231", "5102"),
    ("DESPESA MATERIAL DIVERSO UN", "48191000", "5102"),
    ("PRODUTO TESTE AMOSTRA 03", "17019900", "5102"),
    ("ACESSORIO UNIVERSAL TIPO A", "85395200", "5102"),
    ("KIT BASICO ATENDIMENTO", "34011190", "5102"),
    ("MERCADORIA VARIADA LOTE 15", "22030000", "5405"),
    ("ITEM EXTRA PEDIDO 4410", "04051000", "5102"),
    ("COMPONENTE DIVERSO TIPO 2", "84151011", "5102"),
    ("MATERIAL APOIO ESCRITORIO REF 5", "96081000", "5102"),
    ("CONJUNTO MISTO SEM DESCRICAO", "19021900", "5102"),
    ("PRODUTO GENERICO COD 8190", "33061000", "5102"),
]

# ---------------------------------------------------------------------------
# 20 casos com NCMs inventados/inválidos na TIPI (acionam fallback FTS5/BM25)
# ---------------------------------------------------------------------------

_INVALID_NCM_SPECS: list[tuple[str, str, str, str]] = [
    # (xProd, invented_ncm_not_in_tipi, gt_correct_ncm, cfop)
    ("NTBK DELL LATITUDE 5430 I7 16GB SSD512", "84719988", "84713012", "5102"),
    ("REFRIG COCA COLA PET 2L FD C/6 UN", "22029988", "22021000", "5405"),
    ("CAFE TORRADO E MOIDO TRADICIONAL 500G", "09019977", "09012100", "5102"),
    ("PNEU ARO 15 195/65R15 AUTOMOVEL PASSAGEIRO", "40119966", "40111000", "5405"),
    ("SMARTPHONE SAMSUNG GALAXY A55 5G 256GB", "85179955", "85171300", "5102"),
    ("DIPIRONA 500MG ANALGESICO CX 20 COMP", "30049944", "30049099", "5102"),
    ("ARROZ BRANCO TIPO 1 POLIDO PCT 5KG", "10069933", "10063021", "5102"),
    ("PAPEL SULFITE A4 75G RESMA 500 FLS", "48029922", "48025610", "5102"),
    ("PASTILHA DE FREIO AUTOMOTIVA DIANTEIRA", "87089911", "87083090", "5405"),
    ("LEITE UHT INTEGRAL PIRACANJUBA 1L", "04019900", "04012010", "5102"),
    ("BISCOITO RECHEADO CHOCOLATE DOCE 130G", "19059988", "19053100", "5102"),
    ("PARAFUSO SEXTAVADO ACO M10X40 CX 100", "73189977", "73181500", "5102"),
    ("TENIS CORRIDA ESPORTE CABEDAL TEXTIL N40", "64049966", "64041100", "5102"),
    ("TUBO PVC RIGIDO SOLDAVEL 25MM 6M", "39179955", "39172300", "5102"),
    ("DETERGENTE LIQUIDO LAVA LOUCAS 500ML", "34029944", "34025000", "5102"),
    ("SHAMPOO ANTICASPA CLEAR 400ML", "33059933", "33051000", "5102"),
    ("CIMENTO PORTLAND CP II SACO 50KG", "25239922", "25232910", "5102"),
    ("CAMISETA BASICA MALHA 100% ALGODAO M", "61099911", "61091000", "5102"),
    ("LAMPADA LED BULBO 9W E27 BIVOLT", "85399900", "85395200", "5102"),
    ("CANETA ESFEROGRAFICA BIC AZUL CX 50", "96089988", "96081000", "5102"),
]


def build_tipi_sqlite(db_path: Path) -> int:
    """Cria ``data/tipi_official_v2026.sqlite`` com metadados de vigência e índice FTS5."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with NcmLookupService(
        db_path=db_path,
        seed_data=TIPI_OFFICIAL_V2026_CATALOG,
        load_defaults=False,
        vigencia_inicio=DEFAULT_VIGENCIA_INICIO,
        vigencia_fim=None,
        ato_legal=DEFAULT_ATO_LEGAL,
        tipi_version=DEFAULT_TIPI_VERSION,
    ) as svc:
        return svc.count()


def build_benchmark_300_cases(json_path: Path, tipi_catalog: dict[str, str]) -> dict[str, Any]:
    """Constrói e valida rigorosamente o dataset estratificado de 300 casos."""
    assert len(_COHERENT_SPECS) == 100, f"Esperado 100 coerentes, obtido {len(_COHERENT_SPECS)}"
    assert len(_GROSS_ERROR_SPECS) == 60, f"Esperado 60 erros crassos, obtido {len(_GROSS_ERROR_SPECS)}"
    assert len(_FINE_ERROR_SPECS) == 80, f"Esperado 80 erros finos, obtido {len(_FINE_ERROR_SPECS)}"
    assert len(_AMBIGUOUS_SPECS) == 40, f"Esperado 40 ambíguos, obtido {len(_AMBIGUOUS_SPECS)}"
    assert len(_INVALID_NCM_SPECS) == 20, f"Esperado 20 NCMs inválidos, obtido {len(_INVALID_NCM_SPECS)}"

    cases: list[dict[str, Any]] = []
    idx = 0

    # 1) 100 coerentes
    for xprod, ncm, cfop, vprod in _COHERENT_SPECS:
        idx += 1
        assert ncm in tipi_catalog, f"NCM coerente ausente da TIPI: {ncm}"
        cases.append(
            {
                "case_id": f"F3T-{idx:03d}",
                "category": "coherent",
                "cProd": f"COH-{idx:03d}",
                "xProd": xprod,
                "declared_ncm": ncm,
                "declared_ncm_in_tipi": True,
                "cfop": cfop,
                "natOp": "VENDA DE MERCADORIA",
                "qCom": "1.0000",
                "vProd": vprod,
                "ground_truth_coherent": True,
                "ground_truth_needs_human_review": False,
                "ground_truth_corrected_ncm": None,
            }
        )

    # 2) 60 erros crassos
    for xprod, wrong_ncm, gt_ncm, cfop in _GROSS_ERROR_SPECS:
        idx += 1
        assert wrong_ncm in tipi_catalog, f"NCM declarado ausente da TIPI: {wrong_ncm}"
        assert gt_ncm in tipi_catalog, f"NCM alvo ausente da TIPI: {gt_ncm}"
        assert wrong_ncm[:2] != gt_ncm[:2], (
            f"Erro crasso exige capítulos distintos: {wrong_ncm} vs {gt_ncm}"
        )
        cases.append(
            {
                "case_id": f"F3T-{idx:03d}",
                "category": "gross_error",
                "cProd": f"GRS-{idx:03d}",
                "xProd": xprod,
                "declared_ncm": wrong_ncm,
                "declared_ncm_in_tipi": True,
                "cfop": cfop,
                "natOp": "VENDA DE MERCADORIA",
                "qCom": "2.0000",
                "vProd": "250.00",
                "ground_truth_coherent": False,
                "ground_truth_needs_human_review": False,
                "ground_truth_corrected_ncm": gt_ncm,
            }
        )

    # 3) 80 erros finos (mesmo capítulo TIPI)
    for xprod, wrong_ncm, gt_ncm, cfop in _FINE_ERROR_SPECS:
        idx += 1
        assert wrong_ncm in tipi_catalog, f"NCM declarado ausente da TIPI: {wrong_ncm}"
        assert gt_ncm in tipi_catalog, f"NCM alvo ausente da TIPI: {gt_ncm}"
        assert wrong_ncm != gt_ncm, f"Erro fino não pode ter NCM idêntico: {wrong_ncm}"
        assert wrong_ncm[:2] == gt_ncm[:2], (
            f"Erro fino exige mesmo capítulo TIPI: {wrong_ncm} vs {gt_ncm}"
        )
        cases.append(
            {
                "case_id": f"F3T-{idx:03d}",
                "category": "fine_error",
                "cProd": f"FIN-{idx:03d}",
                "xProd": xprod,
                "declared_ncm": wrong_ncm,
                "declared_ncm_in_tipi": True,
                "cfop": cfop,
                "natOp": "VENDA DE MERCADORIA",
                "qCom": "3.0000",
                "vProd": "180.00",
                "ground_truth_coherent": False,
                "ground_truth_needs_human_review": False,
                "ground_truth_corrected_ncm": gt_ncm,
            }
        )

    # 4) 40 ambíguos
    for xprod, ncm, cfop in _AMBIGUOUS_SPECS:
        idx += 1
        assert ncm in tipi_catalog, f"NCM de caso ambíguo ausente da TIPI: {ncm}"
        cases.append(
            {
                "case_id": f"F3T-{idx:03d}",
                "category": "ambiguous",
                "cProd": f"AMB-{idx:03d}",
                "xProd": xprod,
                "declared_ncm": ncm,
                "declared_ncm_in_tipi": True,
                "cfop": cfop,
                "natOp": "VENDA DE MERCADORIA",
                "qCom": "1.0000",
                "vProd": "100.00",
                "ground_truth_coherent": None,
                "ground_truth_needs_human_review": True,
                "ground_truth_corrected_ncm": None,
            }
        )

    # 5) 20 NCMs inventados/inválidos na TIPI
    for xprod, invalid_ncm, gt_ncm, cfop in _INVALID_NCM_SPECS:
        idx += 1
        assert invalid_ncm not in tipi_catalog, (
            f"NCM inválido NÃO pode existir na TIPI: {invalid_ncm}"
        )
        assert gt_ncm in tipi_catalog, f"NCM alvo ausente da TIPI: {gt_ncm}"
        cases.append(
            {
                "case_id": f"F3T-{idx:03d}",
                "category": "invalid_ncm",
                "cProd": f"INV-{idx:03d}",
                "xProd": xprod,
                "declared_ncm": invalid_ncm,
                "declared_ncm_in_tipi": False,
                "cfop": cfop,
                "natOp": "VENDA DE MERCADORIA",
                "qCom": "1.0000",
                "vProd": "320.00",
                "ground_truth_coherent": False,
                "ground_truth_needs_human_review": False,
                "ground_truth_corrected_ncm": gt_ncm,
            }
        )

    assert len(cases) == 300

    dataset = {
        "metadata": {
            "name": "F3-Tax 300-Case Stratified NF-e Semantic Audit Benchmark",
            "version": "2.0.0",
            "tipi_reference_db": "data/tipi_official_v2026.sqlite",
            "total_cases": len(cases),
            "distribution": {
                "coherent": 100,
                "gross_error": 60,
                "fine_error": 80,
                "ambiguous": 40,
                "invalid_ncm": 20,
            },
            "synthetic_disclaimer": (
                "Dataset sintético desenvolvido pela Polybee AI Research para auditoria "
                "reprodutível sem exposição de documentos fiscais reais (conformidade LGPD)."
            ),
        },
        "cases": cases,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    return dataset


if __name__ == "__main__":
    db_file = REPO_ROOT / "data" / "tipi_official_v2026.sqlite"
    json_file = REPO_ROOT / "data" / "benchmark_300_cases.json"

    n_tipi = build_tipi_sqlite(db_file)
    dataset = build_benchmark_300_cases(json_file, TIPI_OFFICIAL_V2026_CATALOG)

    # Validação de cobertura FTS5 (BM25) nos 160 casos de erro (60 gross + 80 fine + 20 invalid)
    with NcmLookupService(db_path=db_file) as svc:
        recall_at_5 = 0
        total_err = 0
        invalid_fallback_count = 0
        for case in dataset["cases"]:
            res = svc.lookup_with_fts5_fallback(case["declared_ncm"], case["xProd"], top_k=5)
            if case["category"] == "invalid_ncm":
                assert res.fts5_fallback_triggered is True
                invalid_fallback_count += 1
            if case["ground_truth_corrected_ncm"] is not None:
                total_err += 1
                cand_ncms = [c["ncm"] for c in res.candidates]
                if case["ground_truth_corrected_ncm"] in cand_ncms:
                    recall_at_5 += 1

    print(f"TIPI SQLite gerado : {db_file} ({n_tipi} NCMs ativos com FTS5 BM25)")
    print(f"Dataset 300 casos  : {json_file} ({dataset['metadata']['distribution']})")
    print(f"Fallback FTS5 em invalid_ncm : {invalid_fallback_count}/20")
    print(f"FTS5 BM25 Recall@5 (160 erros): {recall_at_5}/{total_err} ({100.0*recall_at_5/total_err:.1f}%)")
