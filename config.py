"""Configuração do Estacionamento Inteligente (SENAI Blumenau - câmera NVR_ch97 "Estac. H2").

Tudo que costuma ser ajustado fica aqui: vídeo de origem, trechos analisados,
parâmetros do modelo YOLO e os setores (regiões de interesse) com a capacidade de vagas.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
# Vídeo (~380 MB) e trechos cortados ficam FORA da pasta do OneDrive para não sincronizar.
DADOS = Path(os.environ.get("INTELIPARK_DADOS", Path.home() / "intelipark_dados"))
FRAMES = RAIZ / "frames"          # imagens de exemplo extraídas do vídeo
RESULTADOS = RAIZ / "resultados"  # CSVs, gráficos, vídeos anotados

# --- Vídeo de origem: corte da câmera NVR_ch97 (Estac. H2) disponibilizado na pasta "Cortes" do Drive ---
# 1 h de vídeo, 27/08/2026 das 18:00 às 20:10 (a câmera só grava quando há movimento).
# Cobre a transição de luz natural para iluminação artificial e o estacionamento enchendo para as aulas da noite.
DRIVE_FILE_ID = "1aHO98Yk43zZo6xhPxpJM97ajGpnADKDj"
DRIVE_PASTA = "https://drive.google.com/drive/folders/1JtlmBYfQAVF-UtWYR0EllgVOojrEwExU"
NOME_VIDEO = "corte_ch97.mp4"

# --- Trechos analisados ---
# "inicio"/"fim" = tempo DENTRO do arquivo; "relogio" = horário lido no carimbo da câmera.
TRECHOS = [
    {"nome": "tarde", "inicio": "00:00:00", "fim": "00:01:40", "relogio": "18:00-18:02",
     "condicao": "Fim de tarde - luz natural", "realce": False},
    {"nome": "anoitecer", "inicio": "00:10:00", "fim": "00:11:40", "relogio": "18:10-18:12",
     "condicao": "Anoitecer - luz natural fraca", "realce": "auto"},
    {"nome": "noite", "inicio": "00:50:00", "fim": "00:51:40", "relogio": "19:10-19:13",
     "condicao": "Noite - iluminação artificial", "realce": True},
]

# Pares (tempo do vídeo -> horário no carimbo da câmera), lidos no próprio vídeo; só rotulam o gráfico do corte
CARIMBO = [("00:00:00", "18:00:00"), ("00:05:00", "18:05:17"), ("00:10:00", "18:10:54"), ("00:15:00", "18:16:11"),
           ("00:20:00", "18:21:10"), ("00:25:00", "18:26:10"), ("00:30:00", "18:31:11"), ("00:35:00", "18:36:44"),
           ("00:40:00", "18:43:24"), ("00:45:00", "18:54:08"), ("00:50:00", "19:10:54"), ("00:55:00", "19:55:11"),
           ("00:59:55", "20:10:22")]
PASSO_VARREDURA_S = 30   # varredura do corte inteiro: 1 imagem a cada 30 s de vídeo

# --- Modelo de IA (pré-treinado no COCO, baixado automaticamente pela Ultralytics) ---
MODELO = "yolo11m.pt"   # n/s = mais rápido | m/l = mais preciso em carros distantes e à noite
CONF = 0.25             # confiança mínima
IOU = 0.5               # sobreposição máxima no NMS
IMGSZ = 1280            # resolução de inferência (maior enxerga melhor os carros do fundo)
CLASSES = {2: "carro", 3: "moto", 5: "onibus", 7: "caminhao"}  # classes COCO de veículos

# --- Regras de ocupação ---
PASSO_FRAMES = 2        # no vídeo, processa 1 a cada N frames
VEL_MOVIMENTO = 0.012   # velocidade (fração da diagonal da imagem por segundo) acima disso = "em movimento"
JANELA_SUAV_S = 5       # janela (s) da mediana móvel que estabiliza a contagem
LIMIAR_ESCURO = 90      # brilho médio (0-255) abaixo do qual o realce noturno é aplicado no modo automático

# --- Setores: polígonos em FRAÇÕES da imagem (0 a 1), valem para qualquer resolução ---
# Direita  = fileira de vagas inclinadas do lado direito, só a parte mais perto da câmera
# Esquerda = fileira do lado esquerdo, sem o fundo
# O corredor central (circulação) e o fundo ficam de fora: carro ali não ocupa vaga monitorada.
# capacidade = vagas do setor. None = sem o número oficial: processar_video.py usa o máximo
# de veículos observados no setor ao longo do corte (varredura de 1 imagem a cada 30 s).
SETORES = {
    "Direita": {
        # contorno desenhado pela equipe sobre a imagem: só os carros mais perto da câmera na fileira da direita
        "poligono": [(0.415, 0.158), (0.425, 0.201), (0.493, 0.357), (0.654, 0.796), (0.774, 0.787),
                     (0.869, 0.747), (0.996, 0.625), (1.0, 0.558), (0.952, 0.499), (0.801, 0.348),
                     (0.569, 0.151), (0.527, 0.125)],
        "capacidade": None,
    },
    "Esquerda": {
        # contorno desenhado pela equipe: fileira da esquerda, sem o fundo
        "poligono": [(0.291, 0.170), (0.190, 0.172), (0.0, 0.398), (0.0, 0.795), (0.166, 0.792),
                     (0.205, 0.497), (0.280, 0.240)],
        "capacidade": None,
    },
}

# Capacidade estimada (gravada por processar_video.py) para os setores com capacidade None
CAPACIDADE_FIXA = {_n: _s["capacidade"] for _n, _s in SETORES.items()}  # None = estimar pela varredura do dia
_cap = RESULTADOS / "capacidade.json"
if _cap.exists():
    import json as _json
    for _n, _v in _json.loads(_cap.read_text(encoding="utf-8")).items():
        if _n in SETORES and SETORES[_n]["capacidade"] is None:
            SETORES[_n]["capacidade"] = int(_v)

# Cores (BGR) usadas nos desenhos, uma por setor
def arquivo_trecho(nome: str) -> Path:
    """Trecho cortado do vídeo de origem (o nome do vídeo entra no arquivo para não misturar fontes)."""
    return DADOS / f"trecho_{Path(NOME_VIDEO).stem}_{nome}.mp4"


CORES = [(255, 170, 0), (0, 200, 255), (200, 0, 255), (0, 255, 120)]
