"""Núcleo do sistema: detecção de veículos com YOLO11 e cálculo da ocupação por setor."""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

import config as C


# ---------------------------------------------------------------- pré-processamento
_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def brilho(img: np.ndarray) -> float:
    """Brilho médio (0-255) da imagem."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def realce_noturno(img: np.ndarray) -> np.ndarray:
    """CLAHE no canal de luminância: clareia áreas escuras sem estourar os faróis."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preparar(img: np.ndarray, realce="auto") -> tuple[np.ndarray, bool]:
    """Aplica o realce quando pedido (True) ou quando a imagem está escura ("auto")."""
    usar = brilho(img) < C.LIMIAR_ESCURO if realce == "auto" else bool(realce)
    return (realce_noturno(img) if usar else img), usar


# ---------------------------------------------------------------- setores
def poligonos_px(w: int, h: int) -> dict[str, np.ndarray]:
    return {n: np.array([(x * w, y * h) for x, y in s["poligono"]], np.int32)
            for n, s in C.SETORES.items()}


def setor_do_ponto(px: float, py: float, polys: dict[str, np.ndarray]) -> str | None:
    for nome, p in polys.items():
        if cv2.pointPolygonTest(p, (float(px), float(py)), False) >= 0:
            return nome
    return None


# ---------------------------------------------------------------- detecção
@dataclass
class Veiculo:
    caixa: tuple[float, float, float, float]
    classe: str
    conf: float
    setor: str | None
    id: int = -1
    em_movimento: bool = False

    @property
    def ponto_chao(self):
        x1, y1, x2, y2 = self.caixa
        return (x1 + x2) / 2, y2   # centro da base da caixa = onde o carro toca o chão


def carregar_modelo(nome: str = C.MODELO):
    from ultralytics import YOLO
    return YOLO(nome)


def dispositivo() -> str | int:
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _para_veiculos(r, polys) -> list[Veiculo]:
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    xyxy = r.boxes.xyxy.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [-1] * len(xyxy)
    for b, c, cf, i in zip(xyxy, cls, conf, ids):
        x1, y1, x2, y2 = map(float, b)
        out.append(Veiculo((x1, y1, x2, y2), C.CLASSES.get(int(c), str(c)), float(cf),
                           setor_do_ponto((x1 + x2) / 2, y2, polys), int(i)))
    return out


def detectar(model, img: np.ndarray, realce="auto", conf=C.CONF, device=None) -> tuple[list[Veiculo], np.ndarray, bool]:
    """Detecta veículos em UMA imagem. Retorna (veículos, imagem usada, se aplicou realce)."""
    entrada, usou = preparar(img, realce)
    h, w = img.shape[:2]
    r = model.predict(entrada, classes=list(C.CLASSES), conf=conf, iou=C.IOU, imgsz=C.IMGSZ,
                      agnostic_nms=True, device=device if device is not None else dispositivo(),
                      verbose=False)[0]
    return _para_veiculos(r, poligonos_px(w, h)), entrada, usou


def ocupacao(veiculos: list[Veiculo], ignorar_em_movimento=True) -> dict[str, dict]:
    """Resumo por setor: veículos estacionados, em movimento, vagas livres e % de ocupação."""
    res = {}
    for nome, s in C.SETORES.items():
        no_setor = [v for v in veiculos if v.setor == nome]
        mov = sum(v.em_movimento for v in no_setor)
        est = len(no_setor) - mov if ignorar_em_movimento else len(no_setor)
        cap = s["capacidade"]
        livres = max(cap - est, 0)
        res[nome] = {"capacidade": cap, "estacionados": est, "em_movimento": mov,
                     "vagas_livres": livres, "ocupacao_pct": round(100 * min(est, cap) / cap, 1)}
    return res


def total(res: dict[str, dict]) -> dict:
    cap = sum(r["capacidade"] for r in res.values())
    est = sum(r["estacionados"] for r in res.values())
    return {"capacidade": cap, "estacionados": est,
            "em_movimento": sum(r["em_movimento"] for r in res.values()),
            "vagas_livres": sum(r["vagas_livres"] for r in res.values()),
            "ocupacao_pct": round(100 * min(est, cap) / cap, 1)}


# ---------------------------------------------------------------- rastreamento (vídeo)
@dataclass
class Rastreador:
    """Acompanha os IDs do ByteTrack e marca quem está em movimento pela velocidade."""
    fps: float
    w: int
    h: int
    historico: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=90)))
    ids_vistos: set = field(default_factory=set)

    def __post_init__(self):
        self.diag = math.hypot(self.w, self.h)
        self.polys = poligonos_px(self.w, self.h)

    def atualizar(self, model, frame, t: float, realce="auto", device=None) -> tuple[list[Veiculo], np.ndarray]:
        entrada, _ = preparar(frame, realce)
        r = model.track(entrada, persist=True, tracker="bytetrack.yaml", classes=list(C.CLASSES),
                        agnostic_nms=True, conf=C.CONF, iou=C.IOU, imgsz=C.IMGSZ,
                        device=device if device is not None else dispositivo(), verbose=False)[0]
        vs = _para_veiculos(r, self.polys)
        for v in vs:
            if v.id < 0:
                continue
            self.ids_vistos.add(v.id)
            px, py = v.ponto_chao
            hist = self.historico[v.id]
            hist.append((t, px, py))
            antigos = [p for p in hist if t - p[0] <= 1.0]   # último ~1 s
            if len(antigos) >= 2 and antigos[-1][0] > antigos[0][0]:
                dt = antigos[-1][0] - antigos[0][0]
                d = math.hypot(antigos[-1][1] - antigos[0][1], antigos[-1][2] - antigos[0][2])
                v.em_movimento = (d / self.diag) / dt > C.VEL_MOVIMENTO
        return vs, entrada


# ---------------------------------------------------------------- desenho
def desenhar(img: np.ndarray, veiculos: list[Veiculo], res: dict | None = None, titulo: str = "") -> np.ndarray:
    vis = img.copy()
    h, w = vis.shape[:2]
    esc = w / 1920
    polys = poligonos_px(w, h)
    camada = vis.copy()
    for i, (nome, p) in enumerate(polys.items()):
        cv2.fillPoly(camada, [p], C.CORES[i % len(C.CORES)])
    vis = cv2.addWeighted(camada, 0.18, vis, 0.82, 0)
    for i, (nome, p) in enumerate(polys.items()):
        cv2.polylines(vis, [p], True, C.CORES[i % len(C.CORES)], max(2, int(3 * esc)), cv2.LINE_AA)
    for v in veiculos:
        x1, y1, x2, y2 = map(int, v.caixa)
        if v.setor is None:
            cor = (150, 150, 150)
        elif v.em_movimento:
            cor = (0, 0, 255)
        else:
            cor = (0, 220, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), cor, max(2, int(2 * esc)), cv2.LINE_AA)
        px, py = map(int, v.ponto_chao)
        cv2.circle(vis, (px, py), max(4, int(5 * esc)), (0, 0, 255), -1, cv2.LINE_AA)
        rot = f"#{v.id} " if v.id >= 0 else ""
        cv2.putText(vis, f"{rot}{v.conf:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * esc + 0.2, cor, max(1, int(2 * esc)), cv2.LINE_AA)
    if res:
        linhas = [titulo] if titulo else []
        for nome, r in res.items():
            linhas.append(f"{nome}: {r['estacionados']}/{r['capacidade']} ocupadas | {r['vagas_livres']} livres")
        tot = total(res)
        linhas.append(f"TOTAL: {tot['vagas_livres']} vagas livres ({tot['ocupacao_pct']}% ocupado)")
        fs = 0.8 * esc + 0.15
        lh = int(34 * esc + 8)
        alt = lh * len(linhas) + 16
        larg = int(max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)[0][0] for l in linhas) + 24)
        y0 = h - alt - 10
        fundo = vis.copy()
        cv2.rectangle(fundo, (10, y0), (10 + larg, h - 10), (0, 0, 0), -1)
        vis = cv2.addWeighted(fundo, 0.6, vis, 0.4, 0)
        for k, l in enumerate(linhas):
            cv2.putText(vis, l, (22, y0 + lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                        max(1, int(2 * esc)), cv2.LINE_AA)
    return vis


def hms_para_s(t: str) -> float:
    h, m, s = [float(x) for x in t.split(":")]
    return h * 3600 + m * 60 + s


def s_para_hms(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
