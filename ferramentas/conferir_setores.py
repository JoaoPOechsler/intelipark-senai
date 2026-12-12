"""Desenha os setores de config.SETORES com uma grade (frações da imagem) sobre as imagens de frames/.

    python ferramentas/conferir_setores.py

Gera resultados/setores_<imagem>.jpg. Use a grade para ajustar os polígonos em config.py.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from intelipark import core  # noqa: E402


def grade(img):
    h, w = img.shape[:2]
    for k in range(1, 10):
        x, y = int(w * k / 10), int(h * k / 10)
        cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.line(img, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(img, f"{k / 10:.1f}", (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(img, f"{k / 10:.1f}", (4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


if __name__ == "__main__":
    C.RESULTADOS.mkdir(exist_ok=True)
    for p in sorted(C.FRAMES.glob("*_50.jpg")):
        img = cv2.imread(str(p))
        vis = grade(core.desenhar(img, []))
        cv2.imwrite(str(C.RESULTADOS / f"setores_{p.name}"), vis)
        print("gerado:", f"setores_{p.name}")
