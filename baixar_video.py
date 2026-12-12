"""Etapa 1 - baixa a gravação da câmera, corta os trechos analisados e extrai imagens de exemplo.

Uso:
    python baixar_video.py                 # baixa do Google Drive (gdown) e corta os trechos
    python baixar_video.py --video C:/caminho/NVR_ch97....mp4   # usa um vídeo já baixado
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2

import config as C
from intelipark.core import hms_para_s


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def baixar(destino: Path) -> Path:
    if destino.exists() and destino.stat().st_size > 1e8:
        print(f"Vídeo já existe: {destino} ({destino.stat().st_size / 1e9:.2f} GB)")
        return destino
    import gdown
    print("Baixando o vídeo do Google Drive (~380 MB)...")
    t0 = time.time()
    ok = gdown.download(id=C.DRIVE_FILE_ID, output=str(destino), quiet=False)
    if not ok or not destino.exists():
        sys.exit("Falha no download. Baixe manualmente da pasta do Drive e rode:\n"
                 f"  python baixar_video.py --video CAMINHO_DO_ARQUIVO\nPasta: {C.DRIVE_PASTA}")
    print(f"Download concluído em {time.time() - t0:.0f}s")
    return destino


def cortar(video: Path):
    for tr in C.TRECHOS:
        saida = C.arquivo_trecho(tr["nome"])
        if saida.exists():
            print(f"Trecho já cortado: {saida.name}")
            continue
        ini, fim = hms_para_s(tr["inicio"]), hms_para_s(tr["fim"])
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(ini), "-i", str(video), "-t", str(fim - ini),
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(saida)]
        print(f"Cortando {tr['nome']} ({tr['inicio']}-{tr['fim']}, {tr['condicao']})...")
        subprocess.run(cmd, check=True)


def extrair_frames():
    """3 imagens por trecho (25%, 50%, 75%): exemplos para o app e para a contagem manual."""
    C.FRAMES.mkdir(exist_ok=True)
    for antigo in C.FRAMES.glob("*.jpg"):   # imagens de uma fonte anterior
        antigo.unlink()
    for tr in C.TRECHOS:
        cap = cv2.VideoCapture(str(C.arquivo_trecho(tr["nome"])))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for q in (0.25, 0.5, 0.75):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * q))
            ok, f = cap.read()
            if ok:
                nome = C.FRAMES / f"{tr['nome']}_{int(q * 100)}.jpg"
                cv2.imwrite(str(nome), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
                print("  frame:", nome.name)
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="caminho de um vídeo já baixado")
    a = ap.parse_args()
    C.DADOS.mkdir(exist_ok=True)
    video = Path(a.video) if a.video else baixar(C.DADOS / C.NOME_VIDEO)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1)
    print(f"Vídeo: {int(cap.get(3))}x{int(cap.get(4))} | {fps:.1f} fps | duração {dur / 60:.1f} min")
    cap.release()
    cortar(video)
    extrair_frames()
    print("\nPronto. Próximo passo: python processar_video.py")


if __name__ == "__main__":
    main()
