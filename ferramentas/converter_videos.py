"""Converte um vídeo anotado para H.264, formato que o navegador toca.

Usado por processar_video.py, que gera resultados/anotado_<trecho>_web.mp4 para o player da aplicação.
Rodar sozinho (python ferramentas/converter_videos.py) converte os anotado_*.mp4 que ainda estiverem em resultados/.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def para_web(origem: Path) -> Path:
    destino = origem.with_name(origem.stem + "_web.mp4")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(origem), "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(destino)]
    subprocess.run(cmd, check=True)
    return destino


if __name__ == "__main__":
    videos = sorted(p for p in C.RESULTADOS.glob("anotado_*.mp4") if not p.stem.endswith("_web"))
    if not videos:
        sys.exit("Nenhum vídeo anotado em resultados/. Rode antes: python processar_video.py")
    for v in videos:
        d = para_web(v)
        print(f"{v.name} -> {d.name} ({d.stat().st_size / 1e6:.1f} MB)")
    print("Pronto. Os vídeos aparecem na aba Resultados da aplicação.")
