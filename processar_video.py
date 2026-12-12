"""Etapa 2 - processa os trechos de vídeo: detecção (YOLO11) + rastreamento (ByteTrack) + ocupação por setor.

Uso:
    python processar_video.py              # processa os trechos de config.TRECHOS
    python processar_video.py --so manha   # só um trecho
    python processar_video.py --dia        # também varre o corte inteiro (1 imagem a cada 30 s de vídeo)

Saídas em resultados/:
    ocupacao_<trecho>.csv      contagem por frame processado
    anotado_<trecho>.mp4       vídeo com caixas, setores e placar
    print_<trecho>_<q>.jpg     imagens anotadas para o relatório/slides
    grafico_<trecho>.png       veículos estacionados por setor ao longo do trecho
    resumo.csv                 resultado final por trecho e setor
"""
import argparse
import json
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from intelipark import core


def processar_trecho(model, tr, device):
    arq = C.arquivo_trecho(tr["nome"])
    cap = cv2.VideoCapture(str(arq))
    if not cap.isOpened():
        raise SystemExit(f"Não encontrei {arq}. Rode antes: python baixar_video.py")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    rast = core.Rastreador(fps, w, h)
    model.predictor = None   # zera o rastreador entre trechos

    out_w = 1280
    out_h = int(h * out_w / w)
    writer = cv2.VideoWriter(str(C.RESULTADOS / f"anotado_{tr['nome']}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps / C.PASSO_FRAMES, (out_w, out_h))
    prints = {int(n * q): q for q in (0.25, 0.5, 0.75)}
    linhas, idx, t0 = [], -1, time.time()
    print(f"\n== {tr['nome']} | {tr['condicao']} | {w}x{h} {fps:.0f} fps | {n} frames")
    while True:
        ok, frame = cap.read()
        idx += 1
        if not ok:
            break
        if idx % C.PASSO_FRAMES:
            continue
        t = idx / fps
        vs, entrada = rast.atualizar(model, frame, t, realce=tr.get("realce", "auto"), device=device)
        res = core.ocupacao(vs)
        linha = {"frame": idx, "t_s": round(t, 2)}
        for s, r in res.items():
            linha[f"{s}_estacionados"] = r["estacionados"]
            linha[f"{s}_em_movimento"] = r["em_movimento"]
        linha["fora_dos_setores"] = sum(v.setor is None for v in vs)
        linhas.append(linha)
        vis = core.desenhar(entrada, vs, res, f"{tr['condicao']}  t={t:5.1f}s")
        writer.write(cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA))
        alvo = next((k for k in prints if abs(k - idx) < C.PASSO_FRAMES), None)
        if alvo is not None:
            cv2.imwrite(str(C.RESULTADOS / f"print_{tr['nome']}_{int(prints.pop(alvo) * 100)}.jpg"), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        if len(linhas) % 100 == 0:
            print(f"  {idx}/{n} frames ({time.time() - t0:.0f}s)")
    cap.release()
    writer.release()
    dur_proc = time.time() - t0
    try:  # cópia em H.264 para o player do navegador (aba Resultados do app)
        from ferramentas.converter_videos import para_web
        bruto = C.RESULTADOS / f"anotado_{tr['nome']}.mp4"
        para_web(bruto)
        bruto.unlink()   # fica só a versão H.264 (anotado_<trecho>_web.mp4), que o navegador toca
    except Exception as e:
        print("  aviso: não converti o vídeo para o navegador:", e)

    df = pd.DataFrame(linhas)
    jan = max(1, int(C.JANELA_SUAV_S * fps / C.PASSO_FRAMES))
    resumo = []
    for s, cfg in C.SETORES.items():
        col = f"{s}_estacionados"
        df[f"{s}_suavizado"] = df[col].rolling(jan, center=True, min_periods=1).median()
        est = int(round(df[f"{s}_suavizado"].median()))
        resumo.append({
            "trecho": tr["nome"], "relogio": tr["relogio"], "condicao": tr["condicao"], "setor": s,
            "capacidade": cfg["capacidade"], "estacionados": est,
            "vagas_livres": max(cfg["capacidade"] - est, 0),
            "ocupacao_pct": round(100 * min(est, cfg["capacidade"]) / cfg["capacidade"], 1),
            "min_bruto": int(df[col].min()), "max_bruto": int(df[col].max()),
            "desvio_bruto": round(float(df[col].std()), 2),
            "media_em_movimento": round(float(df[f"{s}_em_movimento"].mean()), 2),
        })
    df.to_csv(C.RESULTADOS / f"ocupacao_{tr['nome']}.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, s in enumerate(C.SETORES):
        cor = np.array(C.CORES[i % len(C.CORES)][::-1]) / 255
        ax.plot(df.t_s, df[f"{s}_estacionados"], color=cor, alpha=0.3, lw=1)
        ax.plot(df.t_s, df[f"{s}_suavizado"], color=cor, lw=2.2, label=f"{s} (suavizado)")
        ax.axhline(C.SETORES[s]["capacidade"], color=cor, ls="--", lw=1)
    ax.set_xlabel("tempo do trecho (s)")
    ax.set_ylabel("veículos estacionados")
    ax.set_title(f"{tr['condicao']} ({tr['relogio']}) - linha tracejada = capacidade")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(C.RESULTADOS / f"grafico_{tr['nome']}.png", dpi=150)
    plt.close(fig)

    info = {"trecho": tr["nome"], "frames_processados": len(df), "segundos_processamento": round(dur_proc, 1),
            "fps_processamento": round(len(df) / dur_proc, 2), "ids_unicos": len(rast.ids_vistos)}
    print(f"  pronto em {dur_proc:.0f}s ({info['fps_processamento']} frames/s)")
    for r in resumo:
        print(f"  {r['setor']:9s}: {r['estacionados']:2d} estacionados / {r['capacidade']} vagas"
              f" -> {r['vagas_livres']} livres ({r['ocupacao_pct']}%)")
    return resumo, info


def varrer_dia(model, device, passo_s=C.PASSO_VARREDURA_S):
    """Uma imagem a cada passo_s segundos do vídeo inteiro (sem rastreamento).
    Para setores com capacidade None, a capacidade vira o máximo observado (gravada em capacidade.json)."""
    video = C.DADOS / C.NOME_VIDEO
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Não encontrei {video}. Rode antes: python baixar_video.py")
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    xs, ys = zip(*[(core.hms_para_s(a), core.hms_para_s(b)) for a, b in C.CARIMBO])
    relogio = lambda t: core.s_para_hms(np.interp(t, xs, ys))[:5]
    linhas = []
    print(f"\n== Varredura do corte ({dur / 60:.0f} min de vídeo, 1 imagem a cada {passo_s}s)")
    for t in np.arange(1, dur - 1, passo_s):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        vs, _, usou = core.detectar(model, f, realce="auto", device=device)
        cont = {s: sum(v.setor == s for v in vs) for s in C.SETORES}
        linhas.append({"t_video_s": round(t), "relogio": relogio(t),
                       "brilho": round(core.brilho(f), 1), "realce": usou, **cont})
    cap.release()
    df = pd.DataFrame(linhas)
    df.to_csv(C.RESULTADOS / "ocupacao_ao_longo_do_corte.csv", index=False)
    maximos = {s: int(df[s].max()) for s in C.SETORES}
    print("  máximo observado por setor:", maximos)
    estimadas = {}
    for s, cfg in C.SETORES.items():
        if C.CAPACIDADE_FIXA[s] is None:
            cfg["capacidade"] = estimadas[s] = maximos[s]
            print(f"  capacidade de {s} estimada pelo máximo do corte: {maximos[s]} vagas")
    if estimadas:
        (C.RESULTADOS / "capacidade.json").write_text(json.dumps(estimadas, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, s in enumerate(C.SETORES):
        cor = np.array(C.CORES[i % len(C.CORES)][::-1]) / 255
        ax.plot(df.t_video_s / 60, df[s], marker="o", ms=3, color=cor, label=f"{s} ({C.SETORES[s]['capacidade']} vagas)")
    for tr in C.TRECHOS:
        a, b = core.hms_para_s(tr["inicio"]) / 60, core.hms_para_s(tr["fim"]) / 60
        ax.axvspan(a, b, color="#888888", alpha=0.18)
        ax.text(a, ax.get_ylim()[1] * 0.97, tr["nome"], fontsize=9, va="top")
    ticks = np.arange(0, dur / 60 + 1, 10)
    ax.set_xticks(ticks)
    ax.set_xticklabels([relogio(m * 60) for m in ticks])
    ax.set_xlabel("horário da câmera (a câmera só grava quando há movimento, então o eixo não é linear no relógio)")
    ax.set_ylabel("veículos no setor")
    ax.set_title("Veículos detectados por setor ao longo do corte, 27/08/2026")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(C.RESULTADOS / "grafico_ocupacao_corte.png", dpi=150)
    plt.close(fig)


def limpar_resultados():
    """Remove saídas de uma execução anterior (outra fonte ou outros setores)."""
    C.RESULTADOS.mkdir(exist_ok=True)
    for padrao in ("anotado_*.mp4", "print_*.jpg", "grafico_*.png", "ocupacao_*.csv", "aval_*.jpg",
                   "resumo.csv", "desempenho.json", "avaliacao*.csv", "capacidade.json", "setores_*.jpg"):
        for f in C.RESULTADOS.glob(padrao):
            f.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", help="processa só este trecho (manha, tarde, noite)")
    ap.add_argument("--dia", action="store_true", help="também varre o corte inteiro")
    a = ap.parse_args()
    if not a.so:
        limpar_resultados()
        for s, cap in C.CAPACIDADE_FIXA.items():   # reestima a capacidade a cada execução completa
            C.SETORES[s]["capacidade"] = cap
    device = core.dispositivo()
    print("Dispositivo:", "GPU (CUDA)" if device == 0 else "CPU", "| modelo:", C.MODELO)
    model = core.carregar_modelo()
    sem_cap = [s for s, cfg in C.SETORES.items() if cfg["capacidade"] is None]
    if sem_cap or a.dia:   # a capacidade precisa existir antes dos trechos
        varrer_dia(model, device)
    resumo, infos = [], []
    for tr in C.TRECHOS:
        if a.so and tr["nome"] != a.so:
            continue
        r, i = processar_trecho(model, tr, device)
        resumo += r
        infos.append(i)
    if resumo:
        pd.DataFrame(resumo).to_csv(C.RESULTADOS / "resumo.csv", index=False)
        (C.RESULTADOS / "desempenho.json").write_text(json.dumps(infos, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nResultados em:", C.RESULTADOS)


if __name__ == "__main__":
    main()
