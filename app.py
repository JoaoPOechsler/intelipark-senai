"""Aplicação do Estacionamento Inteligente (Streamlit).

    streamlit run app.py

Entrada de imagens/vídeo -> YOLO11 -> ocupação por setor -> painel com vagas livres.
"""
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config as C
from intelipark import core

st.set_page_config(page_title="Estacionamento Inteligente", layout="wide")


@st.cache_resource
def modelo():
    return core.carregar_modelo(), core.dispositivo()


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def painel(res, alvo=None):
    alvo = alvo or st
    cols = alvo.columns(len(res) + 1)
    for col, (nome, r) in zip(cols, res.items()):
        col.metric(f"{nome} - vagas livres", f"{r['vagas_livres']} / {r['capacidade']}",
                   f"{r['estacionados']} ocupadas", delta_color="off")
    t = core.total(res)
    cols[-1].metric("Total livre", f"{t['vagas_livres']} / {t['capacidade']}",
                    f"{t['ocupacao_pct']}% ocupado", delta_color="off")


model, device = modelo()
st.title("Estacionamento Inteligente - SENAI Blumenau")
DESC_SETORES = ", ".join(f"{n} ({s['capacidade']} vagas)" for n, s in C.SETORES.items())
st.caption(f"Modelo {C.MODELO} (pré-treinado COCO) | {'GPU' if device == 0 else 'CPU'} | "
           f"setores: {DESC_SETORES}")

with st.sidebar:
    st.header("Ajustes")
    conf = st.slider("Confiança mínima", 0.05, 0.9, float(C.CONF), 0.05)
    realce_op = st.radio("Realce noturno (CLAHE)", ["auto", "sempre", "nunca"], horizontal=True)
    realce = {"auto": "auto", "sempre": True, "nunca": False}[realce_op]

aba_img, aba_vid, aba_res = st.tabs(["Imagem", "Vídeo", "Resultados"])

# ------------------------------------------------------------------ imagem
with aba_img:
    exemplos = sorted(p.name for p in C.FRAMES.glob("*.jpg")) if C.FRAMES.exists() else []
    c1, c2 = st.columns(2)
    enviada = c1.file_uploader("Envie uma imagem da câmera", type=["jpg", "jpeg", "png"])
    escolhida = c2.selectbox("...ou escolha uma imagem do vídeo", ["-"] + exemplos)
    img = None
    if enviada is not None:
        img = cv2.imdecode(np.frombuffer(enviada.read(), np.uint8), cv2.IMREAD_COLOR)
    elif escolhida != "-":
        img = cv2.imread(str(C.FRAMES / escolhida))
    if img is not None:
        t0 = time.time()
        vs, entrada, usou = core.detectar(model, img, realce=realce, conf=conf, device=device)
        res = core.ocupacao(vs, ignorar_em_movimento=False)
        st.write(f"{len(vs)} veículos detectados em {time.time() - t0:.2f}s"
                 f"{' | realce noturno aplicado' if usou else ''} | brilho médio {core.brilho(img):.0f}")
        painel(res)
        st.image(rgb(core.desenhar(entrada, vs, res)), width="stretch")
        with st.expander("Detecções"):
            st.dataframe(pd.DataFrame([{"classe": v.classe, "confiança": round(v.conf, 2),
                                        "setor": v.setor or "fora (corredor)"} for v in vs]))

# ------------------------------------------------------------------ vídeo
with aba_vid:
    trechos = sorted(p.name for p in C.DADOS.glob(f"trecho_{Path(C.NOME_VIDEO).stem}_*.mp4")) if C.DADOS.exists() else []
    c1, c2 = st.columns(2)
    vid_env = c1.file_uploader("Envie um vídeo curto", type=["mp4", "avi", "mov"])
    vid_esc = c2.selectbox("...ou escolha um trecho gravado", ["-"] + trechos)
    seg = st.slider("Segundos a processar", 5, 100, 20)
    caminho = None
    if vid_env is not None:
        tmp = Path(tempfile.gettempdir()) / vid_env.name
        tmp.write_bytes(vid_env.read())
        caminho = tmp
    elif vid_esc != "-":
        caminho = C.DADOS / vid_esc
    if caminho and st.button("Processar vídeo", type="primary"):
        cap = cv2.VideoCapture(str(caminho))
        fps = cap.get(cv2.CAP_PROP_FPS) or 15
        w, h = int(cap.get(3)), int(cap.get(4))
        rast = core.Rastreador(fps, w, h)
        model.predictor = None
        quadro, placar, barra = st.empty(), st.empty(), st.progress(0.0)
        hist, idx, limite = [], -1, int(seg * fps)
        C.CONF = conf
        while idx < limite:
            ok, frame = cap.read()
            idx += 1
            if not ok:
                break
            if idx % C.PASSO_FRAMES:
                continue
            vs, entrada = rast.atualizar(model, frame, idx / fps, realce=realce, device=device)
            res = core.ocupacao(vs)
            hist.append({"t (s)": idx / fps, **{n: r["estacionados"] for n, r in res.items()}})
            if len(hist) % 2 == 1:
                quadro.image(rgb(cv2.resize(core.desenhar(entrada, vs, res), (1280, int(h * 1280 / w)))),
                             width="stretch")
                with placar.container():
                    painel(res)
            barra.progress(min(idx / limite, 1.0))
        cap.release()
        df = pd.DataFrame(hist).set_index("t (s)")
        est = df.rolling(max(1, int(C.JANELA_SUAV_S * fps / C.PASSO_FRAMES)), center=True, min_periods=1).median()
        st.subheader("Estimativa final (mediana do trecho)")
        final = {n: int(round(est[n].median())) for n in C.SETORES}
        res_final = {n: {"capacidade": s["capacidade"], "estacionados": final[n], "em_movimento": 0,
                         "vagas_livres": max(s["capacidade"] - final[n], 0),
                         "ocupacao_pct": round(100 * min(final[n], s["capacidade"]) / s["capacidade"], 1)}
                     for n, s in C.SETORES.items()}
        painel(res_final)
        st.line_chart(est)
        st.caption(f"{len(rast.ids_vistos)} IDs de veículos rastreados | verde = estacionado, "
                   "vermelho = em movimento, cinza = fora dos setores")

# ------------------------------------------------------------------ resultados salvos
with aba_res:
    videos = sorted(C.RESULTADOS.glob("anotado_*_web.mp4")) if C.RESULTADOS.exists() else []
    if videos:
        st.subheader("Vídeos anotados")
        nomes = {tr["nome"]: C.RESULTADOS / f"anotado_{tr['nome']}_web.mp4" for tr in C.TRECHOS
                 if (C.RESULTADOS / f"anotado_{tr['nome']}_web.mp4").exists()}
        escolha = st.radio("Trecho", list(nomes), horizontal=True, label_visibility="collapsed")
        st.video(str(nomes[escolha]))
        st.caption("Verde = estacionado, vermelho = em movimento, cinza = fora dos setores. Placar no canto inferior esquerdo.")
    resumo = C.RESULTADOS / "resumo.csv"
    if resumo.exists():
        st.subheader("Resultado por trecho (processar_video.py)")
        st.dataframe(pd.read_csv(resumo), width="stretch")
        for tr in C.TRECHOS:
            g = C.RESULTADOS / f"grafico_{tr['nome']}.png"
            if g.exists():
                st.image(str(g))
        if (C.RESULTADOS / "grafico_ocupacao_corte.png").exists():
            st.image(str(C.RESULTADOS / "grafico_ocupacao_corte.png"))
    else:
        st.info("Rode `python processar_video.py` para gerar os resultados dos trechos.")
    aval = C.RESULTADOS / "avaliacao_por_condicao.csv"
    if aval.exists():
        st.subheader("Avaliação contra contagem manual (avaliar.py)")
        st.dataframe(pd.read_csv(aval), width="stretch")
