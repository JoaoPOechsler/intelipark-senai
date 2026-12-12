"""Etapa 3 - avaliação: compara a contagem do modelo com a contagem manual das imagens de teste.

1. Preencha contagem_manual.csv (uma linha por imagem de frames/, com a quantidade
   de veículos estacionados que VOCÊ conta em cada setor).
2. python avaliar.py

Gera resultados/avaliacao.csv e mostra o erro por imagem, por condição de luz e geral.
"""
import cv2
import pandas as pd

import config as C
from intelipark import core


def main():
    manual = pd.read_csv(C.RAIZ / "contagem_manual.csv")
    model = core.carregar_modelo()
    device = core.dispositivo()
    C.RESULTADOS.mkdir(exist_ok=True)
    linhas = []
    for _, m in manual.iterrows():
        img = cv2.imread(str(C.FRAMES / m["imagem"]))
        if img is None:
            print("imagem não encontrada:", m["imagem"])
            continue
        vs, entrada, _ = core.detectar(model, img, realce="auto", device=device)
        res = core.ocupacao(vs, ignorar_em_movimento=False)
        cv2.imwrite(str(C.RESULTADOS / f"aval_{m['imagem']}"), core.desenhar(entrada, vs, res, m["imagem"]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        for s in C.SETORES:
            linhas.append({"imagem": m["imagem"], "condicao": m["imagem"].split("_")[0], "setor": s,
                           "manual": int(m[s]), "modelo": res[s]["estacionados"],
                           "erro": res[s]["estacionados"] - int(m[s])})
    df = pd.DataFrame(linhas)
    df["erro_abs"] = df.erro.abs()
    df.to_csv(C.RESULTADOS / "avaliacao.csv", index=False)

    print(df.to_string(index=False))
    por_cond = df.groupby("condicao").agg(manual=("manual", "sum"), modelo=("modelo", "sum"),
                                          erro_medio_abs=("erro_abs", "mean"))
    por_cond["acerto_contagem_pct"] = (100 * (1 - (por_cond.modelo - por_cond.manual).abs() / por_cond.manual)).round(1)
    print("\nPor condição de iluminação:\n", por_cond.round(2).to_string())
    tot_m, tot_p = df.manual.sum(), df.modelo.sum()
    print(f"\nGeral: manual={tot_m} | modelo={tot_p} | erro médio absoluto por setor/imagem = {df.erro_abs.mean():.2f}"
          f" | acerto na contagem total = {100 * (1 - abs(tot_p - tot_m) / tot_m):.1f}%")
    por_cond.to_csv(C.RESULTADOS / "avaliacao_por_condicao.csv")


if __name__ == "__main__":
    main()
