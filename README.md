# Estacionamento Inteligente — SENAI Blumenau

Protótipo que estima a ocupação das vagas do estacionamento a partir do corte `corte_ch97.mp4` da câmera
`NVR_ch97` (Estac. H2, 27/08/2026, 18:00–20:10, pasta "Cortes" do Drive), usando **YOLO11** (pré-treinado no COCO) + **ByteTrack**.

Equipe: João Pedro Oechsler e Felippe Chagas — UC Inteligência Artificial / Visão Computacional.

## Como funciona

```
vídeo/imagem ──► pré-processamento ──► YOLO11 ──► ByteTrack ──► setor de cada veículo ──► ocupação
                 (CLAHE se escuro)     (carro,     (ID entre     (ponto de contato com    (estacionados,
                                        moto,       frames)       o chão dentro do         vagas livres,
                                        ônibus,                   polígono)                % por setor)
                                        caminhão)
```

1. **Realce noturno**: CLAHE no canal de luminância quando a imagem está escura.
2. **Detecção**: YOLO11m filtrado nas classes de veículos do COCO, `imgsz=1280` para enxergar os carros do fundo.
3. **Rastreamento**: ByteTrack mantém um ID por veículo; a velocidade do ID no último ~1 s separa *estacionado* de *em movimento*.
4. **Setor**: o centro da base da caixa (onde o carro toca o chão) define o setor. O corredor fica fora dos setores.
5. **Ocupação**: vagas livres = capacidade − estacionados; a contagem é estabilizada por mediana móvel de 5 s.

## Instalação (Windows, VSCode)

Jeito fácil: abra `intelipark.code-workspace` no VSCode e use *Terminal → Run Task* (tarefas 1 a 6), ou dê duplo clique nos `.bat` (1 a 5). Os logs ficam em `logs/`. O vídeo (~380 MB) vai para `C:\Users\<usuário>\intelipark_dados`, fora do OneDrive.

Manual:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU NVIDIA
pip install -r requirements.txt
```

## Execução

```powershell
python baixar_video.py          # baixa o corte (~380 MB), corta os trechos e extrai imagens
python processar_video.py --dia # varre o corte, estima a capacidade e processa tarde/anoitecer/noite
python avaliar.py               # compara com a contagem manual (contagem_manual.csv)
streamlit run app.py            # aplicação: envie uma imagem/vídeo e veja as vagas livres
```

## Estrutura

| Arquivo | Função |
|---|---|
| `config.py` | trechos, parâmetros do modelo, setores e capacidade |
| `intelipark/core.py` | realce, detecção, rastreamento, ocupação, desenho |
| `baixar_video.py` | download, corte dos trechos (ffmpeg), extração de imagens |
| `processar_video.py` | processamento dos trechos, CSVs, gráficos, vídeos anotados |
| `avaliar.py` | erro do modelo contra a contagem manual |
| `app.py` | aplicação Streamlit (imagem, vídeo, resultados) |
| `ferramentas/conferir_setores.py` | desenha os setores com grade para ajuste |
| `ferramentas/converter_videos.py` | converte os vídeos anotados para H.264 (player do app) |
| `entrega/` | relatório técnico em .docx e .pdf |

## Limitações conhecidas

- A capacidade dos setores foi estimada pelo máximo de veículos observados no corte (não temos a planta oficial).
- O setor Direita foi cortado na diagonal para monitorar só os carros mais perto da câmera.
- À noite o rastreador perde IDs com mais frequência (faróis, ruído); a contagem de estacionados continua estável por causa da mediana.
- Carros muito no fundo ou atrás de outros (oclusão) podem não ser detectados.
- A câmera só grava quando há movimento, então o tempo do vídeo não corresponde ao horário real (ver `CARIMBO` em config.py).
