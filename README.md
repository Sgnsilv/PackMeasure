# PackMeasure

Sistema de visão computacional clássica com **visão estéreo** para estimação tridimensional de dimensões de objetos e **recomendação automática de embalagens padronizadas dos Correios**, com interface interativa em Streamlit.

---

## Visão Geral do Pipeline

O PackMeasure processa pares de imagens estéreo em etapas modulares e auditáveis:

1. **Captura Estéreo Sincronizada (`src/capture.py`)** — Leitura simultânea de duas câmeras em HD (`1280 × 720`) e gerenciamento de sessão física (`src/session.py`).
2. **Calibração Intrínseca Independente e Estéreo (`src/calibration.py`)** — Calibração monocular individual com mapa de cobertura 8×6, incertezas $1\sigma$ (`cv2.calibrateCameraExtended`) e holdout via `solvePnP`, seguida de calibração estéreo com intrínsecos congelados (`CALIB_FIX_INTRINSIC`, `storage_version = 3.0`) e erro epipolar projetivo ($P = K$).
3. **Retificação, Disparidade e Profundidade (`src/rectification.py`, `src/disparity.py`, `src/depth.py`)** — Retificação epipolar, correspondência estéreo **StereoSGBM** com verificação de consistência Esquerda–Direita (**LRC**), filtro **WLS** (quando disponível) e reprojeção métrica 3D via matriz `Q`.
4. **Segmentação, Plano de Apoio e Reconstrução 3D (`src/segmentation.py`, `src/plane.py`, `src/pointcloud.py`, `src/reconstruction.py`)** — Subtração de fundo com mesa vazia (ou fallback), estimação do plano da superfície de apoio via tabuleiro de xadrez ou RANSAC, filtragem estatística da nuvem de pontos e controle de elegibilidade (*fail-safe*).
5. **Bounding Box 3D Orientada (OBB) e Dimensões (`src/measurement.py`)** — Projeção da nuvem filtrada no plano de apoio, ajuste de retângulo delimitador mínimo (`minAreaRect`) e cálculo de **Comprimento × Largura × Altura**, volume delimitador e critérios de qualidade.
6. **Catálogo e Recomendação de Embalagens (`src/packaging.py`, `data/catalog/embalagens_correios.json`)** — Seleção da menor caixa compatível (P, M, G ou GG) considerando espessura de parede (`0,4 cm`), margem de acondicionamento (`0,5 cm` por face), rotações permitidas e taxa de ocupação volumétrica.
7. **Interface Web, Gravação e Exportação (`app.py`, `pages/`, `src/export.py`, `src/recording.py`)** — Operação guiada passo a passo no Streamlit com nuvem 3D interativa (Plotly), gravação contínua em `.mp4` e exportação completa de auditoria em `.zip`.

---

## Estrutura do Repositório

```text
PackMeasure/
├── app.py                        # Entrada principal da aplicação Streamlit multipage
├── pages/
│   ├── medir_objeto.py           # Fluxo guiado de captura, medição 3D e recomendação
│   ├── calibracao.py             # Inspeção/execução de calibração na interface
│   └── catalogo.py               # Consulta e simulação do catálogo de embalagens
├── src/                          # Biblioteca principal do pipeline
│   ├── capture.py                # Captura estéreo e abstração de pares
│   ├── calibration.py            # Calibração intrínseca independente e estéreo (v3.0)
│   ├── rectification.py          # Retificação estéreo e mapas de remapeamento
│   ├── disparity.py              # StereoSGBM, LRC e pós-filtragem
│   ├── depth.py                  # Reprojeção 3D via matriz Q
│   ├── segmentation.py           # Segmentação do objeto e compatibilidade de fundo
│   ├── plane.py                  # Estimação e persistência do plano de apoio
│   ├── pointcloud.py             # Construção e filtragem estatística de nuvens 3D
│   ├── reconstruction.py         # Orquestrador de segmentação + plano + nuvem 3D
│   ├── measurement.py            # OBB 3D, dimensões, projeção 2D e gates de qualidade
│   ├── packaging.py              # Motor de recomendação de embalagens Correios
│   ├── export.py                 # Exportação de pacotes ZIP auditáveis
│   ├── recording.py              # Gravação de sessão em vídeo MP4
│   ├── session.py                # Estado compartilhado da sessão Streamlit
│   └── ui_components.py          # Componentes visuais e estilização
├── scripts/                      # Ferramentas CLI de calibração e diagnóstico
│   ├── capture_intrinsics.py     # Captura monocular guiada (grade 8×6 + foco V4L2)
│   ├── calibrate_intrinsics.py   # Calibração intrínseca monocular (.npz + relatório JSON)
│   ├── preview_stereo_align.py   # Alinhamento visual estéreo e captura sincronizada
│   ├── diagnose_calibration.py   # Calibração estéreo, inspeção e comparação de experimentos
│   └── diagnose_*.py             # Diagnósticos offline de câmeras, estéreo, medição e UI
├── data/
│   └── catalog/embalagens_correios.json  # Catálogo oficial de caixas P, M, G e GG
├── docs/
│   ├── relatorio_revisao_calibracao_issue2.md
│   └── relatorio_validacao_experimental_issue8.md
└── requirements.txt
```

> Pastas locais de saída (`data/calibration/`, `data/captures/`, `data/diagnostics/`, `data/exports/`, `data/recordings/`) são ignoradas pelo Git (mantendo apenas `.gitkeep`).

---

## Pré-requisitos e Instalação

- **Python 3.10+**
- Duas câmeras UVC/V4L2 compatíveis com OpenCV (em Linux, `v4l-utils` é recomendado para travar foco e ajustar exposição/brilho).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Como Executar

### 1. Interface Principal (Streamlit)

```bash
streamlit run app.py
```

A aplicação oferece três páginas:
- **Medir objeto:** prepara câmeras e calibração ativa, registra fundo vazio e plano de apoio, captura o objeto, exibe nuvem 3D interativa, dimensões OBB, recomendação de embalagem e exportação em `.zip` / gravação `.mp4`.
- **Calibração:** visualização e gerenciamento da calibração estéreo ativa.
- **Catálogo de embalagens:** consulta às caixas P, M, G e GG dos Correios e simulador manual de compatibilidade.

### 2. Fluxo Recomendado de Calibração (CLI)

```bash
# 1. Captura e calibração intrínseca independente de cada câmera
python scripts/capture_intrinsics.py --camera-index 0 --camera-id left --cols 9 --rows 6 --square-size-mm 24.0
python scripts/calibrate_intrinsics.py --input-dir data/calibration/intrinsics/left

python scripts/capture_intrinsics.py --camera-index 1 --camera-id right --cols 9 --rows 6 --square-size-mm 24.0
python scripts/calibrate_intrinsics.py --input-dir data/calibration/intrinsics/right

# 2. Alinhamento físico e captura de pares estéreo sincronizados
python scripts/preview_stereo_align.py --left 0 --right 1

# 3. Calibração estéreo definitiva com intrínsecos congelados (CALIB_FIX_INTRINSIC)
python scripts/diagnose_calibration.py \
  --left-intrinsics data/calibration/intrinsics/left/intrinsics_left.npz \
  --right-intrinsics data/calibration/intrinsics/right/intrinsics_right.npz \
  --save data/calibration/stereo_calibration.npz

# 4. Inspeção dos parâmetros salvos
python scripts/diagnose_calibration.py --inspect data/calibration/stereo_calibration.npz
```

---

## Catálogo de Embalagens (Correios)

| Embalagem | Dimensões Externas (C × L × A) | Preço de Referência |
| :--- | :---: | :---: |
| **Caixa Pequena (P)** | `24,0 × 16,0 × 8,0 cm` | BRL 7,40 |
| **Caixa Média (M)** | `30,0 × 22,0 × 13,0 cm` | BRL 8,30 |
| **Caixa Grande (G)** | `36,0 × 28,0 × 28,0 cm` | BRL 15,35 |
| **Caixa Extra Grande (GG)** | `52,0 × 40,0 × 32,0 cm` | BRL 21,60 |

---

## Resumo da Validação Experimental

Os ensaios completos da bancada definitiva estão documentados em [`docs/relatorio_validacao_experimental_issue8.md`](docs/relatorio_validacao_experimental_issue8.md) (e o histórico comparativo anterior em [`docs/relatorio_revisao_calibracao_issue2.md`](docs/relatorio_revisao_calibracao_issue2.md)):

- **Calibração intrínseca independente:** Esquerda com 51 imagens (`97,9%` de cobertura, holdout PnP `1,184 px`); Direita com 59 imagens (`100,0%` de cobertura, holdout PnP `1,206 px`).
- **Calibração estéreo definitiva (`v3.0`, 21 pares rígidos):** RMS estéreo **`1,113 px`** (-25% vs. baseline legado) e erro epipolar médio **`0,518 px`** (-33,6%), com retificação **`mean|dy| = 0,19 px`**, plano de apoio **`RMSE = 0,31 mm`** e reconstrução 3D do tabuleiro com erro **`< 1 mm`**.
- **Objetos reais medidos (1,48–1,96 s/medição):** 4 itens distintos (2 caixas retangulares + 1 objeto cilíndrico + 1 objeto não retangular/orgânico), incluindo medição aprovada sem alertas críticos (`50,9%` de cobertura, 8 octantes), com recomendações coerentes de Caixas **P** e **M**.
- **Bloqueio seguro (*fail-safe*):** 100% dos cenários críticos testados (cobertura `< 20%` em objetos lisos/monocromáticos ou segmentação ambígua) bloquearam automaticamente a exibição de medidas e recomendações inválidas.

### Limitações Conhecidas

- **Escopo físico da bancada de mesa (`Z ≈ 50–55 cm`):** o campo de visão em sobreposição estéreo cobre objetos de porte **P e M**; encomendas **G/GG** exigem elevar a distância física câmera–mesa (ex.: `Z ≈ 1,0–1,3 m`), sem alteração de software.
- **Estéreo passivo (SGBM):** superfícies totalmente lisas, monocromáticas ou altamente reflexivas reduzem a correspondência de textura (tratadas de forma segura pelo bloqueio automático).
- **Câmeras heterogêneas:** diferenças de brilho/balanço de branco entre modelos distintos exigem alinhamento fotométrico manual (`v4l2-ctl`) para maximizar a cobertura de disparidade.

---

## Licença

Consulte o arquivo [`LICENSE`](LICENSE).
