# 02 — Calibração Individual e Estéreo

Esta pasta consolida os resultados da calibração monocular (método de Zhang) e estéreo (Issue #2, `src/calibration.py`).

## Arquivos e Referências

- Relatório comparativo original da Issue #2: [relatorio_revisao_calibracao_issue2.md](relatorio_revisao_calibracao_issue2.md)
- Par excluído #17 (ângulo elevado + reflexo especular nos cantos superiores): [calib_20261128_203439_790_left.png](calib_20261128_203439_790_left.png)
- Pose de referência (*in-sample*, yaw acentuado ~+50,6°): [calib_20261128_203031_359_left.png](calib_20261128_203031_359_left.png)
- Pares representativos versionados em `data/calibration/pairs/`:
  - `calib_20261128_202719_572`: [esquerda](../../../data/calibration/pairs/calib_20261128_202719_572_left.png) | [direita](../../../data/calibration/pairs/calib_20261128_202719_572_right.png)
  - `calib_20261128_202801_637` (pose de referência *in-sample*): [esquerda](../../../data/calibration/pairs/calib_20261128_202801_637_left.png) | [direita](../../../data/calibration/pairs/calib_20261128_202801_637_right.png)
- Arquivos `.npz` versionados (esquema v2.0, `allow_pickle=False`):
  - [stereo_calibration.npz](../../../data/calibration/stereo_calibration.npz) (cópia ativa do Experimento B)
  - [experiment_A.npz](../../../data/calibration/experiment_A.npz) | [experiment_B.npz](../../../data/calibration/experiment_B.npz) | [experiment_C.npz](../../../data/calibration/experiment_C.npz) | [experiment_D.npz](../../../data/calibration/experiment_D.npz)

## Padrão de Calibração

- **Padrão geométrico:** Tabuleiro de xadrez `10 × 7` quadrados (`9 × 6` cantos internos = `54` pontos por imagem).
- **Espaçamento físico nominal:** `24,0 × 24,0 mm` (`0,024 m`).
- **Detecção:** `cv2.findChessboardCornersSB` (fallback `cv2.findChessboardCorners` + `cv2.cornerSubPix`) com verificação de ordenação consistente (`ensure_corner_ordering_consistency`).

## Comparação dos Experimentos A, B, C e D

*(Valores extraídos diretamente de `experiment_{A..D}.npz` e `relatorio_revisao_calibracao_issue2.md`)*

| Métrica / Parâmetro | Exp. A | **Exp. B (Selecionada)** | Exp. C | Exp. D |
| :--- | :---: | :---: | :---: | :---: |
| **Política Intrínseca** | `CALIB_FIX_INTRINSIC` | `CALIB_FIX_INTRINSIC` | `CALIB_FIX_INTRINSIC` | Conjunta (`fix_intrinsic=False`) |
| **Pares utilizados** | 26 | **24** | 22 | 24 |
| **Pares excluídos** | Nenhum | **#17, #18** | #17, #18, #24, #25 | #17, #18 |
| **RMS Esq. (px)** | 1,535 | **1,440** | 1,342 | 1,452 |
| **RMS Dir. (px)** | 1,227 | **1,186** | 1,054 | 1,214 |
| **RMS Estéreo (px)** | 1,567 | **1,484** | 1,378 | 1,414 |
| **Baseline $\lVert T \rVert$ (cm)** | 21,881 | **21,884** | 22,111 | 21,496 |
| **Erro Epipolar Médio (px)** | 0,869 | **0,780** | 0,790 | 0,646 |
| **Erro Epipolar Mediana (px)** | 0,746 | **0,636** | 0,566 | 0,489 |
| **Erro Epipolar P95 (px)** | 2,092 | **1,949** | 2,129 | 1,720 |
| **Erro Epipolar Máximo (px)** | 4,093 | **3,274** | 3,674 | 3,120 |
| **Epipolar Médio — 3 Poses Ref. (*in-sample*, px)** | 0,746 | **0,746** | 0,719 | 0,562 |

> **Nota sobre as 3 poses de referência:** Os pares `calib_20261128_202801_637`, `calib_20261128_203031_359` e `calib_20261128_203536_224` constam em `pair_ids` de todos os quatro arquivos `.npz` (Experimentos A a D). Portanto, essa métrica constitui uma avaliação *in-sample* de consistência geométrica interna nessas poses específicas, e não um teste cego fora da amostra (*holdout*).

> **Correção metodológica do erro epipolar:** Antes da correção em `compute_epipolar_errors`, os cantos distorcidos eram aplicados diretamente à matriz fundamental $F$, inflando o erro médio de 26 pares para `2,478 px`. Ao mapear primeiro via `cv2.undistortPoints(..., P=K)`, o erro médio real cai para `0,869 px` (Exp. A) e `0,780 px` (Exp. B).

## Parâmetros Completos da Calibração Provisória Selecionada (Experimento B)

- **Matriz Intrínseca Esquerda ($K_{\text{esq}}$):**
  $$K_{\text{esq}} = \begin{bmatrix} 1027{,}2888 & 0 & 673{,}5188 \\ 0 & 1033{,}0027 & 300{,}1471 \\ 0 & 0 & 1 \end{bmatrix}$$
- **Coeficientes de Distorção Esquerda ($D_{\text{esq}}$):** `[0.013472, 0.181597, -0.034866, 0.012576, -0.196398]`
- **Matriz Intrínseca Direita ($K_{\text{dir}}$):**
  $$K_{\text{dir}} = \begin{bmatrix} 930{,}4910 & 0 & 596{,}2109 \\ 0 & 950{,}7228 & 254{,}3665 \\ 0 & 0 & 1 \end{bmatrix}$$
- **Coeficientes de Distorção Direita ($D_{\text{dir}}$):** `[0.178603, -0.715424, -0.049850, -0.018817, 1.203352]`
- **Matriz de Rotação Estéreo ($R$):**
  $$R = \begin{bmatrix} 0{,}855118 & -0{,}295711 & 0{,}425827 \\ 0{,}289249 & 0{,}953779 & 0{,}081490 \\ -0{,}430242 & 0{,}053486 & 0{,}901128 \end{bmatrix}$$
- **Vetor de Translação ($T$, metros):** `[-0.208638, -0.016476, 0.063940]^T` ($\lVert T \rVert = 0{,}218837\text{ m} = 21{,}884\text{ cm}$)

## Seleção da Calibração B e Justificativa das Exclusões

1. **Por que a Calibração B foi selecionada (provisória):** Mantém `CALIB_FIX_INTRINSIC`, preservando os modelos intrínsecos monoculares independentes, reduzindo o RMS estéreo de `1,567` para `1,484 px` e o erro epipolar médio de `0,869` para `0,780 px` sem alterar o baseline físico (`21,88 cm`) nem comprometer a amplitude angular (`111,4°` pitch / `99,7°` yaw). No Experimento D, embora o erro epipolar médio seja menor (`0,646 px`), a otimização conjunta altera $K$ e reduz o baseline estimado para `21,50 cm`.
2. **Exclusão de #17 (`calib_20261128_203439_790`) e #18 (`calib_20261128_203445_306`):** O par #17 teve o maior erro epipolar do conjunto (`1,534 px` no Exp. A) e RMS esquerdo elevado (`2,204 px`) devido ao ângulo elevado e reflexo luminoso nos cantos superiores; o par #18 apresentou o maior erro monocular esquerdo (`2,517 px`) por desfoque de movimento no smartphone.
3. **Rejeição da exclusão de #24 e #25 (Experimento C):** Apesar de diminuir o RMS de treino para `1,378 px`, desestabilizou $k_1$ da câmera esquerda (salto de `0,0135` para `0,1359`), retraiu $c_y$ para `223,9 px` e piorou o percentil 95 epipolar de `1,949` para `2,129 px` (indício de possível sobreajuste e instabilidade paramétrica, motivando sua rejeição).

## Evidências Indisponíveis

- **Visualizações pré-renderizadas da detecção de cantos:** Não há arquivos PNG estáticos de cantos desenhados salvos no workspace. A detecção anotada pode ser visualizada dinamicamente via Streamlit (página `Calibração`) ou pela função `detect_stereo_corners(..., annotate=True)` em `src/calibration.py`.
