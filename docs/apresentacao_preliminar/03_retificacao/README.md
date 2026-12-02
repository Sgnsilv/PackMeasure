# 03 — Geometria Epipolar e Retificação

Esta pasta reúne as evidências de retificação estéreo (Bouguet / `cv2.stereoRectify`), matrizes de projeção e métricas de alinhamento epipolar (Issue #3, `src/rectification.py`).

## Arquivos Disponíveis

- **Comparação epipolar — Par consistente `calib_20261128_202719_572`:**
  - Exp. B (`alpha=1.0`, `CALIB_ZERO_DISPARITY=True`): [calib_20261128_202719_572_experiment_B_epipolar.png](calib_20261128_202719_572_experiment_B_epipolar.png)
  - Exp. B (`alpha=0.5`, `CALIB_ZERO_DISPARITY=True`): [calib_20261128_202719_572_experiment_B_alpha05_epipolar.png](calib_20261128_202719_572_experiment_B_alpha05_epipolar.png)
  - Exp. D (`alpha=1.0`, `CALIB_ZERO_DISPARITY=True`): [calib_20261128_202719_572_experiment_D_epipolar.png](calib_20261128_202719_572_experiment_D_epipolar.png)
  - Originais pré-retificação: [esquerda](../../../data/calibration/pairs/calib_20261128_202719_572_left.png) | [direita](../../../data/calibration/pairs/calib_20261128_202719_572_right.png)
- **Comparação epipolar — Capturas antigas (incompatíveis com Exp. B):**
  - Caixa de filtros (`capture_20261128_195053_261`): [pós-retificação](capture_20261128_195053_261_experiment_B_epipolar.png) | originais [esq](../../../data/captures/capture_20261128_195053_261_left.png) / [dir](../../../data/captures/capture_20261128_195053_261_right.png)
  - Tabuleiro antigo (`capture_20261128_195349_950`): [pós-retificação](capture_20261128_195349_950_experiment_B_epipolar.png) | originais [esq](../../../data/captures/capture_20261128_195349_950_left.png) / [dir](../../../data/captures/capture_20261128_195349_950_right.png)
- **Resumos JSON:** [summary_retificacao_estereo.json](summary_retificacao_estereo.json) | [consistent_validation_summary.json](consistent_validation_summary.json)

## Matrizes de Retificação (Experimento B, `alpha=1.0`, `CALIB_ZERO_DISPARITY=True`)

- **Foco retificado ($f_{\text{rect}}$):** `636,6589 px` | **Baseline retificada ($B_{\text{rect}}$):** `0,218837 m` (`21,884 cm`)
- **Ponto principal retificado:** $c_{x1} = c_{x2} = 755{,}6364\text{ px}$ ($\Delta c_x = 0{,}0\text{ px}$), $c_y = 238{,}4011\text{ px}$

$$R_1 = \begin{bmatrix} 0{,}962751 & -0{,}225749 & 0{,}148822 \\ 0{,}222521 & 0{,}974179 & 0{,}038213 \\ -0{,}153605 & -0{,}003674 & 0{,}988125 \end{bmatrix}, \quad R_2 = \begin{bmatrix} 0{,}953394 & 0{,}075288 & -0{,}292183 \\ -0{,}081521 & 0{,}996629 & -0{,}009198 \\ 0{,}290506 & 0{,}032589 & 0{,}956318 \end{bmatrix}$$

$$P_1 = \begin{bmatrix} 636{,}658903 & 0 & 755{,}636387 & 0 \\ 0 & 636{,}658903 & 238{,}401083 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}, \quad P_2 = \begin{bmatrix} 636{,}658903 & 0 & 755{,}636387 & -139{,}324255 \\ 0 & 636{,}658903 & 238{,}401083 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}$$

$$Q = \begin{bmatrix} 1 & 0 & 0 & -755{,}636387 \\ 0 & 1 & 0 & -238{,}401083 \\ 0 & 0 & 0 & 636{,}658903 \\ 0 & 0 & 4{,}569620 & 0 \end{bmatrix}$$

## Métricas de Alinhamento e Regiões Válidas (24 pares da calibração)

*(Extraído de `summary_retificacao_estereo.json` — `rectification_comparison_24_pairs`)*

| Calib. | $\alpha$ | `zero_disp` | $f_{\text{rect}}$ (px) | Área Válida Esq. / Dir. (%) | Sobrep. Válida (%) | ROI Comum (%) | `in_frame` (%) | $|\Delta y|$ Méd. / Mediana / P95 (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp. B | 0,0 | `True` | 2270,7 | 100,0 / 100,0 | 100,0 | 100,0 | 7,3 | 1,867 / 1,519 / 4,706 |
| Exp. B | 0,5 | `True` | 1453,7 | 95,7 / 97,8 | 93,5 | 61,2 | 56,5 | 1,195 / 0,972 / 3,013 |
| **Exp. B** | **1,0** | **`True`** | **636,7** | **46,5 / 50,8** | **29,4** | **11,7** | **100,0** | **0,523 / 0,426 / 1,319** |
| Exp. B | -1,0 | `True` | 991,9 | 70,7 / 82,8 | 54,9 | 28,4 | 94,4 | 0,815 / 0,663 / 2,056 |
| Exp. B | 1,0 | `False` | 712,7 | 48,9 / 63,7 | 43,4 | 20,8 | 100,0 | 0,586 / 0,477 / 1,477 |
| Exp. D | 1,0 | `True` | 646,9 | 49,6 / 53,0 | 31,4 | 12,4 | 100,0 | 0,447 / 0,337 / 1,201 |
| Exp. D | 0,5 | `True` | 1377,6 | 91,5 / 98,2 | 89,7 | 56,4 | 64,4 | 0,951 / 0,717 / 2,557 |

- **Por que $\alpha=1{,}0$ e `CALIB_ZERO_DISPARITY=True` foram adotados:** Com $\alpha=0{,}0$ ou $\alpha=0{,}5$, a inclinação relativa da montagem faz com que apenas `7,3%` ou `56,5%` dos cantos do tabuleiro permaneçam dentro do quadro útil (`in_frame_pct`), além de inflar $f_{\text{rect}}$ para `2270,7 px`. Com $\alpha=1{,}0$, `100%` dos cantos permanecem visíveis e `CALIB_ZERO_DISPARITY=True` mantém $\Delta c_x = 0$, assegurando a fórmula simples $Z = fB/d$ sem disparidades negativas.
- **Contraste com par antigo incompatível (`capture_20261128_195349_950`):** O erro epipolar mediano/médio nos cantos salta para `41,59 px` / `41,46 px` (máximo `46,33 px`), inviabilizando correspondência horizontal correta.
