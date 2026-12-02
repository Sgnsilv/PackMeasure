# 04 — Disparidade Densa (SGBM) e Profundidade Métrica

Esta pasta consolida os mapas de disparidade SGBM, mapas de profundidade métrica ($Z$), parâmetros utilizados, métricas de cobertura e consistência LRC, além da comparação entre pares consistentes e capturas antigas incompatíveis (Issue #3, `src/disparity.py` e `src/depth.py`).

## Arquivos Disponíveis

### Pares consistentes da sessão de calibração (Experimento B, máscara conservadora)
- `calib_20261128_202719_572`: [disparidade](calib_20261128_202719_572_experiment_B_conservadora_disparity.png) | [profundidade](calib_20261128_202719_572_experiment_B_conservadora_depth.png)
- `calib_20261128_202801_637` (pose de referência *in-sample* da calibração): [disparidade](calib_20261128_202801_637_experiment_B_conservadora_disparity.png) | [profundidade](calib_20261128_202801_637_experiment_B_conservadora_depth.png)

### Capturas antigas incompatíveis (evidência de incompatibilidade geométrica)
- Caixa de filtros (`capture_20261128_195053_261`): [disparidade](capture_20261128_195053_261_experiment_B_disparity.png) | [profundidade](capture_20261128_195053_261_experiment_B_depth.png)
- Tabuleiro antigo (`capture_20261128_195349_950`): [disparidade](capture_20261128_195349_950_experiment_B_disparity.png) | [profundidade](capture_20261128_195349_950_experiment_B_depth.png)

## Parâmetros SGBM e Profundidade Efetivamente Utilizados

| Parâmetro | Valor no Pipeline Padrão (`PipelineConfigBundle`) | Valor no Diagnóstico `issue3` |
| :--- | :--- | :--- |
| **Modo** | `SGBM_3WAY` (`cv2.STEREO_SGBM_MODE_SGBM_3WAY`) | `SGBM_3WAY` |
| **Janela (`block_size`)** | `7` | `7` |
| **`min_disparity` / `num_disparities`** | Auto p/ $Z\in[0{,}25; 1{,}50]\text{ m}$ (`80` / `480` no Exp. B; padrão fixo `80` / `448`) | `80` / `480` |
| **`P1` / `P2` (3 canais BGR)** | $8 \times 3 \times 7^2 = 1176$ / $32 \times 3 \times 7^2 = 4704$ | `1176` / `4704` |
| **`disp12_max_diff`** | `2` px | `2` px |
| **`uniqueness_ratio`** | `10` % | `10` % |
| **`speckle_window_size` / `speckle_range`** | `100` / `2` | `100` / `2` |
| **`pre_filter_cap`** | `31` | `31` |
| **Máscaras conservadoras** | `use_conservative_masks=True` (erosão + máscara pesquisável) | Avaliada antes vs depois |
| **LRC (`compute_lrc` / `apply_lrc_filter`)** | `False` / `False` (opcional na UI; `lrc_max_diff_px=1.5`) | `True` / `False` |
| **Intervalo físico de profundidade** | $Z \in [0{,}15; 2{,}00]\text{ m}$, $d_{\text{eff}} \ge 0{,}001\text{ px}$ | $Z \in [0{,}15; 2{,}00]\text{ m}$ |

## Comparação: Pares Consistentes vs Incompatíveis (Experimento B)

| Par | Tipo / Compatibilidade | Validez Total (%) | Validez na Área Válida (%) | Validez ROI Tabuleiro (%) | Consistência LRC (%) | Cantos Casados | Erro Mediano Interno Z (mm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `calib_20261128_202719_572` | Consistente (Exp. B, pré-máscara) | 9,95% | 21,43% | 37,70% | 87,67% | 46 / 54 | 0,781 mm (coerência interna) |
| `calib_20261128_202719_572` | Consistente (máscara conservadora) | 9,67% | 25,76% (pesq.) | — | — | — | 0,781 mm (coerência interna) |
| `calib_20261128_202801_637` | Consistente *in-sample* (Exp. B, conservadora) | 12,82% | 34,16% (pesq.) | — | — | — | 1,065 mm (coerência interna) |
| `capture_20261128_195053_261` | **Antigo incompatível** (caixa) | 5,96% | 12,82% | 11,81% (ROI aprox.) | 73,96% | — | — |
| `capture_20261128_195349_950` | **Antigo incompatível** (tabuleiro) | 6,46% | 13,91% | 17,70% | 79,51% | 13 / 54 | **87,724 mm** (erro epipolar 41,5 px) |

> **Nota importante:** Os desvios de `0,781 mm` e `1,065 mm` nos cantos do tabuleiro medem exclusivamente a **coerência geométrica interna** entre o SGBM e a triangulação dos cantos sob o mesmo modelo de calibração B; **não** representam precisão dimensional física validada contra trena/paquímetro (Issue #8).

## Varredura de Parâmetros SGBM (Resumo do `sgbm_sweep`)

- **`bs=7, SGBM_3WAY, uniq=10` (adotada):** `168,7 ms`, `21,43%` válidos na área retificada esquerda (`37,70%` no tabuleiro), `46/54` cantos, `11,81%` na ROI da caixa.
- **`bs=7, SGBM_3WAY, uniq=10 + LRC_filter`:** reduz cobertura para `7,15%` na imagem e `2,34%` na caixa (por isso `apply_lrc_filter=False` por padrão).
- **`bs=7, SGBM` / `HH`:** mais lentos (`463,8 ms` e `1208,5 ms`) e menor cobertura (`19,01%` e `12,44%`).
