# 05 — Tabuleiro Xadrez 9×6 — Sessão de Calibração B (`calib_20261128_202719_572`)

- **Cenário:** Tabuleiro plano 9×6 apoiado sobre a mesa na mesma sessão física da Calibração B (`2026-11-28 20:27:19`), **sem objeto elevado sobre ele**.
- **Compatibilidade com a Calibração B (`experiment_B.npz`):** **COMPATÍVEL (`compatible_session_calibration_B`)**.

> **Escopo:** Este par comprova a coerência geométrica interna da sessão calibrada (retificação epipolar subpixel, profundidade SGBM e plano de apoio `RMSE = 0,547 mm`), servindo de contraste direto com os pares incompatíveis `01`–`04`. Como não há objeto tridimensional elevado sobre o tabuleiro, não existe bounding box de objeto físico real (a projeção `bbox_virtual_diag_*` mostra exclusivamente a caixa virtual sintética de `16 × 12 × 8 cm` do diagnóstico `S9`).

---

## Arquivos Disponíveis

| Etapa | Artefato | Origem |
| :--- | :--- | :--- |
| Originais | [original_left.png](original_left.png) \| [original_right.png](original_right.png) | `data/calibration/pairs/` |
| Retificação (antes/depois) | [rectified_before_after.png](rectified_before_after.png) | Gerado offline (Exp. B) |
| Retificação epipolar (máscara conservadora) | [rectified_epipolar_existing.png](rectified_epipolar_existing.png) | `data/diagnostics/issue3_review/` |
| Mapa de disparidade SGBM | [disparity_existing.png](disparity_existing.png) | `data/diagnostics/issue3_review/` |
| Mapa de profundidade Z | [depth_existing.png](depth_existing.png) | `data/diagnostics/issue3_review/` |
| Sobreposição ROI do tabuleiro | [segmentation_overlay_existing.png](segmentation_overlay_existing.png) | `data/diagnostics/issue4/` |
| Máscara visual vs profundidade | [visual_vs_depth_existing.png](visual_vs_depth_existing.png) | `data/diagnostics/issue4/` |
| Projeção 2D XZ (nuvem vs plano) | [cloud_xz_projection_existing.png](cloud_xz_projection_existing.png) | `data/diagnostics/issue4/` |
| Nuvem 3D interativa (CDN Plotly) | [point_cloud_3d_existing.html](point_cloud_3d_existing.html) | `data/diagnostics/issue4/` |
| Diagnóstico S9 — OBB virtual no original | [bbox_virtual_diag_orig_existing.png](bbox_virtual_diag_orig_existing.png) | `data/diagnostics/issue5/` |
| Diagnóstico S9 — OBB virtual no retificado | [bbox_virtual_diag_rect_existing.png](bbox_virtual_diag_rect_existing.png) | `data/diagnostics/issue5/` |
| Métricas consolidadas | [metrics_and_blocking.json](metrics_and_blocking.json) | `issue3_review`, `issue4`, `issue5` |

---

## Métricas e Resultados Obtidos (Calibração B)

### Retificação, Disparidade SGBM e Profundidade (`issue3_review`)
- Alinhamento epipolar pós-retificação (54/54 cantos no quadro): **mediana `|yL - yR| = 0,336 px`**, máximo `1,443 px`.
- Cobertura SGBM (máscara conservadora): **`89 099 px` (`9,67%` total / `25,76%` da área pesquisável `345 914 px`)**.
- Profundidade $Z$ mediana global: **`0,4958 m`** | Na ROI do tabuleiro: mediana SGBM **`0,4535 m`** (vs $Z_{\text{GT}} = 0,4085\text{ m}$ nos cantos).
- Cantos casados pelo SGBM: **`46 / 54`** | Erro mediano interno $Z$ nos cantos: **`0,781 mm`** (vs `87,72 mm` no tabuleiro antigo `195349`).

### Plano de Apoio e Filtragem 3D (`issue4`)
- **Plano por triangulação do tabuleiro (54 cantos):** `normal = [0,15267, -0,80125, -0,57853]`, $d = 0,29059\text{ m}$, **`RMSE = 0,547 mm`**, `MAE = 0,436 mm`, `corner_spacing_rmse = 0,196 mm`.
- **RANSAC denso vs tabuleiro:** `12 787` inliers, `RMSE = 2,175 mm`, erro angular **`1,004°`**, diferença de offset `6,603 mm`.
- **ROI do tabuleiro:** `55 945 px` visuais, `20 492` pontos com profundidade válida (**`36,63%`** cobertura). Após filtragem (`8 384` abaixo do plano, `11 889` pertencentes ao plano, `4` SOR), restam apenas **`215` pontos residuais**, comprovando a remoção adequada da superfície de apoio quando não há objeto sobre a mesa.
- **Projeção diagnóstica `S9` (`issue5`):** `12/12` arestas da OBB virtual (`16 × 12 × 8 cm`, 24 amostras por aresta no espaço original distorcido) projetadas sobre o plano real do tabuleiro sem erro de referência.
