# 06 — Bounding Box 3D Orientada (OBB) e Qualidade Dimensional

Esta pasta reúne as visualizações 2D/3D das bounding boxes orientadas, projeções nas imagens retificada e original, experimentos sintéticos e diagnósticos de oclusão, outliers e subestimação dimensional (Issue #5, `src/measurement.py`).

> **Aviso metodológico obrigatório:** Todos os cenários S1 a S9 abaixo são **experimentos sintéticos controlados** ou **diagnóstico geométrico de projeção** (`real_diag_S9` sobre plano real do tabuleiro). Nenhum resultado desta pasta comprova precisão dimensional física da bancada definitiva (Issue #8).

## Arquivos Disponíveis

- **S1 — Caixa alinhada sintética (16×12×8 cm):** [Projeção 2D no plano](synthetic_S1_plane_2d.png) | [Projeção 3D na imagem](synthetic_S1_obb_proj.png) | [Nuvem + OBB 3D HTML](synthetic_S1_cloud_obb.html)
- **S2 — Invariância rotacional (30°, 45°):** [Plano 2D 45°](synthetic_S2_plane_2d_45deg.png) | [Projeção 30°](synthetic_S2_rot_30.png) | [Projeção 45°](synthetic_S2_rot_45.png)
- **S3 — Plano inclinado (16×12×8 cm vs AABB da câmera):** [Projeção 3D](synthetic_S3_tilted_proj.png) | [Nuvem + OBB HTML](synthetic_S3_tilted_cloud.html)
- **S4 — Ruído e outliers após filtragem:** [Projeção após filtragem](synthetic_S4_filtered_proj.png)
- **S5 — Objeto irregular em L (volume físico 1,224 L vs OBB 1,944 L):** [Plano 2D](synthetic_S5_irregular_plane_2d.png) | [Projeção 3D](synthetic_S5_irregular_proj.png) | [Nuvem + OBB HTML](synthetic_S5_irregular_cloud.html)
- **S9 — Projeção em polilinhas curvas vs retas e diagnóstico real:**
  - [Comparação sintética reta vs polilinha](synthetic_S9_straight_vs_polyline.png)
  - [Diagnóstico real S9 — OBB virtual projetada na imagem original (polilinhas)](real_diag_S9_calib_20261128_202719_572_orig.png)
  - [Diagnóstico real S9 — OBB virtual projetada na imagem retificada](real_diag_S9_calib_20261128_202719_572_rect.png)
- **Resumo quantitativo completo:** [summary_bounding_box.json](summary_bounding_box.json)

> **Dependência de internet para os arquivos `.html`:** Os arquivos `synthetic_S1_cloud_obb.html`, `synthetic_S3_tilted_cloud.html` e `synthetic_S5_irregular_cloud.html` referenciam `plotly-4.1.1.min.js` via CDN externa (`https://cdn.plot.ly/plotly-4.1.1.min.js`) e requerem conexão com a internet para renderização interativa no navegador. Em ambiente sem internet, utilize as projeções estáticas `.png` ou a visualização 3D integrada do Streamlit local.

## Dimensões Esperadas vs Estimadas (Experimentos Sintéticos)

| Cenário | Dimensões Esperadas (cm) | Dimensões Estimadas (cm) | Erro Absoluto (mm) | Status de Qualidade / Recomendação |
| :--- | :---: | :---: | :---: | :--- |
| `S1_aligned_box` | 16,0 × 12,0 × 8,0 | 15,998 × 11,891 × 8,000 | 0,02 / 1,09 / 0,00 | `estimated_no_critical_alerts` → `caixa_m` |
| `S2_yaw_30deg` | 16,0 × 12,0 × 8,0 | 15,999 × 12,000 × 8,000 | 0,01 / 0,00 / 0,00 | `estimated_no_critical_alerts` → `caixa_m` |
| `S2_yaw_45deg` | 16,0 × 12,0 × 8,0 | 15,997 × 11,999 × 8,000 | 0,03 / 0,01 / 0,00 | `estimated_no_critical_alerts` → `caixa_m` |
| `S2_yaw_90deg` | 16,0 × 12,0 × 8,0 | 15,805 × 12,000 × 8,000 | 1,96 / 0,00 / 0,00 | `estimated_no_critical_alerts` (spread ≤ 1,94 mm) |
| `S3_tilted_plane` | 16,0 × 12,0 × 8,0 | 15,999 × 11,997 × 8,000 | 0,01 / 0,03 / 0,00 | AABB da câmera seria **20,92 × 13,91 × 17,09 cm** |
| `S4_before_filtering` | 16,0 × 12,0 × 8,0 | **28,429 × 23,832 × 29,469** | 124,3 / 118,3 / 214,7 | `estimated_requires_review` (suprimida; P2–P98 Δ=213,4 mm) |
| `S4_after_filtering` | 16,0 × 12,0 × 8,0 | 16,302 × 12,838 × 8,287 | 3,02 / 8,38 / 2,87 | `estimated_requires_review` (suprimida; Δ=12,0 mm / 9,3%) |
| `S5_irregular_L_object` | 18,0 × 12,0 × 9,0 (OBB) | 17,999 × 11,998 × 9,000 | 0,01 / 0,02 / 0,00 | Vol. OBB `1,944 L` vs vol. físico real `1,224 L` |

## Oclusão, Subestimação Dimensional e Alertas de Qualidade (S6 e S7)

*(Não há arquivos PNG individuais para S6a–S6d e S7; as evidências quantitativas constam integralmente em [summary_bounding_box.json](summary_bounding_box.json))*

| Cenário Sintético | Fenômeno Simulado | Estimativa (cm) / Erro | Comportamento dos Indicadores Cegos |
| :--- | :--- | :---: | :--- |
| `S6a_lateral_cut_35mm` | Oclusão lateral limpa (-35 mm no comprimento) | 12,499 × 11,997 × 8,000 (**-35,0 mm / 21,88%**) | **Não detectável** sem ground truth (`estimated_no_critical_alerts`) — simula uma caixa menor íntegra |
| `S6b_base_occluded_30mm` | Base oculta até 30 mm acima da mesa | 15,997 × 12,000 × 8,000 (0,03 mm) | Emite aviso informativo `lacuna_na_base_junto_ao_plano` (30 mm), mas **preserva altura** ancorada em $h=0$ |
| `S6c_top_occluded_above_55mm` | Topo oculto acima de 55 mm | 19,995 × 9,595 × 5,500 (**-25,0 mm altura / 31,25%**) | **Não detectável** sem ground truth (recomenda `caixa_p` subdimensionada em vez de `caixa_m`) |
| `S6d_border_truncation` | Objeto truncado na borda direita da imagem | 11,998 × 11,174 × 8,000 (**-40,0 mm / 25,01%**) | **Detectado automaticamente** (`possible_boundary_truncation` em `imagem_direita`); `requires_operator_review=True` e recomendação suprimida |
| `S7a..S7e` | Nuvem vazia, pontos colineares, plano ausente, seg. ambígua, cobertura 8,8% | `None` (bloqueada) | Status `blocked_by_eligibility` ou `degenerate_geometry`; OBB e recomendação estritamente suprimidas |

- **Projeção Geométrica (`S9`):** Erro de ida e volta retificada ↔ original de `3 × 10⁻⁶ px`; omissão de $R_1^T$ causaria erro de `172,26 px`; amostragem de 24 pontos por aresta reduz desvio de corda da distorção (`1,636 px` na periferia do Exp. B e `2,295 px` com $k_1=-0{,}35$).
