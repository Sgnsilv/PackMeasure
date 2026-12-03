# 04 — Tabuleiro Xadrez 9×6 — Sessão Antiga (`capture_20261128_195349_950`)

- **Cenário:** Tabuleiro xadrez 9×6 (`25 mm`) capturado na sessão anterior (`2026-11-28 19:53:49`), atuando como **controle negativo quantitativo** da incompatibilidade geométrica.
- **Compatibilidade com a Calibração B (`experiment_B.npz`, sessão `20h27–20h36`):** **INCOMPATÍVEL (`known_incompatible`)**.

> **Evidência direta do deslocamento das câmeras:** Em [rectified_before_after.png](rectified_before_after.png), observa-se que as linhas epipolares verdes horizontais após a retificação **não cruzam os mesmos cantos** do tabuleiro entre esquerda e direita (`27,73 px` de desalinhamento vertical mediano pós-retificação), contrastando diretamente com [05_tabuleiro_sessao_calibracao/rectified_before_after.png](../05_tabuleiro_sessao_calibracao/rectified_before_after.png) (`0,336 px`).

---

## Arquivos Disponíveis

| Etapa | Artefato | Origem |
| :--- | :--- | :--- |
| Originais | [original_left.png](original_left.png) \| [original_right.png](original_right.png) | `data/captures/` |
| Retificação (antes/depois) | [rectified_before_after.png](rectified_before_after.png) | Gerado offline (Exp. B) |
| Retificação epipolar existente | [rectified_epipolar_existing.png](rectified_epipolar_existing.png) | `data/diagnostics/issue3/` |
| Mapa de disparidade SGBM | [disparity_existing.png](disparity_existing.png) | `data/diagnostics/issue3/` |
| Mapa de profundidade Z | [depth_existing.png](depth_existing.png) | `data/diagnostics/issue3/` |
| Máscara visual (Teal vs descartados) | [segmentation_mask.png](segmentation_mask.png) | Gerado offline (`bg_sub`) |
| Sobreposição na retificada | [segmentation_overlay.png](segmentation_overlay.png) | Gerado offline (`bg_sub`) |
| Máscara visual vs profundidade | [visual_vs_depth.png](visual_vs_depth.png) | Gerado offline (`bg_sub`) |
| Projeção 2D XZ da nuvem | [cloud_xz_projection.png](cloud_xz_projection.png) | Gerado offline |
| Nuvem 3D interativa (CDN Plotly) | [point_cloud_3d.html](point_cloud_3d.html) | Gerado offline |
| Métricas, alertas e bloqueios | [metrics_and_blocking.json](metrics_and_blocking.json) | Consolidado offline |
| **Bounding Box 3D** | *Omitida (`None`)* | Bloqueada por elegibilidade |

---

## Métricas e Resultados Obtidos (Calibração B)

### Auditoria Epipolar e SGBM (Issue #3)
- Erro epipolar pré-retificação (Issue #3): **média `41,46 px`**, **mediana `41,59 px`**, **máximo `46,33 px`**.
- Desalinhamento vertical pós-retificação nos cantos do tabuleiro: **mediana `|yL - yR| = 27,73 px`** (`> 5,00 px` tolerância de segurança).
- Cantos casados pelo SGBM: apenas **`13 / 54`** (contra `46 / 54` no par compatível `202719`), com **erro mediano de disparidade de `52,19 px`** e **erro mediano em $Z$ de `87,72 mm`** (`0,0877 m`, vs `0,78 mm` no par compatível).
- Pixels válidos totais (máscara conservadora): **`56 850 / 921 600` (`6,17%`)** | Área pesquisável: **`16,43%`** | Consistência LRC: **`79,51%`**.

### Segmentação, Plano de Apoio e Bloqueio
- **Tentativa de plano pelo próprio tabuleiro (`estimate_plane_from_chessboard_pair`):** **Rejeitada automaticamente** (`success = False`, `quality_status = "unavailable"`):
  > *"Erro epipolar excessivo nos cantos do tabuleiro (mediana |yL-yR|=27.73 px > 5.00 px). A captura pode ser incompatível com a calibração ativa."*
- **Segmentação (`background_subtraction` com fundo `194802_297`):** `62 156 px` (`14,55%`), cobertura Z `15,55%` (`9 666 px`), nuvem `9 666 → 9 476 pts`.
- **RANSAC:** Falhou (`14,2% < 15,0%` inliers; Tentativa 1 rejeitada com `100,0%` abaixo do plano).
- **Status final:** `blocked_by_eligibility` (`bounding_box = None`, `recommendation = None`), códigos `no_valid_support_plane`, `critically_low_depth_coverage`, `known_geometric_incompatibility`.
