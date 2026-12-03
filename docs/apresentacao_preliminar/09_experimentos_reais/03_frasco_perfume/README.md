# 03 — Frasco de Perfume de Vidro (`capture_20261128_195119_911`)

- **Objeto:** Frasco de perfume cilíndrico transparente com tampa metálica (`LA RIVE 315 PRESTIGE`).
- **Data/hora da captura:** `2026-11-28 19:51:19`.
- **Compatibilidade com a Calibração B (`experiment_B.npz`, sessão `20h27–20h36`):** **INCOMPATÍVEL (`known_incompatible`)**.

> **Caso duplo de falha (material + sessão):** Além de pertencer à sessão anterior incompatível, o vidro transparente refrata o fundo e cria reflexões especulares, violando a premissa de correspondência lambertiana do StereoSGBM.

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

### Disparidade SGBM e Profundidade (Máscara Conservadora)
- Pixels válidos totais: **`57 181 / 921 600` (`6,20%`)** | Na área pesquisável (`345 914 px`): **`16,53%`**.
- Disparidade mediana: **`288,38 px`** (P25 `244,50 px`, P75 `361,56 px`).
- Profundidade $Z$ mediana: **`0,4831 m`** (P05 `0,2859 m`, P95 `0,8136 m`).
- Consistência LRC (relatório Issue #3): **`79,68%`**.

### Segmentação, Reconstrução e Plano (`background_subtraction` com fundo `194802_297`)
- Área visual segmentada: **`15 795 px`** (`3,70%` da área válida esquerda; 6 componentes detectadas, componente do frasco selecionada).
- Cobertura de profundidade dentro da máscara: **`11,95%`** (`1 888 px` válidos — pior cobertura entre os objetos testados). Como visível em [visual_vs_depth.png](visual_vs_depth.png), quase todo o corpo de vidro fica em vermelho (sem profundidade), restando apenas fragmentos na tampa e nas letras frontais.
- Filtragem da nuvem 3D: **`1 888 → 1 841 pts`** (`97,51%` retidos; `-24` SOR, `-23` pequenos clusters).
- Plano de apoio (RANSAC): **Falhou** — Tentativa 1 rejeitada (`77,4%` abaixo do plano); tentativa final com **`14,2% < 15,0%`** de inliers.
- Comparação com `color_intensity`: captura `335 797 px` (`78,60%` da área válida) por causa da folha branca e bloqueia (`dispersão no 2º eixo = 22,95 mm < 30,00 mm`, cobertura `15,49%`).

### Alertas e Motivos de Bloqueio
- **Status:** `blocked_by_eligibility` (`quality_status = "blocked"`, `bounding_box = None`, `recommendation = None`).
- **Códigos de bloqueio:** `no_valid_support_plane`, `critically_low_depth_coverage`, `known_geometric_incompatibility`.
- **Observação:** Sem a flag externa, o pipeline natural bloqueia igualmente por `no_valid_support_plane` e `critically_low_depth_coverage` (`12,0% < 20,0%`).
