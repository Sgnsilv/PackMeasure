# 01 — Caixa de Filtros de Café (`capture_20261128_195053_261`)

- **Objeto:** Caixa de papelão opaca e texturizada (`FILTRO COADOR DE CAFÉ E CHÁ — Tamanho 101`).
- **Data/hora da captura:** `2026-11-28 19:50:53`.
- **Compatibilidade com a Calibração B (`experiment_B.npz`, sessão `20h27–20h36`):** **INCOMPATÍVEL (`known_incompatible`)**.

> **Preservação de resultado ruim:** Embora a caixa tenha textura e geometria cúbica ideais para SGBM, ela foi capturada **antes** do reposicionamento das câmeras usado na Calibração B (deslocamento mediano de fundo de `+80,93 px` em $x$ e `+14,77 px` em $y$ na câmera esquerda). Nenhuma dimensão é válida ou exibida.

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
- Pixels válidos totais: **`52 176 / 921 600` (`5,66%`)** | Na área pesquisável (`345 914 px`): **`15,08%`**.
- Disparidade mediana: **`305,19 px`** (P25 `270,88 px`, P75 `366,00 px`).
- Profundidade $Z$ mediana: **`0,4565 m`** (P05 `0,3272 m`, P95 `0,8985 m`).
- Consistência LRC (relatório Issue #3): **`73,96%`**; na ROI aproximada da caixa (`54 261 px`), apenas `11,81%` (`6 407 px`) tiveram profundidade válida.

### Segmentação, Reconstrução e Plano (`background_subtraction` com fundo `194802_297`)
- Área visual segmentada: **`57 639 px`** (`13,49%` da área válida esquerda; inclui a caixa e parte da sombra lateral esquerda).
- Cobertura de profundidade dentro da máscara: **`12,50%`** (`7 207 px` válidos — abaixo do limiar crítico de `20%`).
- Filtragem da nuvem 3D: **`7 207 → 6 489 pts`** (`90,04%` retidos; `-238` SOR, `-480` pequenos clusters, `0` removidos pelo plano porque o plano falhou).
- Plano de apoio (RANSAC): **Falhou** — Tentativa 1 rejeitada por posicionar `99,6%` do objeto abaixo do plano; tentativa final com proporção de inliers insuficiente (**`14,2% < 15,0%`**).
- Comparação com `color_intensity` (sem fundo prévio): captura `347 303 px` (`81,29%` da área válida) por causa da folha branca, toca a borda e também bloqueia (`95 < 300` candidatos RANSAC e `14,83%` cobertura Z).

### Alertas e Motivos de Bloqueio
- **Status:** `blocked_by_eligibility` (`quality_status = "blocked"`, `bounding_box = None`, `recommendation = None`).
- **Códigos de bloqueio:** `no_valid_support_plane`, `critically_low_depth_coverage`, `known_geometric_incompatibility`.
- **Observação:** Mesmo sem passar a flag externa `known_geometric_incompatibility`, o pipeline já bloqueia naturalmente a medição por `no_valid_support_plane` e `critically_low_depth_coverage` (`12,5% < 20,0%`).
