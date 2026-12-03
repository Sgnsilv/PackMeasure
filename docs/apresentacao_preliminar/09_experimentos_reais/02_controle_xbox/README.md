# 02 — Controle Xbox Preto (`capture_20261128_194807_920`)

- **Objeto:** Controle Xbox preto (superfície opaca curva escura, baixa textura local).
- **Capturas reais no workspace:**
  - **Principal (`194807`):** `capture_20261128_194807_920` (`2026-11-28 19:48:07`) — sobre folha branca com controle RGB à direita, possuindo fundo vazio correspondente (`194802_297`).
  - **Complementar (`194700`):** `capture_20261128_194700_866` (`2026-11-28 19:47:00`) — sem controle RGB à direita; foi o par carregado na gravação completa de 76 s (`06_gravacao_sessao_real/`).
- **Compatibilidade com a Calibração B (`experiment_B.npz`, sessão `20h27–20h36`):** **INCOMPATÍVEL (`known_incompatible`)**.

---

## Arquivos Disponíveis

| Etapa | Artefato | Origem |
| :--- | :--- | :--- |
| Originais principais (`194807`) | [original_left.png](original_left.png) \| [original_right.png](original_right.png) | `data/captures/` |
| Captura complementar (`194700`, vídeo 76 s) | [capture_194700_left.png](capture_194700_left.png) \| [capture_194700_right.png](capture_194700_right.png) | `data/captures/` |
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

### Disparidade SGBM e Profundidade (`194807`, Máscara Conservadora)
- Pixels válidos totais: **`65 945 / 921 600` (`7,16%`)** | Na área pesquisável (`345 914 px`): **`19,06%`**.
- Disparidade mediana: **`287,06 px`** (P25 `235,31 px`, P75 `374,75 px`).
- Profundidade $Z$ mediana: **`0,4853 m`** (P05 `0,2824 m`, P95 `0,8756 m`).
- Consistência LRC (relatório Issue #3): **`79,77%`**.

### Segmentação, Reconstrução e Plano (`background_subtraction` com fundo `194802_297`)
- Área visual segmentada: **`39 051 px`** (`9,14%` da área válida esquerda; isola o controle e sua sombra à esquerda).
- Cobertura de profundidade dentro da máscara: **`17,55%`** (`6 855 px` válidos — concentrados nos botões coloridos, analógicos e bordas; a carcaça preta fosca perde correspondência SGBM, agravada pelo desalinhamento epipolar).
- Filtragem da nuvem 3D: **`6 855 → 6 255 pts`** (`91,25%` retidos; `-85` SOR, `-515` pequenos clusters).
- Plano de apoio (RANSAC): **Falhou** — Tentativa 1 rejeitada (`100,0%` do objeto abaixo do plano); tentativa final com **`14,2% < 15,0%`** de inliers.
- Diagnóstico complementar (`194700_866`, `color_intensity`): `6,94%` (`18,50%` pesquisável) de cobertura SGBM; máscara visual `349 119 px` (folha branca); cobertura Z `17,72%`; plano falhou (`dispersão no 2º eixo = 13,18 mm < 30,00 mm`) — também bloqueado (`bounding_box = None`).

### Alertas e Motivos de Bloqueio
- **Status:** `blocked_by_eligibility` (`quality_status = "blocked"`, `bounding_box = None`, `recommendation = None`).
- **Códigos de bloqueio:** `no_valid_support_plane`, `critically_low_depth_coverage`, `known_geometric_incompatibility`.
- **Observação:** Sem a flag externa, o pipeline natural também bloqueia com `no_valid_support_plane` e `critically_low_depth_coverage` (`17,6% < 20,0%`).
