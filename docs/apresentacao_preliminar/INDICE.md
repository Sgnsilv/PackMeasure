# Índice Navegável — Apresentação Preliminar do PackMeasure

**Data da apresentação:** 03/12/2026

**Escopo:** Consolidação do MVP implementado (Issues #1 a #7) na branch `review-quinta`, sem modificações de código-fonte e sem início da Issue #8 (calibração definitiva e validação física).

---

## 1. Documentos Principais

| Documento | Finalidade |
| :--- | :--- |
| [GUIA_DEMONSTRACAO.md](GUIA_DEMONSTRACAO.md) | Roteiro operacional da demonstração ao vivo no Streamlit (offline), instalação Linux/Windows e plano de contingência |
| [PIPELINE_TECNICO.md](PIPELINE_TECNICO.md) | Especificação matemática e algorítmica das 11 etapas conforme o código-fonte atual |
| [RESULTADOS.md](RESULTADOS.md) | Tabelas consolidadas de métricas reais de calibração/diagnóstico e experimentos sintéticos controlados |
| [LIMITACOES.md](LIMITACOES.md) | Análise das limitações atuais, incompatibilidade das capturas antigas e discussão técnica SIFT vs SGBM |

---

## 2. Evidências Organizadas na Sequência do Pipeline

### Etapa 1 — Aquisição Estéreo (`01_aquisicao/`)
- Guia da etapa: [01_aquisicao/README.md](01_aquisicao/README.md)
- Par de objeto opaco curvo (controle): [esquerda](01_aquisicao/capture_20261128_194807_920_left.png) | [direita](01_aquisicao/capture_20261128_194807_920_right.png)
- Objeto transparente/reflexivo (frasco de vidro): [esquerda](01_aquisicao/capture_20261128_195119_911_left.png)
- Pares operacionais em `data/captures/` e `data/calibration/pairs/`:
  - Caixa de filtros (`195053`): [esquerda](../../data/captures/capture_20261128_195053_261_left.png) | [direita](../../data/captures/capture_20261128_195053_261_right.png)
  - Tabuleiro antigo (`195349`): [esquerda](../../data/captures/capture_20261128_195349_950_left.png) | [direita](../../data/captures/capture_20261128_195349_950_right.png)
  - Tabuleiro sessão calibração (`202719`): [esquerda](../../data/calibration/pairs/calib_20261128_202719_572_left.png) | [direita](../../data/calibration/pairs/calib_20261128_202719_572_right.png)

### Etapa 2 — Calibração Individual e Estéreo (`02_calibracao/`)
- Guia, matrizes e comparativo A/B/C/D: [02_calibracao/README.md](02_calibracao/README.md)
- Relatório técnico da revisão da Issue #2: [relatorio_revisao_calibracao_issue2.md](02_calibracao/relatorio_revisao_calibracao_issue2.md)
- Par excluído #17 (reflexo especular): [calib_20261128_203439_790_left.png](02_calibracao/calib_20261128_203439_790_left.png)
- Pose de referência (*in-sample*, yaw ~+50,6°): [calib_20261128_203031_359_left.png](02_calibracao/calib_20261128_203031_359_left.png)
- Par consistente (`202801`, pose de referência *in-sample*): [esquerda](../../data/calibration/pairs/calib_20261128_202801_637_left.png) | [direita](../../data/calibration/pairs/calib_20261128_202801_637_right.png)
- Calibrações `.npz` portáteis: [stereo_calibration.npz](../../data/calibration/stereo_calibration.npz) | [A](../../data/calibration/experiment_A.npz) | [B](../../data/calibration/experiment_B.npz) | [C](../../data/calibration/experiment_C.npz) | [D](../../data/calibration/experiment_D.npz)

### Etapa 3 — Retificação Epipolar (`03_retificacao/`)
- Guia, matrizes $R_1, R_2, P_1, P_2, Q$ e métricas: [03_retificacao/README.md](03_retificacao/README.md)
- Par consistente `202719` pós-retificação:
  - [Exp. B ($\alpha=1{,}0$)](03_retificacao/calib_20261128_202719_572_experiment_B_epipolar.png)
  - [Exp. B ($\alpha=0{,}5$)](03_retificacao/calib_20261128_202719_572_experiment_B_alpha05_epipolar.png)
  - [Exp. D ($\alpha=1{,}0$)](03_retificacao/calib_20261128_202719_572_experiment_D_epipolar.png)
- Capturas antigas incompatíveis pós-retificação (Exp. B):
  - [Caixa de filtros (`195053`)](03_retificacao/capture_20261128_195053_261_experiment_B_epipolar.png)
  - [Tabuleiro antigo (`195349`)](03_retificacao/capture_20261128_195349_950_experiment_B_epipolar.png)
- JSONs: [summary_retificacao_estereo.json](03_retificacao/summary_retificacao_estereo.json) | [consistent_validation_summary.json](03_retificacao/consistent_validation_summary.json)

### Etapa 4 — Disparidade SGBM e Profundidade Métrica (`04_disparidade_profundidade/`)
- Guia e tabelas comparativas: [04_disparidade_profundidade/README.md](04_disparidade_profundidade/README.md)
- Pares consistentes (Exp. B, máscara conservadora):
  - `202719`: [disparidade](04_disparidade_profundidade/calib_20261128_202719_572_experiment_B_conservadora_disparity.png) | [profundidade](04_disparidade_profundidade/calib_20261128_202719_572_experiment_B_conservadora_depth.png)
  - `202801` (pose de referência *in-sample*): [disparidade](04_disparidade_profundidade/calib_20261128_202801_637_experiment_B_conservadora_disparity.png) | [profundidade](04_disparidade_profundidade/calib_20261128_202801_637_experiment_B_conservadora_depth.png)
- Pares antigos incompatíveis (Exp. B):
  - Caixa (`195053`): [disparidade](04_disparidade_profundidade/capture_20261128_195053_261_experiment_B_disparity.png) | [profundidade](04_disparidade_profundidade/capture_20261128_195053_261_experiment_B_depth.png)
  - Tabuleiro antigo (`195349`): [disparidade](04_disparidade_profundidade/capture_20261128_195349_950_experiment_B_disparity.png) | [profundidade](04_disparidade_profundidade/capture_20261128_195349_950_experiment_B_depth.png)

### Etapa 5 — Segmentação, Nuvem de Pontos e Plano de Apoio (`05_segmentacao_reconstrucao/`)
- Guia, filtragem passo a passo e RANSAC vs tabuleiro: [05_segmentacao_reconstrucao/README.md](05_segmentacao_reconstrucao/README.md)
- Real (`202719`, Exp. B): [overlay](05_segmentacao_reconstrucao/real_calib_20261128_202719_572_overlay.png) | [visual vs Z](05_segmentacao_reconstrucao/real_calib_20261128_202719_572_visual_vs_depth.png) | [projeção XZ](05_segmentacao_reconstrucao/real_calib_20261128_202719_572_xz_proj.png) | [nuvem 3D HTML (requer internet / CDN Plotly)](05_segmentacao_reconstrucao/real_calib_20261128_202719_572_cloud.html)
- Sintético `S1`: [overlay](05_segmentacao_reconstrucao/synthetic_S1_overlay.png) | [visual vs Z](05_segmentacao_reconstrucao/synthetic_S1_visual_vs_depth.png) | [projeção XZ](05_segmentacao_reconstrucao/synthetic_S1_xz_proj.png) | [nuvem 3D HTML (requer internet / CDN Plotly)](05_segmentacao_reconstrucao/synthetic_S1_cloud.html)
- Sintético `S2` (plano inclinado) e `S5` (ambiguidade): [S2 XZ](05_segmentacao_reconstrucao/synthetic_S2_tilted_xz_proj.png) | [S5 máscara](05_segmentacao_reconstrucao/synthetic_S5_ambiguous_mask.png) | [S5 overlay](05_segmentacao_reconstrucao/synthetic_S5_ambiguous_overlay.png)
- JSON: [summary_reconstrucao.json](05_segmentacao_reconstrucao/summary_reconstrucao.json)

### Etapa 6 — Bounding Box 3D Orientada (`06_bounding_box/`)
- Guia, cenários S1–S9 e análise de oclusão/subestimação: [06_bounding_box/README.md](06_bounding_box/README.md)
- `S1` (alinhada): [plano 2D](06_bounding_box/synthetic_S1_plane_2d.png) | [projeção](06_bounding_box/synthetic_S1_obb_proj.png) | [OBB 3D HTML (requer internet / CDN Plotly)](06_bounding_box/synthetic_S1_cloud_obb.html)
- `S2` (rotação 30°/45°): [plano 2D 45°](06_bounding_box/synthetic_S2_plane_2d_45deg.png) | [rot 30°](06_bounding_box/synthetic_S2_rot_30.png) | [rot 45°](06_bounding_box/synthetic_S2_rot_45.png)
- `S3` (plano inclinado): [projeção](06_bounding_box/synthetic_S3_tilted_proj.png) | [OBB 3D HTML (requer internet / CDN Plotly)](06_bounding_box/synthetic_S3_tilted_cloud.html)
- `S4` (pós-filtragem): [projeção](06_bounding_box/synthetic_S4_filtered_proj.png)
- `S5` (irregular em L): [plano 2D](06_bounding_box/synthetic_S5_irregular_plane_2d.png) | [projeção](06_bounding_box/synthetic_S5_irregular_proj.png) | [OBB 3D HTML (requer internet / CDN Plotly)](06_bounding_box/synthetic_S5_irregular_cloud.html)
- `S9` (polilinhas curvas vs retas e diagnóstico real): [sintético reta vs polilinha](06_bounding_box/synthetic_S9_straight_vs_polyline.png) | [real original](06_bounding_box/real_diag_S9_calib_20261128_202719_572_orig.png) | [real retificada](06_bounding_box/real_diag_S9_calib_20261128_202719_572_rect.png)
- JSON: [summary_bounding_box.json](06_bounding_box/summary_bounding_box.json)

### Etapa 7 — Catálogo e Recomendação de Embalagens (`07_embalagens/`)
- Guia, catálogo P/M/G/GG, rotação, margem e bloqueios: [07_embalagens/README.md](07_embalagens/README.md)
- Catálogo oficial de referência: [embalagens_correios.json](../../data/catalog/embalagens_correios.json)

### Etapa 8 — Interface Streamlit e Diagnósticos Integrados (`08_interface/`)
- Guia e tabela das 22 verificações: [08_interface/README.md](08_interface/README.md)
- Composições visuais:
  - [frame_01_preview_offline.png](08_interface/frame_01_preview_offline.png)
  - [frame_02_measured_synthetic.png](08_interface/frame_02_measured_synthetic.png)
  - [frame_03_requires_review_synthetic.png](08_interface/frame_03_requires_review_synthetic.png)
  - [frame_04_operator_confirmed_synthetic.png](08_interface/frame_04_operator_confirmed_synthetic.png)
  - [frame_05_blocked_synthetic.png](08_interface/frame_05_blocked_synthetic.png)
- Vídeo demonstrativo (composição visual sem áudio, 5,0 s): [packmeasure_demo_composicao_visual.mp4](08_interface/packmeasure_demo_composicao_visual.mp4)
- JSON: [summary_interface_22_checks.json](08_interface/summary_interface_22_checks.json)

### Etapa 9 — Experimentos Reais por Objeto e Gravação Completa (`09_experimentos_reais/`)
- Guia consolidado, tabela comparativa e revisão de privacidade: [09_experimentos_reais/README.md](09_experimentos_reais/README.md)
- JSON consolidado: [summary_experimentos_reais.json](09_experimentos_reais/summary_experimentos_reais.json)
- **Caixa de filtros (`195053`, INCOMPATÍVEL com Exp. B — bloqueada):** [pasta](09_experimentos_reais/01_caixa_filtros/README.md) | [originais](09_experimentos_reais/01_caixa_filtros/original_left.png) | [antes/depois retif.](09_experimentos_reais/01_caixa_filtros/rectified_before_after.png) | [disparidade](09_experimentos_reais/01_caixa_filtros/disparity_existing.png) | [profundidade](09_experimentos_reais/01_caixa_filtros/depth_existing.png) | [máscara](09_experimentos_reais/01_caixa_filtros/segmentation_mask.png) | [visual vs Z](09_experimentos_reais/01_caixa_filtros/visual_vs_depth.png) | [projeção XZ](09_experimentos_reais/01_caixa_filtros/cloud_xz_projection.png) | [nuvem 3D HTML (requer internet / CDN Plotly)](09_experimentos_reais/01_caixa_filtros/point_cloud_3d.html) | [métricas/bloqueio](09_experimentos_reais/01_caixa_filtros/metrics_and_blocking.json)
- **Controle Xbox (`194807` + `194700`, INCOMPATÍVEL com Exp. B — bloqueado):** [pasta](09_experimentos_reais/02_controle_xbox/README.md) | [originais](09_experimentos_reais/02_controle_xbox/original_left.png) | [antes/depois retif.](09_experimentos_reais/02_controle_xbox/rectified_before_after.png) | [disparidade](09_experimentos_reais/02_controle_xbox/disparity_existing.png) | [profundidade](09_experimentos_reais/02_controle_xbox/depth_existing.png) | [máscara](09_experimentos_reais/02_controle_xbox/segmentation_mask.png) | [visual vs Z](09_experimentos_reais/02_controle_xbox/visual_vs_depth.png) | [projeção XZ](09_experimentos_reais/02_controle_xbox/cloud_xz_projection.png) | [nuvem 3D HTML (requer internet / CDN Plotly)](09_experimentos_reais/02_controle_xbox/point_cloud_3d.html) | [métricas/bloqueio](09_experimentos_reais/02_controle_xbox/metrics_and_blocking.json)
- **Frasco de perfume de vidro (`195119`, INCOMPATÍVEL com Exp. B — bloqueado):** [pasta](09_experimentos_reais/03_frasco_perfume/README.md) | [originais](09_experimentos_reais/03_frasco_perfume/original_left.png) | [antes/depois retif.](09_experimentos_reais/03_frasco_perfume/rectified_before_after.png) | [disparidade](09_experimentos_reais/03_frasco_perfume/disparity_existing.png) | [profundidade](09_experimentos_reais/03_frasco_perfume/depth_existing.png) | [máscara](09_experimentos_reais/03_frasco_perfume/segmentation_mask.png) | [visual vs Z](09_experimentos_reais/03_frasco_perfume/visual_vs_depth.png) | [projeção XZ](09_experimentos_reais/03_frasco_perfume/cloud_xz_projection.png) | [nuvem 3D HTML (requer internet / CDN Plotly)](09_experimentos_reais/03_frasco_perfume/point_cloud_3d.html) | [métricas/bloqueio](09_experimentos_reais/03_frasco_perfume/metrics_and_blocking.json)
- **Tabuleiro antigo (`195349`, controle negativo INCOMPATÍVEL — bloqueado):** [pasta](09_experimentos_reais/04_tabuleiro_incompativel/README.md) | [antes/depois retif.](09_experimentos_reais/04_tabuleiro_incompativel/rectified_before_after.png) | [visual vs Z](09_experimentos_reais/04_tabuleiro_incompativel/visual_vs_depth.png) | [projeção XZ](09_experimentos_reais/04_tabuleiro_incompativel/cloud_xz_projection.png) | [métricas/bloqueio](09_experimentos_reais/04_tabuleiro_incompativel/metrics_and_blocking.json)
- **Tabuleiro sessão calibração (`202719`, COMPATÍVEL com Exp. B):** [pasta](09_experimentos_reais/05_tabuleiro_sessao_calibracao/README.md) | [antes/depois retif.](09_experimentos_reais/05_tabuleiro_sessao_calibracao/rectified_before_after.png) | [visual vs Z](09_experimentos_reais/05_tabuleiro_sessao_calibracao/visual_vs_depth_existing.png) | [projeção XZ](09_experimentos_reais/05_tabuleiro_sessao_calibracao/cloud_xz_projection_existing.png) | [OBB virtual S9](09_experimentos_reais/05_tabuleiro_sessao_calibracao/bbox_virtual_diag_orig_existing.png) | [métricas](09_experimentos_reais/05_tabuleiro_sessao_calibracao/metrics_and_blocking.json)
- **Gravações completas da sessão real (sem áudio) e fundo branco (`194802`):** [pasta](09_experimentos_reais/06_gravacao_sessao_real/README.md) | [calibração ao vivo WebM (2m49s)](09_experimentos_reais/06_gravacao_sessao_real/calibracao_ao_vivo_coleta_pares.webm) | [sessão offline MP4 (76,0 s)](09_experimentos_reais/06_gravacao_sessao_real/packmeasure_rec_20261129_150259_087.mp4)

---

## 3. Evidências Indisponíveis e Pendências (Issue #8)

- **Fotografias externas da bancada física:** indisponíveis no workspace (confirmado após busca integral e revisão de privacidade).
- **Capturas de objetos reais fisicamente compatíveis com a Calibração B:** indisponíveis (`data/captures/` contém apenas objetos da sessão anterior `19h47–19h53`, todos bloqueados por segurança em `09_experimentos_reais/`).
- **Imagens pré-renderizadas da detecção dos cantos:** geradas dinamicamente na interface (`pages/calibracao.py`) ou via `detect_stereo_corners(..., annotate=True)`.
- **Capturas de tela completas do navegador Streamlit:** substituídas pela demonstração ao vivo offline, pelas 5 composições visuais + vídeo curto em `08_interface/`, pela gravação completa de `76,0 s` e pela gravação real do navegador na página `Calibrar Câmeras` (`2 min 49 s`) em `09_experimentos_reais/06_gravacao_sessao_real/`.
- **Validação dimensional física com objetos reais medidos por paquímetro/trena:** pendente da **Issue #8** (requer rig definitivo rígido, calibração definitiva e novo conjunto consistente de objetos).
