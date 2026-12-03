# 09 — Experimentos Reais por Objeto e Gravação Completa

Esta seção complementa os resultados sintéticos das etapas anteriores (`05_segmentacao_reconstrucao/` e `06_bounding_box/`) demonstrando o comportamento real e sem filtros do pipeline completo do PackMeasure sobre **todas as capturas reais disponíveis no workspace**, processadas com a calibração ativa provisória (**Experimento B**, `data/calibration/experiment_B.npz`, idêntica a `data/calibration/stereo_calibration.npz`), **sem alterar algoritmos e sem contornar travas de segurança**.

> **Aviso metodológico e de escopo:** Os objetos reais presentes em `data/captures/` (`19h47–19h53` de 28/11/2026) foram capturados **antes** do reposicionamento físico das câmeras utilizado na sessão de calibração B (`20h27–20h36`). Conforme comprovado na auditoria epipolar (`41,46 px` de erro médio no tabuleiro antigo e deslocamento de fundo de `+80,93 px` em $x$ e `+14,77 px` em $y$ na câmera esquerda), essas capturas são **geometricamente incompatíveis com a calibração B**. Portanto, **seus resultados negativos e bloqueios são preservados integralmente e nenhuma dimensão ou bounding box é apresentada como válida**. A validação dimensional física definitiva permanece escopo exclusivo da **Issue #8**.

---

## 1. Resumo Comparativo por Cenário Real

| Pasta / Cenário | Par (`pair_id`) | Compatibilidade com Calibração B | Cobertura SGBM Total / Área Pesquisável | Área Visual Segmentada | Cobertura Z no Objeto | Nuvem 3D (Bruta → Filtrada) | Plano de Apoio (RANSAC / Tabuleiro) | Status Final e Bounding Box |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| [01_caixa_filtros/](01_caixa_filtros/README.md) | `capture_20261128_195053_261` | **INCOMPATÍVEL** (`19h50` vs `20h27`) | `5,66%` / `15,08%` | `57 639 px` (`bg_sub`) | `12,50%` (`7 207 px`) | `7 207 → 6 489 pts` | **Falhou** (`14,2% < 15,0%` inliers) | **BLOQUEADO** (`bounding_box = None`) |
| [02_controle_xbox/](02_controle_xbox/README.md) | `capture_20261128_194807_920` (+ `194700_866`) | **INCOMPATÍVEL** (`19h48` vs `20h27`) | `7,16%` / `19,06%` | `39 051 px` (`bg_sub`) | `17,55%` (`6 855 px`) | `6 855 → 6 255 pts` | **Falhou** (`14,2% < 15,0%` inliers) | **BLOQUEADO** (`bounding_box = None`) |
| [03_frasco_perfume/](03_frasco_perfume/README.md) | `capture_20261128_195119_911` | **INCOMPATÍVEL** (`19h51` vs `20h27`) | `6,20%` / `16,53%` | `15 795 px` (`bg_sub`) | `11,95%` (`1 888 px`) | `1 888 → 1 841 pts` | **Falhou** (`14,2% < 15,0%` inliers) | **BLOQUEADO** (`bounding_box = None`) |
| [04_tabuleiro_incompativel/](04_tabuleiro_incompativel/README.md) | `capture_20261128_195349_950` | **INCOMPATÍVEL** (`19h53` vs `20h27`) | `6,17%` / `16,43%` | `62 156 px` (`bg_sub`) | `15,55%` (`9 666 px`) | `9 666 → 9 476 pts` | **Falhou** (RANSAC `14,2%`; Tabuleiro `27,73 px > 5 px`) | **BLOQUEADO** (`bounding_box = None`) |
| [05_tabuleiro_sessao_calibracao/](05_tabuleiro_sessao_calibracao/README.md) | `calib_20261128_202719_572` | **COMPATÍVEL** (`20h27`, sessão Exp. B) | `9,67%` / `25,76%` | `55 945 px` (ROI tabuleiro) | `36,63%` (`20 492 px`) | `20 492 → 215 pts` residuais | **Válido (Tabuleiro)** `RMSE = 0,547 mm` | Sem objeto físico; apenas projeção virtual `S9` |
| [06_gravacao_sessao_real/](06_gravacao_sessao_real/README.md) | `calibracao_ao_vivo_coleta_pares.webm` + `packmeasure_rec_20261129_150259_087.mp4` + `194802_297` | Calibração ao vivo (`15/20` pares) + sessão offline (`194700_866`) + fundo branco | — | — | — | — | — | Vídeos completos sem áudio (`2 min 49 s` WebM + `76,0 s` MP4) |

Arquivo consolidado de métricas e bloqueios: [summary_experimentos_reais.json](summary_experimentos_reais.json).

---

## 2. Principais Conclusões Técnicas Observadas nos Dados Reais

1. **Bloqueio automático íntegro (sem falsos positivos):** Mesmo quando executados **sem** a sinalização manual externa de incompatibilidade (`pipeline_secondary_background_subtraction_natural` em cada `metrics_and_blocking.json`), todos os 4 pares da sessão `19h48–19h53` são bloqueados automaticamente pelo código com `status = "blocked_by_eligibility"` e `bounding_box = None`, devido à combinação de `no_valid_support_plane` e `critically_low_depth_coverage` (`11,95%–17,55% < 20,0%`).
2. **Degradação física mensurada da incompatibilidade:** Na comparação direta entre [04_tabuleiro_incompativel/rectified_before_after.png](04_tabuleiro_incompativel/rectified_before_after.png) e [05_tabuleiro_sessao_calibracao/rectified_before_after.png](05_tabuleiro_sessao_calibracao/rectified_before_after.png), o deslocamento do rig eleva o erro epipolar pós-retificação de `0,336 px` (mediana) para `27,73 px` (rejeitando `estimate_plane_from_chessboard_pair`) e reduz os cantos casados pelo SGBM de `46/54` (`0,781 mm` erro Z) para `13/54` (`87,72 mm` erro Z).
3. **Efeito do material e contraste na segmentação:**
   - Em `background_subtraction` usando o fundo vazio `194802_297`, o algoritmo isola bem a região visual da caixa (`57 639 px`), do controle (`39 051 px`, incluindo sombra lateral) e do frasco (`15 795 px`).
   - Em `color_intensity` (sem fundo prévio), a folha branca sob os objetos faz o canal V/S capturar toda a folha (~`336k–349k px`, tocando a borda válida), confirmando que `color_intensity` foi projetado especificamente para **mesa escura sem folha branca**.
4. **Limitação de superfície transparente:** O frasco de perfume (`03_frasco_perfume`) apresenta a menor área com profundidade válida (`1 888 pts`, `11,95%` de cobertura Z), restrita basicamente à tampa metálica fosca e às letras impressas no vidro.

---

## 3. Revisão de Privacidade

Todas as imagens, projeções e os vídeos completos (`76,0 s` MP4 e `2 min 49 s` WebM) foram inspecionados antes da inclusão nesta pasta:
- **Publicados (aprovados):** As imagens estáticas e o vídeo de composição visual (`76,0 s`) exibem apenas os objetos de teste sobre folha branca/mesa preta, parede lisa, cabos de alimentação e HUD do sistema — **sem rostos, pessoas, mãos, áudio, documentos pessoais, telas identificáveis ou caminhos absolutos locais** (`/home/...`). O vídeo `calibracao_ao_vivo_coleta_pares.webm` (`2 min 49 s`, incluído a pedido do usuário) também não possui áudio, rostos, documentos ou caminhos locais, exibindo apenas a aba do PackMeasure, favoritos genéricos (`github`, `google-cloud`, `oracle`) e as mãos do operador reposicionando o tabuleiro durante a coleta.
- **Omitidos intencionalmente por privacidade:**
  - `data/captures/capture_20261128_205007_579_{left,right}.png` e `capture_20261128_205009_660_{left,right}.png` (dedos do operador segurando escalímetro diante das lentes).
  - `data/calibration/pairs/calib_20261128_203533_412_{left,right}.png` (mão do operador com pulseira segurando o tabuleiro).

---

## 4. Evidências Indisponíveis no Workspace

- **Fotografias externas da montagem física do rig** (smartphone + webcam): não existem no repositório, nos arquivos `.zip` nem no histórico Git.
- **Capturas reais de objetos fisicamente compatíveis com a Calibração B:** todos os pares de objetos em `data/captures/` pertencem à sessão anterior (`19h47–19h53`).
- **Bounding boxes 3D válidas em objetos reais e acurácia dimensional física (paquímetro/trena):** indisponíveis e corretamente suprimidas até a execução da **Issue #8**.
