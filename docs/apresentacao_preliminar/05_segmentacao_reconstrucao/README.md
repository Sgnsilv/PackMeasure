# 05 — Segmentação, Reconstrução 3D e Plano de Apoio

Esta pasta reúne máscaras de segmentação, nuvens de pontos (bruta vs filtrada), estimação do plano de apoio e comparação entre triangulação do tabuleiro e RANSAC (Issue #4, `src/segmentation.py`, `src/pointcloud.py`, `src/plane.py`, `src/reconstruction.py`).

## Arquivos Disponíveis

### Experimento real (pares da sessão de calibração com Experimento B)
- `calib_20261128_202719_572`:
  - [Overlay da segmentação](real_calib_20261128_202719_572_overlay.png)
  - [Máscara visual vs profundidade válida](real_calib_20261128_202719_572_visual_vs_depth.png)
  - [Projeção XZ (plano vs nuvem)](real_calib_20261128_202719_572_xz_proj.png)
  - [Nuvem 3D interativa (HTML Plotly)](real_calib_20261128_202719_572_cloud.html)

### Experimentos sintéticos controlados (cenários S1, S2 e S5)
- `S1` (caixa 16×12×8 cm + ruído 1,5 mm + 70 artefatos injetados):
  - [Overlay](synthetic_S1_overlay.png) | [Visual vs Z](synthetic_S1_visual_vs_depth.png) | [Projeção XZ](synthetic_S1_xz_proj.png) | [Nuvem 3D HTML](synthetic_S1_cloud.html)
- `S2` (plano inclinado sintético): [Projeção XZ](synthetic_S2_tilted_xz_proj.png)
- `S5` (segmentação ambígua com múltiplas componentes): [Máscara](synthetic_S5_ambiguous_mask.png) | [Overlay](synthetic_S5_ambiguous_overlay.png)
- **Resumo quantitativo completo:** [summary_reconstrucao.json](summary_reconstrucao.json)

> **Dependência de internet para os arquivos `.html`:** Os arquivos `real_calib_20261128_202719_572_cloud.html` e `synthetic_S1_cloud.html` referenciam `plotly-4.1.1.min.js` via CDN externa (`https://cdn.plot.ly/plotly-4.1.1.min.js`). Portanto, exigem conexão com a internet para renderização interativa no navegador; sem conexão, utilize os arquivos estáticos `.png` ou a visualização 3D embutida no Streamlit local.

## Filtragem da Nuvem de Pontos (Antes vs Depois)

*(Dados extraídos de `summary_reconstrucao.json`)*

| Cenário / Par | Tipo | Pontos Iniciais ROI | Após `below_plane` | Após `plane_removal` | Após `SOR` | Pontos Finais (`cluster_removal`) | Cobertura Z na ROI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `calib_20261128_202719_572` | Real (sessão calib. Exp. B) | 20 492 | 12 108 (-8 384) | 219 (-11 889) | 215 (-4) | 215 (-0) | 36,63% |
| `calib_20261128_202801_637` | Real (sessão calib. Exp. B) | 20 116 | 11 606 (-8 510) | 2 (-11 604) | 2 (-0) | 2 (-0) | 30,31% |
| `calib_20261128_203533_412` | Real (sessão calib. Exp. B) | 26 202 | 18 095 (-8 107) | 4 027 (-14 068) | 3 984 (-43) | 3 984 (-0) | 39,94% |
| `S1_synthetic_box_and_plane` | **Sintético controlado** | 27 097 | 27 092 (-5) | 25 451 (-1 641) | 25 419 (-32) | 25 394 (-25) | 96,41% |
| `S2_synthetic_tilted_plane` | **Sintético controlado** | 16 063 | 16 057 (-6) | 14 499 (-1 558) | 14 466 (-33) | 14 441 (-25) | — |

> **Observação sobre os pares reais:** Nos pares `202719` e `202801` o tabuleiro está apoiado na mesa, portanto praticamente todos os pontos pertencem ao próprio plano de apoio e são removidos em `plane_point_removal` (restando 215 e 2 pontos residuais). No par `203533`, o tabuleiro é segurado inclinado na mão acima da mesa, restando 3 984 pontos elevados acima do plano estimado.

## Triangulação do Tabuleiro vs RANSAC Denso (3 Pares Reais Exp. B)

| Par Real | Triangulação (54 cantos) RMSE / Espaçamento | RANSAC Inliers / RMSE | Erro Angular Normal (RANSAC vs Tabuleiro) | Dist. Centroide / Dif. Offset $d$ |
| :--- | :---: | :---: | :---: | :---: |
| `calib_20261128_202719_572` | `0,547 mm` / `0,196 mm` | 12 787 / `2,175 mm` | `1,004°` | `1,064 mm` / `6,603 mm` |
| `calib_20261128_202801_637` | `0,505 mm` / `0,200 mm` | 12 501 / `2,086 mm` | `0,442°` | `1,618 mm` / `3,689 mm` |
| `calib_20261128_203533_412` | `1,027 mm` / `0,153 mm` | 17 528 / `2,895 mm` | `1,301°` | `1,425 mm` / `0,545 mm` |

- **Sintético S3 (armadilha da face superior do objeto no RANSAC):** Com 900 pontos de mesa e 1 800 pontos da face superior do objeto, a heurística de rejeição de face (`max_object_below_ratio=0,35`) detectou `18,2%` do objeto abaixo do plano candidato na Tentativa 1, executou *peeling* e recuperou o plano real da mesa com erro angular de `0,0052°`.
- **Verificações de elegibilidade e segurança (1–7):** Confirmadas em `summary_reconstrucao.json`: compensação de espessura de `6,0 mm` ($d_{\text{mesa}} - d_{\text{tab}} = 6{,}0\text{ mm}$), bloqueio de plano diagnóstico para medição física, rejeição de referência de outra sessão (`sessao_A` vs `sessao_B`), bloqueio de fundo incompatível (`known_incompatible`), bloqueio de segmentação ambígua (`S5`) e bloqueio de cobertura crítica (`2,62%`).
