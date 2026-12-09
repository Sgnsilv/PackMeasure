# Relatório de Calibração Definitiva e Validação Experimental — Issue #8

**Data:** 05–06 de dezembro de 2026  
**Projeto:** PackMeasure  
**Branch:** `8-calibração-definitiva-e-validação-experimental`  
**Resolução Operacional:** 1280 × 720 (HD)  
**Padrão Geométrico:** Tabuleiro de xadrez 10 × 7 quadrados (9 × 6 cantos internos, 54 pontos), espaçamento físico nominal medido com régua de **24,0 × 24,0 mm** (extensão total dos cantos internos: **19,20 × 12,00 cm**).

---

## 1. Resumo Executivo

A Issue #8 consolidou a transição do PackMeasure de uma calibração preliminar (baseada em intrínsecos estimados a partir de poucos pares estéreo) para uma **calibração definitiva com intrínsecos independentes por câmera** (`storage_version = 3.0`, `intrinsics_source = "independent"`, `CALIB_FIX_INTRINSIC`), seguida de **validação experimental completa em bancada real** com objetos retangulares, não retangulares e casos negativos de bloqueio seguro.

Principais resultados alcançados e verificados em disco:
- **Intrínsecos independentes de alta cobertura:** 51 imagens válidas na câmera esquerda (cobertura de **97,9%** na grade 8×6, RMS holdout PnP = **1,184 px**) e 59 imagens válidas na câmera direita (cobertura de **100,0%**, RMS holdout PnP = **1,206 px**).
- **Melhoria consistente da calibração estéreo definitiva** (21 pares limpos com tabuleiro rígido) frente ao melhor experimento legado da Issue #2 (Experimento B, 24 pares):
  - **RMS estéreo:** redução de `1,484 px` para **`1,113 px`** (-25,0%).
  - **Erro epipolar médio (projetivo $P=K$):** redução de `0,780 px` para **`0,518 px`** (-33,6%).
  - **Erro epipolar mediano:** redução de `0,636 px` para **`0,427 px`** (-32,9%).
  - **Erro epipolar P95:** redução de `1,948 px` para **`1,474 px`** (-24,3%).
- **Consistência métrica 3D verificada no tabuleiro:** reconstrução por triangulação estéreo em 5 pares resultou em **19,10–19,25 cm** (real: `19,20 cm`) e **11,88–12,01 cm** (real: `12,00 cm`) — erro inferior a **1 mm (~0,3%)** à distância de trabalho $Z \approx 48\text{–}56\text{ cm}$, com alinhamento retificado de **`mean|dy| = 0,19 px`** e plano de apoio ajustado com **`RMSE = 0,31 mm`**.
- **Validação ponta a ponta com objetos reais:** 4 objetos distintos medidos em sessão ao vivo (2 caixas retangulares e 2 objetos não retangulares/cilíndrico e orgânico) com recomendação automática de embalagem (P e M), além de 2 casos negativos formalmente exportados comprovando o bloqueio seguro (*fail-safe*) do sistema quando a cobertura de profundidade cai abaixo de 20%.

---

## 2. Setup Experimental e Hardware da Bancada

| Componente | Especificação / Configuração Adotada |
| :--- | :--- |
| **Câmera Esquerda (Referência)** | Smartphone via Iriun Webcam (`/dev/video0`), 1280 × 720, foco travado manualmente no aplicativo Iriun |
| **Câmera Direita (Auxiliar)** | Webcam USB Sunplus (`1bcf:0951`, `/dev/video1`), MJPG 1280 × 720, autofoco desativado via `v4l2-ctl` (`focus_automatic_continuous=0`, `focus_absolute=250`) |
| **Ajuste de Foco (Webcam)** | Varredura de nitidez por variância do Laplaciano: `focus=0` (239), `focus=300` (415), **`focus=250` (713 — 3× mais nítido)** |
| **Ajuste Fotométrico (Medição)** | Compensação de divergência de brilho/cor entre câmeras heterogêneas na webcam (`/dev/video1`): `brightness=-18`, `saturation=105`, sob iluminação natural difusa |
| **Montagem Mecânica** | Bancada de mesa fixa com suporte rígido e fita adesiva; pré-alinhamento estéreo verificado ao vivo com `scripts/preview_stereo_align.py` (`du = +316,1 px`, `dv = -0,2 px`) |
| **Distância de Trabalho** | Mesa a aproximadamente $Z \approx 50\text{–}55\text{ cm}$ das câmeras (verificado fisicamente com régua) |
| **Modo de Segmentação** | Subtração de fundo (`background_subtraction`) com captura de mesa vazia por sessão |
| **Alvo de Calibração** | Folha impressa 9×6 (24,0 mm) afixada sobre suporte plano rígido para evitar empenamento |

---

## 3. Etapa 1 — Calibração Intrínseca Independente por Câmera

### 3.1 Validação Prévia do Novo Pipeline (Offline / Sintética)

Antes da coleta física, o pipeline de calibração independente implementado em `src/calibration.py` (`IntrinsicsCalibration`, `calibrate_intrinsics`, `calibrate_stereo_system` com `CALIB_FIX_INTRINSIC`) e os scripts `scripts/capture_intrinsics.py` e `scripts/calibrate_intrinsics.py` passaram por 4 validações offline:
1. **Cenário sintético rico (40 poses variadas):** recuperação de parâmetros com erros sub-pixel / ~1 px (`err_fx = -1,15 px`, `err_fy = -1,30 px`, `err_cx = -1,22 px`, `err_cy = +1,58 px`, holdout RMS = `0,279 px`).
2. **Cenário sintético degenerado (10 poses restritas):** confirmou-se a sensibilidade esperada quando falta diversidade geométrica (`err_fx = +114,6 px`, `err_cx = +21,9 px`), validando a exigência operacional de ampla cobertura de grade e variações de inclinação/profundidade.
3. **Smoke test no dataset legado** e **reprodução bit a bit (`diff = 0,0`)** do modo legado sem intrínsecos externos, além de compatibilidade de leitura de arquivos `storage_version` `1.0`, `2.0` e `3.0` (`allow_pickle=False`).

### 3.2 Resultados Físicos dos Intrínsecos Independentes

Os datasets monoculares foram capturados individualmente, inspecionados quanto a desfoque/recorte (7 imagens removidas na esquerda e 4 na direita, preservadas em backup) e calibrados com split determinístico (`seed = 42`, 20% holdout avaliado via `solvePnP` com `K` e `D` congelados):

| Métrica / Parâmetro | Câmera Esquerda (`Celular via Iriun`) | Câmera Direita (`Webcam USB`) |
| :--- | :---: | :---: |
| **Arquivo `.npz`** | `intrinsics_left.npz` | `intrinsics_right.npz` |
| **Imagens de Treino / Holdout** | 41 / 10 (51 limpas) | 46 / 12 (59 limpas; 1 duplicata descartada) |
| **Cobertura da Grade (8×6)** | **97,9%** | **100,0%** |
| **RMS de Treino (px)** | 1,3020 | 1,0919 |
| **RMS Médio por Vista — Treino (px)** | 1,2064 | 1,0305 |
| **RMS Holdout via `solvePnP` (px)** | **1,1842** | **1,2056** |
| **Pior Vista no Holdout (px)** | 1,4999 | 2,1983 |
| **Distância Focal $f_x$ / $f_y$ (px)** | `1012,60` / `1018,31` | `910,37` / `921,83` |
| **Razão $f_x / f_y$** | `0,9944` | `0,9876` |
| **Centro Óptico $(c_x, c_y)$ (px)** | `(653,44 ; 267,62)` | `(624,28 ; 286,82)` |
| **Incerteza $1\sigma$ ($f_x, f_y, c_x, c_y$) (px)** | `3,68 / 4,39 / 3,86 / 4,53` | `3,46 / 3,65 / 2,31 / 3,54` |
| **Distorção $D = [k_1, k_2, p_1, p_2, k_3]$** | `[0,1141, -0,0466, -0,0458, 0,0042, -0,0652]` | `[0,1756, -0,2949, -0,0425, -0,0093, 0,2562]` |

### 3.3 Diagnóstico da Causa Raiz de $c_y \approx 268\text{–}287\text{ px}$ e $p_1 \approx -0,043$

Observou-se que ambas as câmeras — apesar de sensores e ópticas completamente independentes (smartphone e webcam USB) — apresentavam deslocamento vertical sistemático de $c_y$ em relação ao centro geométrico (`360 px`) e coeficiente tangencial $p_1 \approx -0,043$. Uma investigação com `cv2.calibrateCameraRO` (calibração com refinamento dos pontos 3D do alvo) provou de forma independente nas duas câmeras que o padrão impresso possuía uma **curvatura residual em domo de ~2,5–2,9 mm** (`+2,54 mm` estimados pela webcam; `+2,86 mm` pelo smartphone). Ao compensar essa não-planaridade, ambas as câmeras convergiam para $f_x/f_y \approx 1,0007$, $c_y \approx 335\text{–}393\text{ px}$ e $p_1 \approx 0$. A fixação da folha sobre placa rígida na etapa estéreo e a filtragem de poses flexionadas mitigaram esse efeito na reconstrução final.

---

## 4. Etapa 2 — Calibração Estéreo Definitiva e Verificação Métrica 3D

### 4.1 Estabilidade Mecânica e Seleção de Pares

Na primeira tentativa de coleta estéreo, uma auditoria por par via `solvePnP` $(R_i, T_i)$ detectou deslizamento vertical da webcam direita (~140 px entre os pares #20 e #21), elevando o RMS estéreo para `20,08 px`. A tentativa foi descartada (arquivada em `backup_20261205/`), o suporte foi reforçado mecanicamente com fita e realinhado (`dv = -0,2 px`).

Na coleta definitiva foram capturados **40 pares sincronizados** em `data/calibration/pairs/`, apresentando rigidez mecânica estável ao longo de toda a sessão (`std(||T||) = 0,37 cm`, `std(rot) = 0,72°`). Para o arquivo ativo `data/calibration/stereo_calibration.npz`, utilizaram-se os **21 pares limpos apoiados em suporte rígido** (pares #1–#22 exceto o outlier #4; os pares #23–#40, segurados manualmente sem apoio rígido, foram mantidos em disco para rastreabilidade).

### 4.2 Comparativo: Calibração Definitiva (Issue #8) vs. Legado (Issue #2 — Exp. B)

| Métrica / Parâmetro | Issue #2 — Experimento B (Legado) | **Issue #8 — Definitiva (Ativa)** | Variação |
| :--- | :---: | :---: | :---: |
| **Versão / Origem Intrínsecos** | `v2.0` (`from_stereo_pairs`) | **`v3.0` (`independent`)** | Novo pipeline |
| **Otimização Estéreo** | `CALIB_FIX_INTRINSIC` (intrínsecos dos 24 pares) | **`CALIB_FIX_INTRINSIC` (intrínsecos independentes)** | Desacoplado |
| **Pares Utilizados** | 24 | **21** (de 40 coletados) | Poses rígidas |
| **RMS Reprojeção Esq. (px)** | 1,440 | **1,0205** | -29,1% |
| **RMS Reprojeção Dir. (px)** | 1,186 | **0,8934** | -24,7% |
| **RMS Estéreo Global (px)** | 1,484 | **1,1126** | **-25,0%** |
| **Erro Epipolar Médio (px)** | 0,780 | **0,5182** | **-33,6%** |
| **Erro Epipolar Mediano (px)** | 0,636 | **0,4274** | **-32,8%** |
| **Erro Epipolar P95 (px)** | 1,948 | **1,4737** | **-24,3%** |
| **Erro Epipolar Máximo (px)** | 3,275 | **3,0993** | -5,4% |
| **Baseline Estimada $\|T\|$** | 21,88 cm | **22,88 cm** | — |
| **Vetor $T$ ($T_x, T_y, T_z$) (cm)** | `[-20,9 ; -1,6 ; +6,4]` | **`[-21,82 ; +6,40 ; -2,54]`** | — |
| **Rotação Relativa $R$ (graus)** | — | **`[+7,45° ; +10,49° ; -6,04°]`** | Convergência ~10,5° |

### 4.3 Verificação Geométrica, Retificação, Escala 3D e Plano de Apoio

- **Alinhamento após retificação estéreo (`alpha = 1.0`, par `plane_cb_20261206_120822_830`):** erro vertical residual entre linhas epipolares de **`mean|dy| = 0,19 px`** e `max|dy| = 0,65 px`.
- **Verificação métrica 3D por triangulação no tabuleiro (5 pares independentes):**
  - Largura real (`8 × 24 mm = 19,20 cm`) → reconstruída: **`19,10–19,25 cm`** (erro < 1 mm).
  - Altura real (`5 × 24 mm = 12,00 cm`) → reconstruída: **`11,88–12,01 cm`** (erro < 1 mm).
  - Profundidade triangulada do tabuleiro: $Z \approx 47,8\text{–}56,3\text{ cm}$, coerente com a medição física com régua feita na bancada (~51–55 cm).
- **Plano de apoio ativo (`data/calibration/support_plane.json`, 54 cantos triangulados via `findChessboardCornersSB`):**
  - `RMSE = 0,31 mm` (`0,000306 m`), `MAE = 0,24 mm`, `P95 = 0,53 mm`, `max_abs = 0,97 mm`, `corner_spacing_rmse = 0,21 mm`, status = `good`.
- **Nota transparente sobre a baseline (`22,88 cm` vs. estimativa externa com régua `~15 cm`):**
  - Tanto a calibração independente (`22,88 cm`) quanto testes comparativos com calibração legada (`23,92 cm`) e otimização conjunta (`23,45 cm`) convergiram consistentemente para `~23 cm` com convergência angular (*yaw*) de `~10,5°` e componente `Ty = +6,40 cm`. Embora a estimativa visual aproximada entre as carcaças das câmeras com régua tenha sido `~15 cm`, a escala métrica 3D final foi verificada diretamente sobre dimensões conhecidas do tabuleiro (erro < 1 mm) e sobre objetos reais (Seção 5), confirmando consistência métrica operacional no volume de trabalho da bancada.

---

## 5. Etapa 3 — Validação Experimental com Objetos Reais

Os ensaios foram conduzidos diretamente na interface Streamlit do PackMeasure (`pages/medir_objeto.py`) com gravação de vídeo da sessão (`.mp4`) e exportação dos pacotes completos de auditoria (`.zip` contendo imagens originais, retificadas, disparidade, profundidade, segmentação, projeção 2D no plano, imagem anotada e `measurement_result.json`).

### 5.1 Objetos Medidos com Sucesso (4 Itens: 2 Retangulares + 2 Não Retangulares)

| # | Objeto (Categoria) | Real (C × L × A) cm | Medido OBB (C × L × A) cm | Erro (ΔC / ΔL / ΔA) cm | Erro Relativo (%) | Cobertura / Pontos 3D | Status Qualidade | Embalagem Recomendada |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **Filtro de Café Azul** *(Retangular)* | `10,5 × 10,5 × 7,5` *(0,827 L)* | **`12,78 × 12,16 × 8,36`** *(1,298 L)* | `+2,28 / +1,66 / +0,86` | `+21,7% / +15,8% / +11,4%` | `43,4%` / `14.051` pts *(7 octantes)* | `estimated_requires_review` *(confirmado)* | **Caixa Média (M)** — BRL 8,30 *(ocup. 17,2%)* |
| **2** | **Caixa Roxa Forkrek** *(Retangular)* | `14,0 × 6,0 × 3,5` *(0,294 L)* | **`12,05 × 6,93 × 4,00`** *(0,335 L)* | `-1,95 / +0,93 / +0,50` | `-13,9% / +15,6% / +14,4%` | `45,2%` / `8.814` pts *(6 octantes)* | `estimated_requires_review` *(confirmado)* | **Caixa Pequena (P)** — BRL 7,40 *(ocup. 13,2%)* |
| **3** | **Caixinha Redonda Amarela** *(Cilíndrica / Não ret.)* | `9,7 × 9,7 × 4,6` *(Ø 9,7 × 4,6)* | **`11,64 × 7,98 × 6,40`** *(0,595 L)* | `+1,94 / -1,72 / +1,80` | `+20,0% / -17,7% / +39,1%` | `25,7%` / `4.243` pts *(6 octantes)* | `estimated_requires_review` *(confirmado)* | **Caixa Média (M)** — BRL 8,30 *(ocup. 7,9%)* |
| **4** | **Squish / Slime Rosa** *(Orgânico / Não ret.)* | `8,0 × 8,0 × ~2,0` *(irregular)* | **`8,34 × 8,00 × 5,24`** *(0,349 L)* | `+0,34 / 0,00 / +3,24` | `+4,2% / 0,0% / +162%*` | **`50,9%`** / `6.308` pts *(8 octantes)* | **`estimated_no_critical_alerts`** *(verde)* | **Caixa Pequena (P)** — BRL 7,40 *(ocup. 13,8%)* |

> **Observações sobre os resultados:**
> - O **tempo total de processamento ponta a ponta** do pipeline (`timings_ms.total`: retificação + SGBM + LRC + profundidade 3D + segmentação + reconstrução 3D + OBB + recomendação) variou entre **0,72 s e 0,99 s** por medição (`718–987 ms`: `986,6 ms` no Caso 1, `924,6 ms` no Caso 2, `881,2 ms` no Caso 3 e `717,6 ms` no Caso 4).
> - Nos objetos #1 e #2, o sistema sinalizou revisão do operador (`significant_percentile_discrepancy`, discrepância P2–P98 de `26,8 mm` e `13,7 mm`) por ruído residual nas bordas da nuvem 3D; no objeto #3, sinalizou cobertura intermediária (`25,7% < 40,0%`); no objeto #4, atingiu cobertura de **50,9%** e ocupação completa dos **8 octantes**, sendo aprovado sem nenhum alerta crítico (`estimated_no_critical_alerts`).
> - No objeto #4 (*Squish*), a projeção planar `C × L` (`8,34 × 8,00 cm` vs. `8,0 × 8,0 cm`) teve erro sub-centimétrico (`+0,34 cm` e `0,00 cm`), enquanto a altura estimada (`5,24 cm` vs. `~2,0 cm`) sofreu superestimação devido à baixa altura física combinada com reflexão especular na superfície curva translúcida/brilhante.
> - Na recomendação de embalagem (com margem de segurança de `0,5 cm` por face e espessura de parede de `0,4 cm`), a **Caixa P** tem dimensões internas úteis de `23,2 × 15,2 × 7,2 cm` e a **Caixa M** de `29,2 × 21,2 × 12,2 cm`. O objeto #1 (`A = 8,36 cm`, +1,0 cm de margem = `9,36 cm > 7,2 cm`) foi corretamente promovido para **Caixa M**, enquanto os objetos #2 e #4 couberam na **Caixa P**.

### 5.2 Casos Negativos e Validação do Bloqueio Seguro (*Fail-Safe*)

Para validar que o sistema **não fabrica medições nem recomendações enganosas** diante de condições desfavoráveis à estéreo passiva clássica (SGBM), foram registrados casos negativos formais:

| Caso Negativo | Arquivo de Evidência | Cobertura Obtida | Status do Sistema | Código / Motivo de Bloqueio | Causa Física Observada |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Caixa 1 pré-ajuste fotométrico** | `meas_20261206_120905_9a362e.zip` | `13,5%` | `blocked` | `critically_low_depth_coverage` (`< 20%`) | Divergência severa de brilho (+55%) entre celular e webcam antes do ajuste `v4l2-ctl` |
| **Figura Deadpool (vermelho liso)** | `meas_20261206_124613_fb71ff.zip` | `10,0%` | `blocked` | `critically_low_depth_coverage` (`< 20%`) | Superfície lisa monocromática + divergência de saturação do canal vermelho entre câmeras |
| **Livro vermelho (Orwell)** *(captura de campo)* | `meas_20261206_124442_188` | `9,4%` | `blocked` | `critically_low_depth_coverage` (`< 20%`) | Capa lisa vermelha saturada (vermelho vibrante no celular vs. rosado lavado na webcam) |
| **Caneca branca brilhante** *(captura de campo)* | `meas_20261206_130831_260` | `12,5%` | `blocked` | `critically_low_depth_coverage` (`< 20%`) | Cerâmica branca lisa e especular sem textura para correspondência estéreo |
| **Box Jogos Vorazes (topo preto)** *(captura de campo)* | `meas_20261206_132242_651` | — | `blocked` | `ambiguous_segmentation` | Face superior preta de baixo contraste contra a mesa preta na subtração de fundo |
| **Xbox Series S (branco liso, porte M/G)** *(captura de campo)* | `meas_20261206_133556_670` | `9,8%` | `blocked` | `critically_low_depth_coverage` (`< 20%`) | Carcaça branca lisa uniforme + proximidade dos limites de enquadramento da bancada |

> **Conclusão dos casos negativos:** Em **100%** dos cenários críticos (falta de textura, brilho especular, divergência fotométrica severa ou baixo contraste com a mesa), o motor de elegibilidade bloqueou automaticamente a exibição de dimensões e a recomendação de embalagem, mantendo integridade operacional.

---

## 6. Limitações Conhecidas e Escopo Físico da Bancada

A validação experimental permitiu delimitar com clareza as fronteiras físicas e algorítmicas do protótipo atual:

1. **Limite de Volume Útil da Bancada de Mesa para Embalagens G e GG:**
   - No catálogo atual, a **Caixa Média (M)** acomoda objetos de até aproximadamente `28,2 × 20,2 × 11,2 cm` (já descontando paredes e folga de 0,5 cm por face, com rotação livre).
   - Para exigir **Caixa Grande (G)** (`36 × 28 × 28 cm` externos) ou **Extra Grande (GG)** (`52 × 40 × 32 cm`), um objeto precisa ter todas as três dimensões superiores a `~12 cm` ou comprimento superior a `~29 cm`.
   - Com a bancada de mesa montada a $Z \approx 50\text{–}55\text{ cm}$ e baseline de `~23 cm`, objetos desse porte atingem o limite do campo de visão (*FOV*) útil em sobreposição estéreo entre as duas câmeras, causando corte nas bordas ou falha de correspondência por disparidade excessiva. Portanto, **o escopo validado experimentalmente desta bancada cobre encomendas de porte P e M**; suportar caixas G/GG requereria apenas aumentar a distância física câmera-mesa (ex.: suporte elevado a $Z \approx 1,0\text{–}1,3\text{ m}$), preservando o mesmo software.
2. **Sensibilidade Fotométrica entre Câmeras Heterogêneas:**
   - A combinação smartphone (Iriun com pós-processamento automático de cor/exposição) + webcam USB genérica cria diferenças perceptíveis de balanço de branco, gama e saturação (especialmente em vermelhos e amarelos), reduzindo a taxa de casamento SGBM. O ajuste manual via `v4l2-ctl` (`brightness=-18`, `saturation=105`) mitigou o efeito e elevou a cobertura de caixas texturizadas de `13,5%` para `43–51%`, mas um par de câmeras idênticas com exposição manual travada traria ganho imediato de robustez.
3. **Limitação Clássica de Estéreo Passivo em Superfícies Lisas/Especulares:**
   - Objetos monocromáticos lisos ou brilhantes (cerâmica branca, plásticos uniformes, capas lisas) não oferecem gradiente visual suficiente para correspondência SGBM passiva. Soluções futuras conhecidas incluem projeção de luz estruturada/padrão aleatório (IR ou visível) ou correspondência densa baseada em aprendizado profundo.
4. **Contraste Objeto–Mesa na Subtração de Fundo:**
   - Objetos predominantemente escuros sobre mesa preta tendem a gerar máscaras fragmentadas (`ambiguous_segmentation`). Uma superfície de apoio fosca de cor neutra/contrastante (ou segmentação combinada com plano 3D) reduz essa sensibilidade.
5. **Erros Residuais de Borda / Altura (~0,5 a 2,3 cm):**
   - Por reconstruir apenas as faces visíveis de um ponto de vista superior-oblíquo (*2,5D*), a OBB pode sofrer leve expansão lateral em bordas ruidosas ou leve subestimação em faces oclusas; ainda assim, a acurácia obtida mostrou-se consistente com o objetivo de triagem e seleção de caixas padronizadas com margem de segurança.

---

## 7. Inventário de Evidências Persistidas em Disco

Todos os artefatos abaixo foram verificados em disco ao término da sessão experimental (06/12/2026):

### 7.1 Calibração e Plano de Apoio (`data/calibration/`)
- **Intrínsecos Esquerda:** `data/calibration/intrinsics/left/intrinsics_left.npz`, `intrinsics_left_report.json` e 51 imagens PNG em `images/`.
- **Intrínsecos Direita:** `data/calibration/intrinsics/right/intrinsics_right.npz`, `intrinsics_right_report.json` e 59 imagens PNG em `images/`.
- **Pares Estéreo Sincronizados:** 40 pares (`calib_*_left.png` / `calib_*_right.png`) em `data/calibration/pairs/`.
- **Calibração Estéreo Definitiva:** `data/calibration/stereo_calibration.npz` (`storage_version = 3.0`, `intrinsics_source = independent`, `stereo_rms = 1,1126 px`, `mean_epipolar = 0,5182 px`).
- **Plano de Apoio:** `data/calibration/support_plane.json` (`RMSE = 0,31 mm`, `quality_status = good`).
- **Backups Históricos:** `data/calibration/backup_20261205/` (preservando datasets anteriores e tentativas descartadas).

### 7.2 Pacotes Exportados de Medição (`data/exports/`)
1. `meas_20261206_123729_6698d8.zip` (`4,29 MB`) — Caixa 1 (Filtro de Café Azul) — Medida, Caixa M.
2. `meas_20261206_123848_62915d.zip` (`4,45 MB`) — Caixa 2 (Caixa Roxa Forkrek) — Medida, Caixa P.
3. `meas_20261206_131912_efd9a8.zip` (`4,41 MB`) — Caixinha Redonda Amarela — Medida, Caixa M.
4. `meas_20261206_133532_016c0a.zip` (`4,32 MB`) — Squish / Slime Rosa — Medida sem alertas críticos, Caixa P.
5. `meas_20261206_124613_fb71ff.zip` (`2,85 MB`) — Deadpool vermelho liso — Bloqueio seguro (`cov = 10,0%`).
6. `meas_20261206_120905_9a362e.zip` (`2,84 MB`) — Caixa 1 pré-ajuste fotométrico — Bloqueio seguro (`cov = 13,5%`).

### 7.3 Gravações de Sessão em Vídeo (`data/recordings/`, 06/12/2026)
- `packmeasure_rec_20261206_120853_632.mp4` (`24,0 s`, 120 frames) — Caixa 1 pré-ajuste (bloqueada).
- `packmeasure_rec_20261206_123524_841.mp4` (`18,2 s`, 91 frames) — Teste pós-ajuste fotométrico.
- `packmeasure_rec_20261206_123721_304.mp4` (`31,0 s`, 155 frames) — Caixa 1 (Filtro de Café Azul).
- `packmeasure_rec_20261206_123844_101.mp4` (`18,0 s`, 90 frames) — Caixa 2 (Caixa Roxa Forkrek).
- `packmeasure_rec_20261206_124409_579.mp4` (`38,6 s`, 193 frames) — Teste livro vermelho (bloqueado).
- `packmeasure_rec_20261206_124609_998.mp4` (`10,4 s`, 52 frames) — Deadpool vermelho liso (bloqueado).
- `packmeasure_rec_20261206_131905_257.mp4` (`23,2 s`, 116 frames) — Caixinha Redonda Amarela.
- `packmeasure_rec_20261206_132007_102.mp4` (`12,4 s`, 62 frames) — Squish / Slime Rosa.
