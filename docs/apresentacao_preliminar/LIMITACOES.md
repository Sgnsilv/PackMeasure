# Limitações Conhecidas e Discussão Metodológica — PackMeasure

Este documento consolida as limitações técnicas identificadas no estado atual do MVP (Issues #1 a #7) e fundamenta a escolha entre correspondência esparsa e densa.

---

## 1. Limitações Técnicas e Operacionais do MVP

### 1.1 Calibração Provisória e Rig Heterogêneo
- A calibração ativa ([stereo_calibration.npz](../../data/calibration/stereo_calibration.npz), Experimento B) foi obtida com um arranjo provisório composto por um **smartphone** (câmera esquerda) e uma **webcam USB** (câmera direita), com distância focal divergente (`1027×1033 px` vs `931×951 px`), perfis de distorção assimétricos ($k_1 = 0{,}0135$ vs $0{,}1786$) e inclinação relativa acentuada ($T = [-20{,}86, -1{,}65, 6{,}39]\text{ cm}$, rotação $\approx 25°$).
- O RMS estéreo obtido foi `1,484 px` e o erro epipolar médio `0,780 px` (P95 `1,949 px`), patamar classificado pela própria interface como **"Requer atenção"** (`rms >= 1,0 px`).
- A retificação com `alpha=1.0` reduz a área útil válida para `46,5%` (esq.) e `50,8%` (dir.) e a sobreposição na mesma coordenada $(x, y)$ para `29,4%`, restringindo o campo útil de medição.

### 1.2 Incompatibilidade Geométrica das Capturas Antigas de Objetos
- Os pares em `data/captures/` (`capture_20261128_194700` a `195349`) foram adquiridos **antes** da sessão de calibração (`20h27–20h36`), com posicionamento físico diferente do par de câmeras.
- A auditoria em [summary_retificacao_estereo.json](03_retificacao/summary_retificacao_estereo.json) quantificou:
  - Erro epipolar médio de **`41,46 px`** (máximo `46,33 px`) no tabuleiro antigo `capture_20261128_195349_950` sob o Experimento B.
  - Deslocamento mediano de fundo de **`+80,93 px` em $x$** e **`+14,77 px` em $y$** na câmera esquerda.
- Por essa razão, nenhum par antigo de objeto pode ser utilizado para validação dimensional física; na aplicação, tentativas de cruzar fundo/plano de sessões ou calibrações divergentes são bloqueadas (`known_geometric_incompatibility`).

### 1.3 Dependência de Textura e Iluminação
- O algoritmo StereoSGBM depende de variação local de intensidade/cor ao longo das epipolares para resolver correspondências sem ambiguidade.
- Regiões homogêneas (superfície branca da folha de apoio, faces lisas de papelão sem estampa, centro dos quadrados do tabuleiro) e superfícies transparentes ou especulares (como o frasco de vidro em [capture_20261128_195119_911_left.png](01_aquisicao/capture_20261128_195119_911_left.png)) produzem lacunas na disparidade por falha no teste de unicidade (`uniqueness_ratio=10`) ou correspondências espúrias.
- Nos pares reais da sessão de calibração, a cobertura de profundidade válida sobre a ROI do tabuleiro variou entre **`30,3%` e `39,9%`**, exigindo iluminação difusa e objetos opacos com textura superficial.

### 1.4 Oclusão e Superfícies Não Observadas pelas Câmeras
- O sistema opera com um **único par estéreo frontal/inclinado**. Qualquer face voltada para trás, para baixo (em contato com a mesa) ou auto-ocluída pela própria geometria do objeto é fisicamente invisível para uma ou ambas as câmeras.
- Mesmo na região frontal, áreas visíveis apenas em uma câmera (oclusão monocular nas bordas laterais por paralaxe do baseline de `21,88 cm`) não possuem correspondência estéreo válida.
- **Importante:** O código não realiza completamento geométrico artificial nem interpolação de faces ocultas (`src/pointcloud.py` preserva exclusivamente os pontos 3D efetivamente observados e filtrados).

### 1.5 Possibilidade de Subestimação Dimensional
- Como a OBB é ajustada sobre a nuvem de pontos 3D observada e filtrada (ancorada apenas no plano de apoio $h = 0$), a ausência de pontos em uma extremidade lateral, frontal ou superior provoca **subestimação direta** das dimensões.
- Os experimentos sintéticos `S6a`–`S6d` ([summary_bounding_box.json](06_bounding_box/summary_bounding_box.json)) quantificam esse risco:
  - Corte lateral de `35 mm` (`S6a`): comprimento estimado em `12,499 cm` contra `16,0 cm` reais (**`-21,88%`**).
  - Oclusão de topo acima de `55 mm` (`S6c`): altura estimada em `5,500 cm` contra `8,0 cm` reais (**`-31,25%`**), levando à recomendação errônea da `caixa_p` em vez da `caixa_m`.
  - Truncamento na borda da imagem (`S6d`): subestimação de `40,0 mm` (**`-25,01%`**) no comprimento.

### 1.6 Limitações dos Indicadores Cegos de Qualidade
- Os alertas implementados em `src/measurement.py` (`_evaluate_dimensional_quality`) detectam com eficácia:
  - Truncamento nas bordas da imagem/ROI (`S6d`),
  - Cobertura de profundidade criticamente baixa (`< 20%`) ou moderadamente baixa (`< 40%`),
  - Discrepância entre extensão máxima e percentis P2–P98 (`S4`),
  - Extremidades sustentadas por poucos pontos (`sparse_extremity_support`),
  - Lacuna junto à base (`S6b` — onde o plano de apoio ancora $h=0$ e preserva a altura).
- Contudo, os próprios cenários `S6a` e `S6c` comprovam que **oclusões limpas sem borda esparsa e sem contato com a borda da imagem não são detectáveis cegamente sem *ground truth***: uma caixa de 16 cm cortada de forma limpa em 12,5 cm é geometricamente indistinguível, para uma única vista estéreo, de uma caixa íntegra de 12,5 cm.

### 1.7 Ausência de Validação Dimensional Física Definitiva (Issue #8)
- Até o momento (Issues #1 a #7), a acurácia dimensional foi avaliada apenas em **cenários sintéticos controlados** (`S1`–`S9`) e em métricas de **coerência geométrica interna** (resíduos do tabuleiro de `0,50–1,03 mm` e erro interno nos cantos de `0,78 mm`).
- A validação física real — comparando dimensões estimadas pelo pipeline contra medições de referência com paquímetro/trena em objetos variados com um rig mecânico rígido definitivo — é o escopo específico da **Issue #8**, ainda não iniciada.

### 1.8 Estimativa das Dimensões Internas das Embalagens
- O catálogo oficial dos Correios ([embalagens_correios.json](../../data/catalog/embalagens_correios.json)) divulga apenas as **dimensões externas nominais** das caixas montadas.
- O espaço interno útil é estimado pela hipótese de projeto `d_int = d_ext - 2 * wall_thickness`, com padrão `0,4 cm` por parede (`-0,8 cm` por eixo). Variações reais de espessura do papelão ondulado, abas internas ou deformações da caixa não estão modeladas no catálogo. Além disso, objetos irregulares côncavos (como o formato em L do cenário `S5`) têm o seu envelope delimitador (OBB) avaliado, e não a geometria côncava detalhada.

---

## 2. Discussão Técnica: Correspondência Esparsa (SIFT) versus Correspondência Densa (SGBM)

Na escolha do algoritmo de correspondência estéreo para reconstrução dimensional, avaliou-se o contraste entre métodos baseados em pontos-chave esparsos (como **SIFT** — *Scale-Invariant Feature Transform*) e correspondência densa semi-global (**SGBM** — *Semi-Global Matching*).

### 2.1 Limitações da Correspondência Esparsa (SIFT) para Medição 3D
1. **Amostragem insuficiente das extremidades do objeto:** O SIFT detecta *keypoints* em extremos locais do espaço de escala (Diferença de Gaussianas), concentrando-se em cantos de textura interna, logotipos ou estampas impressas. Em uma caixa de encomenda ou objeto industrial, as **arestas externas e faces periféricas** frequentemente possuem baixo contraste ou textura uniforme, ficando desprovidas de pontos SIFT.
2. **Subestimação sistemática da OBB:** Como a Bounding Box 3D orientada é calculada pelo fecho convexo 2D e pela altura máxima dos pontos reconstruídos (`min`/`max` sobre o plano), perder amostras nas bordas externas faz o fecho convexo "encolher" para o núcleo texturizado central do objeto, subestimando comprimento, largura e altura mesmo quando o objeto está totalmente visível.
3. **Ausência de restrição densa por varredura horizontal:** Embora se possa filtrar pares SIFT pela linha epipolar após a retificação, o conjunto resultante permanece esparso (dezenas ou poucas centenas de pontos isolados), tornando filtros estatísticos (SOR), remoção de plano (RANSAC) e verificação de cobertura por octantes muito mais frágeis a poucos *outliers*.

### 2.2 Vantagens do SGBM no PackMeasure
- Após a retificação epipolar (`cv2.stereoRectify`), a busca de correspondência reduz-se a um problema 1D ao longo da mesma linha horizontal $y$.
- O `StereoSGBM` (modo `SGBM_3WAY`) avalia custos pixel a pixel (BT/Sobel) e os agrega em múltiplas direções com penalidades de suavidade $P_1$ (variações de 1 px em superfícies inclinadas) e $P_2$ (descontinuidades/degraus de profundidade em bordas de objetos), entregando dezenas de milhares de pontos 3D com precisão subpixel ($\times 16$) sobre toda a superfície visível texturizada.

### 2.3 Densidade da Reconstrução $\neq$ Completude Geométrica
- **É fundamental não confundir reconstrução densa com reconstrução geométrica completa.**
- O SGBM produz uma **nuvem densa sobre as superfícies frontalmente visíveis e texturizadas**, mas **não resolve o problema das faces ocultas** (face traseira, laterais auto-ocluídas, face apoiada na mesa ou regiões sem textura/especulares).
- Em termos práticos: o SGBM melhora drasticamente a cobertura sobre a porção observada do objeto (reduzindo o risco de subestimação por escassez de *keypoints* nas faces visíveis em comparação ao SIFT), porém a estimativa dimensional completa continua dependente da visibilidade das extremidades do objeto no par estéreo frontal e das salvaguardas de qualidade descritas na Seção 1.6.
