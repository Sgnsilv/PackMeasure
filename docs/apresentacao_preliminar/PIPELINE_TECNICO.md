# Pipeline Técnico de Visão Estéreo — PackMeasure (MVP)

Este documento descreve **exclusivamente a implementação efetiva** do pipeline no código-fonte atual (`src/`, `pages/`, `app.py`), detalhando as 11 etapas em sequência.

---

## Etapa 1 — Aquisição Estéreo

### 1.1 Objetivo
Capturar pares sincronizados por software de imagens BGR de duas câmeras independentes com mínima latência de buffer e validação estrutural antes do processamento estéreo.

### 1.2 Fundamentação Matemática
Como o rig não dispõe de trigger de hardware, a latência entre a captura da câmera esquerda ($t_L$) e direita ($t_R$) é minimizada separando a trava de quadro (`grab()`) da decodificação (`retrieve()`), de modo que $\Delta t = |t_R - t_L|$ corresponda apenas ao intervalo entre duas chamadas `VIDIOC_DQBUF` consecutivas no driver V4L2, mantendo `CAP_PROP_BUFFERSIZE = 1` para evitar quadros obsoletos em fila.

### 1.3 Equações e Variáveis
- $\Delta t_{\text{sync}} = |t_{\text{grab},R} - t_{\text{grab},L}|$ (intervalo entre os dois `grab()`).
- Resolução do par: $(W_L, H_L) = (W_R, H_R) = (1280, 720)$ px, 3 canais BGR.

### 1.4 Algoritmos Utilizados
1. Abertura de `CameraDevice` com tentativa de backend `cv2.CAP_V4L2` (e fallback para `cv2.CAP_ANY` em fontes de rede/outros SOs).
2. Configuração de `FOURCC` opcional, resolução `(width, height)`, `fps` e `buffer_size=1`.
3. Em `read(flush_buffer=True)`: descarte prévio de um par de quadros (`grab()` em ambos), disparo `grab_synced()` (`left.grab()`, `right.grab()`), decodificação (`retrieve()` em ambos) e validação estrutural (`validate_pair`).

### 1.5 Funções OpenCV e Bibliotecas
- `cv2.VideoCapture`, `cv2.CAP_V4L2`, `cv2.CAP_ANY`, `cv2.CAP_PROP_BUFFERSIZE`, `cv2.CAP_PROP_FRAME_WIDTH`, `cv2.CAP_PROP_FRAME_HEIGHT`, `cv2.CAP_PROP_FPS`, `cv2.CAP_PROP_FOURCC`, `cv2.VideoWriter_fourcc`, `cv2.imwrite`.

### 1.6 Parâmetros Efetivamente Adotados
- `CameraConfig`: `width=1280`, `height=720`, `fps=30`, `fourcc=None`, `buffer_size=1`.
- Sessão padrão Streamlit (`ensure_app_session_state`): `left_camera_index="0"`, `right_camera_index="2"`, `resolution_label="1280 × 720 (HD)"`.

### 1.7 Entradas e Saídas
- **Entradas:** `CameraSource` (`int`, caminho `/dev/video*` ou URL HTTP/RTSP).
- **Saídas:** `StereoPair(left: np.ndarray, right: np.ndarray, timestamp: float)` em BGR `uint8`.

### 1.8 Unidades e Sistemas de Coordenadas
- Coordenadas de pixel $(u, v)$ com origem no canto superior esquerdo, $u \in [0, W-1]$ à direita, $v \in [0, H-1]$ para baixo; intensidades em `uint8` $[0, 255]$.

### 1.9 Justificativa das Decisões Metodológicas
- Separar `grab()` e `retrieve()` em `grab_synced()` reduz o atraso inter-câmeras sem exigir hardware dedicado; `validate_pair` bloqueia imagens nulas, vazias, com menos de 3 canais ou com resoluções divergentes antes da retificação.

### 1.10 Referências no Código-Fonte
- [`src/capture.py`](../../src/capture.py): `CameraConfig` (L69), `StereoPair` (L90), `CameraDevice` (L123), `StereoCameraCapture.grab_synced` (L428), `StereoCameraCapture.read` (L442), `StereoCameraCapture.validate_pair` (L489), `StereoCameraCapture.save_pair` (L526).

### 1.11 Resultados Experimentais Disponíveis
- Pares reais de `1280 × 720` em [01_aquisicao/](01_aquisicao/README.md) (`26` pares de calibração + `9` pares em `data/captures/`). Identificada incompatibilidade de sessão (`80,93 px` de deslocamento de fundo) entre capturas das 19h50 e calibração das 20h27.

---

## Etapa 2 — Calibração Individual pelo Método de Zhang

### 2.1 Objetivo
Estimar separadamente a matriz intrínseca $K$ e o vetor de coeficientes de distorção $D$ de cada câmera a partir de múltiplas vistas de um tabuleiro planar conhecido.

### 2.2 Fundamentação Matemática
Sob o modelo *pinhole* com distorção radial-tangencial de Brown-Conrady, um ponto 3D $P_w = [X_w, Y_w, Z_w]^T$ no plano do tabuleiro ($Z_w = 0$) projeta-se para o plano normalizado por homografia $H = K [r_1\; r_2\; t]$ e sofre distorção não linear antes da conversão em pixels. O método de Zhang inicializa $K$ em forma fechada a partir das homografias de $\ge 3$ vistas e refina todos os parâmetros por minimização não linear (Levenberg-Marquardt) do erro de reprojeção.

### 2.3 Equações e Variáveis
$$x_n = \frac{X_c}{Z_c}, \quad y_n = \frac{Y_c}{Z_c}, \quad r^2 = x_n^2 + y_n^2$$
$$x_d = x_n(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2p_1 x_n y_n + p_2(r^2 + 2x_n^2)$$
$$y_d = y_n(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y_n^2) + 2p_2 x_n y_n$$
$$u = f_x x_d + c_x, \quad v = f_y y_d + c_y, \quad K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}, \quad D = [k_1, k_2, p_1, p_2, k_3]$$
$$\text{RMS} = \sqrt{\frac{1}{M \cdot N}\sum_{i=1}^{M}\sum_{j=1}^{N} \lVert \hat{p}_{ij} - p_{ij} \rVert_2^2}$$
onde $M$ é o número de vistas, $N = 54$ cantos por vista, $p_{ij}$ o canto detectado e $\hat{p}_{ij}$ sua reprojeção.

### 2.4 Algoritmos Utilizados
1. Detecção de cantos (`detect_corners`): tentativa prioritária com `cv2.findChessboardCornersSB` (`CALIB_CB_NORMALIZE_IMAGE | CALIB_CB_ACCURACY`); fallback com `cv2.findChessboardCorners` + refinamento subpixel `cv2.cornerSubPix` (janela `11×11`, 30 iterações, $\varepsilon=0{,}001$).
2. Consistência de ordenação (`ensure_corner_ordering_consistency`): garante que o vetor dos cantos da imagem esquerda e direita siga a mesma direção espacial ($\Delta u_{\text{med}}, \Delta v_{\text{med}}$ compatíveis; caso o produto escalar dos vetores de varredura seja $< -0{,}2$, inverte a sequência da direita).
3. Calibração individual via `cv2.calibrateCamera` e cálculo do erro de reprojeção por vista via `cv2.projectPoints`.

### 2.5 Funções OpenCV e Bibliotecas
- `cv2.findChessboardCornersSB`, `cv2.findChessboardCorners`, `cv2.cornerSubPix`, `cv2.calibrateCamera`, `cv2.projectPoints`, `cv2.solvePnP`.

### 2.6 Parâmetros Efetivamente Adotados
- `ChessboardConfig`: `columns=9`, `rows=6` (`54` cantos internos de tabuleiro `10×7`), `square_size_x=0.024` m, `square_size_y=0.024` m.
- `cornerSubPix`: `winSize=(11, 11)`, `zeroZone=(-1, -1)`, `criteria=(EPS+MAX_ITER, 30, 0.001)`.

### 2.7 Entradas e Saídas
- **Entradas:** listas de `object_points` `(54, 3)` em metros e `image_points` `(54, 1, 2)` em pixels, `image_size=(1280, 720)`.
- **Saídas:** `CameraCalibrationResult(camera_matrix, dist_coeffs, rms, per_view_reprojection_errors, mean_reprojection_error, rvecs, tvecs)`.

### 2.8 Unidades e Sistemas de Coordenadas
- Pontos do tabuleiro em **metros**; pontos de imagem, $f_x, f_y, c_x, c_y$ e RMS em **pixels**; coeficientes $D$ adimensionais.

### 2.9 Justificativa das Decisões Metodológicas
- `findChessboardCornersSB` é baseado em filtros de setores, mais imune a ruído e distorção radial moderada que o detector clássico; `ensure_corner_ordering_consistency` evita inversões de 180° em tabuleiros simétricos que destruiriam a calibração estéreo.

### 2.10 Referências no Código-Fonte
- [`src/calibration.py`](../../src/calibration.py): `ChessboardConfig` (L128), `detect_corners` (L523), `ensure_corner_ordering_consistency` (L629), `detect_stereo_corners` (L712), `calibrate_single_camera` (L850).

### 2.11 Resultados Experimentais Disponíveis
- No Experimento B (24 pares): RMS monocular esquerdo `1,440 px` ($f_x=1027{,}3, f_y=1033{,}0$), direito `1,186 px` ($f_x=930{,}5, f_y=950{,}7$). Ver [02_calibracao/README.md](02_calibracao/README.md).

---

## Etapa 3 — Calibração Estéreo

### 3.1 Objetivo
Estimar a transformação rígida extrínseca $(R, T)$ entre as duas câmeras, as matrizes essencial $E$ e fundamental $F$, a baseline métrica e os erros epipolares corrigidos.

### 3.2 Fundamentação Matemática
Um ponto $X_l$ no referencial da câmera esquerda mapeia-se para a câmera direita por $X_r = R X_l + T$. A restrição coplanar entre raios normalizados é $x_{n,r}^T E x_{n,l} = 0$ com $E = [T]_\times R$, e entre pixels ideais sem distorção é $x_{r,\text{ideal}}^T F x_{l,\text{ideal}} = 0$ com $F = K_r^{-T} E K_l^{-1}$.

### 3.3 Equações e Variáveis
- Baseline física: $B = \lVert T \rVert_2 = \sqrt{T_x^2 + T_y^2 + T_z^2}$.
- Erro epipolar simétrico ponto-linha após desdistorção para $P = K$:
  $$x'_l = \text{undistortPoints}(p_l, K_l, D_l, P=K_l), \quad x'_r = \text{undistortPoints}(p_r, K_r, D_r, P=K_r)$$
  $$\ell_r = F x'_l = [a_r, b_r, c_r]^T, \quad \ell_l = F^T x'_r = [a_l, b_l, c_l]^T$$
  $$d_{\text{sym}} = \frac{1}{2}\left(\frac{|a_r u'_r + b_r v'_r + c_r|}{\sqrt{a_r^2 + b_r^2}} + \frac{|a_l u'_l + b_l v'_l + c_l|}{\sqrt{a_l^2 + b_l^2}}\right)$$

### 3.4 Algoritmos Utilizados
1. Execução de `calibrate_single_camera` para esquerda e direita.
2. `cv2.stereoCalibrate` com `CALIB_FIX_INTRINSIC` (padrão; ou reotimização conjunta se `fix_intrinsic=False`, recalculando resíduos monoculares com `cv2.solvePnP`).
3. Cálculo de $B$ e avaliação de `compute_epipolar_errors` com estatísticas (`mean`, `median`, `p95`, `max` e por par).
4. Persistência em `.npz` versão `2.0` (`allow_pickle=False`, validação de ortogonalidade de $R$ e consistência com $\lVert T \rVert$).

### 3.5 Funções OpenCV e Bibliotecas
- `cv2.stereoCalibrate`, `cv2.CALIB_FIX_INTRINSIC`, `cv2.undistortPoints`, `cv2.computeCorrespondEpilines`, `cv2.solvePnP`.

### 3.6 Parâmetros Efetivamente Adotados
- `fix_intrinsic=True` (`cv2.CALIB_FIX_INTRINSIC`), `criteria=(EPS+MAX_ITER, 100, 1e-5)`.

### 3.7 Entradas e Saídas
- **Entradas:** `object_points`, `image_points_left`, `image_points_right`, `image_size`, `chessboard_config`, `pair_ids`.
- **Saídas:** `StereoCalibrationResult(left_camera, right_camera, R, T, E, F, stereo_rms, baseline_meters, baseline_cm, mean/median/p95/max_epipolar_error, ...)`.

### 3.8 Unidades e Sistemas de Coordenadas
- $R \in SO(3)$ adimensional; $T$ e `baseline_meters` em **metros** (`baseline_cm` em cm); erros RMS e epipolares em **pixels**.

### 3.9 Justificativa das Decisões Metodológicas
- `CALIB_FIX_INTRINSIC` isola a estimativa extrínseca $(R, T)$ dos parâmetros internos de cada lente; a desdistorção prévia com `P=K` em `compute_epipolar_errors` corrigiu o viés de `2,478 px` para `0,869 px` no conjunto completo.

### 3.10 Referências no Código-Fonte
- [`src/calibration.py`](../../src/calibration.py): `StereoCalibrationResult` (L233), `compute_epipolar_errors` (L923), `compute_monocular_residuals_with_pnp` (L1041), `calibrate_stereo_system` (L1089).

### 3.11 Resultados Experimentais Disponíveis
- Comparativo A, B, C, D em [02_calibracao/README.md](02_calibracao/README.md) e [RESULTADOS.md](RESULTADOS.md). Exp. B selecionado: `24` pares, `stereo_rms=1,484 px`, `B=21,884 cm`, `mean_epipolar_error=0,780 px`.

---

## Etapa 4 — Geometria Epipolar e Retificação

### 4.1 Objetivo
Projetar ambas as imagens em um plano comum coplanar e alinhado às linhas horizontais ($y_L = y_R$), eliminando distorções ópticas e reduzindo a busca estéreo para 1D.

### 4.2 Fundamentação Matemática
O algoritmo de Bouguet decompõe a rotação $R$ em duas rotações parciais $R_1, R_2$ para alinhar os eixos $X$ à linha de base $T$ e equalizar os planos de imagem, gerando novas projeções ideais $P_1, P_2$ e a matriz de reprojeção $Q$.

### 4.3 Equações e Variáveis
$$P_1 = \begin{bmatrix} f_{\text{rect}} & 0 & c_{x1} & 0 \\ 0 & f_{\text{rect}} & c_y & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}, \quad P_2 = \begin{bmatrix} f_{\text{rect}} & 0 & c_{x2} & T_x^{\text{rect}} f_{\text{rect}} \\ 0 & f_{\text{rect}} & c_y & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}$$
$$Q = \begin{bmatrix} 1 & 0 & 0 & -c_{x1} \\ 0 & 1 & 0 & -c_y \\ 0 & 0 & 0 & f_{\text{rect}} \\ 0 & 0 & -1/T_x^{\text{rect}} & (c_{x1} - c_{x2})/T_x^{\text{rect}} \end{bmatrix}$$
onde $B_{\text{rect}} = |P_2[0,3]| / f_{\text{rect}}$ e $\Delta c_x = c_{x1} - c_{x2}$ (`0` quando `CALIB_ZERO_DISPARITY=True`).

### 4.4 Algoritmos Utilizados
1. Validação estrita de resolução (`validate_images`) sem redimensionamento silencioso.
2. Cache de mapas identificado por chave SHA-256 (`_build_cache_key`) combinando parâmetros de calibração e `RectificationConfig`.
3. `cv2.stereoRectify` + `cv2.initUndistortRectifyMap(..., cv2.CV_32FC1)` + geração das máscaras válidas (`valid_mask_left`, `valid_mask_right`, interseção `common_roi`).
4. `cv2.remap(..., flags=interpolation, borderMode=cv2.BORDER_CONSTANT)`.

### 4.5 Funções OpenCV e Bibliotecas
- `cv2.stereoRectify`, `cv2.CALIB_ZERO_DISPARITY`, `cv2.initUndistortRectifyMap`, `cv2.remap`, `cv2.INTER_LINEAR`, `cv2.undistortPoints` (para avaliação epipolar nos cantos).

### 4.6 Parâmetros Efetivamente Adotados
- `RectificationConfig`: `alpha=1.0`, `zero_disparity=True`, `interpolation=cv2.INTER_LINEAR`.

### 4.7 Entradas e Saídas
- **Entradas:** `StereoPair` BGR (`1280×720`) + `StereoCalibrationResult` + `RectificationConfig`.
- **Saídas:** `RectificationResult(left_rectified, right_rectified, maps: RectificationMaps, remap_time_ms, was_cached)`.

### 4.8 Unidades e Sistemas de Coordenadas
- Coordenadas de saída em pixels retificados $(u_{\text{rect}}, v_{\text{rect}})$; $f_{\text{rect}}, c_{x1}, c_{x2}, c_y$ em pixels; $B_{\text{rect}}$ em metros.

### 4.9 Justificativa das Decisões Metodológicas
- `alpha=1.0` evita o corte severo causado pela rotação relativa do rig (`in_frame_pct` sobe de `7,3%` em $\alpha=0$ para `100%` em $\alpha=1{,}0$); `zero_disparity=True` garante $c_{x1}=c_{x2}$ e disparidades estritamente positivas para objetos finitos.

### 4.10 Referências no Código-Fonte
- [`src/rectification.py`](../../src/rectification.py): `RectificationConfig` (L56), `RectificationMaps` (L94), `StereoRectifier.get_maps` (L356), `StereoRectifier.rectify_pair` (L498), `evaluate_chessboard_rectification_alignment` (L735).

### 4.11 Resultados Experimentais Disponíveis
- Com Exp. B ($\alpha=1{,}0$): $f_{\text{rect}}=636{,}66\text{ px}$, $|\Delta y|$ mediano `0,426 px` (24 pares) e `0,336 px` no par `202719`; `41,59 px` nos pares antigos incompatíveis. Ver [03_retificacao/README.md](03_retificacao/README.md).

---

## Etapa 5 — Correspondência Densa Utilizando SGBM

### 5.1 Objetivo
Calcular um mapa denso de disparidades horizontais $d(u, v) = u_L - u_R$ com precisão subpixel e filtragem de regiões inválidas ou sem suporte de janela.

### 5.2 Fundamentação Matemática
O algoritmo *Semi-Global Block Matching* (SGBM) minimiza uma função de energia global aproximada ao longo de caminhos 1D (8 direções no `SGBM_3WAY`):
$$E(D) = \sum_p C(p, D_p) + \sum_{q \in \mathcal{N}_p} P_1 \mathbf{1}[|D_p - D_q| = 1] + \sum_{q \in \mathcal{N}_p} P_2 \mathbf{1}[|D_p - D_q| > 1]$$
onde $C(p, D_p)$ é o custo de casamento de bloco (derivada de Sobel/Birchfield-Tomasi) e $P_1 < P_2$ penalizam pequenas inclinações e descontinuidades. A faixa de busca é dimensionada automaticamente para $Z \in [Z_{\min}, Z_{\max}]$ via $d(Z) = \frac{f_{\text{rect}} B_{\text{rect}}}{Z} + (c_{x1} - c_{x2})$.

### 5.3 Equações e Variáveis
- Penalidades padrão: $P_1 = 8 \cdot C \cdot b^2$, $P_2 = 32 \cdot C \cdot b^2$ ($C=3$ canais, $b=\text{block\_size}$).
- Conversão de saída do OpenCV (`int16` escala $\times 16$): $d_{\text{px}}(u,v) = \text{raw}(u,v) / 16{,}0$, sendo inválidos os pixels com $\text{raw} < \text{minDisparity} \times 16$.

### 5.4 Algoritmos Utilizados
1. `estimate_disparity_range`: calcula `min_disparity` (múltiplo de 16) e `num_disparities` (múltiplo de 16) a partir de $[Z_{\min}, Z_{\max}]$.
2. `cv2.StereoSGBM_create(...).compute(...)` sobre as imagens retificadas BGR (ou escala de cinza se `use_grayscale=True`).
3. Máscaras conservadoras (`use_conservative_masks=True`): erosão de `valid_mask_left` e `valid_mask_right` pelo raio $\lfloor b/2 \rfloor$ (`erode_valid_mask_for_sgbm`) e construção de `searchable_mask_left` (`compute_searchable_mask`), assegurando que o bloco correspondente $u_R = u_L - d$ também caia em região válida da imagem direita.
4. Validação opcional LRC (Left-Right Consistency) usando mapa invertido `flip` horizontal (`compute_lrc`, filtro `apply_lrc_filter`).

### 5.5 Funções OpenCV e Bibliotecas
- `cv2.StereoSGBM_create`, `cv2.STEREO_SGBM_MODE_SGBM_3WAY`, `cv2.erode`, `cv2.flip`.

### 5.6 Parâmetros Efetivamente Adotados
- `SGBMConfig` / `PipelineConfigBundle`: `use_auto_disparity=True` (`range_min_z_m=0.25`, `range_max_z_m=1.5`, resultando em `min_disparity=80`, `num_disparities=480` no Exp. B; padrão fixo `min_disparity=80`, `num_disparities=448`), `block_size=7`, `P1=1176`, `P2=4704`, `disp12_max_diff=2`, `uniqueness_ratio=10`, `speckle_window_size=100`, `speckle_range=2`, `pre_filter_cap=31`, `mode="SGBM_3WAY"`, `use_grayscale=False`, `use_conservative_masks=True`, `compute_lrc=False`, `apply_lrc_filter=False`, `lrc_max_diff_px=1.5`.

### 5.7 Entradas e Saídas
- **Entradas:** `RectificationResult`, `SGBMConfig`.
- **Saídas:** `DisparityResult(disparity_px: float32, raw_disparity_int16: int16, valid_mask: bool, searchable_mask_left, lrc, stats_full, stats_searchable)`.

### 5.8 Unidades e Sistemas de Coordenadas
- Disparidade $d_{\text{px}}$ em **pixels** (com `np.nan` fora de `valid_mask`) no grid da câmera esquerda retificada.

### 5.9 Justificativa das Decisões Metodológicas
- O sweep de 8 configurações (`summary.json`) mostrou que `bs=7, SGBM_3WAY, uniq=10` oferece melhor equilíbrio entre tempo (`~169 ms`), cobertura e nitidez; a máscara conservadora impede artefatos de borda preta nas fronteiras da retificação (`alpha=1.0`).

### 5.10 Referências no Código-Fonte
- [`src/disparity.py`](../../src/disparity.py): `SGBMConfig` (L91), `erode_valid_mask_for_sgbm` (L307), `compute_searchable_mask` (L335), `estimate_disparity_range` (L380), `compute_disparity` (L690).

### 5.11 Resultados Experimentais Disponíveis
- Em `202719` (Exp. B, conservadora): `25,76%` válidos na área pesquisável, LRC `87,67%`; em `195349` (incompatível): apenas `17,70%` na ROI do tabuleiro e LRC `79,51%`. Ver [04_disparidade_profundidade/README.md](04_disparidade_profundidade/README.md).

---

## Etapa 6 — Reprojeção 3D e Profundidade Métrica

### 6.1 Objetivo
Converter cada pixel de disparidade válida em coordenadas 3D métricas $(X, Y, Z)$ no referencial da câmera esquerda retificada, filtrando valores não físicos.

### 6.2 Fundamentação Matemática
A reprojeção homogênea aplica a matriz $Q$ gerada em `stereoRectify`:
$$[X_h, Y_h, Z_h, W]^T = Q \cdot [u, v, d, 1]^T, \quad (X, Y, Z) = \left(\frac{X_h}{W}, \frac{Y_h}{W}, \frac{Z_h}{W}\right)$$
Como $Q[3,2] = -1/T_x^{\text{rect}}$ e $Q[3,3] = (c_{x1}-c_{x2})/T_x^{\text{rect}}$ (com $T_x^{\text{rect}} < 0$), resulta:
$$Z = \frac{f_{\text{rect}} \cdot B_{\text{rect}}}{d - (c_{x1} - c_{x2})} \xrightarrow{c_{x1}=c_{x2}} Z = \frac{f_{\text{rect}} \cdot B_{\text{rect}}}{d}$$
$$r = \sqrt{X^2 + Y^2 + Z^2}$$

### 6.3 Equações e Variáveis
- Disparidade efetiva: $d_{\text{eff}} = d - (c_{x1} - c_{x2})$.
- Condição de validade física (`physical_ok`): finitude de $(X,Y,Z)$, $W > 10^{-6}$, $d_{\text{eff}} \ge 0{,}001\text{ px}$ e $Z \in [Z_{\min}, Z_{\max}]$.

### 6.4 Algoritmos Utilizados
1. Chamada direta de `cv2.reprojectImageTo3D(disp_safe, Q, handleMissingValues=False)`.
2. Máscara física `physical_ok` rejeitando profundidades fora de `[min_depth_m, max_depth_m]` e atribuindo `np.nan` sem preenchimento artificial.
3. Cálculo da distância euclidiana radial $r$ distinta de $Z$ e estatísticas (`compute_depth_stats`).

### 6.5 Funções OpenCV e Bibliotecas
- `cv2.reprojectImageTo3D`, `numpy.linalg.norm`.

### 6.6 Parâmetros Efetivamente Adotados
- `DepthConfig`: `min_depth_m=0.15` m, `max_depth_m=2.0` m, `min_effective_disparity_px=0.001` px.

### 6.7 Entradas e Saídas
- **Entradas:** `DisparityResult`, `RectificationMaps.Q`, `DepthConfig`.
- **Saídas:** `DepthResult(depth_z_m, euclidean_distance_m, points_3d_m: (H, W, 3) float32, valid_mask, formula_metadata, stats_full)`.

### 6.8 Unidades e Sistemas de Coordenadas
- Coordenadas $(X, Y, Z)$ e $r$ em **metros**, no referencial da câmera esquerda retificada ($X$ para a direita, $Y$ para baixo, $Z$ para frente).

### 6.9 Justificativa das Decisões Metodológicas
- Utilizar diretamente `Q` de `stereoRectify` garante coerência caso `zero_disparity=False` seja testado ($Q_{33} \neq 0$); rejeitar $Z$ não físico evita explosão de pontos 3D quando $d \to 0$.

### 6.10 Referências no Código-Fonte
- [`src/depth.py`](../../src/depth.py): `DepthConfig` (L51), `DepthFormulaMetadata` (L80), `compute_depth_stats` (L169), `estimate_depth` (L244).

### 6.11 Resultados Experimentais Disponíveis
- Em `202719` (Exp. B): mediana $Z=0{,}495\text{ m}$ na cena inteira e `0,453 m` na ROI do tabuleiro; erro mediano interno nos cantos casados `0,781 mm` (vs `87,724 mm` no par antigo incompatível `195349`). Ver [04_disparidade_profundidade/README.md](04_disparidade_profundidade/README.md).

---

## Etapa 7 — Segmentação

### 7.1 Objetivo
Isolar na imagem esquerda retificada a região 2D correspondente ao objeto de interesse, mantendo separação explícita entre máscara visual (`visual_mask`) e disponibilidade de profundidade válida (`depth_coverage_pct`).

### 7.2 Fundamentação Matemática
- **Subtração de fundo (`background_subtraction`):** converte cena atual e fundo vazio para o espaço perceptualmente mais uniforme CIELab após suavização gaussiana e calcula:
  $$\Delta_{\text{Lab}} = \sqrt{(w_L |\Delta L|)^2 + \Delta a^2 + \Delta b^2}, \quad \Delta_{\text{BGR}} = \max_{c\in\{B,G,R\}} |I_c - B_c|, \quad S = \max(\Delta_{\text{Lab}}, 0{,}75\,\Delta_{\text{BGR}})$$
- **Contraste sobre mesa escura (`color_intensity`):** usa espaço HSV selecionando pixels com valor $V \ge V_{\min}$ ou saturação $S \ge S_{\min}$ com $V \ge V_{\text{sat}}$.
- **Região manual (`manual_roi`):** utiliza diretamente o retângulo informado dentro de `valid_mask_left`.

### 7.3 Equações e Variáveis
- Limiar binário: $S(u,v) \ge \tau_{\text{eff}}$ (fixo `diff_threshold=22.0` ou Otsu com piso `min_otsu_threshold=18.0`).
- Cobertura de profundidade no objeto:
  $$\text{depth\_coverage\_pct} = 100 \times \frac{|\text{visual\_mask} \cap \text{depth\_valid\_mask}|}{|\text{visual\_mask}|}$$

### 7.4 Algoritmos Utilizados
1. Para `background_subtraction`, validação obrigatória via `validate_background_compatibility` (chaves de retificação, `setup_id`, `calibration_fingerprint`, e checagem de borda/área).
2. Segmentação + operações morfológicas (`MORPH_OPEN` 5×5, `MORPH_CLOSE` 9×9) + preenchimento de buracos internos (`cv2.floodFill` na borda invertida).
3. Rotulação via `cv2.connectedComponentsWithStats`, remoção de componentes menores que `min_area_px` ou maiores que `max_area_ratio`, pontuação ponderada (área, centralidade e não contato com borda) e detecção de ambiguidade quando segunda componente supera `ambiguity_area_ratio` e `ambiguity_score_ratio`.

### 7.5 Funções OpenCV e Bibliotecas
- `cv2.GaussianBlur`, `cv2.cvtColor` (`COLOR_BGR2Lab`, `COLOR_BGR2HSV`), `cv2.threshold`, `cv2.morphologyEx`, `cv2.floodFill`, `cv2.connectedComponentsWithStats`.

### 7.6 Parâmetros Efetivamente Adotados
- `SegmentationConfig`: `blur_ksize=5`, `diff_threshold=22.0`, `lightness_weight=0.7`, `min_hsv_value=60`, `min_hsv_saturation=50`, `min_value_for_saturated=35`, `morph_open_ksize=5`, `morph_close_ksize=9`, `fill_holes=True`, `min_area_px=500`, `max_area_ratio=0.85`, `border_margin_px=4`, `ambiguity_area_ratio=0.35`, `ambiguity_score_ratio=0.75`. Na página `medir_objeto.py`, a estratégia inicial padrão na UI é `color_intensity`.

### 7.7 Entradas e Saídas
- **Entradas:** `left_rectified`, `valid_mask_left`, `depth_valid_mask`, fundo retificado opcional e metadados de sessão.
- **Saídas:** `SegmentationResult(visual_mask, object_depth_mask, visual_area_px, valid_depth_area_px, depth_coverage_pct, components, is_ambiguous, background_compatibility)`.

### 7.8 Unidades e Sistemas de Coordenadas
- Máscaras booleanas `(H, W)` em pixels retificados; áreas em `px`; cobertura em `%`.

### 7.9 Justificativa das Decisões Metodológicas
- Separar `visual_mask` de `depth_valid_mask` impede mascarar falhas de correspondência SGBM (ex.: objeto sem textura com máscara visual grande e cobertura Z de apenas 8%, que é bloqueado por elegibilidade).

### 7.10 Referências no Código-Fonte
- [`src/segmentation.py`](../../src/segmentation.py): `SegmentationConfig` (L75), `validate_background_compatibility` (L229), `_select_components` (L438), `segment_object` (L598).

### 7.11 Resultados Experimentais Disponíveis
- Cenário sintético `S5` detectou corretamente segmentação ambígua (competidora de `6 881 px` vs `10 201 px`) e bloqueou a medição; em `S1`, cobertura foi `96,41%`; nos pares reais de tabuleiro, `30,3%–39,9%`. Ver [05_segmentacao_reconstrucao/README.md](05_segmentacao_reconstrucao/README.md).

---

## Etapa 8 — Reconstrução e Filtragem da Nuvem de Pontos

### 8.1 Objetivo
Construir as nuvens 3D da cena e do objeto com rastreabilidade exata 2D↔3D, remover ruídos e pontos do plano de apoio sem suavização ou preenchimento artificial, e avaliar a elegibilidade algorítmica para medição.

### 8.2 Fundamentação Matemática
Os pontos são extraídos diretamente de `DepthResult.points_3d_m` nos pixels $(u,v)$ válidos. Os filtros aplicam:
- Distância com sinal ao plano: $h_i = n \cdot p_i + d$ (rejeição abaixo de $-5\text{ mm}$ e remoção do plano para $h_i \le 8\text{ mm}$).
- **SOR (*Statistical Outlier Removal*):** para cada ponto $p_i$, calcula-se a distância média $\bar{d}_i$ aos $k=20$ vizinhos mais próximos; rejeita-se $\bar{d}_i > \mu_{\bar{d}} + 2{,}5\,\sigma_{\bar{d}}$, com resgate de extremidades (percentis 5% / 95% de $X, Y, Z$) que possuam $\ge 3$ vizinhos próximos e $\bar{d}_i \le 1{,}8(\mu + 2{,}5\sigma)$.
- **Remoção de clusters pequenos:** quantização auxiliar em grade de passo $r = 15\text{ mm}$ apenas para grafo de conectividade (`query_pairs(r=1.75)` entre voxels), mantendo as coordenadas 3D exatas dos componentes com $\ge \max(30,\; 0{,}05 \cdot N_{\max})$ pontos.

### 8.3 Equações e Variáveis
- Limites físicos (`PointCloudBounds`): $X, Y \in [-1{,}5; 1{,}5]\text{ m}$, $Z \in [0{,}15; 2{,}0]\text{ m}$.
- Elegibilidade (`evaluate_measurement_eligibility`): exige plano válido não apenas diagnóstico, compatibilidade conhecida/aceita de fundo e plano, `not is_ambiguous`, área visual > 0, `final_points >= 100` e `depth_coverage_pct >= 20,0%`.

### 8.4 Algoritmos Utilizados
1. `build_scene_and_object_clouds` reutilizando `points_3d_m` sem nova chamada a `reprojectImageTo3D`.
2. Pipeline sequencial `filter_object_point_cloud` em 5 passos auditáveis (`finite_and_bounds` → `below_plane_rejection` → `plane_point_removal` → `statistical_outlier_removal` → `small_cluster_removal`).
3. `evaluate_measurement_eligibility` e `subsample_point_cloud_for_display` (apenas para Plotly até 15 000 pts, nunca para medição).

### 8.5 Funções OpenCV e Bibliotecas
- `scipy.spatial.cKDTree`, `scipy.sparse.coo_matrix`, `scipy.sparse.csgraph.connected_components`, `cv2.cvtColor`, `plotly.graph_objects`.

### 8.6 Parâmetros Efetivamente Adotados
- `PointCloudFilterConfig`: `below_plane_tolerance_m=0.005`, `plane_distance_threshold_m=0.008`, `sor_k_neighbors=20`, `sor_std_ratio=2.5`, `preserve_extremities=True`, `extremity_percentile=5.0`, `cluster_radius_m=0.015`, `min_cluster_points=30`, `min_cluster_ratio=0.05`.
- `ReconstructionConfig`: `critical_coverage_warning_pct=20.0`, `low_coverage_warning_pct=40.0`, `min_recommended_points=100`.

### 8.7 Entradas e Saídas
- **Entradas:** `RectificationResult`, `DepthResult`, `ReconstructionConfig`, plano prévio opcional ou fundo.
- **Saídas:** `ReconstructionResult(segmentation, plane_result, scene_cloud, object_cloud_raw, filter_result, object_cloud_filtered, eligibility, quality)`.

### 8.8 Unidades e Sistemas de Coordenadas
- Coordenadas `points_xyz` em **metros** (`float32`), referencial esquerdo retificado; `pixel_coords` `(N, 2)` `(u, v)` em pixels; cores RGB `uint8`.

### 8.9 Justificativa das Decisões Metodológicas
- A preservação de extremidades no SOR evita que cantos legítimos de caixas (naturalmente com menos vizinhos nos vértices) sejam podados como *outliers*; a quantização em voxels só indexa conectividade sem alterar as coordenadas reais usadas na OBB.

### 8.10 Referências no Código-Fonte
- [`src/pointcloud.py`](../../src/pointcloud.py): `build_point_cloud` (L353), `_apply_statistical_outlier_removal` (L486), `_apply_small_cluster_removal` (L547), `filter_object_point_cloud` (L621).
- [`src/reconstruction.py`](../../src/reconstruction.py): `evaluate_measurement_eligibility` (L197), `run_reconstruction_pipeline` (L477).

### 8.11 Resultados Experimentais Disponíveis
- Em `S1` sintético: redução de `27 097 → 25 394` pontos (`0` limites, `-5` abaixo do plano, `-1 641` no plano, `-32` no SOR, `-25` na remoção de pequenos clusters), com extensão XYZ preservada em `[121,33; 141,91; 145,98] mm` e altura máxima filtrada de `83,04 mm` (referência `81,80 mm`). Nos pares reais `202719`, `202801` e `203533`: `20 492 → 215`, `20 116 → 2` e `26 202 → 3 984` pontos. Ver [05_segmentacao_reconstrucao/README.md](05_segmentacao_reconstrucao/README.md).

---

## Etapa 9 — Estimação do Plano de Apoio

### 9.1 Objetivo
Determinar a equação do plano físico da mesa $n \cdot X + d = 0$ no referencial retificado esquerdo, servindo de base para remoção da mesa e definição da altura do objeto.

### 9.2 Fundamentação Matemática
- **Ajuste por SVD (`fit_plane_svd`):** dado o centroide $\bar{p} = \frac{1}{N}\sum p_i$ e a matriz centrada $A = P - \bar{p}$, a normal unitária $n$ é o vetor singular direito correspondente ao menor valor singular de $A$, e $d = -n \cdot \bar{p}$.
- **Orientação e compensação de espessura:** orienta-se $n$ para a origem da câmera $(0,0,0)$ impondo $d = -n \cdot \bar{p} > 0$ (`orient_plane_normal`). Se o tabuleiro possui espessura $e > 0$ sobre a mesa, desloca-se o plano no sentido $-n$ (`shift_along_normal(-e)`): $d_{\text{mesa}} = d_{\text{tab}} + e > d_{\text{tab}}$.

### 9.3 Equações e Variáveis
$$n \cdot X + d = 0, \quad \lVert n \rVert_2 = 1, \quad h(X) = n \cdot X + d$$
Para cantos do tabuleiro: $u_l = \text{undistortPoints}(p_l, K_l, D_l, R=R_1, P=P_1)$, triangulação DLT com $(P_1, P_2)$ via `cv2.triangulatePoints`.

### 9.4 Algoritmos Utilizados
1. **Via tabuleiro (`estimate_plane_from_chessboard`, preferencial):** detecta os 54 cantos, desdistorce para o espaço retificado, verifica erro epipolar mediano $|\Delta y| \le 5{,}0\text{ px}$, triangula 3D, ajusta plano via SVD, valida $\text{RMSE} \le 0{,}01\text{ m}$ e compensa `board_thickness_m`. Pode ser persistido em `data/calibration/support_plane.json` com `calibration_fingerprint`, `rectification_cache_key` e `setup_id`.
2. **Via RANSAC (`estimate_plane_ransac`, alternativo):** seleciona pontos fora da máscara do objeto dilatada (ou da cena de fundo vazia), executa até 1 000 iterações de 3 pontos não colineares com limiar de inliers de `8 mm`, refina por SVD nos inliers e aplica proteção contra captura da face superior do objeto (`reject_object_face`: se $> 35\%$ dos pontos do objeto ficarem abaixo do plano candidato além de `10 mm`, descarta inliers e tenta *peeling* até 2 vezes).

### 9.5 Funções OpenCV e Bibliotecas
- `cv2.undistortPoints`, `cv2.triangulatePoints`, `cv2.dilate`, `cv2.getStructuringElement`, `numpy.linalg.svd`.

### 9.6 Parâmetros Efetivamente Adotados
- `ChessboardPlaneConfig`: `board_thickness_m=0.0`, `max_epipolar_error_px=5.0`, `min_depth_m=0.15`, `max_depth_m=2.0`, `max_rmse_m=0.01`, `confirmed_resting_on_table=False`.
- `RansacPlaneConfig`: `distance_threshold_m=0.008`, `max_iterations=1000`, `min_inliers=300`, `min_inlier_ratio=0.15`, `max_rmse_m=0.015`, `object_mask_dilation_px=9`, `reject_object_face=True`, `max_object_below_ratio=0.35`, `max_peel_attempts=2`, `random_seed=42`.

### 9.7 Entradas e Saídas
- **Entradas:** par de imagens do tabuleiro (ou nuvem 3D + máscara dilatada para RANSAC).
- **Saídas:** `PlaneEstimationResult(success, method, plane: SupportPlane, residuals: PlaneResiduals, points_used, quality_status)` e opcionalmente `PersistedPlaneReference`.

### 9.8 Unidades e Sistemas de Coordenadas
- Normal $n$ adimensional unitária; $d$, centroide, espessura e resíduos em **metros** no referencial esquerdo retificado.

### 9.9 Justificativa das Decisões Metodológicas
- A triangulação dos 54 cantos do tabuleiro gera RMSE ~4× menor que o RANSAC denso (`0,55 mm` vs `2,18 mm`) e evita que o plano seja contaminado por faces planas grandes do objeto; a vinculação a `setup_id` e `calibration_fingerprint` bloqueia referências de sessões ou calibrações antigas.

### 9.10 Referências no Código-Fonte
- [`src/plane.py`](../../src/plane.py): `SupportPlane` (L101), `orient_plane_normal` (L440), `fit_plane_svd` (L473), `estimate_plane_from_chessboard` (L516), `validate_plane_reference_compatibility` (L858), `estimate_plane_ransac` (L1117).

### 9.11 Resultados Experimentais Disponíveis
- Nos 3 pares reais Exp. B: RMSE tabuleiro `0,547` / `0,505` / `1,027 mm` vs RANSAC `2,175` / `2,086` / `2,895 mm`, erro angular entre métodos de `0,44°–1,30°`. Ver [05_segmentacao_reconstrucao/README.md](05_segmentacao_reconstrucao/README.md).

---

## Etapa 10 — Bounding Box 3D Orientada (OBB) e Qualidade Dimensional

### 10.1 Objetivo
Estimar comprimento, largura, altura e orientação da caixa delimitadora 3D com base paralela ao plano de apoio, avaliar a qualidade dimensional da nuvem e projetar os 8 vértices e 12 arestas de volta para a imagem esquerda.

### 10.2 Fundamentação Matemática
Constrói-se um referencial ortonormal destro $(O; u, v, n)$ sobre o plano (`build_plane_coordinate_frame`, com $\det([u, v, n]) = +1$). Cada ponto $p_i$ transforma-se para coordenadas locais $(a_i, b_i, h_i) = ((p_i - O)\cdot u,\; (p_i - O)\cdot v,\; n\cdot p_i + d)$. Sobre o plano $(a, b)$, calcula-se o fecho convexo 2D e busca-se exatamente, dentre todas as arestas do fecho, o retângulo envolvente de área mínima (*rotating calipers* / busca direta sobre as arestas do fecho, **sem PCA**, evitando viés por densidade heterogênea de amostragem). A altura é ancorada na mesa ($h_{\text{base}} = 0$, $A = \max_i h_i$).

### 10.3 Equações e Variáveis
- Dimensões: $C \ge L$ no plano da mesa ($\text{eixo}_C \perp \text{eixo}_L$), $A = \max h_i$.
- Transformação de volta ao espaço da câmera esquerda original para projeção (`project_bounding_box_to_original_left`):
  $$X_{\text{orig}} = R_1^T X_{\text{rect}}$$
  seguida de `cv2.projectPoints(X_orig, rvec=0, tvec=0, K_left, D_left)` com amostragem de `24` pontos por aresta (polilinhas curvas sob distorção radial/tangencial) e recorte 2D de Liang-Barsky.

### 10.4 Algoritmos Utilizados
1. `build_plane_coordinate_frame` + projeção `(a, b, h)`.
2. `_compute_min_area_rectangle_2d` usando `scipy.spatial.ConvexHull` e canonicalização de ângulo $\text{yaw} \in [0, \pi)$.
3. `verify_bounding_box_coherence`: valida ortonormalidade, contenção de todos os pontos na OBB ($10^{-6}\text{ m}$) e coerência entre projeção retificada/original.
4. `_evaluate_dimensional_quality`: verifica cobertura Z (`< 40%`), truncamento de borda (`_detect_boundary_truncation`), suporte nas extremidades, lacuna na base (`base_gap_m > 0.02 m`), densidade e comparação diagnóstica P2–P98 (`_compute_robust_comparison`, que **nunca substitui** as dimensões observadas).
5. Classificação em `MeasurementQualityStatus`: `ESTIMATED_NO_CRITICAL_ALERTS`, `ESTIMATED_REQUIRES_REVIEW` (suprime recomendação automática) ou `BLOCKED`.

### 10.5 Funções OpenCV e Bibliotecas
- `scipy.spatial.ConvexHull`, `cv2.projectPoints`, `cv2.polylines`, `cv2.line`, `cv2.circle`.

### 10.6 Parâmetros Efetivamente Adotados
- `MeasurementConfig`: `min_points=10`, `min_dimension_m=0.002`, `robust_lower_percentile=2.0`, `robust_upper_percentile=98.0`, `robust_discrepancy_abs_m=0.010`, `robust_discrepancy_rel_pct=8.0`, `base_occlusion_gap_m=0.020`, `low_coverage_review_pct=40.0`, `min_octants_for_reliable_distribution=3`, `min_density_per_cm2=0.5`, `boundary_truncation_margin_px=2`.
- Projeção original: `edge_samples=24`.

### 10.7 Entradas e Saídas
- **Entradas:** `ReconstructionResult`, `MeasurementConfig`, `PackagingParams`.
- **Saídas:** `MeasurementResult(status, quality_status, bounding_box: OrientedBoundingBox3D, dimensional_quality, recommendation, automatic_recommendation_allowed, requires_operator_review)` e `BoundingBoxProjectionResult`.

### 10.8 Unidades e Sistemas de Coordenadas
- Dimensões internas da OBB em **metros** (`dimensions_cm` em cm, volume em `cm³` e `L`); vértices em metros no referencial esquerdo retificado; projeção 2D em pixels (`rectified_left` ou `original_left`).

### 10.9 Justificativa das Decisões Metodológicas
- O fecho convexo 2D + área mínima é invariante à distribuição desigual de densidade de pontos (onde PCA entorta o eixo principal para regiões mais texturizadas). A amostragem de 24 pontos por aresta com $R_1^T$ elimina desvios de corda (`1,64 px` no Exp. B) e erro de `172,26 px` que ocorreria se $R_1^T$ fosse omitido.

### 10.10 Referências no Código-Fonte
- [`src/measurement.py`](../../src/measurement.py): `build_plane_coordinate_frame` (L268), `_compute_min_area_rectangle_2d` (L779), `verify_bounding_box_coherence` (L881), `_evaluate_dimensional_quality` (L1038), `estimate_oriented_bounding_box` (L1255), `measure_object_from_reconstruction` (L1516), `project_bounding_box_to_original_left` (L1980).

### 10.11 Resultados Experimentais Disponíveis
- Sintéticos `S1`–`S9` e diagnóstico `real_diag_S9` sobre plano de `202719` em [06_bounding_box/README.md](06_bounding_box/README.md) e [RESULTADOS.md](RESULTADOS.md).

---

## Etapa 11 — Recomendação de Embalagens

### 11.1 Objetivo
Selecionar a embalagem padronizada dos Correios de menor volume interno útil (e menor preço) capaz de acomodar o objeto medido (ou informado manualmente), respeitando margem de segurança, espessura de parede e travas de qualidade.

### 11.2 Fundamentação Matemática
Para cada embalagem do catálogo com dimensões externas $(E_1, E_2, E_3)$ e espessura de parede $e$:
$$I_j = E_j - 2e \quad (j \in \{1, 2, 3\}), \qquad V_{\text{útil}} = I_1 \cdot I_2 \cdot I_3$$
Para o objeto com dimensões $(d_C, d_L, d_A)$ e margem por face $m$:
$$r_k = d_k + 2m \quad (k \in \{C, L, A\})$$
Testam-se todas as $3! = 6$ permutações $(r_{\pi(1)}, r_{\pi(2)}, r_{\pi(3)})$; a embalagem é compatível se existir $\pi$ tal que $r_{\pi(j)} \le I_j \;\forall j \in \{1,2,3\}$, escolhendo a orientação de maior folga residual equilibrada.

### 11.3 Equações e Variáveis
- Taxa de ocupação volumétrica útil (sem margem):
  $$\text{ocup}_{\text{útil}}(\%) = 100 \times \frac{d_C \cdot d_L \cdot d_A}{V_{\text{útil}}}$$
- Classificação funcional (`PackageStatus`):
  - `RECOMMENDED`: menor embalagem compatível (por $V_{\text{útil}}$, desempate por preço e volume externo), independente de $\text{ocup}_{\text{útil}}$.
  - `ALTERNATIVE`: demais compatíveis com $\text{ocup}_{\text{útil}} \ge 20\%$.
  - `NOT_RECOMMENDED`: demais compatíveis com $\text{ocup}_{\text{útil}} < 20\%$.
  - `INCOMPATIBLE`: nenhuma das 6 permutações cabe em $(I_1, I_2, I_3)$.

### 11.4 Algoritmos Utilizados
1. Carga e validação do catálogo JSON (`PackageRecommender.load_catalog`).
2. Cálculo de `required_dimensions` e avaliação das 6 permutações via `itertools.permutations` em todas as caixas.
3. Ordenação das compatíveis por `(internal_volume, price, external_volume, id)` e atribuição dos 4 status.
4. Na integração 3D (`measure_object_from_reconstruction`): supressão automática em `ESTIMATED_REQUIRES_REVIEW` (liberável apenas via `confirm_operator_review_for_measurement`) e bloqueio incondicional em `BLOCKED`.

### 11.5 Funções OpenCV e Bibliotecas
- Biblioteca padrão Python (`itertools.permutations`, `json`, `dataclasses`, `pathlib`); sem dependência de OpenCV nesta etapa.

### 11.6 Parâmetros Efetivamente Adotados
- `DEFAULT_WALL_THICKNESS = 0.4` cm (`-0,8 cm` por eixo).
- `DEFAULT_MARGIN_PER_FACE = 0.5` cm (`+1,0 cm` por eixo).
- `DEFAULT_MIN_OCCUPANCY_THRESHOLD = 20.0` % (heurística própria do projeto).
- Catálogo padrão: [`data/catalog/embalagens_correios.json`](../../data/catalog/embalagens_correios.json) (`caixa_p`, `caixa_m`, `caixa_g`, `caixa_gg`).

### 11.7 Entradas e Saídas
- **Entradas:** dimensões `(length, width, height)` em cm e `PackagingParams`.
- **Saídas:** `RecommendationResult(recommended, alternatives, not_recommended, all_compatible, evaluations, disclaimer)`.

### 11.8 Unidades e Sistemas de Coordenadas
- Todas as dimensões lineares em **centímetros (cm)**, volumes em **cm³** (exibidos em litros $1\text{ L} = 1000\text{ cm}^3$), preços em **BRL**.

### 11.9 Justificativa das Decisões Metodológicas
- Testar as 6 permutações ortogonais permite acomodar objetos altos ou alongados rotacionando-os na caixa (ex.: `11×10×25 cm` na Caixa M); a regra de menor volume útil evita recomendar caixas grandes quando uma menor comporta o item; o bloqueio em medições com qualidade insuficiente impede recomendações baseadas em nuvens truncadas ou sem plano.

### 11.10 Referências no Código-Fonte
- [`src/packaging.py`](../../src/packaging.py): `Package` (L110), `PackageRecommender` (L503), `PackageRecommender.recommend` (L740).
- [`src/session.py`](../../src/session.py): `confirm_operator_review_for_measurement` (L1027).

### 11.11 Resultados Experimentais Disponíveis
- Cenários `S8a–S8d` (`issue5/summary.json`), bateria completa de `scripts/diagnose_packaging.py --scenarios` e verificações `7–10` e `22` de `diagnose_issue7.py`. Ver [07_embalagens/README.md](07_embalagens/README.md).
