# Guia Operacional da Demonstração — Apresentação Preliminar

Roteiro prático para a apresentação de acompanhamento (03/12), projetado para execução local em qualquer computador (Linux ou Windows) a partir do pacote da branch `review-quinta`, **sem câmeras conectadas**. A aplicação Streamlit, as imagens `.png` e os vídeos `.mp4`/`.webm` operam 100% offline; os 10 arquivos `.html` avulsos das nuvens 3D (5 em `05_`–`06_` e 5 em `09_experimentos_reais/`) utilizam Plotly via CDN (`https://cdn.plot.ly/plotly-4.1.1.min.js`) e requerem acesso à internet.

---

## 1. Instalação e Execução Portátil (Linux e Windows)

### Linux (bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Windows (PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

> Todos os caminhos usados pela aplicação (`data/calibration/stereo_calibration.npz`, `data/catalog/embalagens_correios.json`, `data/captures/`, `data/calibration/pairs/`) são relativos à raiz do repositório. Execute sempre o comando a partir da pasta raiz do projeto.

---

## 2. Ordem de Navegação no Streamlit (Demonstração Ao Vivo)

### Passo 1 — Página `Catálogo de embalagens` (barra lateral)
1. Abrir a página **Catálogo de embalagens**.
2. Mostrar os 4 modelos oficiais dos Correios (`P`, `M`, `G`, `GG`), destacando dimensões externas nominais, cálculo do espaço útil interno (`-0,8 cm` por eixo considerando parede de `0,4 cm`) e preços de referência unitários.
3. Expandir **Tabela técnica comparativa** se necessário.

### Passo 2 — Página `Medir objeto` → Aba `Demonstração Manual`
1. Selecionar a aba **Demonstração Manual** (independente de câmeras).
2. Testar 3 entradas rápidas (com parâmetros padrão da barra lateral: margem `0,5 cm`, parede `0,4 cm`, limiar `20%`):
   - **Caso 1 (Objeto compacto):** `18,0 × 12,0 × 5,0 cm` → esperado: **Caixa P** (`RECOMMENDED`, R$ 7,40).
   - **Caso 2 (Rotação ortogonal):** `11,0 × 10,0 × 25,0 cm` → esperado: **Caixa M** (`RECOMMENDED`, R$ 8,30), evidenciando a permutação automática do eixo de 25 cm.
   - **Caso 3 (Incompatível):** `55,0 × 42,0 × 35,0 cm` → esperado: nenhuma embalagem compatível.

### Passo 3 — Página `Calibração`
1. Mostrar o ribbon de 4 etapas e o banner de **Calibração Ativa**: `stereo_calibration.npz` carregada automaticamente com classificação **Provisória**.
2. Apontar as métricas principais do **Experimento B**:
   - RMS Esq. `1,440 px` | RMS Dir. `1,186 px` | RMS Estéreo `1,484 px` (aviso "Requer atenção")
   - Baseline `21,88 cm` | Erro Epipolar Médio `0,780 px` (P95 `1,949 px`) | `24` pares usados vs `2` disponíveis na versão portátil (`26` no dataset completo local).
3. Expandir **Matrizes Intrínsecas e Extrínsecas** para mostrar $K_{\text{esq}}, D_{\text{esq}}, K_{\text{dir}}, D_{\text{dir}}, R, T$ e explicar a geometria do rig provisório.

### Passo 4 — Página `Medir objeto` → Aba `Medição Estéreo` (Fluxo Offline)
1. **Etapa 1 — Preparar câmeras:**
   - Expandir **Carregar par estéreo local (modo diagnóstico offline)**.
   - Selecionar origem **`Calibração (data/calibration/pairs)`**, par **`calib_20261128_202719_572`**, clicar em **Carregar par offline**.
   - Resultado esperado: imagens 1280×720 carregadas nos viewports esquerdo e direito com tag `Offline · Original`.
2. **Etapa 2 — Preparar a área de medição:**
   - Manter *"Contraste sobre mesa escura (não exige fundo prévio)"* e *"Tabuleiro apoiado na mesa (recomendado)"* (ou *"Estimativa automática da cena (RANSAC)"* para demonstração alternativa).
   - No bloco do tabuleiro, selecionar origem **`Calibração (data/calibration/pairs)`** → par **`calib_20261128_202719_572`**, marcar a confirmação horizontal sobre a mesa e clicar em **Estimar com par local**.
   - Resultado esperado: banner verde *"Plano de apoio salvo — retire o tabuleiro"* (`status: Compatível`).
3. **Etapa 4 — Executar pipeline e inspecionar detalhes técnicos:**
   - Clicar em **Processar par carregado (diagnóstico)** (ou **Medir par carregado** conforme estado do botão).
   - Expandir **Detalhes técnicos e diagnósticos** e navegar pelas abas:
     - *Retificação*: linhas epipolares verdes alinhadas horizontalmente e matriz $Q$.
     - *Disparidade* e *Profundidade*: mapas coloridos Turbo com estatísticas de cobertura e mediana $Z \approx 0{,}45\text{ m}$ no tabuleiro.
     - *Segmentação*, *Plano de Apoio* (`RMSE ≈ 0,55 mm`, 54 cantos) e *Reconstrução e Filtragem* (tabela com contagens de cada filtro).
   - *(Nota esperada para o par `202719`):* Como o par contém apenas o tabuleiro apoiado na mesa, após `plane_point_removal` restam apenas ~215 pontos residuais, ilustrando a remoção correta da superfície de apoio.

---

## 3. Materiais Complementares para Abrir Durante a Apresentação

Manter abertos em abas do navegador / visualizador de imagens na ordem dos tópicos:

1. **Aquisição e Incompatibilidade:**
   - [01_aquisicao/capture_20261128_194807_920_left.png](01_aquisicao/capture_20261128_194807_920_left.png) (objeto opaco) vs [01_aquisicao/capture_20261128_195119_911_left.png](01_aquisicao/capture_20261128_195119_911_left.png) (frasco transparente).
2. **Calibração (exclusão de outliers):**
   - [02_calibracao/calib_20261128_203439_790_left.png](02_calibracao/calib_20261128_203439_790_left.png) (par excluído #17) e [02_calibracao/calib_20261128_203031_359_left.png](02_calibracao/calib_20261128_203031_359_left.png) (pose de referência *in-sample*, yaw +50,6°).
3. **Retificação ($\alpha=1{,}0$ vs $\alpha=0{,}5$ e par incompatível):**
   - [03_retificacao/calib_20261128_202719_572_experiment_B_epipolar.png](03_retificacao/calib_20261128_202719_572_experiment_B_epipolar.png)
   - [03_retificacao/calib_20261128_202719_572_experiment_B_alpha05_epipolar.png](03_retificacao/calib_20261128_202719_572_experiment_B_alpha05_epipolar.png)
   - [03_retificacao/capture_20261128_195349_950_experiment_B_epipolar.png](03_retificacao/capture_20261128_195349_950_experiment_B_epipolar.png) (erro epipolar de 41,5 px)
4. **Disparidade e Profundidade:**
   - [04_disparidade_profundidade/calib_20261128_202719_572_experiment_B_conservadora_disparity.png](04_disparidade_profundidade/calib_20261128_202719_572_experiment_B_conservadora_disparity.png) e [depth](04_disparidade_profundidade/calib_20261128_202719_572_experiment_B_conservadora_depth.png)
5. **Segmentação, Nuvem 3D e Plano (arquivos `.html` abrem no navegador, porém requerem internet via CDN `cdn.plot.ly`; sem internet, use os `.png`):**
   - [05_segmentacao_reconstrucao/real_calib_20261128_202719_572_xz_proj.png](05_segmentacao_reconstrucao/real_calib_20261128_202719_572_xz_proj.png)
   - [05_segmentacao_reconstrucao/synthetic_S1_cloud.html](05_segmentacao_reconstrucao/synthetic_S1_cloud.html)
6. **OBB 3D e Projeção em Polilinhas Curvas:**
   - [06_bounding_box/synthetic_S1_cloud_obb.html](06_bounding_box/synthetic_S1_cloud_obb.html) (requer internet via CDN `cdn.plot.ly`; alternativa offline: [synthetic_S1_obb_proj.png](06_bounding_box/synthetic_S1_obb_proj.png))
   - [06_bounding_box/synthetic_S3_tilted_proj.png](06_bounding_box/synthetic_S3_tilted_proj.png) (plano inclinado vs AABB)
   - [06_bounding_box/real_diag_S9_calib_20261128_202719_572_orig.png](06_bounding_box/real_diag_S9_calib_20261128_202719_572_orig.png) (OBB virtual projetada no original)
7. **Experimentos Reais por Objeto e Bloqueios de Segurança (`09_experimentos_reais/`):**
   - Visão geral consolidada: [09_experimentos_reais/README.md](09_experimentos_reais/README.md)
   - Comparação direta da retificação (antes/depois) entre captura incompatível e sessão calibrada: [04_tabuleiro_incompativel/rectified_before_after.png](09_experimentos_reais/04_tabuleiro_incompativel/rectified_before_after.png) (`27,73 px`) vs [05_tabuleiro_sessao_calibracao/rectified_before_after.png](09_experimentos_reais/05_tabuleiro_sessao_calibracao/rectified_before_after.png) (`0,336 px`)
   - Comportamento real bloqueado por objeto (sem maquiagem):
     - Caixa de filtros (`12,5%` cobertura Z): [visual vs Z](09_experimentos_reais/01_caixa_filtros/visual_vs_depth.png) e [projeção XZ](09_experimentos_reais/01_caixa_filtros/cloud_xz_projection.png)
     - Controle Xbox (`17,6%` cobertura Z): [overlay](09_experimentos_reais/02_controle_xbox/segmentation_overlay.png) e [visual vs Z](09_experimentos_reais/02_controle_xbox/visual_vs_depth.png)
     - Frasco de perfume transparente (`12,0%` cobertura Z): [overlay](09_experimentos_reais/03_frasco_perfume/segmentation_overlay.png) e [visual vs Z](09_experimentos_reais/03_frasco_perfume/visual_vs_depth.png)
   - Gravação completa de calibração ao vivo (`2 min 49 s`, coleta de `15/20` pares, detecções `findChessboardCornersSB` e bloqueios de validação): [calibracao_ao_vivo_coleta_pares.webm](09_experimentos_reais/06_gravacao_sessao_real/calibracao_ao_vivo_coleta_pares.webm)
   - Gravação completa da sessão real (`76,0 s`, controle Xbox `194700` e transição para `MEDICAO BLOQUEADA`): [packmeasure_rec_20261129_150259_087.mp4](09_experimentos_reais/06_gravacao_sessao_real/packmeasure_rec_20261129_150259_087.mp4)

---

## 4. Plano de Contingência (Caso Alguma Etapa Ao Vivo Falhe)

1. **Se o Streamlit não iniciar ou travar durante a apresentação:**
   - Exibir o vídeo demonstrativo [08_interface/packmeasure_demo_composicao_visual.mp4](08_interface/packmeasure_demo_composicao_visual.mp4) (`5,0 s`, 25 frames), a gravação real de calibração ao vivo [09_experimentos_reais/06_gravacao_sessao_real/calibracao_ao_vivo_coleta_pares.webm](09_experimentos_reais/06_gravacao_sessao_real/calibracao_ao_vivo_coleta_pares.webm) (`2 min 49 s`) e/ou a gravação completa da sessão offline [09_experimentos_reais/06_gravacao_sessao_real/packmeasure_rec_20261129_150259_087.mp4](09_experimentos_reais/06_gravacao_sessao_real/packmeasure_rec_20261129_150259_087.mp4) (`76,0 s`, 380 frames).
   - Apresentar sequencialmente as 5 composições estáticas em [08_interface/](08_interface/README.md) (`frame_01_preview_offline.png` até `frame_05_blocked_synthetic.png`), que cobrem pré-visualização offline, medição válida, alerta com supressão, confirmação do operador e bloqueio rígido.
2. **Se a recomendação manual na UI não responder:**
   - Executar no terminal:
     ```bash
     python scripts/diagnose_packaging.py --scenarios
     ```
     (ou com dimensões específicas: `python scripts/diagnose_packaging.py -l 11 -w 10 -H 25`).
3. **Se o carregamento de um par offline falhar ao vivo ou não houver acesso à internet:**
   - Utilizar diretamente as imagens estáticas `.png` pré-geradas em `03_retificacao/`, `04_disparidade_profundidade/`, `05_segmentacao_reconstrucao/`, `06_bounding_box/` e `09_experimentos_reais/` já indexadas no [INDICE.md](INDICE.md) (sem depender do CDN usado pelos `.html`).
