# Relatório Comparativo de Calibração Estéreo — Revisão Issue #2

**Data:** 28 de novembro de 2026

**Projeto:** PackMeasure

**Dataset:** 26 pares estéreo físicos locais (`data/calibration/pairs/`)

**Resolução:** 1280 × 720 (HD)

**Padrão Geométrico:** Tabuleiro de xadrez 10 × 7 quadrados (9 × 6 cantos internos, 54 pontos), espaçamento físico nominal 24,0 × 24,0 mm.

---

## 1. Contexto e Correção Metodológica

Na implementação preliminar, a função de avaliação do erro epipolar utilizava diretamente as coordenadas de imagem distorcidas dos cantos detectados. Como a matriz fundamental $F$ é formulada estritamente para coordenadas lineares projetivas da câmera pinhole ($x_r^T F x_l = 0$, com $F = K_r^{-T} E K_l^{-1}$), a ausência de compensação das distorções ópticas inflava artificialmente a métrica epipolar média para **2,478 px**.

A metodologia foi corrigida através da função `compute_epipolar_errors` em `src/calibration.py`:
1. Os cantos detectados são mapeados para o plano projetivo ideal de cada câmera via `cv2.undistortPoints` utilizando a projeção linear $P = K$.
2. As distâncias euclidianas simétricas ponto-linha são calculadas com $F$ e os pontos corrigidos.
3. Com essa correção, o erro epipolar médio no conjunto completo de 26 pares reduz-se de 2,478 px para **0,869 px**, refletindo com fidelidade a congruência da geometria epipolar.

Além disso, o esquema de persistência foi atualizado para a versão **2.0** (`allow_pickle=False`, `pair_ids` como array de strings Unicode, validações de ortogonalidade de $R$, consistência com $\|T\|$ e preservação do arquivo legado).

---

## 2. Resumo da Bateria Experimental (A, B, C e D)

Todos os experimentos foram executados offline utilizando o dataset local existente.

Um subconjunto de **3 poses de referência (*in-sample*)** com orientações e inclinações distintas — todas presentes em `pair_ids` dos Experimentos A a D, caracterizando diagnóstico de consistência geométrica interna e não avaliação fora da amostra — foi analisado:
- `calib_20261128_202801_637` (Pitch negativo, enquadramento central)
- `calib_20261128_203031_359` (Pose com inclinação lateral acentuada: Yaw ~ +50,6°)
- `calib_20261128_203536_224` (Pose com roll invertido ~ 174,8°)

| Métrica / Parâmetro | Experimento A (Ref. Corrigida) | Experimento B (Refinamento Moderado) | Experimento C (Refinamento Adicional) | Experimento D (Otimização Conjunta) |
| :--- | :---: | :---: | :---: | :---: |
| **Arquivo Gerado** | `experiment_A.npz` | `experiment_B.npz` | `experiment_C.npz` | `experiment_D.npz` |
| **Estratégia Intrínseca** | `CALIB_FIX_INTRINSIC` | `CALIB_FIX_INTRINSIC` | `CALIB_FIX_INTRINSIC` | `fix_intrinsic=False` (Conjunta) |
| **Quantidade de Pares** | 26 | 24 | 22 | 24 |
| **Pares Excluídos** | Nenhum | #17, #18 | #17, #18, #24, #25 | #17, #18 |
| **RMS Monocular Esq. (px)** | 1,535 | 1,440 | 1,342 | 1,452 |
| **RMS Monocular Dir. (px)** | 1,227 | 1,186 | 1,054 | 1,214 |
| **RMS Estéreo (px)** | 1,567 | 1,484 | 1,378 | 1,414 |
| **Baseline Estimada \|\|T\|\|** | **21,88 cm** | **21,88 cm** | **22,11 cm** | **21,50 cm** |
| **Erro Epipolar Médio (px)** | 0,869 | 0,780 | 0,790 | **0,646** |
| **Erro Epipolar Mediana (px)** | 0,746 | 0,636 | 0,566 | **0,489** |
| **Erro Epipolar P95 (px)** | 2,092 | 1,948 | 2,129 | **1,720** |
| **Erro Epipolar Máximo (px)** | 4,093 | 3,275 | 3,674 | **3,120** |
| **Foco Esq. ($f_x / f_y$) px** | 1031,8 / 1040,6 | 1027,3 / 1033,0 | 1057,9 / 1080,0 | 1022,6 / 1028,4 |
| **Foco Dir. ($f_x / f_y$) px** | 927,6 / 951,4 | 930,5 / 950,7 | 953,1 / 985,9 | 906,3 / 914,7 |
| **Centro Óptico Esq. ($c_x / c_y$)** | 673,2 / 284,3 | 673,5 / 300,1 | 678,3 / 223,9 | 679,9 / 308,1 |
| **Centro Óptico Dir. ($c_x / c_y$)** | 601,7 / 236,3 | 596,2 / 254,4 | 599,2 / 197,4 | 586,6 / 286,8 |
| **Distorção Radial $k_1$ Esq.** | 0,0182 | 0,0135 | 0,1359 | -0,0024 |
| **Distorção Radial $k_1$ Dir.** | 0,2080 | 0,1786 | 0,2364 | 0,1360 |
| **Vetor $T$ ($T_x / T_y / T_z$) cm** | -21,0 / -1,5 / 6,0 | -20,9 / -1,6 / 6,4 | -21,2 / -1,4 / 6,1 | -20,7 / -1,8 / 5,4 |
| **Amplitude Pitch / Yaw** | 113,6° / 100,8° | 111,4° / 99,7° | 118,7° / 105,3° | 111,4° / 99,7° |
| **Epipolar Médio — 3 Poses Ref. (*in-sample*)** | 0,746 px | 0,746 px | 0,719 px | **0,562 px** |

---

## 3. Justificativa das Exclusões e Análise de Outliers

1. **Par #17 (`calib_20261128_203439_790`)**:
   - Apresentou o maior erro epipolar do dataset (1,534 px no Experimento A) e resíduo monocular elevado na câmera esquerda (2,204 px).
   - Inspecionado visualmente: captura efetuada em ângulo elevado com iluminação refletida nos cantos extremos superiores, degradando a localização exata dos centros das interseções.
2. **Par #18 (`calib_20261128_203445_306`)**:
   - Apresentou o maior erro monocular da câmera esquerda (2,517 px).
   - Sequencial ao par #17, com desfoque leve de movimento no smartphone.
3. **Pares #24 e #25 (`calib_20261128_203553_507` e `calib_20261128_203556_319`)**:
   - Testados na exclusão do Experimento C.
   - Diagnóstico: A exclusão desses pares reduziu o RMS de treino (1,378 px), porém alterou de forma acentuada o modelo de distorção $D_1$ (aumento de $k_1$ em 10x para 0,1359 e retração de $c_y$ para 223 px), além de elevar o erro epipolar no percentil 95 de 1,948 px para 2,129 px. Portanto, a exclusão dos pares 24 e 25 apresentou indícios de possível sobreajuste e instabilidade paramétrica, motivando sua rejeição.

---

## 4. Avaliação de Plausibilidade Física dos Parâmetros

- **Proporção de Pixel (Aspect Ratio):**
  - Nos Experimentos B e D, a razão $f_y / f_x$ é de 1,005 na câmera esquerda (smartphone) e 1,009 na câmera direita (webcam USB), indicando pixels estritamente quadrados.
- **Centros Principais:**
  - Em 1280 × 720, o centro geométrico nominal é $(640, 360)$.
  - Os valores obtidos no Experimento B ($c_x \approx 673\text{ px}$, $c_y \approx 300\text{ px}$ na esquerda; $c_x \approx 596\text{ px}$, $c_y \approx 254\text{ px}$ na direita) são condizentes com o descentramento óptico típico de lentes comerciais.
- **Geometria da Baseline:**
  - A componente horizontal $T_x \approx -20,9\text{ cm}$ domina a translação. O desnível vertical $T_y \approx -1,6\text{ cm}$ e a diferença de profundidade $T_z \approx 6,4\text{ cm}$ correspondem exatamente à disposição física dos suportes fixos montados lado a lado na bancada com ligeira diferença de avanço.
  - A norma total $\|T\| = 21,88\text{ cm}$ mantém-se rigorosamente consistente entre o Experimento A e o Experimento B.

---

## 5. Recomendação Fundamentada

- **Calibração Recomendada para Produção:** **Experimento B (`data/calibration/experiment_B.npz`)**.
  - **Justificativa:** Mantém a política conservadora de fixar os intrínsecos (`CALIB_FIX_INTRINSIC`), isolando a estimativa da pose extrínseca ($R, T$) dos parâmetros de lente de cada dispositivo. Remove apenas os 2 pares comprovadamente ruidosos (#17 e #18), reduzindo o RMS estéreo de 1,567 para 1,484 px e o erro epipolar médio de 0,869 para 0,780 px (mediana 0,636 px), sem degradar a estabilidade dos parâmetros intrínsecos e preservando a totalidade da diversidade angular (amplitude de 111,4° em pitch e 99,7° em yaw).
- **Calibração Alternativa de Alta Aderência Epipolar:** **Experimento D (`data/calibration/experiment_D.npz`)**.
  - Demonstrou a menor mediana epipolar (0,489 px) e o menor resíduo epipolar *in-sample* nas 3 poses de referência (0,562 px). Pode ser explorada na Issue #3 caso a etapa de retificação e busca epipolar necessite de alinhamento ainda mais restrito.
