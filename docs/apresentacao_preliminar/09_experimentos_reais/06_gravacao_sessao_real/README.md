# 06 — Gravação Completa da Sessão Real e Fundo de Referência

Esta pasta reúne a **gravação contínua completa** realizada na interface Streamlit do PackMeasure e o par estéreo de **fundo vazio** utilizado na segmentação por subtração de fundo dos experimentos reais `01` a `04`.

---

## Arquivos Disponíveis

| Arquivo | Descrição | Propriedades |
| :--- | :--- | :--- |
| [calibracao_ao_vivo_coleta_pares.webm](calibracao_ao_vivo_coleta_pares.webm) | Gravação de tela da coleta de pares ao vivo na página `Calibrar Câmeras` (`localhost:8501`) | `1920 × 1080`, VP9, `60,00 fps`, **`169,16 s` (`2 min 49 s`)**, `5,82 MiB` (`6 103 927 bytes`), **sem áudio** |
| [packmeasure_rec_20261129_150259_087.mp4](packmeasure_rec_20261129_150259_087.mp4) | Gravação contínua completa da sessão offline (viewports e HUD) | `1280 × 540`, `5,00 fps`, `380 frames`, **`76,0 s`**, `2,37 MB`, **sem áudio** |
| [background_folha_branca_194802_left.png](background_folha_branca_194802_left.png) | Fundo vazio com folha branca (câmera esquerda, `19:48:02`) | `1280 × 720`, mesma sessão de `194807`, `195053`, `195119`, `195349` |
| [background_folha_branca_194802_right.png](background_folha_branca_194802_right.png) | Fundo vazio com folha branca (câmera direita, `19:48:02`) | `1280 × 720` |

---

## Cronologia da Gravação de Calibração Ao Vivo (`calibracao_ao_vivo_coleta_pares.webm`)

Gravação de tela completa do navegador (`2 min 49 s`) mostrando a página **Calibrar Câmeras** em execução com as duas câmeras conectadas ao vivo (`Ao vivo (1280 x 720)`):
1. **`00:00 – 00:04` (Configuração e rolagem):** Barra lateral com `Câmera Esquerda: Conectada`, `Câmera Direita: Conectada`, `Calibração Estéreo: Indisponível`; padrão `10 × 7` (`9 × 6` cantos internos), quadrado `24,00 mm`, meta `20` pares e botão `Calibrar sistema estéreo` desabilitado.
2. **`00:05 – 00:13` (Teste de detecção e Par 1):** Clique em *Testar detecção (sem salvar)* confirma detecção nas duas câmeras; captura e validação do **Par 1** (`1 de 20 pares (5%)`).
3. **`00:15 – 00:24` (Par 2):** Reposicionamento manual do tabuleiro e captura do **Par 2** (`10%`).
4. **`00:26 – 00:45` (1ª falha real de detecção e recuperação):** Ao puxar o tabuleiro para a borda inferior (`00:33`), o sistema bloqueia o salvamento com o banner vermelho *"Padrão não validado: Câmera esquerda não detectou o padrão e câmera direita não detectou o padrão"* e expande automaticamente **Inspeção visual da última detecção** em vermelho. Após ajuste do tabuleiro, o **Par 3** (`15%`) é validado e os indicadores ficam verdes (`Padrão detectado (findChessboardCornersSB)`).
5. **`00:46 – 01:51` (Pares 4 a 11):** Variação sistemática de quadrantes e inclinações na mesa, avançando de `20%` a `55%` (`11 de 20 pares`).
6. **`01:52 – 02:18` (2ª falha real e recuperação):** Levantamento e reposicionamento inclinado próximo à borda (`02:02`) dispara novamente o bloqueio de validação; após planificação na mesa, o **Par 12** (`60%`) volta a ser validado.
7. **`02:19 – 02:48` (Pares 13 a 15 e encerramento):** Rotações adicionais atingindo **`15 de 20 pares (75%)`**; o botão `Calibrar sistema estéreo` permanece desabilitado até atingir a meta de `20` pares.

---

## Cronologia da Gravação Completa (`packmeasure_rec_20261129_150259_087.mp4`)

Inspeção quadro a quadro dos 76 segundos gravados:
1. **`00:00 – 01:05` (`CAPTURA DISPONIVEL`):** Exibição lado a lado dos viewports esquerdo e direito (`1280 × 720`) com o par real `capture_20261128_194700_866` (controle Xbox preto sobre folha branca) carregado em modo offline (`OFFLINE`), aguardando processamento do pipeline.
2. **`01:06 – 01:10` (`MEDICAO BLOQUEADA`):** Transição automática para estado de bloqueio na interface após execução sem máscara válida (`"Mascara visual do objeto esta vazia (0 px)"`), mantendo `C: -- cm | L: -- cm | A: -- cm` e suprimindo a recomendação (`"Embalagem: bloqueada / Recomendacao suprimida"`).
3. **`01:11 – 01:15` (`AGUARDANDO CAPTURA`):** Retorno ao estado de pré-visualização limpa (`"Preview ativo: nenhuma medicao associada"`).

> **Nota sobre gravações curtas locais:** Outros arquivos em `data/recordings/` (`0,20 s` / `5,00 s`) são saídas automatizadas do teste `diagnose_issue7.py` (já representado por `08_interface/packmeasure_demo_composicao_visual.mp4`). O arquivo aqui incluído (`20261129_150259_087.mp4`, `76,0 s`) é a única gravação contínua completa sobre captura real existente no workspace.

---

## Revisão de Privacidade e Evidências Físicas Indisponíveis

- **Privacidade:**
  - `packmeasure_rec_20261129_150259_087.mp4`: não possui trilha de áudio, não exibe rostos, mãos, documentos ou caminhos de sistema do usuário, mostrando exclusivamente os viewports das câmeras com o controle Xbox e o HUD do PackMeasure.
  - `calibracao_ao_vivo_coleta_pares.webm`: não possui trilha de áudio, rostos, documentos ou caminhos locais; exibe a aba do PackMeasure em `localhost:8501`, favoritos genéricos (`github`, `google-cloud`, `oracle`) e as mãos do operador movendo o tabuleiro durante a coleta (inclusão solicitada pelo usuário).
- **Fotografias da montagem física:** Após busca completa no repositório, arquivos `.zip` e histórico Git, confirma-se que **não existem fotografias externas da bancada física** (suporte, posicionamento das câmeras e cabos visto de fora) no workspace. As capturas `capture_20261128_205007_579` e `205009_660` existentes em `data/captures/` são medições de régua em frente às lentes com dedos do operador visíveis, omitidas por privacidade e por não retratarem o rig externo.
