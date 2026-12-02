# 01 — Aquisição Estéreo

Esta pasta reúne as evidências e especificações da etapa de aquisição estéreo do PackMeasure, correspondente à Issue #1 (`src/capture.py`).

## Arquivos Disponíveis

### Cópias nesta pasta
- [capture_20261128_194807_920_left.png](capture_20261128_194807_920_left.png) e [capture_20261128_194807_920_right.png](capture_20261128_194807_920_right.png) — par estéreo de objeto opaco curvo (controle).
- [capture_20261128_195119_911_left.png](capture_20261128_195119_911_left.png) — imagem esquerda de objeto transparente/reflexivo (frasco de vidro), evidenciando caso desafiador de textura e reflexão especular.

### Pares versionados diretamente no diretório operacional (`data/`)
- Caixa de filtros de café (par antigo de objeto): [esquerda](../../../data/captures/capture_20261128_195053_261_left.png) | [direita](../../../data/captures/capture_20261128_195053_261_right.png)
- Tabuleiro na sessão antiga de capturas: [esquerda](../../../data/captures/capture_20261128_195349_950_left.png) | [direita](../../../data/captures/capture_20261128_195349_950_right.png)
- Tabuleiro representativo da sessão de calibração (consistente com Experimento B): [esquerda](../../../data/calibration/pairs/calib_20261128_202719_572_left.png) | [direita](../../../data/calibration/pairs/calib_20261128_202719_572_right.png)

## Identificação das Câmeras e Configuração Utilizada

| Parâmetro | Valor / Especificação |
| :--- | :--- |
| **Câmera Esquerda (Referência)** | Smartphone (`dev:0` na sessão de testes), captura via `cv2.VideoCapture` |
| **Câmera Direita (Auxiliar)** | Webcam USB (`dev:2` na sessão de testes), captura via `cv2.VideoCapture` |
| **Backend padrão (Linux)** | `cv2.CAP_V4L2` (com fallback automático para `cv2.CAP_ANY`) |
| **Resolução efetiva** | `1280 × 720` px (HD, 3 canais BGR `uint8`) |
| **FPS configurado** | `30` fps |
| **Tamanho do buffer** | `CAP_PROP_BUFFERSIZE = 1` |
| **Sincronização** | Chamada sequencial `grab()` nas duas câmeras (`grab_synced()`) seguida de `retrieve()`, com opção `flush_buffer=True` antes da captura estática |

## Limitações de Sincronização e Posicionamento

1. **Sincronização por software:** O rig provisório utiliza dois dispositivos independentes sem trigger de hardware (*genlock*). Embora `grab_synced()` reduza o intervalo entre disparos para a ordem de milissegundos em cenas estáticas, qualquer movimento do objeto ou do operador durante a exposição gera dessincronização e desfoque (como observado no par excluído #18).
2. **Heterogeneidade óptica:** Smartphone e webcam USB possuem sensores, distâncias focais ($f_x \approx 1027\text{ px}$ na esquerda vs $930\text{ px}$ na direita) e perfis de distorção distintos ($k_1 \approx 0{,}013$ vs $0{,}179$ no Experimento B).
3. **Deslocamento físico entre sessões (incompatibilidade geométrica):** Os pares em `data/captures/` (`capture_20261128_194700..195349`) foram capturados às 19h47–19h53, **antes** do reposicionamento utilizado na sessão de calibração (`20h27–20h36`). Auditoria registrada em `data/diagnostics/issue3/summary.json` detectou deslocamento mediano de fundo de `80,93 px` em $x$ e `14,77 px` em $y$ na câmera esquerda e erro epipolar de `41,46 px` ao aplicar a calibração B ao par `capture_20261128_195349_950`. Portanto, esses pares antigos servem apenas como evidência diagnóstica de incompatibilidade geométrica.

## Evidências Indisponíveis

- **Fotografias da bancada física:** Não existem fotografias externas da bancada ou da fixação mecânica das câmeras no workspace.
