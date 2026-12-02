# 07 — Catálogo e Recomendação de Embalagens

Esta pasta consolida o catálogo oficial de referência dos Correios utilizado no PackMeasure e os exemplos operacionais de recomendação, rotação ortogonal, margem de segurança, incompatibilidade e supressão por qualidade insuficiente (Issue #6, `src/packaging.py`).

- **Catálogo JSON utilizado pela aplicação:** [embalagens_correios.json](../../../data/catalog/embalagens_correios.json)
- **Script de validação interativa e cenários:** [diagnose_packaging.py](../../../scripts/diagnose_packaging.py)

## Catálogo Utilizado (Versão `1.1`, consulta em `2026-11-27`)

Fonte: Simulador oficial de Preços e Prazos dos Correios (`https://www2.correios.com.br/sistemas/precosPrazos/`).
Espaço interno útil estimado com a hipótese padrão de espessura de parede de **0,4 cm por face** (`-0,8 cm` por eixo).

| ID | Modelo | Dimensões Externas (cm) | Volume Externo | Espaço Interno Estimado (cm) | Volume Útil Estimado | Preço Ref. (BRL) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `caixa_p` | Caixa de Encomenda Pequena (P) | 24,0 × 16,0 × 8,0 | 3,07 L | 23,2 × 15,2 × 7,2 | 2,54 L (2 539,0 cm³) | R$ 7,40 |
| `caixa_m` | Caixa de Encomenda Média (M) | 30,0 × 22,0 × 13,0 | 8,58 L | 29,2 × 21,2 × 12,2 | 7,55 L (7 552,3 cm³) | R$ 8,30 |
| `caixa_g` | Caixa de Encomenda Grande (G) | 36,0 × 28,0 × 28,0 | 28,22 L | 35,2 × 27,2 × 27,2 | 26,04 L (26 042,4 cm³) | R$ 15,35 |
| `caixa_gg` | Caixa de Encomenda Extra Grande (GG) | 52,0 × 40,0 × 32,0 | 66,56 L | 51,2 × 39,2 × 31,2 | 62,62 L (62 619,6 cm³) | R$ 21,60 |

## Parâmetros e Regras de Decisão

- **Margem de segurança (`margin_per_face`):** `0,5 cm` por face (`+1,0 cm` por eixo nas dimensões necessárias).
- **Orientação:** São avaliadas todas as `6` permutações ortogonais $(C, L, A)$ do objeto dentro da embalagem.
- **Critério de seleção:** Dentre as embalagens compatíveis, é escolhida como `RECOMMENDED` a de **menor volume interno útil** (desempate por menor preço e menor volume externo).
- **Limiar heurístico de ocupação (`min_occupancy_threshold`):** `20,0%` (heurística interna do projeto, **não** regra dos Correios). A menor embalagem compatível é sempre `RECOMMENDED` mesmo com ocupação < 20% (ex.: objeto muito pequeno na Caixa P); as demais compatíveis recebem `ALTERNATIVE` (ocupação ≥ 20%) ou `NOT_RECOMMENDED` (ocupação < 20%).

## Exemplos de Recomendação, Rotação, Margem e Incompatibilidade

*(Executados via `src/packaging.py` / `scripts/diagnose_packaging.py --scenarios` e integração `S8` em [summary_bounding_box.json](../06_bounding_box/summary_bounding_box.json))*

| Caso | Dimensões Objeto (cm) | Com Margem (+1,0 cm/eixo) | Resultado Principal | Ocupação Útil / Folga / Observação |
| :--- | :---: | :---: | :--- | :--- |
| **Objeto Pequeno (`S8a`)** | 18,0 × 12,0 × 5,0 | 19,0 × 13,0 × 6,0 | `caixa_p` (`RECOMMENDED`, R$ 7,40) | Folga `C: 4,2 cm \| L: 2,2 cm \| A: 1,2 cm` |
| **Rotação Obrigatória (`S8b`)** | 11,0 × 10,0 × 25,0 | 12,0 × 11,0 × 26,0 | `caixa_m` (`RECOMMENDED`, R$ 8,30) | Só cabe rotacionado (`26,0 cm` no comprimento interno de `29,2 cm`; folgas `3,2 / 9,2 / 1,2 cm`) |
| **Limite Exato de Margem (`S8c`)** | 22,0 × 14,0 × 6,0 | 23,0 × 15,0 × 7,0 | `caixa_p` (`RECOMMENDED`, R$ 7,40) | Folga mínima uniforme de `0,2 cm` em todos os eixos (`23,2 / 15,2 / 7,2 cm`) |
| **Limite Exato sem Folga Extra** | 22,2 × 14,2 × 6,2 | 23,2 × 15,2 × 7,2 | `caixa_p` (`RECOMMENDED`, R$ 7,40) | Caso limítrofe exato do `diagnose_packaging.py` (folgas `0,0 cm`); ocupação 76,97% |
| **Acima do Limite (`S8d`)** | 55,0 × 42,0 × 35,0 | 56,0 × 43,0 × 36,0 | Sem embalagem (`INCOMPATIBLE`) | Excede a `caixa_gg` (`51,2 × 39,2 × 31,2 cm`) em todos os eixos |

## Bloqueio e Supressão por Qualidade Insuficiente

Quando a recomendação é acoplada ao pipeline 3D (`measure_object_from_reconstruction` em `src/measurement.py`), o sistema impõe travas rígidas:
1. **`ESTIMATED_REQUIRES_REVIEW` (ex.: `S4_after_filtering`, `S5_irregular_L_object`, `S6d_border_truncation`, `frame_03`):** A recomendação automática é **suprimida** (`recommendation_id=None`, `recommendation_context="requires_review_suppressed"`). Na interface Streamlit, o operador pode revisar os alertas e liberar a sugestão explicitamente (`confirm_operator_review_for_measurement`, evidenciado em `frame_04`), mantendo o aviso de não validação física.
2. **`BLOCKED` (ex.: `S7a`–`S7e`, ausência de plano de apoio, incompatibilidade geométrica conhecida, cobertura < 20%, `frame_05`):** O cálculo da OBB e qualquer recomendação de embalagem são **bloqueados** (`recommendation=None`), não existindo mecanismo de contorno pelo operador.
