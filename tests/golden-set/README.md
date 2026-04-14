# BG Swap — Golden Set

Set de regressão visual pra `bg-swap/engine.py`.

## Por quê

4 ciclos de fix→regressão em 4 semanas. Cada correção quebrava um caso anterior.
Causa raiz: não existia suite de testes; tudo era validado na base do "parece OK".
Este set resolve isso.

## Conteúdo

- `manifest.yaml` — registro de todos os 10 cases + coverage matrix
- `test-strategy.md` — métricas (M1–M5), thresholds, gate logic
- `cases/` — 10 pastas, cada uma com:
  - `input.jpg` (quando disponível)
  - `bugged-output.{jpg,png,jpeg}` (referência visual do bug)

## Status atual (2026-04-13)

| Componente | Estado |
|------------|--------|
| Imagens | ✅ 15 arquivos coletados |
| Manifest | ✅ 10 cases especificados |
| Test strategy | ✅ M1–M5 definidas |
| Gate template | ✅ docs/qa/gates/bg-swap-golden-set-v1.yaml |
| Runner (pytest) | ⛔ aguarda @architect + @dev |
| ROIs pixel-exact | ⛔ só semânticas por enquanto |
| Inputs faltando | ⚠️ 3 cases (01, 02, 04) sem input original |

## Próximos passos

1. **@architect (Aria)** — desenhar arquitetura do pipeline que passa 100% deste set
   - Opções candidatas: hole filling via flood-fill; trocar birefnet-lite→full; pós-processamento morfológico
2. **@dev (Dex)** — implementar o runner pytest + tradução das ROIs
3. **@qa (Quinn)** — reexecuta gate `bg-swap-golden-set-v1` e emite verdict

## Fonte original das imagens

Downloads do user (`~/Downloads/`):
- `WhatsApp Image 2026-04-13 at 16.41.15.jpeg` → case 01
- `WhatsApp Image 2026-04-13 at 13.42.41.jpeg` → case 02
- `IMG_9956-2-2.jpg` → case 03
- `WhatsApp Image 2026-04-07 at 10.47.30.jpeg` → case 04
- `IMG_0079-2-2 (2).jpg` → case 05
- `IMG_0081-2-2 (1).jpg` + `bg-swap-IMG_0081-2-2 (1).jpg` → case 06
- `IMG_0082-2-2 (3).jpg` + `bg-swap-IMG_0082-2-2 (3) (1).jpg` → case 07
- `IMG_0113-2-2.jpg` + `bg-swap-IMG_0113-2-2.jpg` → case 08
- `IMG_1555-2-2.jpg` + `bg-swap-IMG_1555-2-2.png` → case 09
- `IMG_1578-2-2.jpg` + `bg-swap-IMG_1578-2-2.png` → case 10
