# BG Swap — Test Strategy

**Owner:** @qa (Quinn)
**Created:** 2026-04-13
**Status:** DRAFT — aguarda @architect definir arquitetura do pipeline antes de implementação

## Objetivo

Quebrar o ciclo whack-a-mole de bugs regredindo. Toda mudança no `bg-swap/engine.py` DEVE passar 100% dos cases blocking do `manifest.yaml` antes de ser deployada pro HF Space.

## Contexto — por que existe este set

Histórico de bugs (5 categorias, ~4 ciclos de regressão em 4 semanas):

1. **Gap da pulseira** (u2net era) → tentativa de fix quebrou sapatos brancos
2. **Sola branca virando cinza** ("inutilizável" em produção) — feedback `bgswap-never-break-core`
3. **Bleed de cor em sapato claro** (drift 10.7 unidades)
4. **Halo do novo fundo na plataforma madeira** (sandália preta)
5. **Hole filling falhando no thong + ankle strap** (bug ATIVO, 2026-04-13)

Cada fix anterior foi validado contra 1 imagem por vez. Resultado: cada correção regrediu outra coisa.
Este golden set valida contra **todas** as classes simultaneamente.

## Métricas

As métricas são **funcionais, não pixel-perfect** — não temos expected_output de referência, então medimos comportamento esperado por região.

### M1 — Shoe Body Preservation (SBP)

**Pergunta:** os pixels sólidos do sapato ficaram 100% intactos?

**Como medir:**
1. Segmenta input com BiRefNet → mask alpha ≥ 0.9 define "miolo sólido"
2. Erode essa mask 5px pra remover boundary
3. Compara pixel-por-pixel input vs output **apenas dentro do miolo erodido**
4. Conta pixels com Δ RGB (L1) ≤ 2

**Fórmula:** `SBP = pixels_preserved / pixels_eroded_mask`

**Threshold default:** ≥ 99.0% (cases CRITICAL: ≥ 99.5%)

**Motivação:** "O sapato não pode mexer nem um pouco" (user, 2026-04-13).

### M2 — Background Coverage (BGC)

**Pergunta:** o fundo original foi 100% substituído pelo target (incluindo holes)?

**Como medir:**
1. Mask background do input = pixels com cor ≈ corner_color ± 15 (heurística)
2. Contar pixels no output **dentro dessa mask** que estão perto de `target_color * shadow_ratio(±5%)`
3. Incluir holes enclosed via flood fill a partir das bordas da imagem (GARANTE que área thong / ankle strap interior conta)

**Fórmula:** `BGC = pixels_matching_target / pixels_bg_mask`

**Threshold default:** ≥ 95.0% (cases hole_filling CRITICAL: ≥ 95%)

**Motivação:** o bug #5 (hole filling) é exatamente o gap que BGC pega e SBP ignora.

### M3 — Boundary Cleanness (BCleM)

**Pergunta:** há halos do novo fundo invadindo o sapato (ou vice-versa)?

**Como medir:**
1. Erode mask + dilate → pega "banda" de 3-5px ao redor da borda
2. Nessa banda, calcula variância de cor e presença de "tones out of place"
3. Halo = pixel com cor ∉ {shoe colors ∪ target shadow} e ∈ banda

**Fórmula:** `BCleM = 1 - (halo_pixels / band_pixels)`

**Threshold default:** ≥ 99.9% (halo_pixels < 0.1% da banda)

**Motivação:** bug #4 (plataforma madeira) era exatamente halo de 1-2px não detectado visualmente mas presente.

### M4 — Thin Structure Preservation (TSP)

**Pergunta:** tiras finas continuam presentes no output?

**Como medir:**
1. Input → BiRefNet mask → morphological skeletonize
2. Output → BiRefNet mask → skeletonize
3. Compara comprimento total dos skeletons
4. Diff > 15% = estruturas finas foram destruídas

**Fórmula:** `TSP = skeleton_length(output) / skeleton_length(input)`

**Threshold default:** ≥ 0.85 (perda ≤ 15%)

**Motivação:** bug #1 original (gap + tiras destruídas pelo erode=10 antigo).

### M5 — File Size (FS)

**Pergunta:** output ≤ 2480 KB?

**Como medir:** `len(compressed_bytes) / 1024 ≤ 2480`

**Threshold:** ≤ 2480 KB sempre (feedback `bg-swap-output-size`).

## Gate Logic

```yaml
gate_verdict: PASS se todos verdadeiros:
  - 100% dos cases CRITICAL blocking=true passam 100% das métricas aplicáveis
  - 0 regressão quantificada vs baseline histórico (M1 drift ≤ 1 unidade)
  - File size ≤ 2480 KB em TODOS os outputs

gate_verdict: CONCERNS se:
  - Todos CRITICAL blocking passam
  - MAS algum case MEDIUM/HIGH non-blocking falha
  - Engenheiro documenta waiver com rationale

gate_verdict: FAIL se:
  - Qualquer case blocking=true falha qualquer métrica
  - OU regressão detectada vs baseline histórico
  - Deploy BLOQUEADO
```

## Como rodar (futuro — ainda não implementado)

```bash
# Dentro do bg-swap repo
cd bg-swap
source venv/bin/activate
pytest tests/golden-set/ -v
# Gera: tests/golden-set/results/{case-id}/report.yaml + visual diff maps
```

## Infra necessária (handoff pra @architect + @dev)

- [ ] Script `run_case.py` que roda engine.process_image + mede M1-M5
- [ ] Helper `roi_tools.py` pra converter `roi_hint` em bbox (ou skip se semantic)
- [ ] Resultado em `tests/golden-set/results/{timestamp}/` com report.yaml + diff maps
- [ ] Baseline em `tests/golden-set/baselines/` com output histórico "golden" de cada case rodado pelo pipeline atual (frozen snapshot pra regression)
- [ ] Decisão de @architect: rodar no CI do bg-swap? Local? Docker?

## Requisitos não-funcionais

- **Runtime por case:** ≤ 30s (BiRefNet CPU ~15s + métricas)
- **Runtime total:** ≤ 5 min pro set completo
- **Determinismo:** output byte-idêntico entre runs (seed fixa se houver randomness)
- **Sem GPU:** HF Space free não tem GPU, test precisa rodar em CPU

## Não-escopo

- CI integration (depois)
- Perf regression (cobertura manual por enquanto)
- Multi-target-color (só `#E3DFDC` por enquanto — adicionar quando app suportar mais cores)
