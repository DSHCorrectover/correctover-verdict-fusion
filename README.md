# Correctover Verdict Fusion

**Fused verdict asset: Correctover semantic verdict schema × Qwen-code distillation strike-group pattern vectors.**

This repository is a **snapshot asset** for the post-open-model era: it fuses two independently
proven asset classes into one replayable, offline-checkable corpus.

## What is fused here

| Layer | Source | Provenance |
|---|---|---|
| **Verdict schema** | Correctover semantic judgment (action–object–confirmation triple) | 2,158-schema four-arm ablation: rules F1 0.5894, bag-of-words distillation 0.2587, semantic triple = only winner (`DSHCorrectover/ecr-verdict-baseline`) |
| **Weakness pattern vectors** | Strike-group modes M1–M6 distilled from a 223.7万行 Qwen-code runtime audit | `case/qwen-distillation/` internal archive; playbook modes each carry grep probes + gate commands |
| **Receipt & checker** | CCS 30-field strict / fail-closed receipts + independent checker | `DSHCorrectover/ccs-conformance-vectors` (third-party byte-level recomputed) |

## Honest boundaries

1. **No model weights are shipped.** "Distillation" here is **methodology distillation** (audited
   weakness classes, probe patterns, verdict semantics) — not weight-level model fusion. We ship
   the evidence, not a checkpoint.
2. The semantic verdict engine itself is **not open-source** (see
   [What is not here](#what-is-not-here)). What ships: labelled vectors, the deterministic
   quick-check, and the reproducible receipts.
3. All numbers quoted must carry scope: 2,158 MCP tool schemas, rev-labels, grouped splits.

## Layout

- `vectors/` — fused vector groups (see `vectors/README.md` for per-group semantics)
- `checker/quick_check.py` — deterministic offline replay over `vectors/`
- `ci/check.yml` — CI gate: checker must exit 0 and assert non-empty coverage

## What is not here

- The semantic classifier / model weights (commercial asset, G-Trusted Data Center)
- Qwen Code source or model files (Alibaba property; only our audit-derived metadata appears)

## Reproduce

```bash
python3 checker/quick_check.py vectors/
```

Exit 0 = all fused vectors consistent (schema fields present, hashes match, dispositions
non-contradictory).

## License

MIT (code). Vector data: CC0.
