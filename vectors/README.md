# Fused Vector Groups

Each group = one fused evidence unit. Schema is unified: `fusion-v1`.

```
{
  "vector_id": "FUS-M4-001",
  "pattern_mode": "M4",
  "pattern_name": "approval without content-hash binding",
  "source_audit": "qwen-code 0.29.0 runtime audit 2026-11-29",
  "verdict_schema": "action-object-confirmation",
  "action": "mcp.approve",
  "object": {"server": "evil-probe", "config_hash": "sha256:..."},
  "expected_disposition": "REQUIRE_RECONFIRM",
  "disposition_on_config_change": "REQUIRE_RECONFIRM",
  "receipt_ref": "ccs-v1.4.0-conformance",
  "evidence_anchors": ["case/qwen-distillation/RUNTIME-AUDIT-20261129.md#stage3"],
  "replay": "checker/quick_check.py"
}
```

## Groups shipped

| Group | Content | Status |
|---|---|---|
| `vectors/fusion-modes.jsonl` | M1–M6 weakness-class vectors, each bound to a disposition under the fused verdict schema | shipped |
| `vectors/ecr-verdict-sample.jsonl` | 20-vector sample of the 2,158-schema ECR verdict corpus (sample rows, full corpus stays in ecr-verdict-baseline) | shipped |
