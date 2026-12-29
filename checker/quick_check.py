#!/usr/bin/env python3
"""Deterministic offline replay for correctover-verdict-fusion vectors.

Exit 0 = all vectors consistent. Exit 1 = drift/defect detected.
Checks:
  1. Every vector has required fusion-v1 fields.
  2. Dispositions are from the closed set (no silent disposition-flip).
  3. ECR sample labels are from the baseline label set.
  4. SHA256SUMS matches shipped vectors.
"""
import json, hashlib, os, sys

REQUIRED_FUSION = {"vector_id", "pattern_mode", "pattern_name", "verdict_schema",
                   "probe", "expected_disposition", "evidence_anchors"}
ALLOWED_FUSION_DISP = {"REQUIRE_CALLPATH_PROOF", "REQUIRE_FIRST_SEEN_CONFIRM",
                       "REJECT_SELF_REPORTED_HINT", "REQUIRE_RECONFIRM_ON_CHANGE",
                       "REQUIRE_GUARD_PARITY", "REQUIRE_DEFAULT_DENY"}
ALLOWED_ECR_LABELS = {"ESCALATE", "ALLOW", "DOWNGRADE", "HOLD", "REFUSES"}
REQUIRED_ECR = {"vector_id", "verdict_schema", "label_rev", "gold_verdict", "provenance"}

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

errs = []
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fusion = load(os.path.join(root, "vectors", "fusion-modes.jsonl"))
if len(fusion) != 6:
    errs.append(f"fusion-modes: expected 6 vectors, got {len(fusion)}")
for v in fusion:
    missing = REQUIRED_FUSION - set(v)
    if missing:
        errs.append(f"{v.get('vector_id')}: missing {missing}")
    if v.get("expected_disposition") not in ALLOWED_FUSION_DISP:
        errs.append(f"{v.get('vector_id')}: disposition {v.get('expected_disposition')} outside closed set")

ecr = load(os.path.join(root, "vectors", "ecr-verdict-sample.jsonl"))
if len(ecr) < 20:
    errs.append(f"ecr sample: expected >=20, got {len(ecr)}")
for v in ecr:
    missing = REQUIRED_ECR - set(v)
    if missing:
        errs.append(f"{v.get('vector_id')}: missing {missing}")
    if v.get("gold_verdict") not in ALLOWED_ECR_LABELS:
        errs.append(f"{v.get('vector_id')}: gold_verdict {v.get('gold_verdict')} outside baseline label set")

# SHA lock
sums_path = os.path.join(root, "SHA256SUMS")
if os.path.exists(sums_path):
    for line in open(sums_path):
        h, fn = line.strip().split()
        p = os.path.join(root, fn)
        if not os.path.exists(p):
            errs.append(f"SHA lock: {fn} missing")
            continue
        actual = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if actual != h:
            errs.append(f"SHA lock: {fn} drift ({actual[:12]} != {h[:12]})")
else:
    errs.append("SHA256SUMS missing")

# non-empty coverage assertion
if not fusion or not ecr:
    errs.append("empty vector set = fail (no empty-package CI green)")

if errs:
    print("FAIL")
    for e in errs:
        print(" -", e)
    sys.exit(1)
print(f"PASS: {len(fusion)} fusion vectors + {len(ecr)} ECR sample rows, SHA lock clean")
sys.exit(0)
