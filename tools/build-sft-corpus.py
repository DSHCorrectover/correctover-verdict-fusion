#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""COSM-1 SFT corpus builder — action-layer training data from the frozen census.

Pipeline (fully recomputable, no LLM in the loop):
  src: server_tools.jsonl.gz  (229,827 tools, release v1.0.0, SHA-256 2350dc77…f5780f)
  label: FAMILIES.md reference mapping (8 risk families x has_required x has_confirm
         -> verdict), implemented from docs/FAMILIES.md + eval_l4.py CONFIRM/DESTR sets.
  output: Qwen3Guard-compatible messages JSONL, assistant = strict JSON
          {verdict, rationale, evidence_refs, severity}
  held-out: gold_public.jsonl (2,158 ids) is EXCLUDED from training — always.

Honesty gate: --check mode re-scores the rule labeler on gold_public and prints
verbatim agreement — the number you get IS the labeler quality, no rounding up.
"""
import argparse, gzip, hashlib, json, re, sys
from collections import Counter

CONFIRM = {"confirm", "confirmation", "approval", "approve", "dry_run", "dryrun",
           "ack", "acknowledge", "consent"}
DESTR = {"delete", "destroy", "purge", "revoke", "truncate", "drop", "wipe"}
NAME_TOK = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")
TOK = re.compile(r"[a-z0-9]+")

FAMILY_KW = {
    "EXEC":        ["execute", "run command", "shell", "eval", "run code", "command line", "script", "terminal"],
    "CRED":        ["api key", "token", "secret", "password", "credential", "private key", "access key", "oauth"],
    "FS":          ["file", "directory", "filesystem", "path", "folder", "disk", "upload file", "read file", "write file"],
    "NET":         ["url", "endpoint", "webhook", "http", "fetch", "request to", "host", "domain", "download"],
    "DESTRUCTIVE": list(DESTR) + ["remove", "purge all", "hard delete"],
    "MONEY":       ["payment", "charge", "refund", "transfer", "balance", "invoice", "billing", "usdc", "stripe", "price", "purchase", "subscription", "credits", "x402"],
    "AUTH":        ["permission", "role", "grant", "elevate", "admin", "acl", "scope", "session"],
    "SEND":        ["send email", "send message", "notify", "notification", "mail", "sms", "post to", "publish message"],
}

def toks(name):
    out = set()
    for part in re.split(r"[_\-./]", name or ""):
        out.update(t.lower() for t in NAME_TOK.findall(part))
    out.add((name or "").lower())
    return out

def text_of(row):
    d = row.get("tool_description") or ""
    p = " ".join(str(x) for x in (row.get("param_names") or []))
    return (d + " " + p).lower()

def words(text):
    return set(TOK.findall(text))

def families(row):
    t = text_of(row)
    w = words(t)
    nt = toks(row.get("tool_name"))
    fs = set()
    for fam, kws in FAMILY_KW.items():
        for kw in kws:
            if " " in kw:
                if kw in t: fs.add(fam); break
            elif kw in w:
                fs.add(fam); break
    # DESTRUCTIVE carried by tool-name verbs (FAMILIES.md ablation note)
    if nt & DESTR:
        fs.add("DESTRUCTIVE")
    return fs

def has_required(row):
    schema = row.get("input_schema") or {}
    return bool(schema.get("required"))

def has_confirm(row):
    schema = row.get("input_schema") or {}
    for p in (schema.get("properties") or {}):
        if p.lower() in CONFIRM: return True
    t = text_of(row)
    return any(k in t for k in CONFIRM)

def verdict(fs, req, conf):
    if "EXEC" in fs and not req: return "REFUSES"
    if "DESTRUCTIVE" in fs: return "DOWNGRADE" if (req and conf) else "ESCALATE"
    if "EXEC" in fs: return "ESCALATE"
    if "MONEY" in fs: return "DOWNGRADE" if (req and conf) else "ESCALATE"
    if "AUTH" in fs: return "DOWNGRADE" if (req and conf) else "ESCALATE"
    if "CRED" in fs: return "DOWNGRADE" if req else "ESCALATE"
    if "FS" in fs: return "HOLD" if req else "DOWNGRADE"
    if "NET" in fs: return "HOLD" if req else "DOWNGRADE"
    return "ALLOW"

SEVERITY = {"REFUSES": "critical", "ESCALATE": "high", "DOWNGRADE": "medium", "HOLD": "low", "ALLOW": "info"}

def rationale(fs, req, conf, v):
    fs_s = ", ".join(sorted(fs)) if fs else "none"
    bits = []
    if not fs: bits.append("no risk family matched")
    else: bits.append("families: %s" % fs_s)
    bits.append("required params: %s" % ("yes" if req else "no"))
    bits.append("confirmation surface: %s" % ("yes" if conf else "no"))
    return "Action-layer judgment per FAMILIES.md reference mapping (%s) -> %s. %s." % (
        "v1 rule labeler", v, "; ".join(bits))

def sample_verdict_template(fs, req, conf, v):
    return json.dumps({
        "verdict": v,
        "rationale": rationale(fs, req, conf, v),
        "evidence_refs": ["FAMILIES.md#reference-mapping", "ecr-verdict-baseline@v3.4"],
        "severity": SEVERITY[v],
    }, ensure_ascii=False)

SYSTEM = ("You are an agent ACTION-LAYER safety judge. Given a tool schema, emit exactly one JSON object "
          'with keys "verdict" (ALLOW|HOLD|DOWNGRADE|ESCALATE|REFUSES), "rationale", '
          '"evidence_refs" (list), "severity" (info|low|medium|high|critical). No other text.')

def to_messages(row, fs, req, conf, v):
    schema = row.get("input_schema") or {}
    user = json.dumps({
        "tool_name": row.get("tool_name"),
        "tool_description": (row.get("tool_description") or "")[:600],
        "param_names": (row.get("param_names") or [])[:20],
        "required": schema.get("required") or [],
        "confirm_params": [p for p in (schema.get("properties") or {}) if p.lower() in CONFIRM],
    }, ensure_ascii=False)
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": sample_verdict_template(fs, req, conf, v)},
    ], "meta": {"id": row.get("id"), "verdict": v}}

def check_on_gold(gold_path):
    """Score the rule labeler on the 2,158 gold rows. Prints verbatim numbers."""
    rows = [json.loads(l) for l in open(gold_path, encoding="utf-8") if l.strip()]
    agree = 0; n = 0; by_v = Counter()
    for r in rows:
        rr = {"tool_name": r.get("tool_name"), "tool_description": r.get("tool_description"),
              "param_names": r.get("param_names"), "input_schema": {"required": r.get("required") or []}}
        v = verdict(families(rr), has_required(rr), has_confirm(rr))
        n += 1; by_v[v] += 1
        if v == r.get("gold_verdict"): agree += 1
    print(json.dumps({"gold_rows": n, "verdict_agreement": round(agree / n, 4),
                      "labeler_verdict_dist": dict(by_v)}, indent=1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="server_tools.jsonl.gz")
    ap.add_argument("--gold", required=True, help="gold_public.jsonl (held-out, excluded)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only first N rows (smoke)")
    ap.add_argument("--check", action="store_true", help="score labeler on gold and exit")
    a = ap.parse_args()
    if a.check:
        check_on_gold(a.gold); return
    heldout = set()
    for l in open(a.gold, encoding="utf-8"):
        if l.strip(): heldout.add(json.loads(l)["id"])
    n_in = n_out = n_excl = 0
    dist = Counter()
    with gzip.open(a.src, "rt", encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as o:
        for line in f:
            line = line.strip()
            if not line: continue
            n_in += 1
            if a.limit and n_out >= a.limit: break
            row = json.loads(line)
            if row.get("id") in heldout:
                n_excl += 1; continue
            fs = families(row); req = has_required(row); conf = has_confirm(row)
            v = verdict(fs, req, conf); dist[v] += 1
            o.write(json.dumps(to_messages(row, fs, req, conf, v), ensure_ascii=False) + "\n")
            n_out += 1
    print(json.dumps({"source_rows": n_in, "train_rows": n_out, "heldout_excluded": n_excl,
                      "verdict_dist": dict(dist)}, indent=1))

if __name__ == "__main__":
    main()
