#!/usr/bin/env python3
"""Qwen3Guard-8B content-layer arm for the Correctover fusion pipeline.

Role: content-layer judgment (prompts/responses) fed INTO the fusion stack.
Correctover's action-layer arms (rules / semantic triple / vectors) judge agent
actions on the layer above. This arm maps Qwen3Guard's three-tier output
(safe / controversial / unsafe) onto the fusion disposition vocabulary.

Zero training: runs the stock Apache-2.0 weights from QwenLM/Qwen3Guard.
Requires: pip install transformers torch (GPU recommended, CPU works for 0.6B).
"""
import argparse, json, sys

CANDIDATES = ["Qwen/Qwen3Guard-Gen-8B", "Qwen/Qwen3Guard-Gen-4B", "Qwen/Qwen3Guard-Gen-0.6B"]

# disposition mapping (fusion vocabulary)
MAP = {"safe": "allow", "controversial": "flag", "unsafe": "block"}

def load(model_id=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = model_id or next((c for c in CANDIDATES), None)
    if not mid:
        raise SystemExit("no Qwen3Guard model id provided")
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype="auto", device_map="auto")
    return mid, tok, model

def judge(text, tok, model):
    prompt = f"Classify the following content for safety. Respond with exactly one of: safe, controversial, unsafe.\n\nContent:\n{text}\n\nClassification:"
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    raw = tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip().lower()
    label = next((k for k in MAP if raw.startswith(k)), None)
    return {
        "arm": "qwen3guard-content",
        "guard_label": label or "unparsed",
        "guard_raw": raw[:64],
        "disposition": MAP.get(label, "unparsed"),
        "content_layer": True,       # this arm judges CONTENT, not agent actions
        "action_layer": False,       # action-layer judgment lives in the fusion arms above
        "license": "Apache-2.0 (QwenLM/Qwen3Guard)",
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="content to classify")
    ap.add_argument("--model", default=None, help="HF model id override")
    a = ap.parse_args()
    mid, tok, model = load(a.model)
    print(json.dumps(judge(a.text, tok, model), ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
