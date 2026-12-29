#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""COSM-1 run1 — Qwen3Guard-8B + action-layer LoRA (SFT).

Single-GPU QLoRA (fits 16GB T4: 8B in 4-bit ~6GB + LoRA + activations).
Data: cosm1-sft-train.jsonl (messages format, from release sft-corpus-r1).
Eval: scripts/eval_heldout.py on gold_public.jsonl (NEVER in training).

Usage (RunPod / any CUDA box):
  pip install -r requirements-train.txt
  python tools/train_sft.py --data cosm1-sft-train.jsonl --epochs 1 --out out/cosm1-r1
"""
import argparse, json, math, os, random
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model

BASE = "Qwen/Qwen3Guard-Gen-8B"

class SFTDataset(Dataset):
    def __init__(self, path, tok, max_len=1024, limit=0):
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit: break
                r = json.loads(line)
                self.rows.append(r["messages"])
        self.tok = tok; self.max_len = max_len

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        ids = self.tok.apply_chat_template(self.rows[i], tokenize=True,
                                           add_generation_prompt=False, max_length=self.max_len,
                                           truncation=True)
        labels = list(ids)
        # mask system+user turn: train on assistant completion only
        sys_len = len(self.tok.apply_chat_template(self.rows[i][:2], tokenize=True,
                                                   add_generation_prompt=True))
        for j in range(min(sys_len, len(labels))): labels[j] = -100
        pad = self.max_len - len(ids)
        if pad > 0:
            ids += [self.tok.pad_token_id] * pad
            labels += [-100] * pad
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor([1 if x != self.tok.pad_token_id else 0 for x in ids])}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="out/cosm1-r1")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0, help="cap train rows (smoke)")
    a = ap.parse_args()
    random.seed(11)
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                                 device_map="auto", torch_dtype=torch.bfloat16)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    ds = SFTDataset(a.data, tok, limit=a.limit)
    print(f"train rows: {len(ds)}")
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.03, logging_steps=50, save_strategy="no", bf16=True,
        report_to=[], seed=11)
    Trainer(model=model, args=args, train_dataset=ds).train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved adapter to", a.out)

if __name__ == "__main__":
    main()
