# COSM-1 run1 — one-click launch

## RunPod / any CUDA box (A100 40G+ or T4 16GB, ~2-4h on T4)
```bash
curl -LO https://github.com/DSHCorrectover/correctover-verdict-fusion/releases/download/sft-corpus-r1/cosm1-sft-train.jsonl
git clone https://github.com/DSHCorrectover/correctover-verdict-fusion && cd correctover-verdict-fusion
pip install -r tools/requirements-train.txt
# smoke first (200 rows, minutes): then full
python tools/train_sft.py --data ../cosm1-sft-train.jsonl --limit 200 --out out/smoke
python tools/train_sft.py --data ../cosm1-sft-train.jsonl --epochs 1 --out out/cosm1-r1
python tools/eval_heldout.py --adapter out/cosm1-r1 --gold <gold_public.jsonl path>
# upload adapter + eval-result.json back as release cosm1-r1
```

## Kaggle (free T4, 30h/week)
Notebook = tools/kaggle-cosm1.ipynb (same steps, data pulled from release URL).

## Baselines (pre-registered)
rules 0.507 (gold agreement, verbatim) | bag-of-words 0.26 | COSM-1 target >= 0.90
North star: FALSE-BLOCK RATE — reported in eval-result.json every run.
