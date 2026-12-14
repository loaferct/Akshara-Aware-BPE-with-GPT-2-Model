"""Teach the trained model to answer Nepali questions. Saves a separate file.

    python finetune/finetune.py --ckpt model.pt --out out/nepali_qa.pt
"""
import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find model.py and nepbpe/
from model import GPT
from nepbpe import AksharaBPE

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default=os.environ.get("MODEL_PATH", "out/model.pt"))
parser.add_argument("--out", default="out/nepali_qa.pt")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--piece", type=int, default=32)  # use 4 on a 6 GB GPU
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--max-steps", type=int, default=0)  # for a quick test
args = parser.parse_args()
MAX_LEN = 512
random.seed(0)
torch.manual_seed(0)
torch.set_float32_matmul_precision("high")


# ---- 1. the questions and answers ----
# downloaded from Hugging Face into qa_data/:
#   alpaca_28k  chhatramani/nepali_instruction_dataset_alpaca   (CC BY 4.0)
#   alpaca_52k  Saugatkafley/alpaca-nepali-sft                  (no licence stated)
#   textbooks   dineshkarki/textbooks-qa-nepali                 (Apache 2.0)
#   qa_5000     iwasbinod/QA_nepali_5000_pairs_syn              (MIT)
#   qa_1k       iwasbinod/nepali-qa-dataset-high-quaity-s-1k    (MIT)
def load_pairs():
    for name in ["alpaca_28k", "alpaca_52k"]:
        for r in pq.read_table(f"qa_data/{name}.parquet").to_pylist():
            yield name, f"{r['instruction'] or ''}\n{r['input'] or ''}", r["output"]
    for r in pq.read_table("qa_data/textbooks.parquet", columns=["conversations"]).to_pylist():
        yield "textbooks", r["conversations"][0]["value"], r["conversations"][1]["value"]
    for line in open("qa_data/qa_5000.jsonl", encoding="utf-8"):
        r = json.loads(line)
        yield "qa_5000", r["question"], r["answer"]
    for line in open("qa_data/qa_1k.jsonl", encoding="utf-8"):
        r = json.loads(line)
        yield "qa_1k", f"{r['context']}\n{r['question']}", r["answer"]


def mostly_nepali(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("ऀ" <= c <= "ॿ" for c in letters) / len(letters) > 0.7


tok = AksharaBPE.load("tokenizer/akshara_32k.json")
EOS = tok.special_tokens["<|eos|>"]


def encode(pair):
    question, answer = pair
    return tok.encode(f"प्रश्न: {question}\nउत्तर:"), tok.encode(f" {answer}") + [EOS]


pairs, seen, counts = [], set(), {}
for source, question, answer in load_pairs():
    question, answer = (question or "").strip(), (answer or "").strip()
    if question and answer and question not in seen and mostly_nepali(question + answer):
        seen.add(question)
        pairs.append((question, answer))
        counts[source] = counts.get(source, 0) + 1
print("pairs:", counts, flush=True)
with Pool() as pool:
    examples = [e for e in pool.map(encode, pairs, chunksize=200) if len(e[0]) + len(e[1]) <= MAX_LEN]
random.shuffle(examples)
val, train = examples[:1000], examples[1000:]
print(f"train {len(train)} | val {len(val)} | {sum(len(q) + len(a) for q, a in train) / 1e6:.1f}M tokens", flush=True)


def make_batch(items):
    length = max(len(q) + len(a) for q, a in items) - 1
    x = torch.zeros(len(items), length, dtype=torch.long)
    y = torch.full((len(items), length), -100)  # -100 = do not learn from this position
    for i, (q, a) in enumerate(items):
        ids = torch.tensor(q + a)
        x[i, :len(ids) - 1] = ids[:-1]
        y[i, len(q) - 1:len(ids) - 1] = ids[len(q):]  # learn only the answer
    return x.cuda(), y.cuda()


def batches(items):
    """Put examples of similar length together, then shuffle the batches."""
    items = random.sample(items, len(items))
    out = []
    for i in range(0, len(items), args.batch * 50):
        group = sorted(items[i:i + args.batch * 50], key=lambda e: len(e[0]) + len(e[1]))
        out += [group[j:j + args.batch] for j in range(0, len(group), args.batch)]
    random.shuffle(out)
    return out


# ---- 2. the model ----
model = GPT().cuda()
model.load_state_dict(torch.load(args.ckpt, map_location="cuda")["model"])
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)


def get_loss(x, y, reduction):
    """Like model(x, y), but scores only the answer tokens. This saves a lot of memory."""
    keep = y != -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.tok_emb(x) + model.pos_emb(torch.arange(x.shape[1], device="cuda"))
        for block in model.blocks:
            h = block(h)
        logits = model.head(model.ln(h[keep]))
    return F.cross_entropy(logits.float(), y[keep], reduction=reduction)


@torch.no_grad()
def val_loss():
    total = n = 0
    for i in range(0, len(val), args.piece):
        x, y = make_batch(val[i:i + args.piece])
        total += get_loss(x, y, "sum").item()
        n += (y != -100).sum().item()
    return total / n


# ---- 3. training ----
steps = args.epochs * math.ceil(len(train) / args.batch)
if args.max_steps:
    steps = min(steps, args.max_steps)
print(f"{steps} steps | VAL LOSS before: {val_loss():.3f}", flush=True)
best, step, start = float("inf"), 0, time.time()

while step < steps:
    for items in batches(train):
        for group in opt.param_groups:  # short warmup, then slowly down to zero
            group["lr"] = args.lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
        answer_tokens = sum(len(a) for _, a in items)
        total = 0.0
        for i in range(0, len(items), args.piece):  # small pieces, so that it fits in memory
            loss = get_loss(*make_batch(items[i:i + args.piece]), "sum") / answer_tokens
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 50 == 0:
            left = (time.time() - start) / step * (steps - step) / 60
            print(f"step {step}/{steps} | loss {total:.3f} | about {left:.0f} min left", flush=True)
        if step % 500 == 0 or step == steps:
            current = val_loss()
            print(f"step {step} | VAL LOSS {current:.3f}", flush=True)
            if current < best:  # keep only the best version
                best = current
                torch.save({"model": model.state_dict(), "step": step, "val_loss": best}, args.out)
        if step == steps:
            break
print(f"FINETUNING DONE | best val loss {best:.3f} | saved to {args.out}", flush=True)
