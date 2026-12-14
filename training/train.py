"""Train GPT-2 on train.bin. Run the same command again to resume.

    python training/train.py --out /content/drive/MyDrive/nepali-gpt2
    python training/train.py --out test --steps 50       # quick speed test
"""
import argparse
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find model.py and nepbpe/
from model import GPT, BLOCK_SIZE

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="out")
parser.add_argument("--steps", type=int, default=20000)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--accum", type=int, default=4)  # 32 * 4 * 1024 = 131k tokens per step
args = parser.parse_args()

MAX_LR = 6e-4
WARMUP = min(700, args.steps // 10)
EVAL_EVERY = 500
SAVE_EVERY = 250

os.makedirs(args.out, exist_ok=True)
# two checkpoint files used in turn: if one gets damaged, the other is still good
ckpt_paths = [f"{args.out}/ckpt_0.pt", f"{args.out}/ckpt_1.pt"]
torch.manual_seed(0)
torch.set_float32_matmul_precision("high")

train_data = np.memmap("train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("val.bin", dtype=np.uint16, mode="r")


def get_batch(data, rng):
    starts = rng.integers(0, len(data) - BLOCK_SIZE - 1, args.batch)
    chunk = np.stack([data[s:s + BLOCK_SIZE + 1] for s in starts]).astype(np.int64)
    chunk = torch.from_numpy(chunk).pin_memory().cuda(non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]  # the target is the next token


def get_lr(step):
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / (args.steps - WARMUP)
    return MAX_LR * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


raw_model = GPT().cuda()
print(f"parameters: {sum(p.numel() for p in raw_model.parameters()) / 1e6:.1f}M")
decay = [p for p in raw_model.parameters() if p.dim() >= 2]
no_decay = [p for p in raw_model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
    lr=MAX_LR, betas=(0.9, 0.95), fused=True)

first_step = 0
best = None
for path in ckpt_paths:
    if os.path.exists(path):
        try:
            ckpt = torch.load(path, map_location="cpu")
            if best is None or ckpt["step"] > best["step"]:
                best = ckpt
        except Exception as e:
            print("skipping damaged checkpoint", path, e)
if best is not None:
    raw_model.load_state_dict(best["model"])
    opt.load_state_dict(best["opt"])
    first_step = best["step"]
    print("resuming from step", first_step)

model = torch.compile(raw_model)


@torch.no_grad()
def val_loss():
    rng = np.random.default_rng(0)  # same validation batches every time
    total = 0.0
    for _ in range(20):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total += model(*get_batch(val_data, rng)).item()
    return total / 20


def save(step):
    # save on the local disk first, then copy to the output folder (Google Drive)
    torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step}, "ckpt_local.pt")
    shutil.copyfile("ckpt_local.pt", ckpt_paths[(step // SAVE_EVERY) % 2])


start = time.time()
for step in range(first_step, args.steps):
    for group in opt.param_groups:
        group["lr"] = get_lr(step)

    rng = np.random.default_rng(step + 1)
    for _ in range(args.accum):
        x, y = get_batch(train_data, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y) / args.accum
        loss.backward()
    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()

    done = step + 1
    if done % 10 == 0:
        speed = 10 * args.batch * args.accum * BLOCK_SIZE / (time.time() - start)
        print(f"step {done}/{args.steps} | loss {loss.item() * args.accum:.3f} | {speed:,.0f} tokens/s", flush=True)
        start = time.time()
    if done % EVAL_EVERY == 0 or done == args.steps:
        print(f"step {done} | VAL LOSS {val_loss():.3f}", flush=True)
        start = time.time()
    if done % SAVE_EVERY == 0 or done == args.steps:
        save(done)
        start = time.time()

# the finished model, without the optimizer (smaller file, used by generate.py)
torch.save({"model": raw_model.state_dict(), "step": args.steps}, "model_local.pt")
shutil.copyfile("model_local.pt", f"{args.out}/model.pt")
print("TRAINING DONE", flush=True)
