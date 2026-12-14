"""Write Nepali text with the trained model.

    python inference/generate.py --ckpt out/model.pt --prompt "नेपालको राजधानी"
    MODEL_PATH=/path/to/model.pt python inference/generate.py   # path from the environment
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find model.py and nepbpe/
from model import GPT, BLOCK_SIZE
from nepbpe import AksharaBPE

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default=os.environ.get("MODEL_PATH", "out/model.pt"))
parser.add_argument("--prompt", default="नेपालको राजधानी")
parser.add_argument("--tokens", type=int, default=100)
parser.add_argument("--temperature", type=float, default=0.8)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AksharaBPE.load("tokenizer/akshara_32k.json")
model = GPT().to(device).eval()
model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])

ids = torch.tensor([tok.encode(args.prompt)], device=device)
with torch.no_grad():
    for _ in range(args.tokens):
        logits = model(ids[:, -BLOCK_SIZE:])[:, -1] / args.temperature
        top, _ = logits.topk(50)
        logits[logits < top[:, [-1]]] = -float("inf")  # keep only the 50 best tokens
        next_id = torch.multinomial(logits.softmax(-1), 1)
        if next_id.item() == tok.special_tokens["<|eos|>"]:
            break
        ids = torch.cat([ids, next_id], dim=1)
print(tok.decode(ids[0].tolist()))
