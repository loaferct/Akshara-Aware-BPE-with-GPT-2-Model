"""Ask the question-answering model something in Nepali.

    MODEL_PATH=/path/to/nepali_qa.pt python inference/ask.py "नेपालको राजधानी कुन हो?"
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find model.py and nepbpe/
from model import GPT, BLOCK_SIZE
from nepbpe import AksharaBPE

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AksharaBPE.load("tokenizer/akshara_32k.json")
model = GPT().to(device).eval()
model.load_state_dict(torch.load(os.environ.get("MODEL_PATH", "out/nepali_qa.pt"), map_location=device)["model"])


@torch.no_grad()
def ask(question, max_tokens=200, temperature=0.3):
    ids = torch.tensor([tok.encode(f"प्रश्न: {question}\nउत्तर:")], device=device)
    start = ids.shape[1]
    for _ in range(max_tokens):
        logits = model(ids[:, -BLOCK_SIZE:])[0, -1]
        used = ids[0, start:].unique()  # make words it already used a little less likely
        logits[used] = torch.where(logits[used] > 0, logits[used] / 1.15, logits[used] * 1.15)
        next_id = torch.multinomial((logits / temperature).softmax(-1), 1)
        if next_id.item() == tok.special_tokens["<|eos|>"]:
            break
        ids = torch.cat([ids, next_id[None]], dim=1)
    return tok.decode(ids[0, start:].tolist()).strip()


for question in sys.argv[1:]:
    print(f"प्रश्न: {question}\nउत्तर: {ask(question)}\n", flush=True)
