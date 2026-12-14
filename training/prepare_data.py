"""Download the Nepali text and turn it into token files: train.bin and val.bin

    python training/prepare_data.py              # all 46 training files
    python training/prepare_data.py --shards 1   # small test
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find model.py and nepbpe/
from nepbpe import AksharaBPE

REPO = "IRIIS-RESEARCH/Nepali-Text-Corpus"
tok = AksharaBPE.load("tokenizer/akshara_32k.json")
EOS = tok.special_tokens["<|eos|>"]


def encode(doc):
    # <|eos|> marks where each article ends. uint16 is enough for 32,000 ids.
    return np.array(tok.encode(doc) + [EOS], dtype=np.uint16)


def load_docs(filename):
    path = hf_hub_download(REPO, filename, repo_type="dataset")
    docs = pq.read_table(path, columns=["Article"])["Article"].to_pylist()
    os.remove(os.path.realpath(path))  # free the disk space
    return [d for d in docs if d and d.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=46)
    args = parser.parse_args()

    val_docs = load_docs("data/test-00000-of-00011.parquet")[:5000]
    val_set = set(val_docs)

    with Pool() as pool:
        np.concatenate(pool.map(encode, val_docs)).tofile("val.bin")

        total, start = 0, time.time()
        with open("train.bin", "wb") as f:
            for i in range(args.shards):
                docs = load_docs(f"data/train-{i:05d}-of-00046.parquet")
                docs = [d for d in docs if d not in val_set]  # keep validation unseen
                for ids in pool.imap(encode, docs, chunksize=256):
                    ids.tofile(f)
                    total += len(ids)
                print(f"file {i + 1}/{args.shards} | {total / 1e6:.0f}M tokens | {time.time() - start:.0f}s", flush=True)
