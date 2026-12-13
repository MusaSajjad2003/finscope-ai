"""Verify embeddings.npy alignment with chunks.parquet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from finscope import config, llm, retrieval


def main():
    chunks = pd.read_parquet(config.DATA_PROCESSED / "chunks.parquet").reset_index(drop=True)
    emb = retrieval.load_embeddings(chunks)
    if emb is None:
        sys.exit("Could not use embeddings.npy for these chunks (file missing, or the row count differs "
                 "from chunks.parquet). Run: Get-Content data\\processed\\embeddings_manifest.json "
                 "-TotalCount 40 and send me the output.")
    vectors, model = emb["vectors"], emb["model"]
    print(f"Loaded {vectors.shape[0]} vectors x {vectors.shape[1]} dims (model: {model})")
    print(f"Alignment: {emb['note']}")
    pool = chunks[(~chunks["is_table"]) & (chunks["n_words"] >= 60)]
    sample = pool.sample(6, random_state=7)
    dim = emb["dim"] if emb["dim"] != 3072 else None
    probe = llm.embed_texts(sample["text"].tolist(), task_type="RETRIEVAL_DOCUMENT", model=model,
                            dim=dim, batch_size=6, pause=0)
    if probe.shape[1] != vectors.shape[1]:
        sys.exit(f"Dimension mismatch: API gives {probe.shape[1]}, file has {vectors.shape[1]}.")
    sims = probe @ vectors.T
    top1 = top3 = 0
    for row, idx in zip(sims, sample.index):
        order = np.argsort(-row)[:3]
        top1 += int(order[0] == idx)
        top3 += int(idx in order)
    print(f"Self-retrieval check: {top1}/6 chunks found at rank 1, {top3}/6 within the top 3")
    if top3 >= 5:
        print("RESULT: embeddings are aligned with the chunks. Dense search is safe to use.")
    else:
        print("RESULT: PROBLEM. The vectors do not line up with the chunks. Send me this output "
              "and the first 40 lines of embeddings_manifest.json.")


if __name__ == "__main__":
    main()
