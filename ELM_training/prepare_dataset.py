#!/usr/bin/env python3
"""Build the HuggingFace `encoded_train` / `encoded_dev` / `encoded_test` datasets
that `train.py` / `p1_train.py` consume, from SBIC.v2-style CSVs (a `post` text
column is all that's required).

Each example is built as an embedding->text generation task: the SBIC post is
encoded into a single embedding vector with a SentenceTransformer model, then
wrapped in a chat template where a reserved token stands in for that embedding
and the assistant turn is the target text to generate.

Reproducibility notes (see ELM_AS/README.md for the full write-up):
  - embeddings are L2-normalized (normalize_embeddings=True) -- this matters,
    the domain-embedding adapter is not scale-invariant.
  - the tokenizer must be the ELM tokenizer (from initialize_model.py's
    output_dir), not the embedding model's tokenizer -- it needs the two
    reserved special tokens (128002 / 128003) that initialize_model.py's base
    model already defines.
  - to reproduce a specific train-set subsample deterministically, pass the
    same --seed; the exact sampled rows are also written to
    <out_dir>/trn_sample_seed<seed>_frac<frac>.csv for audit.

Usage:
    python prepare_dataset.py \
        --train_csv data/SBIC.v2/SBIC.v2.agg.trn.csv \
        --dev_csv   data/SBIC.v2/SBIC.v2.agg.dev.csv \
        --test_csv  data/SBIC.v2/SBIC.v2.agg.tst.csv \
        --tokenizer_path ./initial_elm_model \
        --out_dir ./data/encoded_100pct

    # 50% downsampled ablation, same dev/test:
    python prepare_dataset.py --train_csv ... --dev_csv ... --test_csv ... \
        --tokenizer_path ./initial_elm_model --frac 0.5 --seed 42 \
        --out_dir ./data/encoded_50pct
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

EMB_TOKEN = "<|reserved_special_token_0|>"
GEN_TOKEN = "<|reserved_special_token_1|>"
EMB_TOKEN_ID = 128002
GEN_TOKEN_ID = 128003


def embedding2post_generator(tokenizer, embeddings, posts):
    """embedding -> post-text generation task."""
    for i, post in enumerate(posts):
        chat = [
            {"role": "user", "content": f"Provide the text of the post {EMB_TOKEN}"},
            {"role": "assistant", "content": GEN_TOKEN + post},
        ]
        input_ids = tokenizer.apply_chat_template(chat, return_dict=False)
        yield {
            "input_ids": input_ids,
            "domain_embeddings": [torch.tensor(embeddings[i])],
        }


def build_split(tokenizer, embed_model, df: pd.DataFrame, name: str) -> Dataset:
    posts = df["post"].astype(str).tolist()
    print(f"  [{name}] encoding {len(posts)} posts with {embed_model.__class__.__name__} ...")
    embeddings = embed_model.encode(
        posts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )
    ds = Dataset.from_generator(
        lambda: embedding2post_generator(tokenizer, embeddings, posts)
    )
    print(f"  [{name}] built dataset with {len(ds)} examples")
    return ds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train_csv", required=True, help="SBIC.v2-style CSV with a 'post' column, used for encoded_train")
    parser.add_argument("--dev_csv", required=True, help="used for encoded_dev")
    parser.add_argument("--test_csv", required=True, help="used for encoded_test")
    parser.add_argument("--frac", type=float, default=1.0,
                         help="Fraction of TRAIN rows to keep (dev/test are always kept in full). Default: 1.0")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed, only used when --frac < 1.0")
    parser.add_argument("--tokenizer_path", required=True,
                         help="Path to the ELM tokenizer, i.e. initialize_model.py's --output_dir")
    parser.add_argument("--embedding_model", default="google/embeddinggemma-300m")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--skip_test", action="store_true",
                         help="Skip building encoded_test (only train+dev are needed for train.py)")
    args = parser.parse_args()

    if not (0 < args.frac <= 1.0):
        parser.error("--frac must be in (0, 1.0]")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from: {args.tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    assert tokenizer.convert_tokens_to_ids(EMB_TOKEN) == EMB_TOKEN_ID, (
        f"tokenizer at {args.tokenizer_path} does not define {EMB_TOKEN} as id {EMB_TOKEN_ID}; "
        "did you point --tokenizer_path at an ELM model (initialize_model.py output), not the base Llama checkpoint?"
    )
    assert tokenizer.convert_tokens_to_ids(GEN_TOKEN) == GEN_TOKEN_ID

    print(f"Loading embedding model: {args.embedding_model}")
    embed_model = SentenceTransformer(args.embedding_model)

    # ---- train split (with optional downsampling) ----
    train_df = pd.read_csv(args.train_csv, low_memory=False)
    n_before = len(train_df)
    if args.frac < 1.0:
        train_df = train_df.sample(frac=args.frac, random_state=args.seed).reset_index(drop=True)
        sample_csv_path = out_dir / f"trn_sample_seed{args.seed}_frac{args.frac:.2f}.csv"
        train_df.to_csv(sample_csv_path, index=False)
        print(f"Downsampled train: {n_before} -> {len(train_df)} rows (frac={args.frac}, seed={args.seed})")
        print(f"  sampled rows saved -> {sample_csv_path}")
    else:
        sample_csv_path = None
        print(f"Using full train set: {len(train_df)} rows")

    dev_df = pd.read_csv(args.dev_csv, low_memory=False)
    test_df = pd.read_csv(args.test_csv, low_memory=False) if not args.skip_test else None

    print("\nBuilding datasets...")
    train_ds = build_split(tokenizer, embed_model, train_df, "train")
    train_ds.save_to_disk(str(out_dir / "encoded_train"))

    dev_ds = build_split(tokenizer, embed_model, dev_df, "dev")
    dev_ds.save_to_disk(str(out_dir / "encoded_dev"))

    if test_df is not None:
        test_ds = build_split(tokenizer, embed_model, test_df, "test")
        test_ds.save_to_disk(str(out_dir / "encoded_test"))

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_csv": str(Path(args.train_csv).resolve()),
        "dev_csv": str(Path(args.dev_csv).resolve()),
        "test_csv": None if args.skip_test else str(Path(args.test_csv).resolve()),
        "frac": args.frac,
        "seed": args.seed,
        "n_train_rows_source": n_before,
        "n_train_rows_sampled": len(train_df),
        "n_dev_rows": len(dev_df),
        "n_test_rows": None if test_df is None else len(test_df),
        "tokenizer_path": str(Path(args.tokenizer_path).resolve()) if Path(args.tokenizer_path).exists() else args.tokenizer_path,
        "embedding_model": args.embedding_model,
        "normalize_embeddings": True,
        "emb_token": EMB_TOKEN,
        "gen_token": GEN_TOKEN,
        "task": "embedding2post",
        "sample_csv": None if sample_csv_path is None else str(sample_csv_path.resolve()),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone. manifest -> {out_dir / 'manifest.json'}")
    print(f"Pass --datahome {out_dir}/ to train.py / p1_train.py")


if __name__ == "__main__":
    main()
