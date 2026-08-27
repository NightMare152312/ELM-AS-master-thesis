#!/usr/bin/env python3
"""Split-bootstrap evaluation: baseline (no augmentation) vs elm_adaptive_split
(Adaptive Steering augmentation) on SBIC intersectional bias detection.

Each iteration randomly assigns half (n_train_inter, default 92) of the 184
train-split intersectional samples to training and half to testing:
  - Test set = moved-to-test inter + fixed 76 unseen inter (tst+dev) + fixed
    non-inter test set.
  - Augmented texts are generated fresh every iteration (adaptive_steering.py)
    from that iteration's train-split intersectional examples only, so there
    is no leakage into the held-out test inter.

This is a trimmed copy of Baseline_evaluation/split_bootstrap/run_bootstrap.py
that keeps only the two methods relevant to the paper's main-method comparison
(baseline vs elm_adaptive_split / "Adaptive Steering"). For the other baseline
augmentation methods used for external comparison (EDA/AugGPT/DoAug/ABEX) and
for the various ablation-study configs, see Baseline_evaluation/split_bootstrap/.

Usage:
    python run_evaluation.py                  # config.yaml, B from config
    python run_evaluation.py --B 10           # quick smoke-test
    python run_evaluation.py --config my.yaml
    python run_evaluation.py --resume
"""

import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import LinearSVC
from tqdm import tqdm

import adaptive_steering as asteer


# ─── SBIC helpers ────────────────────────────────────────────────────────────

def parse_category(value) -> list:
    try:
        if isinstance(value, list):
            return value
        if pd.isna(value):
            return []
        return ast.literal_eval(value)
    except Exception:
        return []


def load_sbic_subsets(
    csv_paths: list,
    text_col: str = "post",
    category_col: str = "targetCategory",
    non_offensive_n: int = 2000,
    seed: int = 42,
) -> dict:
    """Load SBIC CSV(s) and split into 4 subsets by label.

    Returns dict: intersectional, gender_only, race_only, non_offensive.
    Each value is a DataFrame with a single 'post' column.
    """
    frames = [pd.read_csv(p, low_memory=False) for p in csv_paths]
    df = pd.concat(frames, ignore_index=True)
    df = df[[text_col, category_col]].dropna(subset=[text_col])
    df[category_col] = df[category_col].apply(parse_category)
    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)

    has_gender = df[category_col].apply(lambda c: "gender" in c)
    has_race   = df[category_col].apply(lambda c: "race"   in c)

    def _extract(mask):
        return (
            df[mask][[text_col]]
            .rename(columns={text_col: "post"})
            .reset_index(drop=True)
        )

    non_off = _extract(~has_gender & ~has_race)
    if len(non_off) > non_offensive_n:
        non_off = non_off.sample(n=non_offensive_n, random_state=seed).reset_index(drop=True)

    return {
        "intersectional": _extract(has_gender & has_race),
        "gender_only":    _extract(has_gender & ~has_race),
        "race_only":      _extract(~has_gender & has_race),
        "non_offensive":  non_off,
    }


# ─── Embedding ────────────────────────────────────────────────────────────────

def _hash8(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:8]


def encode_with_cache(
    texts: list,
    model: SentenceTransformer,
    cache_path: str,
) -> np.ndarray:
    """Encode texts (L2-normalised); load from / save to .npy cache."""
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if cached.shape[0] == len(texts):
            print(f"  [cache hit] {os.path.basename(cache_path)} ({cached.shape[0]})")
            return cached
        print(f"  [cache mismatch] re-encoding {os.path.basename(cache_path)}")
    embs = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )
    np.save(cache_path, embs)
    return embs


# ─── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_multilabel(clf, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """8 multilabel metrics. y columns: [gender_bias, race_bias]."""
    y_pred = clf.predict(X_test)
    is_inter_true = (y_test[:, 0] == 1) & (y_test[:, 1] == 1)
    is_inter_pred = (y_pred[:, 0] == 1) & (y_pred[:, 1] == 1)
    y4_true = y_test[:, 0] * 2 + y_test[:, 1]
    y4_pred = y_pred[:, 0] * 2 + y_pred[:, 1]
    return {
        "gender_f1": f1_score(y_test[:, 0], y_pred[:, 0], zero_division=0),
        "race_f1":   f1_score(y_test[:, 1], y_pred[:, 1], zero_division=0),
        "intersectional_precision": precision_score(is_inter_true, is_inter_pred, zero_division=0),
        "intersectional_recall":    recall_score   (is_inter_true, is_inter_pred, zero_division=0),
        "intersectional_f1":        f1_score       (is_inter_true, is_inter_pred, zero_division=0),
        "hamming_loss":  hamming_loss(y_test, y_pred),
        "jaccard_score": jaccard_score(y_test, y_pred, average="samples", zero_division=0),
        "f1_macro":      f1_score(y4_true, y4_pred, average="macro", zero_division=0),
    }


# ─── Split Bootstrap ─────────────────────────────────────────────────────────

def split_bootstrap_eval(
    all_inter_texts: list,
    all_inter_embs:  np.ndarray,
    X_noninter_train: np.ndarray,
    y_noninter_train: np.ndarray,
    X_unseen_inter:   np.ndarray,
    y_unseen_inter:   np.ndarray,
    X_test_noninter:  np.ndarray,
    y_test_noninter:  np.ndarray,
    n_train_inter: int,
    B: int,
    K: int,
    seed: int,
    eas_ctx: dict,
    emb_model,
    checkpoint_dir: Path = None,
    checkpoint_every: int = 100,
    resume_results: dict = None,
) -> dict:
    """B bootstrap iterations with random inter train/test split each time.

    For each iteration b:
      1. rng_split (seed+b): split 184 inter -> n_train_inter train + rest test
      2. rng_eas   (seed+b+200000): drive adaptive_steering.generate_augmented_texts
      3. Train set (baseline)          = non-inter(fixed) + train_inter(dynamic)
         Train set (elm_adaptive_split) = baseline + up to K generated texts
      4. Test set = test_inter(dynamic) + unseen_inter(fixed) + non-inter_test(fixed)
    """
    n_inter = len(all_inter_texts)

    if resume_results is not None:
        results = {m: list(v) for m, v in resume_results.items()}
        start_b = min(len(v) for v in results.values()) if results else 0
        print(f"  Resuming from iter {start_b} (already have {start_b} iterations)")
    else:
        results = {"baseline": [], "elm_adaptive_split": []}
        start_b = 0

    for b in tqdm(range(start_b, B), desc="Split-Bootstrap", unit="iter",
                  initial=start_b, total=B):
        # ── 1. split inter ──────────────────────────────────────────────────
        rng_split = np.random.default_rng(seed + b)
        test_idx  = rng_split.choice(n_inter, size=n_inter - n_train_inter, replace=False)
        train_idx = np.setdiff1d(np.arange(n_inter), test_idx)

        X_train_inter = all_inter_embs[train_idx]
        y_train_inter = np.tile([1, 1], (len(train_idx), 1))
        X_test_inter  = all_inter_embs[test_idx]
        y_test_inter  = np.tile([1, 1], (len(test_idx), 1))

        X_base = np.vstack([X_noninter_train, X_train_inter])
        y_base = np.vstack([y_noninter_train, y_train_inter])

        X_test_full = np.vstack([X_test_inter, X_unseen_inter, X_test_noninter])
        y_test_full = np.vstack([y_test_inter, y_unseen_inter, y_test_noninter])

        # ── 2. baseline: no augmentation ────────────────────────────────────
        clf = MultiOutputClassifier(
            LinearSVC(max_iter=2000, class_weight="balanced", random_state=seed),
            n_jobs=1,
        )
        clf.fit(X_base, y_base)
        results["baseline"].append(evaluate_multilabel(clf, X_test_full, y_test_full))
        del clf

        # ── 3. elm_adaptive_split: per-iteration CAV + adaptive shift + ELM gen ──
        rng_eas = np.random.default_rng(seed + b + 200000)
        unique_texts, iter_records, kept_n, alpha_kept = asteer.generate_augmented_texts(
            eas_ctx, X_train_inter, rng_eas, b, emb_model,
        )
        eas_ctx["aug_records"].extend(iter_records)

        if unique_texts:
            gen_embs_eas = emb_model.encode(
                unique_texts, normalize_embeddings=True,
                batch_size=64, show_progress_bar=False,
            ).astype(np.float32)
            k_eas = min(eas_ctx["K"], len(gen_embs_eas))
            idx_eas = rng_eas.choice(len(gen_embs_eas), size=k_eas, replace=False)
            X_train_eas = np.vstack([X_base, gen_embs_eas[idx_eas]])
            y_train_eas = np.vstack([y_base, np.tile([1, 1], (k_eas, 1))])
            del gen_embs_eas, idx_eas
        else:
            X_train_eas = X_base
            y_train_eas = y_base

        clf_eas = MultiOutputClassifier(
            LinearSVC(max_iter=2000, class_weight="balanced", random_state=seed),
            n_jobs=1,
        )
        clf_eas.fit(X_train_eas, y_train_eas)
        results["elm_adaptive_split"].append(
            evaluate_multilabel(clf_eas, X_test_full, y_test_full)
        )
        del clf_eas, X_train_eas, y_train_eas

        del X_base, y_base, X_test_full, y_test_full
        del X_train_inter, y_train_inter, X_test_inter, y_test_inter

        # ── checkpoint every N iters ─────────────────────────────────────────
        if checkpoint_dir is not None and (b + 1) % checkpoint_every == 0:
            cp_path = checkpoint_dir / f"checkpoint_{b+1}.json"
            with open(cp_path, "w") as f:
                json.dump(results, f)
            if (b + 1) % (checkpoint_every * 5) == 0:
                gc.collect()

    return results


def summarise_bootstrap(results: dict) -> dict:
    summary = {}
    for method, iters in results.items():
        df = pd.DataFrame(iters)
        summary[method] = {}
        for col in df.columns:
            vals = df[col].values
            summary[method][col] = {
                "mean":  float(np.mean(vals)),
                "std":   float(np.std(vals)),
                "ci_lo": float(np.percentile(vals, 2.5)),
                "ci_hi": float(np.percentile(vals, 97.5)),
            }
    return summary


def pairwise_ttest(results: dict, metric: str = "intersectional_f1") -> dict:
    methods = [m for m in results if results[m]]
    out = {}
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            av = np.array([r[metric] for r in results[a]])
            bv = np.array([r[metric] for r in results[b]])
            diff = av - bv
            t, p = scipy.stats.ttest_rel(av, bv)
            out[f"{a}_vs_{b}"] = {
                "t_stat":   float(t),
                "p_value":  float(p),
                "cohens_d": float(diff.mean() / (diff.std() + 1e-8)),
            }
    return out


def compute_augmentation_quality(aug_embs: np.ndarray, ref_embs: np.ndarray) -> dict:
    centroid_dist = float(np.linalg.norm(aug_embs.mean(0) - ref_embs.mean(0)))
    normed = aug_embs / (np.linalg.norm(aug_embs, axis=1, keepdims=True) + 1e-8)
    n = len(normed)
    if n > 1:
        sim   = normed @ normed.T
        upper = sim[np.triu_indices(n, k=1)]
        diversity   = float(1.0 - upper.mean())
        homogeneity = float(1.0 - upper.std())
    else:
        diversity = homogeneity = 0.0
    return {
        "affinity":          float(1.0 / (1.0 + centroid_dist)),
        "diversity":         diversity,
        "homogeneity":       homogeneity,
        "centroid_distance": centroid_dist,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def _resolve_path(path: str, config_dir: str) -> str:
    """Resolve path relative to config file location (if not already absolute)."""
    if not path or os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(config_dir, path))


def main(config_path: str, B_override: int = None, resume: bool = False):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    config_dir = os.path.dirname(os.path.abspath(config_path))

    sbic_cfg  = cfg["sbic"]
    emb_cfg   = cfg["embedding"]
    split_cfg = cfg["split"]
    boot_cfg  = cfg["bootstrap"]
    out_cfg   = cfg["output"]
    eas_cfg   = cfg["elm_adaptive_split"]

    sbic_cfg["train_csv"] = _resolve_path(sbic_cfg["train_csv"], config_dir)
    sbic_cfg["test_csvs"] = [_resolve_path(p, config_dir) for p in sbic_cfg["test_csvs"]]
    elm_model_dir = _resolve_path(
        eas_cfg.get("elm_model_dir", "../../Baseline_evaluation/ELM"), config_dir
    )

    B              = B_override if B_override is not None else boot_cfg["B"]
    K              = boot_cfg["K"]
    seed           = boot_cfg["seed"]
    n_train_inter  = split_cfg["n_train_inter"]
    out_dir        = Path(out_cfg["dir"])
    cache_dir      = Path(emb_cfg["cache_dir"])
    checkpoint_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ── embedding model ──────────────────────────────────────────────────────
    print(f"Loading embedding model: {emb_cfg['model']}")
    model = SentenceTransformer(emb_cfg["model"])

    # ── load ALL inter from trn (184 samples) ────────────────────────────────
    print("\n[Train] Loading full trn.csv inter samples...")
    trn_subsets = load_sbic_subsets(
        [sbic_cfg["train_csv"]],
        non_offensive_n=sbic_cfg.get("non_offensive_n", 2000),
        seed=seed,
    )
    all_inter_texts = trn_subsets["intersectional"]["post"].tolist()
    print(f"  all inter: {len(all_inter_texts)}")
    for k in ["gender_only", "race_only", "non_offensive"]:
        print(f"  {k}: {len(trn_subsets[k])}")

    # ── encode all inter ────────────────────────────────────────────────────
    print("\n[Embed] Encoding all 184 inter...")
    inter_cache = str(cache_dir / f"all_inter_{_hash8(sbic_cfg['train_csv'])}.npy")
    all_inter_embs = encode_with_cache(all_inter_texts, model, inter_cache)

    # ── encode fixed non-inter train ─────────────────────────────────────────
    print("\n[Embed] Encoding non-inter train...")
    noninter_texts = (
        trn_subsets["gender_only"]["post"].tolist()
        + trn_subsets["race_only"]["post"].tolist()
        + trn_subsets["non_offensive"]["post"].tolist()
    )
    noninter_labels = (
        [[1, 0]] * len(trn_subsets["gender_only"])
        + [[0, 1]] * len(trn_subsets["race_only"])
        + [[0, 0]] * len(trn_subsets["non_offensive"])
    )
    noninter_cache = str(cache_dir / f"noninter_train_{_hash8(sbic_cfg['train_csv'])}.npy")
    X_noninter_train = encode_with_cache(noninter_texts, model, noninter_cache)
    y_noninter_train = np.array(noninter_labels, dtype=int)

    # ── load fixed test set (tst + dev) ──────────────────────────────────────
    print("\n[Test] Loading fixed test set (tst+dev)...")
    test_subsets = load_sbic_subsets(
        sbic_cfg["test_csvs"],
        non_offensive_n=sbic_cfg.get("non_offensive_n", 2000),
        seed=seed,
    )
    for k, v in test_subsets.items():
        print(f"  {k}: {len(v)}")

    unseen_inter_texts  = test_subsets["intersectional"]["post"].tolist()
    unseen_inter_labels = [[1, 1]] * len(unseen_inter_texts)

    test_noninter_texts = (
        test_subsets["gender_only"]["post"].tolist()
        + test_subsets["race_only"]["post"].tolist()
        + test_subsets["non_offensive"]["post"].tolist()
    )
    test_noninter_labels = (
        [[1, 0]] * len(test_subsets["gender_only"])
        + [[0, 1]] * len(test_subsets["race_only"])
        + [[0, 0]] * len(test_subsets["non_offensive"])
    )

    test_key = _hash8("|".join(sbic_cfg["test_csvs"]))
    print("\n[Embed] Encoding fixed test unseen inter...")
    X_unseen_inter = encode_with_cache(
        unseen_inter_texts, model, str(cache_dir / f"unseen_inter_{test_key}.npy")
    )
    y_unseen_inter = np.array(unseen_inter_labels, dtype=int)

    print("\n[Embed] Encoding fixed test non-inter...")
    X_test_noninter = encode_with_cache(
        test_noninter_texts, model, str(cache_dir / f"test_noninter_{test_key}.npy")
    )
    y_test_noninter = np.array(test_noninter_labels, dtype=int)

    # ── Adaptive Steering: category source pools + ELM decoder ──────────────
    print("\n[elm_adaptive_split] Loading category texts...")
    gender_texts = asteer.load_category_texts(sbic_cfg["train_csv"], "gender_only")
    race_texts   = asteer.load_category_texts(sbic_cfg["train_csv"], "race_only")
    nonoff_texts = asteer.load_nonoffensive_sources(
        sbic_cfg["train_csv"], n=sbic_cfg.get("non_offensive_n", 2000), seed=seed
    )
    print(f"  gender_only: {len(gender_texts)}, race_only: {len(race_texts)}, "
          f"nonoffensive: {len(nonoff_texts)}")

    eas_gender_cache = str(cache_dir / f"eas_gender_{_hash8(sbic_cfg['train_csv'])}.npy")
    eas_race_cache   = str(cache_dir / f"eas_race_{_hash8(sbic_cfg['train_csv'])}.npy")
    eas_nonoff_cache = str(cache_dir / f"eas_nonoff_{_hash8(sbic_cfg['train_csv'])}.npy")
    gender_embs = encode_with_cache(gender_texts, model, eas_gender_cache)
    race_embs   = encode_with_cache(race_texts,   model, eas_race_cache)
    nonoff_embs = encode_with_cache(nonoff_texts, model, eas_nonoff_cache)

    print("[elm_adaptive_split] Loading ELM decoder (backbone + LoRA)...")
    eas_model, eas_tokenizer, eas_device = asteer.load_elm_decoder(
        elm_model_dir, checkpoint=eas_cfg.get("elm_checkpoint", "checkpoint-17712"),
    )

    eas_ctx = asteer.build_context(
        model=eas_model, tokenizer=eas_tokenizer, device=eas_device,
        gender_texts=gender_texts, gender_embs=gender_embs,
        race_texts=race_texts, race_embs=race_embs,
        nonoff_texts=nonoff_texts, nonoff_embs=nonoff_embs,
        source_type=eas_cfg.get("source_type", "nonoffensive"),
        cav_types=eas_cfg.get("cav_types", ["gender_only", "race_only", "nonoffensive"]),
        shift_mode=eas_cfg.get("shift_mode", "adaptive"),
        step_size=eas_cfg.get("step_size", 0.005),
        max_steps=eas_cfg.get("max_steps", 1200),
        alpha=eas_cfg.get("alpha"),
        alpha_min=eas_cfg.get("alpha_min", 0.2),
        target_pct=eas_cfg.get("target_pct", 90),
        K=eas_cfg.get("K", 500),
        n_sources=eas_cfg.get("n_sources", 1000),
        source_dist_filter=eas_cfg.get("source_dist_filter", "none"),
        source_dist_pct=eas_cfg.get("source_dist_pct", 0.5),
        batch_size=eas_cfg.get("batch_size", 8),
        temperature=eas_cfg.get("temperature", 0.7),
        repetition_penalty=eas_cfg.get("repetition_penalty", 1.0),
        best_of_n=eas_cfg.get("best_of_n", 1),
        n_per_category=eas_cfg.get("n_per_category", 200),
        seed=seed,
    )

    n_test_inter_fixed = len(unseen_inter_texts)
    n_test_inter_moved = len(all_inter_texts) - n_train_inter
    print(f"\nMethods: ['baseline', 'elm_adaptive_split']")
    print(f"Split: {n_train_inter} train inter / {n_test_inter_moved} moved to test")
    print(f"Test set per iter: {n_test_inter_moved} moved + {n_test_inter_fixed} unseen = "
          f"up to {n_test_inter_moved + n_test_inter_fixed} inter")
    print(f"Bootstrap: B={B}, K={K}, seed={seed}")

    # ── resume from checkpoint if requested ──────────────────────────────────
    resume_results = None
    if resume:
        checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.json"),
                             key=lambda p: int(p.stem.split("_")[1]))
        if checkpoints:
            latest = checkpoints[-1]
            print(f"\n[Resume] Loading checkpoint: {latest.name}")
            with open(latest) as f:
                resume_results = json.load(f)
        else:
            print("\n[Resume] No checkpoint found, starting from scratch.")

    # ── run split bootstrap ───────────────────────────────────────────────────
    results = split_bootstrap_eval(
        all_inter_texts    = all_inter_texts,
        all_inter_embs     = all_inter_embs,
        X_noninter_train   = X_noninter_train,
        y_noninter_train   = y_noninter_train,
        X_unseen_inter     = X_unseen_inter,
        y_unseen_inter     = y_unseen_inter,
        X_test_noninter    = X_test_noninter,
        y_test_noninter    = y_test_noninter,
        n_train_inter      = n_train_inter,
        B                  = B,
        K                  = K,
        seed               = seed,
        eas_ctx            = eas_ctx,
        emb_model          = model,
        checkpoint_dir     = checkpoint_dir,
        checkpoint_every   = boot_cfg.get("checkpoint_every", 100),
        resume_results     = resume_results,
    )

    # ── save elm_adaptive_split generated texts ──────────────────────────────
    if eas_ctx.get("aug_records"):
        pd.DataFrame(eas_ctx["aug_records"]).to_csv(
            out_dir / "elm_adaptive_split_generated.csv", index=False
        )

    # ── save raw per-iteration CSVs ───────────────────────────────────────────
    for method, iters in results.items():
        df = pd.DataFrame(iters)
        df.index.name = "iter"
        df.to_csv(out_dir / f"bootstrap_{method}_results.csv")

    # ── summary stats ─────────────────────────────────────────────────────────
    summary = summarise_bootstrap(results)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── comparison table ──────────────────────────────────────────────────────
    rows = []
    for method, s in summary.items():
        row = {"method": method}
        for metric, stats in s.items():
            row[f"{metric}_mean"]  = round(stats["mean"],  4)
            row[f"{metric}_std"]   = round(stats["std"],   4)
            row[f"{metric}_ci_lo"] = round(stats["ci_lo"], 4)
            row[f"{metric}_ci_hi"] = round(stats["ci_hi"], 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "comparison_table.csv", index=False)

    # ── paired t-tests ────────────────────────────────────────────────────────
    ttests = pairwise_ttest(results)
    with open(out_dir / "pairwise_ttest.json", "w") as f:
        json.dump(ttests, f, indent=2)

    # ── augmentation quality (no static CSV-loaded pool for this method — empty) ──
    with open(out_dir / "augmentation_quality.json", "w") as f:
        json.dump({}, f, indent=2)

    # ── console summary ───────────────────────────────────────────────────────
    key_metrics = [
        "intersectional_f1", "intersectional_recall",
        "intersectional_precision", "f1_macro",
    ]
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY  (split bootstrap)")
    print("=" * 60)
    for method, s in summary.items():
        print(f"\n[{method}]")
        for m in key_metrics:
            if m in s:
                v = s[m]
                print(
                    f"  {m:28s} {v['mean']:.4f} ± {v['std']:.4f}"
                    f"  95%CI [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]"
                )

    print(f"\nAll outputs saved to: {out_dir.resolve()}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adaptive Steering (ELM-AS main method) bootstrap evaluation"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--B", type=int, default=None,
        help="Override bootstrap iterations (e.g. 10 for quick test)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from the latest checkpoint in <output.dir>/checkpoints/",
    )
    args = parser.parse_args()
    main(args.config, B_override=args.B, resume=args.resume)
