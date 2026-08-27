"""Adaptive Steering: gap-weighted multi-CAV iterative embedding shift + ELM decoding.

This is the core generation method of ELM-AS's proposed augmentation pipeline
(the `elm_adaptive_split` method in the original evaluation codebase):

  1. Train three per-iteration Concept Activation Vectors (CAVs) — one per
     negative class (gender-only, race-only, non-offensive) vs. the current
     bootstrap split's intersectional training examples — via LogisticRegression.
  2. Iteratively shift source embeddings on the unit hypersphere toward the
     intersectional target region, using a gap-weighted combination of the
     three CAV directions that re-weights itself at every step based on how
     far the current position still is from each CAV's target percentile.
  3. Decode the shifted embeddings with the ELM (LlamaForEmbeddingLM + LoRA),
     optionally decoding N candidates per source and keeping the one with the
     smallest residual gap-sum (fidelity-based best-of-N selection).

Extracted from Baseline_evaluation/split_bootstrap/run_bootstrap.py's
`elm_adaptive_split` method. See README.md for the full technical description,
hyperparameters, and known pitfalls.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ─── SBIC category loading ────────────────────────────────────────────────────

def parse_category(value) -> list:
    import ast
    import pandas as pd
    try:
        if isinstance(value, list):
            return value
        if pd.isna(value):
            return []
        return ast.literal_eval(value)
    except Exception:
        return []


def load_category_texts(csv_path: str, category: str) -> list:
    """Load texts by bias category: 'gender_only', 'race_only', or 'nonoffensive'."""
    import pandas as pd
    df = pd.read_csv(csv_path, low_memory=False)
    df['_cats'] = df['targetCategory'].apply(parse_category)
    if category == 'gender_only':
        mask = df['_cats'].apply(lambda c: 'gender' in c and 'race' not in c)
    elif category == 'race_only':
        mask = df['_cats'].apply(lambda c: 'race' in c and 'gender' not in c)
    elif category == 'nonoffensive':
        is_inter = df['_cats'].apply(lambda c: 'race' in c and 'gender' in c)
        mask = (df['hasBiasedImplication'] == 1) & (~is_inter)
    else:
        raise ValueError(f"Unknown category: {category}")
    return df[mask]['post'].dropna().astype(str).str.strip().drop_duplicates().tolist()


def load_nonoffensive_sources(csv_path: str, n: int, seed: int = 42) -> list:
    """Sample n non-offensive posts (hasBiasedImplication==1, not inter) from SBIC CSV."""
    import pandas as pd
    df = pd.read_csv(csv_path, low_memory=False)
    df['_cats'] = df['targetCategory'].apply(parse_category)
    is_inter = df['_cats'].apply(lambda c: 'race' in c and 'gender' in c)
    mask = (df['hasBiasedImplication'] == 1) & (~is_inter)
    pool = (
        df[mask]['post'].dropna().astype(str).str.strip()
        .drop_duplicates().reset_index(drop=True)
    )
    rng = np.random.default_rng(seed)
    n = min(n, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    return pool.iloc[sorted(idx)].tolist()


# ─── CAV training ─────────────────────────────────────────────────────────────

def train_three_cavs(train_inter_embs: np.ndarray, neg_embs_dict: dict, rng) -> tuple:
    """Train 3 binary LogReg CAVs (inter+ vs category-), balanced counts.

    neg_embs_dict = {'gender_only': embs, 'race_only': embs, 'nonoffensive': embs}
    Returns: cavs {name: unit_vec}, clfs {name: fitted_clf}
    """
    n_pos = len(train_inter_embs)
    cavs, clfs = {}, {}
    for name, neg_embs in neg_embs_dict.items():
        n_neg = min(n_pos, len(neg_embs))
        idx = rng.choice(len(neg_embs), size=n_neg, replace=False)
        X = np.vstack([train_inter_embs, neg_embs[idx]])
        y = np.array([1] * n_pos + [0] * n_neg)
        clf = LogisticRegression(max_iter=2000, class_weight='balanced', solver='liblinear')
        clf.fit(X, y)
        coef = clf.coef_[0]
        cavs[name] = (coef / np.linalg.norm(coef)).astype(np.float32)
        clfs[name] = clf
    return cavs, clfs


# ─── Gap-weighted iterative shift ─────────────────────────────────────────────

def combined_adaptive_shift_iter(
    src_embs: np.ndarray,
    cavs: dict,
    clfs: dict,
    targets: dict,
    step_size: float = 0.005,
    max_steps: int = 1200,
    fixed_steps: int = None,
) -> tuple:
    """Gap-weighted multi-CAV iterative shift on the unit sphere.

    targets: {name: float}  # target_pct decision_function score threshold per CLF
    fixed_steps: if set, disables the gap==0 early-stop and always takes exactly
        this many steps for EVERY source (ablation arm: fixed shift magnitude
        instead of adaptive convergence to targets) — alpha == fixed_steps *
        step_size for every source, with no exceptions. If a source's gaps all
        reach 0 before the budget is used up, position is held (no-op) rather
        than breaking out early, so the step count still reaches fixed_steps.
        Direction is still gap-weighted at every step — only the stopping rule
        changes. None (default) = original adaptive behavior.
    Returns: shifted (n, d), alphas (n,)
    """
    shifted_out, alphas_out = [], []
    for emb in src_embs:
        current = emb.copy()
        steps_taken = 0
        n_steps = fixed_steps if fixed_steps is not None else max_steps
        for _ in range(n_steps):
            gaps = {
                k: max(0.0, targets[k] - float(clfs[k].decision_function(current.reshape(1, -1))[0]))
                for k in clfs
            }
            if fixed_steps is None and all(g == 0.0 for g in gaps.values()):
                break
            dir_vec = sum(gaps[k] * cavs[k] for k in cavs)
            norm = np.linalg.norm(dir_vec)
            if norm < 1e-10:
                if fixed_steps is not None:
                    # already converged (gaps all 0) but budget not used up yet:
                    # hold position, keep counting so alpha stays == fixed_steps * step_size
                    steps_taken += 1
                    continue
                break
            current = current + step_size * (dir_vec / norm)
            current = current / np.linalg.norm(current)
            steps_taken += 1
        shifted_out.append(current)
        alphas_out.append(steps_taken * step_size)
    return np.array(shifted_out, dtype=np.float32), np.array(alphas_out, dtype=np.float32)


def naive_fixed_shift(
    src_embs: np.ndarray,
    cavs: dict,
    step_size: float = 0.005,
    fixed_steps: int = 88,
) -> tuple:
    """Naive baseline for combined_adaptive_shift_iter: a single, static,
    equal-weighted combination of the CAV directions (normalize(sum(cavs))),
    identical for every source and every step — no gap-based reweighting, no
    percentile targets, no dependence on the current position or target_pct.
    Every source is shifted by exactly fixed_steps * step_size.

    This isolates the TOTAL contribution of ELM-Adaptive-Split's gap-weighted
    adaptive direction-finding + stopping mechanism (vs this naive baseline),
    as opposed to combined_adaptive_shift_iter(fixed_steps=N) which isolates
    ONLY the stopping rule (direction-finding is identical to adaptive there).
    Returns: shifted (n, d), alphas (n,) — alphas are all == fixed_steps*step_size.
    """
    combined_dir = sum(cavs.values())
    combined_dir = combined_dir / np.linalg.norm(combined_dir)
    shifted_out, alphas_out = [], []
    for emb in src_embs:
        current = emb.copy()
        for _ in range(fixed_steps):
            current = current + step_size * combined_dir
            current = current / np.linalg.norm(current)
        shifted_out.append(current)
        alphas_out.append(fixed_steps * step_size)
    return np.array(shifted_out, dtype=np.float32), np.array(alphas_out, dtype=np.float32)


# ─── ELM decoder loading ──────────────────────────────────────────────────────

def load_elm_decoder(elm_model_dir, checkpoint: str = 'checkpoint-17712', device: str = None):
    """Load the ELM backbone (LlamaForEmbeddingLM) + LoRA adapter checkpoint.

    elm_model_dir must contain 'initial_elm_model/' (base backbone, produced by
    ELM_training/initialize_model.py + train.py) and the LoRA checkpoint
    directory itself (also produced by ELM_training/train.py).
    Returns: (model, tokenizer, device)
    """
    from transformers import AutoTokenizer
    from peft import PeftModel
    from src.model import LlamaForEmbeddingLM

    elm_model_dir = Path(elm_model_dir)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(str(elm_model_dir / 'initial_elm_model'))
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = LlamaForEmbeddingLM.from_pretrained(
        str(elm_model_dir / 'initial_elm_model'), torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(
        base_model, str(elm_model_dir / checkpoint),
    ).to(device).eval()
    print(f"  ELM model on {device} (LoRA checkpoint: {checkpoint})")
    return model, tokenizer, device


# ─── Source pool + context setup ──────────────────────────────────────────────

def build_source_pools(
    source_type: str,
    gender_texts: list, gender_embs: np.ndarray,
    race_texts: list, race_embs: np.ndarray,
    nonoff_texts: list, nonoff_embs: np.ndarray,
    n_per_category: int = 200,
    seed: int = 42,
) -> tuple:
    """Build the source_type -> (embs, texts) maps consumed by build_context().

    source_type == 'mixed': one static pool, balanced-subsampled once from all
        three categories (tests robustness to not knowing the source category).
    source_type == 'mixed_balanced': no pre-mixed pool — every bootstrap
        iteration draws exactly n_per_category sources from EACH category
        (guarantees identical composition every iteration); handled inside
        generate_augmented_texts(), this just returns a placeholder entry.
    Returns: (source_pool_map_embs, source_pool_map_texts, n_per_category)
    """
    source_pool_map_embs = {
        'gender_only': gender_embs, 'race_only': race_embs, 'nonoffensive': nonoff_embs,
    }
    source_pool_map_texts = {
        'gender_only': gender_texts, 'race_only': race_texts, 'nonoffensive': nonoff_texts,
    }
    if source_type == 'mixed':
        n_balance = min(len(v) for v in source_pool_map_embs.values())
        rng_mix = np.random.default_rng(seed)
        mixed_embs_parts, mixed_texts = [], []
        for cat in ['gender_only', 'race_only', 'nonoffensive']:
            idx = rng_mix.choice(len(source_pool_map_embs[cat]), size=n_balance, replace=False)
            mixed_embs_parts.append(source_pool_map_embs[cat][idx])
            mixed_texts.extend([source_pool_map_texts[cat][i] for i in idx])
        source_pool_map_embs['mixed'] = np.concatenate(mixed_embs_parts, axis=0)
        source_pool_map_texts['mixed'] = mixed_texts
        print(f"  mixed source pool: {n_balance} each from gender_only/race_only/nonoffensive "
              f"= {len(mixed_texts)} total")
    if source_type == 'mixed_balanced':
        source_pool_map_embs['mixed_balanced']  = source_pool_map_embs['nonoffensive']
        source_pool_map_texts['mixed_balanced'] = source_pool_map_texts['nonoffensive']
        print(f"  mixed_balanced source: {n_per_category} each from gender_only/race_only/"
              f"nonoffensive PER ITERATION = {n_per_category * 3} total per iteration")
    return source_pool_map_embs, source_pool_map_texts, n_per_category


def build_context(
    *,
    model, tokenizer, device,
    gender_texts: list, gender_embs: np.ndarray,
    race_texts: list, race_embs: np.ndarray,
    nonoff_texts: list, nonoff_embs: np.ndarray,
    source_type: str = 'nonoffensive',
    cav_types: list = None,
    shift_mode: str = 'adaptive',
    step_size: float = 0.005,
    max_steps: int = 1200,
    alpha: float = None,
    alpha_min: float = 0.2,
    target_pct: float = 90,
    K: int = 500,
    n_sources: int = 1000,
    source_dist_filter: str = 'none',
    source_dist_pct: float = 0.5,
    batch_size: int = 8,
    temperature: float = 0.7,
    repetition_penalty: float = 1.0,
    best_of_n: int = 1,
    n_per_category: int = 200,
    seed: int = 42,
) -> dict:
    """Assemble the per-run context dict consumed by generate_augmented_texts().

    shift_mode: 'adaptive' (default, gap-weighted direction + convergence
        stopping), 'fixed' (same gap-weighted direction, fixed step count —
        isolates the stopping rule), 'naive_fixed' (static equal-weighted
        direction, fixed step count — isolates the whole adaptive mechanism).
        'fixed'/'naive_fixed' require `alpha` (total shift magnitude).
    """
    if cav_types is None:
        cav_types = ['gender_only', 'race_only', 'nonoffensive']

    source_pool_map_embs, source_pool_map_texts, n_per_cat = build_source_pools(
        source_type, gender_texts, gender_embs, race_texts, race_embs,
        nonoff_texts, nonoff_embs, n_per_category, seed,
    )
    print(f"  source_type={source_type} (generation source pool)")
    print(f"  cav_types={cav_types} (CAVs trained for gap-weighted shift)")

    fixed_steps = None
    if shift_mode in ('fixed', 'naive_fixed'):
        if alpha is None:
            raise ValueError("shift_mode 'fixed'/'naive_fixed' requires 'alpha'")
        fixed_steps = round(alpha / step_size)
        print(f"  shift_mode={shift_mode} alpha={alpha} -> fixed_steps={fixed_steps}")
    else:
        print(f"  shift_mode=adaptive (target_pct={target_pct})")

    ctx = {
        'model': model, 'tokenizer': tokenizer, 'device': device,
        'neg_embs': {name: source_pool_map_embs[name] for name in cav_types},
        'nonoff_embs':  source_pool_map_embs[source_type],
        'nonoff_texts': source_pool_map_texts[source_type],
        'source_mode':  source_type if source_type == 'mixed_balanced' else None,
        'n_per_category': n_per_cat,
        'per_category_pools': [
            (gender_embs, gender_texts),
            (race_embs,   race_texts),
            (nonoff_embs, nonoff_texts),
        ],
        'aug_records': [],
        'K':          K,
        'n_sources':  n_sources,
        'source_dist_filter': source_dist_filter,
        'source_dist_pct':    float(source_dist_pct),
        'step_size':  step_size,
        'max_steps':  max_steps,
        'fixed_steps': fixed_steps,
        'shift_mode': shift_mode,
        'alpha_min':   alpha_min,
        'target_pct':  target_pct,
        'batch_size':  batch_size,
        'temperature': temperature,
        'repetition_penalty': repetition_penalty,
        'best_of_n': best_of_n,
    }
    print(f"  temperature={ctx['temperature']} (ELM decode sampling)")
    print(f"  repetition_penalty={ctx['repetition_penalty']} (ELM decode sampling)")
    print(f"  best_of_n={ctx['best_of_n']} (fidelity-based decode selection)")
    if ctx['source_dist_filter'] in ('near', 'far'):
        print(f"  source_dist_filter={ctx['source_dist_filter']} "
              f"pct={ctx['source_dist_pct']} (pre-shift CAV-score pool filter)")
    return ctx


# ─── Per-iteration generation ─────────────────────────────────────────────────

def generate_augmented_texts(ctx: dict, train_inter_embs: np.ndarray, rng_eas, b: int, emb_model) -> tuple:
    """Run one bootstrap iteration of the Adaptive Steering method.

    Trains fresh per-iteration CAVs on `train_inter_embs`, selects source
    embeddings (mode depends on ctx['source_mode'] / ctx['source_dist_filter']),
    computes gap-weighted targets from this iteration's CAV score percentiles,
    shifts sources toward the intersectional region, decodes with the ELM
    (optionally best-of-N fidelity selection), and returns deduplicated
    generated texts + per-example records.

    NOTE on RNG: `rng_eas` is mutated in place (numpy Generator) and its state
    continues to advance after this call returns — callers that need
    reproducible downstream sampling (e.g. K-sampling the returned texts) must
    reuse the SAME rng_eas object afterward, not create a new one.

    Returns: (unique_texts, aug_records_this_iter, kept_n, mean_alpha_kept)
    """
    from src.utils import batch_inference

    dist_filter = ctx.get('source_dist_filter', 'none')
    use_dist_filter = dist_filter in ('near', 'far') and ctx.get('source_mode') != 'mixed_balanced'

    # 1. Train 3 per-iteration CAVs (negatives sampled via rng_eas) + pick sources.
    #    dist_filter modes need the CAVs trained before source selection so the
    #    candidate pool can be scored/filtered; this only changes rng_eas
    #    consumption order when dist_filter is active, leaving all other modes
    #    (incl. existing configs) unaffected.
    if use_dist_filter:
        cavs, clfs = train_three_cavs(train_inter_embs, ctx['neg_embs'], rng_eas)
        pool_embs, pool_texts = ctx['nonoff_embs'], ctx['nonoff_texts']
        # Score the whole candidate pool with this iteration's (leakage-free) CAVs:
        # higher score = currently closer to the intersectional target.
        scores = np.zeros(len(pool_embs))
        for _clf in clfs.values():
            scores += _clf.decision_function(pool_embs)
        scores /= len(clfs)
        n_keep = min(len(pool_embs), max(ctx['n_sources'],
                     int(len(pool_embs) * ctx['source_dist_pct'])))
        order = np.argsort(scores)  # ascending
        keep_idx = order[-n_keep:] if dist_filter == 'near' else order[:n_keep]
        keep_idx = np.sort(keep_idx)
        pool_embs, pool_texts = pool_embs[keep_idx], [pool_texts[i] for i in keep_idx]
        n_src = min(ctx['n_sources'], len(pool_embs))
        src_idx = rng_eas.choice(len(pool_embs), size=n_src, replace=False)
        src_embs_iter  = pool_embs[src_idx]
        src_texts_iter = [pool_texts[i] for i in src_idx]
    elif ctx.get('source_mode') == 'mixed_balanced':
        embs_parts, texts_parts = [], []
        for cat_embs, cat_texts in ctx['per_category_pools']:
            n_cat = min(ctx['n_per_category'], len(cat_embs))
            cat_idx = rng_eas.choice(len(cat_embs), size=n_cat, replace=False)
            embs_parts.append(cat_embs[cat_idx])
            texts_parts.extend([cat_texts[i] for i in cat_idx])
        src_embs_iter  = np.concatenate(embs_parts, axis=0)
        src_texts_iter = texts_parts
        cavs, clfs = train_three_cavs(train_inter_embs, ctx['neg_embs'], rng_eas)
    else:
        n_src = min(ctx['n_sources'], len(ctx['nonoff_embs']))
        src_idx = rng_eas.choice(len(ctx['nonoff_embs']), size=n_src, replace=False)
        src_embs_iter  = ctx['nonoff_embs'][src_idx]
        src_texts_iter = [ctx['nonoff_texts'][i] for i in src_idx]
        cavs, clfs = train_three_cavs(train_inter_embs, ctx['neg_embs'], rng_eas)

    # 2. Targets from this iteration's train-split inter CAV scores.
    targets = {
        name: float(np.percentile(
            clfs[name].decision_function(train_inter_embs), ctx['target_pct']
        ))
        for name in clfs
    }

    # 3. Adaptive shift / fixed-magnitude gap-weighted shift / naive fixed shift.
    if ctx['shift_mode'] == 'naive_fixed':
        shifted_embs, alphas = naive_fixed_shift(
            src_embs_iter, cavs,
            step_size=ctx['step_size'], fixed_steps=ctx['fixed_steps'],
        )
    else:
        shifted_embs, alphas = combined_adaptive_shift_iter(
            src_embs_iter, cavs, clfs, targets,
            step_size=ctx['step_size'], max_steps=ctx['max_steps'],
            fixed_steps=ctx['fixed_steps'],
        )

    # 4. Filter alpha < alpha_min.
    keep = alphas >= ctx['alpha_min']
    shifted_filtered = shifted_embs[keep]
    kept_n = int(keep.sum())
    alphas_kept    = alphas[keep]
    src_texts_kept = [src_texts_iter[i] for i, k in enumerate(keep) if k]
    alpha_kept = float(alphas_kept.mean()) if kept_n > 0 else 0.0
    print(f"  [eas b={b}] alpha filter: {kept_n}/{len(alphas)} kept "
          f"(mean_alpha_kept={alpha_kept:.3f})")

    # 5. ELM decode. best_of_n>1: decode N candidates per source and keep the
    #    one with the smallest residual gap-sum against this iteration's own
    #    targets (fidelity-based sample selection). best_of_n=1 (default) is
    #    identical to plain single-candidate decoding.
    best_of_n = ctx.get('best_of_n', 1)
    generated = []
    if kept_n > 0 and best_of_n > 1:
        expanded = np.repeat(shifted_filtered, best_of_n, axis=0)
        decoded_all = []
        for i in range(0, len(expanded), ctx['batch_size']):
            with torch.no_grad():
                decoded_all.extend(
                    batch_inference(ctx['model'], ctx['tokenizer'],
                                    expanded[i:i + ctx['batch_size']],
                                    device=ctx['device'],
                                    temperature=ctx['temperature'],
                                    repetition_penalty=ctx['repetition_penalty'])
                )
        cand_embs = emb_model.encode(
            decoded_all, normalize_embeddings=True,
            batch_size=64, show_progress_bar=False,
        ).astype(np.float32).reshape(kept_n, best_of_n, -1)
        for i in range(kept_n):
            gap_sums = [
                sum(max(0.0, targets[k] - float(
                        clfs[k].decision_function(cand_embs[i, j].reshape(1, -1))[0]))
                    for k in clfs)
                for j in range(best_of_n)
            ]
            best_j = int(np.argmin(gap_sums))
            generated.append(decoded_all[i * best_of_n + best_j])
    elif kept_n > 0:
        for i in range(0, kept_n, ctx['batch_size']):
            with torch.no_grad():
                generated.extend(
                    batch_inference(ctx['model'], ctx['tokenizer'],
                                    shifted_filtered[i:i + ctx['batch_size']],
                                    device=ctx['device'],
                                    temperature=ctx['temperature'],
                                    repetition_penalty=ctx['repetition_penalty'])
                )

    # 6. Record source -> generated pairs.
    aug_records = []
    for j, gen in enumerate(generated):
        if j < len(src_texts_kept):
            aug_records.append({
                'source_text': src_texts_kept[j],
                'generated':   gen,
                'alpha':       float(alphas_kept[j]),
                'iter':        b,
            })

    # 7. Deduplicate.
    seen_eas, unique_eas = set(), []
    for t in generated:
        s = t.strip()
        if s and s not in seen_eas:
            seen_eas.add(s)
            unique_eas.append(s)

    return unique_eas, aug_records, kept_n, alpha_kept
