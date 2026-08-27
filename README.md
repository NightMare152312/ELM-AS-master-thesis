# ELM_AS

## ELM_training

`ELM_training/` 是 ELM（Embedding Language Model）從零開始訓練的**可重現程式碼包**：把原本分散在多個專案（來源於家瑄學長提供的 `open-elm-main`、`Pubmed_200K_RCT-main` 的 notebook、`Baseline_evaluation`）裡的初始化 / 資料集準備 / 訓練程式碼整理成一組獨立可跑的腳本。**不含模型權重、checkpoint、embedding 快取等大型檔案** —— 這些請依下方步驟自行產生。

ELM-AS的任務是 SBIC.v2 的 **embedding→post** 生成：把一則貼文（post）用 sentence embedding 表示，訓練 ELM 在給定該 embedding 時把原文生成回來。

### 目錄結構

```
ELM_training/
├── requirements.txt
├── src/
│   ├── model.py         # LlamaForEmbeddingLM：把 domain embedding 投影後注入 <emb_token> 位置
│   ├── model_gemma.py   # 同機制的 Gemma backbone 版本（備用，未在本流程實際使用）
│   └── utils.py         # collate function、batch_inference 等輔助函式
├── initialize_model.py  # step 1：從 base Llama causal-LM 建立 ELM（adapter 隨機初始化）
├── prepare_dataset.py   # step 2：SBIC CSV -> HuggingFace encoded_train/dev/test
├── train.py              # step 3：Phase 2 訓練（adapter + LoRA(q_proj,k_proj)，實際驗證過的主要流程）
└── p1_train.py           # 選用：Phase 1 訓練（只訓練 adapter，其餘凍結）
```

### 環境建置

```bash
conda create -n ELM python=3.11 -y
conda activate ELM
pip install -r ELM_training/requirements.txt
```

版本鎖定的原因見 `requirements.txt` 內註解：`transformers` 必須 `>=5.x`，否則 `google/embeddinggemma-300m` 會靜默退化成 causal attention，embedding 品質下降但不會報錯（已於本專案實測驗證過差異）。

### 前置資料

1. **base 模型**：`meta-llama/Meta-Llama-3.1-8B-Instruct`（需要 HF 帳號並申請存取權限）
2. **embedding 模型**：`google/embeddinggemma-300m`（`sentence-transformers` 會自動下載）
3. **SBIC.v2 CSV**：Social Bias Inference Corpus v2（Sap et al., 2020）。程式只需要一個含 `post` 欄位的 CSV，訓練/驗證/測試各一份。本工作區內已有一份可用的複本在 `Baseline_evaluation/data/SBIC.v2/`。

### 使用步驟

**Step 1 — 初始化 ELM（只需執行一次）**

```bash
cd ELM_training
python initialize_model.py \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --dim_embed_domain 768 \
    --output_dir ./initial_elm_model
```

輸出 `./initial_elm_model/`：backbone 權重與 base 模型逐層相同，domain-embedding adapter（`Linear(768→2048)→ReLU→Linear(2048→4096)`）隨機初始化。後續所有訓練都從這裡開始。

**Step 2 — 準備資料集**

```bash
python prepare_dataset.py \
    --train_csv /path/to/SBIC.v2.agg.trn.csv \
    --dev_csv   /path/to/SBIC.v2.agg.dev.csv \
    --test_csv  /path/to/SBIC.v2.agg.tst.csv \
    --tokenizer_path ./initial_elm_model \
    --out_dir ./data/encoded_100pct
```

要做資料量 ablation（例如 50%），加 `--frac 0.5 --seed 42` 即可；`--seed` 固定就能重現同一批抽樣，抽中的原始列也會另存一份 CSV 供稽核。腳本會自動驗證 tokenizer 是否為 ELM tokenizer（檢查兩個保留特殊 token 的 id），避免誤用 embedding 模型自己的 tokenizer。

**Step 3 — 訓練**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --datahome ./data/encoded_100pct/ \
    --output_dir ./output/run1 \
    --checkpoint_path ./initial_elm_model \
    --batch_size 2
```

`--datahome` 結尾要有斜線，資料夾底下需含 `encoded_train/`、`encoded_dev/`。

### 復現時注意的事情

1. **多 GPU 機器一定要設 `CUDA_VISIBLE_DEVICES=0`。** `LlamaForEmbeddingLM.forward()` 用 `domain_embeddings` 這個自訂的 Python list 傳遞 embedding（不是規則張量）。這支腳本沒有用 `torchrun`/`accelerate` 啟動，如果有 2 張以上 GPU 可見，HuggingFace `Trainer` 會自動用舊式 `nn.DataParallel` 包住模型，而 `DataParallel` 的自動 scatter 機制沒辦法正確切分這個 list，會直接炸 `RuntimeError: CUDA error: an illegal memory access was encountered`。限制成單卡可見，`Trainer` 就不會誤觸發 `DataParallel`。
2. **`optim` 要手動指定 `adamw_torch_fused`。** 這是為了對齊本專案先前訓練的 checkpoint（`training_args.bin` 裡記錄的優化器）；目前版本的 `transformers`（5.x）預設是 `adamw_torch`，不會自動變成 fused 版本，需要在 `--optim` 明確指定（`train.py` 已經把它設成預設值）。
3. **embedding 一定要做 L2 normalize。** `prepare_dataset.py` 呼叫 `SentenceTransformer.encode(..., normalize_embeddings=True)`，這點務必維持一致 —— domain-embedding adapter 只是一個沒有正規化層的 2 層 MLP，對輸入的 scale 不是不變的,訓練與之後任何推論、CAV 操作都必須用同一個 norm 慣例，否則 adapter 會看到訓練時沒見過的輸入分布。
4. **`p1_train.py` 的資料夾命名做了修正。** 原始 `open-elm-main` 版本的 `p1_train.py` 讀取的是 `encoded_training`（多了 `ing`），跟 `train.py`、`prepare_dataset.py` 產生的 `encoded_train` 對不上，是一個從未被實際跑過而暴露出來的死路徑。這裡已經修正成 `encoded_train`，並在重構後的路徑上重新跑過 smoke test 驗證：adapter-only 凍結邏輯正確生效（可訓練參數 9,967,616 / 8,040,228,864，遠小於 Phase 2 LoRA 版本的 16.7M）、資料路徑讀取正常。

### 參考基準

| 訓練資料量 | max_steps（8 epoch, batch_size=2, grad_accum=8） | 實測耗時（單張 GPU） | 全程平均 train_loss |
|---|---|---|---|
| 35,424 筆（100%） | 17,712 | ≈2.46 小時 | ≈1.57 |
| 17,712 筆（50%） | 8,856 | ≈73 分鐘 | ≈1.58 |

### 不在這個資料夾裡的東西

- **模型權重 / checkpoint / embedding 快取**：`initial_elm_model/`、LoRA checkpoint、`.npy`/`.pkl` embedding 快取都不包含在內，請照上面步驟自行產生。
- **下游評估與 CAV 引導生成**：屬於 `ELM_AS/Adaptive_steering/` 與 `Baseline_evaluation/` 的範疇，不在本資料夾。
- **PubMed 多任務（abstract/section/PLS/commonality/difference）版本的訓練資料準備**：`prepare_dataset.py` 目前只涵蓋 SBIC 的 embedding→post 單一任務，這是本專案實際驗證過、目前在用的版本；PubMed 多任務版本存在於 `Pubmed_200K_RCT-main/prepare_hf_dataset_SBIC.ipynb` 的其他 cell，未整理進來。

---

## Adaptive_steering

`Adaptive_steering/` 是 ELM-AS 論文提出的**主方法** 的獨立可重現程式碼包：對 SBIC 交叉性偏見偵測任務，用 **per-iteration CAV 訓練 + gap-weighted 多超平面迭代位移 + ELM 解碼** 三個元件產生增強文本，訓練下游多標籤分類器。

### 目錄結構

```
Adaptive_steering/
├── requirements.txt
├── src/
│   ├── model.py             # LlamaForEmbeddingLM（與 ELM_training/src/model.py 逐位元組相同）
│   └── utils.py              # batch_inference 等輔助函式（與 ELM_training/src/utils.py 相同）
├── adaptive_steering.py       # 核心方法：CAV 訓練、gap-weighted 迭代位移、ELM 解碼（含 best-of-N）
├── run_evaluation.py          # Split-bootstrap 評估流程：baseline（無增強）vs elm_adaptive_split
└── config.yaml                # 主方法的預設設定（對應論文回報的 B=100 結果）
```

### 環境建置

```bash
conda create -n ELM python=3.11 -y
conda activate ELM
pip install -r Adaptive_steering/requirements.txt
```

版本鎖定原因見 `requirements.txt` 內註解：`sentence-transformers`/`transformers`/`peft` 三者的版本必須互相搭配，否則 `google/embeddinggemma-300m` 會靜默退化成 causal attention（不報錯，但 embedding 品質下降，已實測驗證過差異）。

### 前置資料

1. **ELM 模型**：`initial_elm_model/`（基座）+ LoRA checkpoint（例如 `checkpoint-17712/`）。這兩者由上面的 `ELM_training/` 產生——本資料夾**不含**這些權重檔案，`config.yaml` 的 `elm_adaptive_split.elm_model_dir` 需指向包含它們的目錄（預設指向 `Baseline_evaluation/ELM/`，因為目前的權重仍放在那裡）。
2. **SBIC.v2 CSV**：`SBIC.v2.agg.trn.csv` / `.tst.csv` / `.dev.csv`，需含 `post`、`targetCategory`、`hasBiasedImplication` 欄位。`config.yaml` 預設指向 `Baseline_evaluation/data/SBIC.v2/`。
3. **embedding 模型**：`google/embeddinggemma-300m`（`sentence-transformers` 自動下載）。

### 方法說明

**任務定義**：SBIC 貼文的多標籤二元分類：`gender_bias`（`targetCategory` 含 `"gender"`）、`race_bias`（含 `"race"`）。四種輸出類別中 `[1,1]`（交叉性，race ∧ gender 同時）是主要優化目標；`[0,0]` 為無偏見（`hasBiasedImplication==1`，欄位語義與欄位名稱相反）。

訓練集（`SBIC.v2.agg.trn.csv`）統計：交叉性 184 筆、僅 gender 3,351 筆、僅 race 3,699 筆、無偏見來源池 ~1,920+ 筆（去重後）。固定測試集（tst+dev）：未見過的交叉性 76 筆。

**1. Embedding**：所有文本以 `google/embeddinggemma-300m`（SentenceTransformer，`normalize_embeddings=True`）編碼為 768 維、L2-normalized、位於單位超球面上的向量，編碼結果快取為 `.npy`。

**2. ELM 解碼器**：`LlamaForEmbeddingLM`（Llama-3.1-8B 骨幹）+ LoRA（`r=16, alpha=32, dropout=0.05, target_modules=[q_proj,k_proj]`）。給定一個目標 embedding 向量，透過 `src/utils.py: batch_inference()`（`do_sample=True`）解碼出自然語言文本，不需要文字 prompt，直接以 embedding 作為條件輸入。

**3. 三個 Concept Activation Vector（CAV）**：每一輪 bootstrap 迭代都**重新訓練** 3 個獨立的二元 `LogisticRegression`，各自對比交叉性樣本（正類）與一種負類：

| CAV 名稱 | 正類 | 負類 | 負類池大小 |
|---|---|---|---|
| `gender_only` | 交叉性（92 筆，本輪訓練分割） | 僅 gender 偏見 | 3,351 |
| `race_only` | 交叉性（92 筆） | 僅 race 偏見 | 3,699 |
| `nonoffensive` | 交叉性（92 筆） | 無偏見 | ~1,920–2,000 |

每個 CAV 的負類都下採樣到與正類數量相等（`n_neg = min(n_pos, len(neg_pool))`），確保 92-vs-92 的平衡訓練集。CAV 只使用**本輪訓練分割**的 92 筆交叉性樣本，測試分割的 92 筆從不參與，避免 leakage（`adaptive_steering.py: train_three_cavs`）。分類器係數 L2-normalize 後即為 CAV 方向。

**4. Gap-Weighted 迭代位移**：每個來源 embedding 在單位球面上迭代位移，每一步依「目前分數距離目標還差多少（gap）」動態加權三個 CAV 方向：

```
gap_k   = max(0, target_k − clf_k.decision_function(current))
dir_vec = Σ_k gap_k · cav_k
current ← normalize(current + step_size · dir_vec / ‖dir_vec‖)
```

直到三個 gap 同時歸零（每個分類器的分數都達到該分類器的目標門檻）或達到 `max_steps` 才停止（`adaptive_steering.py: combined_adaptive_shift_iter`）。目標門檻 `target_k` 是本輪訓練分割 92 筆交叉性樣本在 `clf_k` 上分數的第 `target_pct` 百分位數。位移總量 `alpha = steps_taken × step_size` 會被記錄，並可用 `alpha_min` 過濾掉幾乎沒有位移的樣本（預設 0，不過濾）。

`config.yaml` 的 `shift_mode` 也支援兩種消融用途的替代機制（皆需搭配 `alpha` 參數，固定步數，不做梯度式收斂判斷）：
- `fixed`：方向計算方式與 adaptive 相同（gap-weighted），但固定走 `alpha` 步，用來隔離「收斂停止規則」本身的貢獻。
- `naive_fixed`：方向固定為三個 CAV 的等權重平均（不做 gap 加權），同樣固定走 `alpha` 步，用來隔離整個 adaptive 機制（方向計算 + 停止規則）相對最簡單基準線的總貢獻。

**5. 來源文本池**：來源文本預設為訓練集中的無偏見貼文（`hasBiasedImplication==1` 且非交叉性），從 2,000 筆固定池中，每輪迭代重新隨機抽樣 `n_sources`（預設 1,000）筆。`source_type` 也可設為 `gender_only`／`race_only`／`mixed`（三類各取相同筆數混合成一個固定池）／`mixed_balanced`（每輪各類別各抽固定筆數，組成永遠等比例的來源）。

**6. ELM 解碼與 Best-of-N 選樣**：位移後的 embedding 送入 ELM 解碼。當 `best_of_n > 1` 時，每個來源解碼 N 個候選文本，重新編碼後用與位移相同的 gap-sum 公式評分，保留殘差最小（最貼近目標）的候選（fidelity-based selection）；`best_of_n=1`（預設）就是單一候選解碼。

**7. 下游分類器與評估**：生成文本去重後，抽樣 `K`（預設 500）筆加入訓練集（標記為 `[1,1]`），與固定的非交叉性訓練集 + 本輪 92 筆交叉性訓練樣本一起，訓練 `MultiOutputClassifier(LinearSVC(class_weight='balanced'))`。測試集為本輪另外 92 筆交叉性（held-out）+ 固定 76 筆未見過交叉性（tst+dev）+ 固定非交叉性測試集。主要指標為交叉性類別 `[1,1]` 的 F1（`Inter F1`），另回報 Recall/Precision/F1 Macro/Gender F1/Race F1/Hamming Loss/Jaccard。

**RNG 消耗順序（可重現性關鍵）**：

```
rng_split = np.random.default_rng(seed + b)            # 92/92 train-test 分割
rng_eas   = np.random.default_rng(seed + b + 200000)   # CAV 負例抽樣 + 來源抽樣 + K-抽樣
```

`rng_eas` 是同一個物件、依序被多個步驟消耗（CAV 訓練 → 來源選擇 → 生成文本的 K-抽樣），呼叫端（`run_evaluation.py`）必須重複使用同一個 `rng_eas`，不能中途重建，否則會破壞跟既有結果比較用的可重現性。當 `source_dist_filter` 啟用（`near`/`far`）時，CAV 訓練會被提前到來源抽樣**之前**執行（因為篩選來源池需要先有 CAV 分數）——這只會改變 `rng_eas` 在該模式下的消耗順序，其餘模式（含預設）完全不受影響。

### 使用步驟

```bash
cd Adaptive_steering

# Smoke test（B=2，確認環境與路徑正常）
python run_evaluation.py --B 2

# 正式執行（B=100，約 3.5–4 小時，視 best_of_n 而定）
nohup python run_evaluation.py > /tmp/adaptive_steering.log 2>&1 &

# 中斷後續跑
nohup python run_evaluation.py --resume > /tmp/adaptive_steering.log 2>&1 &
```

結果輸出到 `output.dir`（預設 `./results/`）：
- `bootstrap_baseline_results.csv` / `bootstrap_elm_adaptive_split_results.csv`（每輪指標）
- `summary.json`（mean/std/95% CI）
- `comparison_table.csv`、`pairwise_ttest.json`（paired t-test, Cohen's d）
- `elm_adaptive_split_generated.csv`（每輪的 source→generated 配對紀錄）

`config.yaml` 的 `elm_adaptive_split` 區塊：

| 欄位 | 預設值 | 說明 |
|---|---|---|
| `elm_model_dir` | `../../Baseline_evaluation/ELM` | 需含 `initial_elm_model/` 與 `elm_checkpoint` 指定的資料夾 |
| `elm_checkpoint` | `checkpoint-17712` | LoRA checkpoint 資料夾名稱（相對於 `elm_model_dir`） |
| `cav_types` | 三個都用 | 要訓練哪些類別的 CAV |
| `source_type` | `nonoffensive` | 生成來源池類別（`gender_only`/`race_only`/`nonoffensive`/`mixed`/`mixed_balanced`） |
| `shift_mode` | `adaptive` | `adaptive`/`fixed`/`naive_fixed`；後兩者需要 `alpha` |
| `target_pct` | 95 | 位移目標門檻的百分位數 |
| `n_sources` | 1000 | 每輪迭代抽樣的來源筆數 |
| `K` | 500 | 每輪加入訓練集的生成樣本數 |
| `best_of_n` | 1 | >1 時啟用 fidelity-based best-of-N 解碼選樣 |
| `temperature` / `repetition_penalty` | 0.7 / 1.0 | ELM 解碼抽樣參數 |

### 復現時注意的事情

1. **`sentence-transformers` 版本相容性**：見 `requirements.txt` 開頭註解——舊版本會靜默退化，不報錯但 embedding 品質下降（實測 cosine similarity 只剩 ~0.6–0.7）。
2. **`rng_eas` 必須被同一個物件持續消耗**：`generate_augmented_texts()` 內部會 mutate 傳入的 `rng_eas`；呼叫端接著用同一個物件做生成文本的 K-抽樣，才能重現既有結果（見上方「RNG 消耗順序」）。
3. **`combined_adaptive_shift_iter` 的 `fixed_steps` 分支**：早期版本在 gap 已收斂為 0 時仍會提早跳出迴圈，導致 `fixed_steps` 模式下不同來源實際走的步數不一致，破壞了「每個來源固定走 N 步」的消融設計。目前版本已修正為在該情況下原地不動（no-op）但持續計數，確保 `alpha == fixed_steps * step_size` 對每個來源都成立。
4. **多 GPU 機器需注意 checkpoint 路徑**：不同 `elm_checkpoint` 之間僅差在 LoRA adapter 權重，`initial_elm_model/`（基座）共用一份即可，不需要每個 checkpoint 各自複製一份基座。

### 參考基準

以下數字取自 `config.yaml` 預設設定（3-CAV、`target_pct=95`、`n_sources=1000`、`best_of_n=1`、`elm_checkpoint=checkpoint-17712`）B=100 的實際跑出結果，可用來檢查重現結果是否落在合理範圍：

| 方法 | Inter F1 | Inter Recall | Inter Precision | F1 Macro |
|---|---|---|---|---|
| `baseline`（無增強） | 0.3031 ± 0.0258 | 0.2313 ± 0.0238 | 0.4407 ± 0.0255 | 0.6757 ± 0.0067 |
| `elm_adaptive_split` | 0.4568 ± 0.0238 | 0.4808 ± 0.0312 | 0.4356 ± 0.0208 | 0.7111 ± 0.0071 |

`target_pct` 從 50→75→90→95 呈單調遞增趨勢（各級距 paired t-test 皆顯著，Cohen's d > 0.75）；`best_of_n=4` 相對 `best_of_n=1` 的 Inter F1 提升 +0.0164（B=100, p=8.85e-13, d=0.82），是目前觀察到效果量最大、最穩定的延伸機制。

### 不在這個資料夾裡的東西

- **模型權重 / checkpoint / embedding 快取**：比照 `ELM_training/` 的慣例，不放大型檔案；`elm_model_dir` 指向現有位置即可，或改指向自己用 `ELM_training/` 產生的新 checkpoint。
- **其他 baseline 比較方法**（EDA、AugGPT、DoAug、ABEX）與各項 ablation study 的設定檔/結果：屬於 `Baseline_evaluation/` 的範疇，因為它們不是本論文提出的主方法，不搬進本資料夾。若需要重現任何一個 ablation（例如 CAV 數量、shift_mode、distance-stratified 來源池等），`run_evaluation.py`/`adaptive_steering.py` 已保留完整的 config 旗標（`cav_types`、`shift_mode`、`source_dist_filter`、`best_of_n` 等），可直接從本資料夾指向對應設定重跑。
- **ELM 的訓練流程**：屬於 `ELM_AS/ELM_training/` 的範疇。
