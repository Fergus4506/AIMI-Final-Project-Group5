# CLIP 加強 DR 五分類實驗報告（給組員）

2026-12-19 · 施正祐

## 摘要

把凍結的特徵抽取器從 RETFound-Green 換成眼底專用的 CLIP 模型 RET-CLIP，是這次唯一確認有效的改進。只訓練線性分類頭，10% 標註下 IDRiD Macro-F1 從 0.346 升到 0.440，DDR 從 0.308 升到 0.425，在 5 個新 seed 上全部獲勝。

- 一般 CLIP（OpenAI ViT-B/16、ViT-L/14）比 RETFound-Green 差，不建議使用。
- FLAIR 分數最高，但它的預訓練用過 APTOS、IDRiD、DDR，有資料洩漏，不能當結論。
- CLIP 的文字端（zero-shot、文字初始化分類頭），以及部分解凍 RET-CLIP，都沒有通過驗證，沒有確認到額外好處。
- 本系列實驗都不使用 SSUG（SME、USCG、HDC）。

## CLIP 在實驗流程中的角色

CLIP 只替換了特徵抽取器，其餘流程都沿用組員的 member 流程。原本的流程是：眼底影像 → RETFound-Green（凍結）→ 特徵 → 線性分類頭 → 0–4 級。

RETFound-Green 只用眼底影像預訓練，沒有任何文字。CLIP 同時有影像編碼器和文字編碼器，用「影像＋描述」配對訓練，讓配對的兩者在同一個空間裡靠近。眼底 CLIP（RET-CLIP）用的文字是醫師的診斷報告，所以它的影像特徵是依臨床病變整理的。

CLIP 接入流程的方式有兩種：

1. **影像端取代 RETFound-Green**：只換掉特徵抽取器。資料切分、前處理、線性分類頭和選擇規則都不變。改進主要來自這裡。
2. **使用文字端**：把五個分級的文字描述轉成 5 個文字向量。
    - zero-shot：影像跟哪個文字向量最像，就判成哪一級，完全不用標註。
    - 文字初始化分類頭：把這 5 個向量當成分類頭的起始權重，再用標註微調。

## 實驗設定

資料與評估方式完全沿用 member 流程，數字可以和組員先前的 RETFound-Green 結果直接比較。

| 項目 | 設定 |
| --- | --- |
| 訓練資料 | APTOS 去重後切分（`data/splits_member`）：100% 共 2,383 張，10% 共 238 張 |
| 挑選設定用 | APTOS val，421 張 |
| 只用來報告 | APTOS test 700 張、IDRiD test 455 張、DDR test 3,757 張 |
| 前處理 | 392×392 PNG 快取，CLIP 類模型再縮到各自的輸入大小；不做擴增、不加類別權重 |
| 指標 | 五分類 Macro-F1 |
| seed | 挑選用 17、42、2026；驗證用 101–105 |

| 模型 | 預訓練資料 | 架構與輸入 |
| --- | --- | --- |
| RETFound-Green（對照） | 眼底影像，沒有文字 | ViT-S/14，392px |
| CLIP ViT-B/16、ViT-L/14 | 網路上的一般圖文 | OpenAI 權重，224 / 336px |
| FLAIR | 38 個公開眼底資料集＋類別名稱 | ResNet-50，512px |
| RET-CLIP | 約 19 萬名病人的雙眼眼底影像＋中文診斷報告 | ViT-B/16＋中文 RoBERTa，224px |

**選擇規則（事先定好）**：比較 APTOS val 的 Macro-F1，取 10% 與 100% 標註的平均，稱為「規則分」。差距小於 0.01 視為沒有差別。差距 ≥ 0.01 只算候選，要用沒參與挑選的新 seed 101–105 重跑確認，才能採用。測試集只拿來報告，不用來挑設定。

## 第 1 階段：凍結特徵＋線性分類頭

RET-CLIP 的規則分 0.675，比 RETFound-Green 的 0.594 高 0.081，並通過新 seed 驗證。分類頭用 L-BFGS 多類別邏輯回歸，L2 強度依 val 從 6 個候選值挑選。程式在 `src/clip_probe.py`。

| 特徵來源 | 規則分 | 10% APTOS test | 10% IDRiD | 10% DDR | 100% APTOS test | 100% IDRiD | 100% DDR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RETFound-Green（對照） | 0.594 | .542 | .346 | .308 | .671 | .385 | .397 |
| CLIP ViT-B/16 | 0.540 | | | | | | |
| CLIP ViT-L/14 | 0.596 | .509 | .325 | .238 | .642 | .429 | .294 |
| FLAIR（有洩漏） | 0.763 | .676 | .552 | .476 | .695 | .501 | .456 |
| **RET-CLIP** | **0.675** | .593 | .440 | .425 | .704 | .491 | .464 |
| RETFound-Green＋RET-CLIP | 0.662 | .610 | .407 | .384 | .726 | .510 | .444 |

10% 標註取 3 個 seed 的平均；100% 標註只跑 seed 42。完整數字在 `results/clip_linear.json`。

**新 seed 驗證**（10% 標註，seed 101–105，RET-CLIP 減 RETFound-Green，`results/clip_linear_confirm.json`）：APTOS val +0.088、APTOS test +0.077、IDRiD +0.116、DDR +0.115，四項都是 5/5 全贏。

**合併特徵**：把 RETFound-Green 和 RET-CLIP 的特徵串接，規則分 0.662，低於單獨使用 RET-CLIP，不採用。和一般 CLIP 合併也都沒有被選上。

**Zero-shot**（完全不用標註，Macro-F1，`results/clip_zeroshot.json`）：

| 模型 | APTOS test | IDRiD | DDR |
| --- | --- | --- | --- |
| CLIP ViT-B/16 | .019 | .062 | .020 |
| CLIP ViT-L/14 | .225 | .216 | .208 |
| FLAIR | .571 | .639 | .583 |
| RET-CLIP | .218 | .404 | .430 |

一般 CLIP 的 zero-shot 不能用。B/16 幾乎全部判成第 3 級。RET-CLIP 在 APTOS 上大多判成第 1 級，700 張中有 308 張。

## 第 2 階段：RET-CLIP 當 backbone

RET-CLIP 只訓練分類頭（rc_lp），規則分 0.664，已經高過 RETFound-Green 解凍後的 pt3（0.649）。文字初始化分類頭和部分解凍都沒有確認到額外好處。這一階段把 RET-CLIP 影像端接進訓練框架（`src/train.py`，AdamW、3000 步、cosine），設定檔是 `configs/member_retclip.yaml`。

| 設定 | 內容 | 可訓練參數 |
| --- | --- | --- |
| rc_lp | 凍結 backbone，隨機初始化分類頭 | 3,845 |
| rc_lp_text | 凍結 backbone，分類頭用 5 個分級的中文描述向量初始化；分類頭學習率 1e-3 | 0.92M |
| rc_lp_text_lr4 | 同上，分類頭學習率 1e-4 | 0.92M |
| rc_pt3 | 解凍最後 3 個 block 與 ln_post | 21.27M |
| rc_pt3_text | 解凍＋文字初始化分類頭，學習率 1e-3 | 21.27M |

Macro-F1，seed 17、42、2026 平均。RETFound-Green 數字取自 `runs/2026-12-12_member`，測試集相同。

| 設定 | 規則分 | 10% APTOS test | 10% IDRiD | 10% DDR | 100% APTOS test | 100% IDRiD | 100% DDR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RETFound-Green lp | 0.597 | .539 | .343 | .313 | .674 | .418 | .378 |
| RETFound-Green pt3 | 0.649 | .580 | .382 | .347 | .700 | .483 | .431 |
| **rc_lp** | **0.664** | .589 | .417 | .427 | .707 | .486 | .447 |
| rc_lp_text | 0.659 | .582 | .444 | .442 | .702 | .481 | .488 |
| rc_lp_text_lr4 | 0.668 | .607 | .455 | .425 | .698 | .476 | .453 |
| rc_pt3 | 0.683 | .601 | .421 | .403 | .676 | .493 | .455 |
| rc_pt3_text | 0.669 | .585 | .446 | .400 | .716 | .526 | .481 |

- **文字初始化分類頭**：凍結時跟 rc_lp 差不到 0.01，算沒有差別；解凍時反而低 0.014。它在外部測試集常常比較高，但測試集不能用來挑設定。
- **rc_pt3 比 rc_lp 高 0.019**，達到候選門檻，所以用 seed 101–105 重跑兩者確認。

**新 seed 驗證**（rc_pt3 減 rc_lp，括號內是 5 個 seed 中贏的次數）：

| 標註比例 | APTOS val | APTOS test | IDRiD | DDR |
| --- | --- | --- | --- | --- |
| 10% | −0.000（3/5） | +0.026（5/5） | +0.016（3/5） | +0.013（4/5） |
| 100% | +0.019（4/5） | +0.011（3/5） | +0.021（3/5） | −0.008（2/5） |

每個 seed 的規則分差距是 −0.006、+0.001、+0.007、+0.011、+0.033，平均 +0.009，沒有達到 0.01，判定為沒有差別。第 2 階段維持較簡單的 rc_lp。原本看到的 +0.019，大約一半來自挑選時的運氣。

## 限制與疑慮

- **FLAIR 有資料洩漏**：它的預訓練資料包含 APTOS、IDRiD、OIA-DDR，而且是用各資料集的分級名稱當文字配對，等於看過分級標籤。它在 IDRiD 的 zero-shot 達 0.639，比 RETFound-Green 用全部 APTOS 標註訓練的結果還高，因此不列入結論。
- **RET-CLIP 與 DDR 可能有重疊**：RET-CLIP 的私有預訓練資料和 DDR 都來自中國的醫院，可能有相同的相機與族群，甚至有重疊影像，目前無法確認。DDR 的進步要保守解讀；IDRiD（印度）比較不受這點影響。RET-CLIP 在 APTOS 的 zero-shot 只有 0.218，看不出看過 APTOS 的分級標籤。
- **授權**：RET-CLIP 的 GitHub repo 沒有附 LICENSE 檔，權重也只放在作者的 Google Drive。因此這個分支不包含 RET-CLIP 的程式和權重，只提供下載方式。
- **精度有限**：APTOS val 只有 421 張，第 3、4 級各只有 21、33 張，同一設定換 seed，Macro-F1 就會明顯變動（rc_lp 在 10% 標註、seed 101–105 的 val 從 0.604 到 0.702）。所以小於 0.01 的差距不下結論。

## 結論與建議

建議把 RET-CLIP 凍結特徵＋線性分類頭當成新的基準，取代 RETFound-Green。

1. 改進幾乎全部來自換用眼底專用的 CLIP。10% 標註下，IDRiD 從 0.346 升到 0.440，DDR 從 0.308 升到 0.425，也勝過 RETFound-Green 解凍後的 pt3。
2. 一般 CLIP 抓不到 DR 的病變細節，不建議使用。
3. CLIP 的文字端（zero-shot、文字初始化分類頭）在這個流程裡沒有確認到額外貢獻。
4. 解凍 RET-CLIP 最後 3 個 block，新 seed 上只高 0.009，在本實驗的精度下無法確認有好處。
5. 報告 DDR 結果時要附註可能和 RET-CLIP 預訓練資料重疊；跨資料集的主要證據以 IDRiD 為準。

可能的後續：把 SSUG 套到 RET-CLIP backbone 上，或換用沒有用到中國醫院資料的眼底基礎模型，確認 DDR 的進步是否成立。

## 重現方式

需要的套件（裝在 `ssug` 環境）：`pip install open_clip_torch gdown six git+https://github.com/jusiro/FLAIR.git`

1. 下載 RET-CLIP 程式與權重（不在本 repo）：
   ```
   git clone https://github.com/sStonemason/RET-CLIP third_party/RET-CLIP
   ```
   ViT-B/16 權重依 RET-CLIP README 的 Google Drive 連結下載，存成 `weights/retclip/ret-clip.pt`。
2. 第 1 階段（需要先有組員切分的影像快取 `data/cache_member`）：
   ```
   python -m src.clip_probe --stage features
   python -m src.clip_probe --stage linear
   python -m src.clip_probe --stage zeroshot
   ```
3. 第 2 階段：
   ```
   python -m src.run_all --grid configs/member_retclip.yaml
   python -m src.run_all --grid configs/member_retclip.yaml --variants rc_pt3_text
   python -m src.run_all --grid configs/member_retclip.yaml --seeds 101 102 103 104 105 --variants rc_lp rc_pt3
   ```

| 位置 | 內容 |
| --- | --- |
| `src/clip_probe.py` | 第 1 階段：抽特徵、線性分類頭、zero-shot、合併特徵 |
| `src/retclip_backbone.py` | RET-CLIP 影像端包裝與文字初始化分類頭 `TextHead` |
| `src/model.py` | 加入 `timm_name: retclip` 與 `head_init: text` 的支援 |
| `configs/member_retclip.yaml` | 第 2 階段的設定與變體 |
| `results/clip_*.json` | 第 1 階段的線性分類頭、驗證與 zero-shot 結果 |
| `runs/2026-12-19_retclip/` | 第 2 階段每組的 `config.yaml`、`metrics.json`、`log.txt` |
| `reports/observations.md` | 2026-12-19 的 CLIP 段落：逐步的觀察與決策紀錄 |
