# 施正祐的實驗分支：DR 五分類跨資料集泛化（SSUG-Cls、部分解凍、domain shift 原因分析）

APTOS 訓練，IDRiD / DDR 外部測試；backbone 以 RETFound-Green 為主。完整結論見 **`reports/team_report.md`**（給組員的報告）。

## 主要結論
| 問題 | 結論 |
|---|---|
| 什麼方法有可靠提升？ | 解凍 RETFound-Green 最後幾個 block 一起微調（pt3）。8 個 seed 配對比較，三個測試集都高於組員的線性分類頭（100% IDRiD Macro-F1 0.381 → 0.471） |
| SSUG（SME＋USCG＋HDC）有沒有幫助？ | 沒有可靠提升，差距多在 ±0.02 |
| 類別加權、增強、順序損失、全解凍？ | 沒有一種穩定勝過 pt3 |
| 加入少量目標資料集的有標籤影像？ | 明顯有效：36 個配對平均 +0.086 |
| 只用目標影像的頻譜統計（不用標籤）？ | 沒有效果：平均 +0.000 |
| 換資料集為什麼掉分？ | 不是影像風格。IDRiD 主要是分級門檻位置不同；DDR 是資料本身較難分。不用標籤的校正（EM / BBSE）都無效；至少 20 張、最好 50 張以上目標標籤再加入微調 |

## CLIP 實驗（2026-12-19，不使用 SSUG）
完整報告見 **`reports/clip_report.md`**。
| 問題 | 結論 |
|---|---|
| 把 RETFound-Green 換成 CLIP 特徵有沒有幫助？ | 眼底專用的 RET-CLIP 有，新 seed 5/5 全贏（10% 標註 IDRiD 0.346 → 0.440、DDR 0.308 → 0.425）；一般 CLIP 比較差；FLAIR 有資料洩漏不列入 |
| CLIP 的文字端（zero-shot、文字初始化分類頭）？ | 沒有確認到額外貢獻 |
| 解凍 RET-CLIP 最後 3 個 block？ | 新 seed 上只高 0.009，未達 0.01，視為沒有差別 |
| 注意 | RET-CLIP 預訓練資料與 DDR 都來自中國醫院，DDR 結果要保守解讀；RET-CLIP 程式與權重不在 repo 內（原 repo 無 LICENSE），下載方式見報告 |

## 檔案導覽
| 位置 | 內容 |
|---|---|
| `reports/team_report.md` | 給組員的完整報告（方法、結果表、結論、建議） |
| `reports/observations.md` | 每次實驗的人工觀察與決策紀錄（依日期） |
| `reports/experiment_results.md` | 所有 run 的自動彙整表（`python -m src.report` 產生） |
| `results/` | summary.csv、各分析的 JSON（`shift_probe/`、`shift_probe2/`）、圖（`figures/`） |
| `runs/<日期>_<實驗>/<run>/` | 每組的 `config.yaml`、`metrics.json`、`log.txt`（checkpoint 未上傳） |
| `configs/` | 各階段的實驗設定與事先寫定的判斷規則 |
| `data/splits*/` | 所有切分的影像清單 CSV（路徑指向本機快取，需自行產生影像） |
| `src/`、`scripts/`、`tests/` | 程式碼、批次執行腳本、測試與視覺化 |

## 未上傳的內容
- 模型權重與 checkpoint（`*.pt`，約 7 GB）：可用 `configs/` 與 `python -m src.run_all --grid <設定檔>` 重訓。
- 影像快取 `data/cache*`：APTOS、IDRiD、DDR 請自行下載，再用 `python -m src.prepare_data`（專案原始切分）或 `python -m src.prepare_member --stage data`（組員切分，需要組員的 `member_scripts`）產生。
- RETFound-Green 預訓練權重：https://github.com/justinengelmann/RETFound_Green/releases/download/v0.1/retfoundgreen_statedict.pth ，放到 `weights/`。

---

# SSUG-Cls：把 SSUG 的跨域泛化模組搬到 DR 五分類（方案 B）

來源論文：Li et al., *Segment Anything Model with Symmetric Spectral Uncertainty Gating for Generalizable Medical Image Segmentation*（官方程式 https://github.com/HiLab-git/SSUG）。
只搬它的三個泛化模組，不使用 SAM 的分割部分：

| 模組 | 檔案 | 作用 |
|---|---|---|
| SME 頻域風格外推 | `src/sme.py` | FFT 後保留相位，依來源域統計量外推頻帶內振幅 → 模擬其他相機/醫院 |
| USCG 通道門控 | `src/modules.py` `USCGGate` | 比較原圖與 SME 圖每個通道的 mean/std 差異，壓低對風格敏感的通道 |
| HDC 一致性損失 | `src/modules.py` `hdc_loss` | 各 stage 特徵與最終 embedding 的 L1 一致性 |

USCG 插在每個 stage 後：ResNet18、ConvNeXt-Tiny 各 4 個 stage，RETFound-Green（ViT）每個 block 後各一個。

## 安裝
```
conda create -n ssug python=3.11 -y
conda activate ssug
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
注意：PyTorch 的 CUDA 版沒有 Python 3.14 的套件，請用 3.11。`conda activate` 之後提示字元要從 `(base)` 變成 `(ssug)`，再執行 pip。
實測（RTX 3080，SSUG 全開，batch 32）：ResNet18 約 0.13 秒/步、ConvNeXt-Tiny 約 0.3 秒/步、RETFound-Green（392px）約 0.5 秒/步。

## 步驟
1. **整理資料**（裁黑邊、快取成 512px、切出 APTOS test/val 與 5/10/25/100% 巢狀子集）
   ```
   python -m src.prepare_data --aptos_csv <APTOS>/train.csv --aptos_dir <APTOS>/train_images \
     --idrid_csvs "<IDRiD>/a. IDRiD_Disease Grading_Training Labels.csv" "<IDRiD>/b. IDRiD_Disease Grading_Testing Labels.csv" \
     --idrid_dirs <IDRiD>/train_images <IDRiD>/test_images --ddr_dir <DDR>/DR_grading
   ```
2. **下載 RETFound-Green 權重** 放到 `weights/retfoundgreen_statedict.pth`，並對照官方 repo 確認 `configs/base.yaml` 裡的 `timm_name`、`img_size`、`mean/std`。載入時若出現「缺少的權重很多」警告，代表架構名稱對不上。
3. **檢查 SME 效果**（建議先做，見下方「待決定」）
   ```
   python tests/visualize_sme.py data/splits/aptos_pool.csv --out results/figures/sme_check.png
   ```
4. **冒煙測試**：`python -m src.run_all --smoke --backbones resnet18 --fracs 0.05 --seeds 0`
5. **跑完整網格**：`python -m src.run_all`（3 backbone × 4 比例 × 3 seed × 6 variant = 216 組；中斷後重跑會自動跳過已完成的組合）
6. **結果紀錄**：`reports/experiment_results.md` 在 `run_all` 每跑完一組就自動更新（也可手動 `python -m src.report`）；人工觀察寫在 `reports/observations.md`，會附在文件最後。
7. **彙整**：`python -m src.summarize --run_dir runs/2026-12-10_ssug` → `results/summary.csv`、`summary_agg.csv`（mean ± std）、標註效率曲線圖

只跑部分組合：`python -m src.run_all --backbones resnet18 --variants baseline ssug --fracs 0.05 0.25`
單一實驗：`python -m src.train --set model.backbone=convnext_tiny sme.enabled=true data.label_frac=0.1`
Kaggle：加上 `--set output_root=/kaggle/working/runs data.splits_dir=/kaggle/working/data/splits`。

## 消融設計（`configs/ablation.yaml`，對應論文 Table 3）
`baseline` → `mixstyle`（原 Option 1 對照）→ `sme` → `sme_uscg` / `sme_hdc` → `ssug`（三者全開）。
選做：`ssug_lowband`（只擾動低頻）、`ssug_logit`（加 logits 一致性）。

## 和論文/官方程式一致的地方
- SME：log 振幅、通道 × 半徑分箱的 EMA（0.99）、z 沿半徑平滑（視窗 5）、頻帶內直接替換、保留相位。
- USCG：輸入 2C 維的 |Δ mean, Δ std|、reduction 4、warm start 初值 0.001、同一門控乘兩個分支、**推論時不使用**。
- 損失：`CE(原圖) + CE(SME 圖) + 0.1·(L_emb + L_feat)`；AdamW、lr 1e-4。

## 為分類任務做的改動（報告中要說明）
- 以 APTOS val 的 Macro-F1 挑 checkpoint，外部資料完全不參與。
- 用固定步數（3000 步）而非 epoch，讓 5% 與 100% 的更新次數相同。
- 預設 `train_mode: partial`（解凍最後一個 stage，ViT 為最後 3 個 block）。原因：USCG 推論時不啟用，若 backbone 全凍結（lp），它只能透過分類頭間接起作用，效果會很有限。
- 類別加權 CE（`class_weight: balanced`），因為 Severe 只佔 5.3%。
- USCG 門控用專用學習率 1e-2、不加 weight decay。論文設定（lr 1e-4）下，θ 在 3000 步內幾乎不動，門控停在 0.9996，等於沒有作用；改後實測門控強度在 1200 步內由 0.001 升到約 0.16。
- Early stopping：連續 1000 步 val Macro-F1 沒進步就停止（5% 標註實測省下約 40% 時間），checkpoint 仍取 val 最佳。
- 圓形 mask：SME 做完後把黑邊重新設為 0。

## 待決定（會影響結論）
1. **SME 頻帶（已決定：用論文頻帶）**：真實 APTOS 影像上（`results/figures/sme_check_224.png`、`_392.png`），論文頻帶 ρ∈[0.25, 0.45] 只造成輕微的紋理變化，滲出物與出血點都保留；低頻帶 [0.02, 0.15] 則會產生類似出血的深色斑塊，會製造假病灶，因此不採用。
2. **凍結方式**：`partial`（預設）或 `lp`（與原本 linear probing 的設定一致）。
3. **DDR**：RETFound-Green 預訓練時看過 DDR，它的 DDR 結果要分開解讀。
