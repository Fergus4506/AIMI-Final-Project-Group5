# 階段一至二執行計畫｜APTOS 全標註線性分類基準

**要回答的問題**　使用可用訓練池的全部標註，在凍結的 RETFound-Green 上擬合五級線性分類頭，其 Macro-F1、各級 Recall 與 Accuracy 如何？在相同標註成本下，是否值得採為後續少標註實驗的追趕目標？

**範圍**　階段一固定資料與評估協定；階段二先做全標註線性分類與同預算 5-NN，再建立低預算線性分類的驗證曲線。階段三的原型設計與 IDRiD 外測留待後續。每個階段完成後另開一個獨立 agent 審查，通過並經專題負責人確認後，提交該階段的 commit，再進入下一階段。搭配 [驗收標準](02_acceptance_criteria.md) 與 [確認清單](03_checklist.md) 使用。

## 階段一　固定切分、標註預算及驗證規則

### 建立專案虛擬環境

從 repo 根目錄以 Python 3.12 建立 `.venv`。建立後，安裝依賴、執行腳本及驗收一律使用 `.venv\Scripts\python.exe`。保持 `include-system-site-packages = false`。`.venv/` 已列入 Git 忽略。

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r docs/aptos_linear_probe/requirements-stage1.txt
& $python -m pip check
```

若 Windows 的 `py` 未登錄 Python 3.12，可用該版本的直譯器絕對路徑執行第一行的 `-m venv .venv`。

### 核對輸入與建立清單

1. 從 repo 根目錄進行。分支為 `experiment/aptos-linear-probe`，起點是前測提交 `55c2ce3`。本機既有輸入位於 `.worktrees/retfound-green/artifacts/`，新機器可依 [前測 README](../../README.md) 重建。stage3 與 stage4 是前測產物的目錄名。
2. 唯讀載入 `stage3/aptos_reference.csv`、`aptos_test.csv`、`stage4/aptos_reference.npz`、`aptos_test.npz` 及各目錄的 `audit.json`。核對兩份清單與快取的 SHA-256、逐列 ID 與標籤、特徵有限值、影像及 pixel hash 跨組重複。預期形狀為 2,804 × 384 與 700 × 384。記錄 v0.1 權重雜湊、392 × 392 前處理與全圖平均池化設定。
3. 保留原 700 張內測。建議從 2,804 張中分層留 421 張驗證（約 15%），其餘 **2,383 張為 100% 訓練池**。依各級樣本比例以最大餘數法分配整數張數，同餘數取較小等級。各級內先按 ID 排序，再以 NumPy default_rng(42) 按級別順序洗牌。若已知病人或重複群組需綁定，優先維持群組完整，記錄偏差後重算分母。
4. 以種子 17、42、2026 分別在訓練池內產生巢狀的 5%、10%、20%、40%。每種子對每級只洗牌一次，各預算取相同序列前綴，每級取最接近該級樣本數乘以比例的整數（0.5 進位，至少 1 張）。記錄實際張數 n、分母 N 與驗證成本 V。
5. 固定五級順序 0–4、主要指標 Macro-F1、次要指標 Accuracy、各級 Recall 和混淆矩陣。沒有任何正確預測的類別保留在平均中，分母為零的 F1 設為 0。正式選模只看驗證集。歷史 APTOS 內測結果已知，報告需標明此集合曾用於前測。

**階段一產出**　在已忽略的 `artifacts/aptos_lp/<run_id>/` 保存 split 與 subset 清單、每級計數、輸入雜湊、環境與實驗設定。提交驗收 A1–A3，經確認後開始擬合。

## 階段二　先確認 100% 線性分類頭的效果

開始階段二前，先用同一個虛擬環境安裝固定版本的依賴。套件索引未能提供原定的 scikit-learn，本次以 NumPy 實作同一個帶 L2 的五類 softmax 目標，使用 L-BFGS 配合回溯線搜尋。收斂以平均目標梯度的無窮範數 ≤ 1e-7 判定。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r docs/aptos_linear_probe/requirements-stage2.txt
& $python -m pip check
& $python -c "import numpy; print(numpy.__version__, numpy.__file__)"
```

| 順序 | 實作與評估 | 交付 |
|---|---|---|
| 2A 全標註驗證 | 只以 N 張訓練特徵擬合 384 → 5 的多類別 logistic regression。建議採含偏置、L2 正則、無類別加權的 multinomial softmax，使用 lbfgs 求解；每個候選單獨擬合，C ∈ {0.01, 0.1, 1, 10}。輸入為原始全圖向量。以驗證 Macro-F1 選 C，同分取較小 C。所有候選須收斂。 | 候選參數、收斂紀錄、最佳模型、驗證逐張分數。 |
| 2B 同預算對照 | 用相同 N 張作 5-NN 參考庫，沿用前測的 cosine、等權投票與平票規則，先在相同驗證集比較。另用訓練集多數類別建立簡單對照。 | 線性頭、5-NN、多數類別的比較表與各級 Recall。 |
| 2C 鎖定後內測 | 保存分類頭及固定設定，以同一批 700 張一次評估上列三組。列成對 Macro-F1 差值與區間、Accuracy、五級 Recall 和混淆矩陣，特別列出第 3、4 級被低估的張數。先向負責人回報基準品質；若結果弱，保留實測分數及限制。 | 一頁全標註基準報告、測試預測、模型與設定雜湊。 |
| 2D 低標註起點 | 使用階段一各子集分別從頭擬合相同線性頭，沿用相同候選與選模規則。三種子 × 四比例共 12 組，以固定驗證集報告各組及平均、標準差，加入 100% 參考點。 | 一份標註張數對驗證 Macro-F1 的曲線或表，以及各級 Recall 與混淆矩陣。 |

**判讀時的比較對象**　前測 Macro-F1 55.50% 使用 2,804 張參考標註。此次切出驗證集後，以同樣 N 張重跑的 5-NN 才能量出分類頭本身的改善。原總計畫的 2 個百分點容許差用於後續「少標註追平全標註」討論；本階段的基準強弱按[驗收標準](02_acceptance_criteria.md)判讀。

**重現交付**　實作時記錄從 repo 根目錄執行的實際命令、Python／套件版本、提交 ID、輸入與 split 的 SHA-256。逐張輸出保留 image_id、真值、預測及線性頭五級機率。以新 run_id 重跑，保留前測快取、各次設定與結果。
