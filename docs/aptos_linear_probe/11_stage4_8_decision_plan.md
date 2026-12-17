# Stage 4–8｜少標註五級分類實驗計畫

[驗收標準](12_stage4_8_acceptance_criteria.md) · [執行 Checklist](13_stage4_8_checklist.md)

本計畫延續 [少標註研究目標](10_label_efficiency_goal.md)，整合 [組員提出的預訓練與切塊方法](https://github.com/Fergus4506/AIMI-Final-Project-Group5/blob/33c4051dabab7f3e4419fd1aefefe20a638ab81e/plan.md)。每階段先交付紀錄，經確認才啟動下一階段。方法未達標也應保留結果與停止理由。

## Planner + Executor 動態雙工與版本管理

本規則從 Stage 4 起適用。每個階段由 Planner 拆分任務、固定資料邊界與驗收條件，優先交由成本較低的 Executor 執行。執行期間 Planner 可同步檢查前置條件及前一批證據。每次交接只傳目標、輸入版本、可寫路徑、停止條件和結果位置，避免重送資料或完整紀錄。

1. Executor 負責套件檢索、程式實作、實驗及紀錄。平行工作須分開輸出目錄，單張 GPU、共用環境及 Git 索引各只允許一個寫入者。未解決的錯誤或方法變更交回 Planner。
2. Planner 或未執行該項工作的另一名 Executor 從原始結果獨立核算指標，檢查資料洩漏、版本及必要對照。若證據不足，退回修復後複驗。效果未提升可依停損方案結案，必要環境或實驗缺失時不得宣告完成。
3. Planner 確認階段無待修問題後，在目前實驗分支建立一次本機 commit。只納入本階段相關程式、環境清單、計畫、驗收紀錄和精簡結果。逐檔加入，檢查暫存差異及敏感資訊，禁止納入原圖、權重、快取、.venv 或無關變更。Stage 4 首次提交可納入尚未追蹤的研究目標與階段計畫，遠端既有 plan.md、ideas.md 保留原提交來源。
4. 提交前檢查分支、HEAD、既有暫存區及 Git 歷史，避免重複提交或帶入他人變更。提交後核對父提交、檔案和工作樹，回報短 SHA、結果、限制與下一步。未經另行指示不推送、不更動 main。每階段仍須等使用者確認才進入下一階段。

允許在準備期間檢索官方套件來源和本機套件快取。外部目錄限唯讀檢索或匯入經驗證的發行檔，不直接引用其他環境的 site-packages。所有新下載均置於 repo，安裝及實驗仍只使用下述 .venv。

## 執行邊界與環境

唯一工作根目錄為 `D:\人工智慧醫學影像應用\project\final_project_repo`。以下適用 Stage 4–8、補救、重跑、計時和繪圖。所有相對路徑從此處起算。每次開啟新 PowerShell 工作階段先執行下列設定，再用同一視窗啟動實驗。

```powershell
$ErrorActionPreference = 'Stop'
$root = 'D:\人工智慧醫學影像應用\project\final_project_repo'
Set-Location -LiteralPath $root
if ([IO.Path]::GetFullPath((git rev-parse --show-toplevel)) -ne $root) { throw 'Repo mismatch' }
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Missing repo .venv' }
Remove-Item Env:PYTHONHOME,Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:VIRTUAL_ENV = Join-Path $root '.venv'
$env:PATH = "$(Join-Path $root '.venv\Scripts');$env:PATH"
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PIP_REQUIRE_VIRTUALENV = '1'
$env:PIP_CONFIG_FILE = 'NUL'
$env:HF_HUB_OFFLINE = '1'
$cache = Join-Path $root 'artifacts\runtime'
foreach ($key in 'TEMP','TMP','PIP_CACHE_DIR','TORCH_HOME','HF_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME') {
    $dir = Join-Path $cache $key
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Set-Item "Env:$key" $dir
}
& $python -I -B -c "import sys,pathlib as p; v=p.Path('.venv').resolve(); assert v.parent==p.Path.cwd() and p.Path(sys.prefix).resolve()==v and sys.prefix!=sys.base_prefix and p.Path(sys.executable).resolve()==v/'Scripts'/'python.exe'; print(sys.version,sys.executable)"
if ($LASTEXITCODE) { throw 'Wrong Python environment' }
& $python -I -B -m pip --disable-pip-version-check check
if ($LASTEXITCODE) { throw 'Dependency conflict' }
```

- 禁止直接使用裸指令 python、py、pip、conda、全域套件、使用者 site-packages 或其他 worktree 的 Python。僅允許根目錄 .venv，保持 include-system-site-packages=false。允許讀取該 venv 所需的基底 Python 標準庫、Windows 元件和 GPU 驅動。上述設定限當前程序，不改系統設定。
- 先檢查路徑實際指向，拒絕越出 repo 的絕對路徑、上層跳轉及連結。實驗腳本放 scripts/，以 `& $python -B -s .\scripts\腳本名稱.py` 執行，保留同目錄模組匯入。子程序沿用 sys.executable。各命令檢查退出碼，失敗即停。筆記本若使用也須核對核心路徑。
- 原始影像只讀 data/raw/，切分沿用 artifacts/aptos_lp/stage1_venv/。舊 .worktrees/retfound-green/ 僅作一次性只讀匯入來源，核對 audit.json 後將權重複製至 models/，特徵及稽核紀錄複製至 artifacts/aptos_lp/pilot_import/。不覆蓋既有不同內容，不從舊 worktree 啟動腳本。權重 SHA-256 已核對為 `431de5dbc1bebbb32f60e2c0bcf8daa4f8bcbf06f7cb1e1dc97ec589713942e1`。
- 每次執行建立獨立的 artifacts/aptos_lp/stageN/實驗組別/預算/種子/執行編號/，保存設定、套件清單、Git 版本與未提交差異、輸入雜湊、計時、顯存、預測和指標。權重放 models/stageN/執行編號/，報告放 reports/aptos_linear_probe/。不提交環境、原始資料、快取或權重。正式實驗不連網下載。
- 套件準備獨立於訓練。先保留 NumPy 2.3.5 基準，用同一解譯器的 `-I -B -m pip` 檢查及準備相容的 CUDA torch、torchvision、timm、Pillow。前測版本為 2.11.0+cu128、0.26.0+cu128、1.0.31、13.0.0，當時 NumPy 2.5.4 與本次不同，不能直接當作已驗證的鎖定清單。先核對來源與相容性，再以 repo 內 artifacts/wheels/ 和版本清單離線安裝，保留安裝前後 freeze。無相容套件時暫停，禁止改用其他環境。

## 硬體可行性與時間預算

以下保留啟動前的資源快照與原始假設。更新後的 [Stage 4 驗收紀錄](14_stage4_record.md) 優先。環境已補齊，鎖定版本見 [requirements-stage4.txt](requirements-stage4.txt)。新實測每秒 2.20 張含逐張讀圖與前處理，與歷史推論速度差距大。Stage 5 先用同一批原圖比較單張解碼及共用解碼切塊，分開記錄 I/O 和 GPU 時間，再排定全量抽取。Stage 6 須另測反向傳播。

2026-12-13 本機快照。i5-14600KF，20 個邏輯處理器，實體 RAM 可見 31.84 GiB、可用 15.65 GiB。RTX 4070 共 12,282 MiB，當時可用 9,509 MiB，驅動 610.88。D 槽可用約 274 GiB。可用量會變動。根目錄 .venv 為 Python 3.12.14，僅有 pip 25.0.1、NumPy 2.3.5，尚不能執行 GPU 模型。pip check 通過只表示已裝套件無相依衝突。

### 估算依據

- 歷史紀錄來自 .worktrees/retfound-green/artifacts/stage4/audit.json（前測的特徵抽取，與本計畫 Stage 4 不同）。同型 GPU、392 輸入、batch 8，2,804 張用 173.53 秒，另 700 張用 93.54 秒、103 張用 7.72 秒。Stage 2 全量、低預算 LP 紀錄分別為 1.69、1.86 秒，均不含重抽特徵。
- Stage 5 開發集共 2,804 張，每張十個視角。以歷史每視角 0.062–0.134 秒粗估，28,040 個視角約 29–63 分鐘，重用全圖解碼可能更快。單套 float32 特徵約 41 MiB。跨種子、預算共用相同權重及前處理的快取。切塊逐批送入，禁止把 10 個視角乘進原 batch 一次送入。
- Stage 6 暫按 APTOS 2,383＋1,928 張、去重前上限 4,311 張、20 epochs、A1 和 A2 各訓練一次。自監督權重跨預算及抽樣種子共用，種子只改下游訓練清單。兩組合計最多 172,440 次影像處理。以下是吞吐量情境，尚無本機反向傳播實測。原估每組 1–2 小時需達約 12–24 張／秒。

| 含讀取與反向傳播的吞吐量 | 每組 20 epochs | A1＋A2 |
|---|---:|---:|
| 10 張／秒 | 2.40 小時 | 4.79 小時 |
| 20 張／秒 | 1.20 小時 | 2.40 小時 |
| 40 張／秒 | 0.60 小時 | 1.20 小時 |

### 單卡排程草估

| 階段 | 預留機器時間 | 可行性與範圍 |
|---|---|---|
| 4 | 10–30 分鐘 | CPU 可做清單、基準與雜湊核對。GPU 驗收須先補套件 |
| 5 | 40–90 分鐘 | 凍結抽取及小型分類頭可行性高，含一次特徵建立及下游比較 |
| 6 | 1.2–4.8 小時訓練，另留 30–90 分鐘 | 教師與學生最吃顯存，須實測。額外預留遮罩生成、重抽特徵與一次組合評估 |
| 7 | 15–45 分鐘 | 限快取可重用的下游實驗，選配頻域增強另計 |
| 8 | 15–40 分鐘 | 含 803 張推論、指標及配對重抽，無再訓練 |

合計約 3–10 小時，作為單輪排程參考，非保證上限。未含安裝、開發、人工確認、補救、額外預訓練種子或報告撰寫。若每組權重各重訓三次，僅 A1＋A2 即約 3.6–14.4 小時。每階段按實際吞吐量更新預算。

### 執行前校準

Stage 5 從 8 個視角一批起測。Stage 6 先用 AMP、教師停梯度、學生 micro-batch 2，累積 16 次得到有效 batch 32。先測 2 再視餘裕測 4 或 8。使用預先縮放的 392 影像，避免全量原圖載入 RAM。資料載入從 2 個 workers 開始，Windows 使用主程式進入點保護。

階段獲准後才計時。只用訓練池，先暖機 5 批，再量至少 50 批並完成整數個梯度累積週期。使用臨時模型副本，涵蓋資料讀取、教師前向、學生前後向與更新。計時前後同步 CUDA，記錄峰值 allocated、reserved、整卡剩餘顯存及吞吐量。重設權重與隨機狀態後再開始正式訓練。估時以實際影像數 × epochs ÷ 每秒影像數計算，另加存檔和驗證時間。

## 研究問題與比較方式

在固定 APTOS 切分下，能否以更少訓練標註追平全標註 LP，並保留少數等級的辨識能力？10% 是主分析，40% 是可行性檢查。兩者都要報告。主要比較固定為同預算 LP 及全標註 LP。若使用未標註資料，另列來源、去重後張數與額外計算量。

以下依 stage2_low/metrics.json 各組 candidates 取驗證 Accuracy 最高者，同分取較小 C，再平均三種子。百分比取至小數兩位。全標註驗證 Accuracy 為 351/421（83.37%），內測為 585/700（83.57%）。兩者分開比較。

| 10% 訓練種子 | Accuracy | Macro-F1 | DR 1 Recall | DR 3 判對 | DR 4 Recall |
|---|---:|---:|---:|---:|---:|
| 17 | 78.15% | 46.97% | 25.00% | 0/21 | 21.21% |
| 42 | 78.38% | 48.14% | 30.00% | 0/21 | 21.21% |
| 2026 | 77.67% | 55.13% | 42.50% | 4/21 | 30.30% |
| 平均 | 78.07% | 50.08% | 32.50% | 6.35% | 24.24% |

## 實驗設計

凍結 RETFound-Green 的線性探測（LP）是共同基準。先在 10% 與 40% 篩選方法，使用相同訓練影像及種子 17、42、2026。以固定 421 張驗證集選模。若兩種預算選出不同方法，主分析優先看 10%，40% 的結果另列。測試集只在 Stage 8 評估鎖定方案。

## Stage 4｜鎖定資料與比較協定

重建既有 LP 的驗證結果，確認樣本對應、預處理及特徵快取。固定各組的選模指標、候選數、訓練輪次選擇方式與隨機種子。核實可用的 APTOS 未標註影像，隔離驗證及測試資料。主線不以 IDRiD 資料更新模型。

交付資料稽核表、逐種子混淆矩陣與選模設定。

## Stage 5｜全圖與局部資訊

比較裁切、局部影像及注意力對分類的影響。B2–B4 共用裁黑邊後的 392 全圖及 1,176 × 1,176 影像切出的九張 392 × 392 局部圖，每張產生 384 維向量。

| 組別 | 方法 | 要回答的問題 |
|---|---|---|
| B0 | 原始全圖＋LP | 原有基準表現如何？ |
| B1 | 裁黑邊全圖＋LP | 裁切有無幫助？ |
| B2 | 十個向量等權平均＋LP | 局部資訊有無增益？ |
| B3 | 共用注意力聚合＋線性分類 | 學習區域權重能否勝過平均？ |
| B4（條件式） | 共享投影，每級各學十張圖的權重並輸出該級分數 | 類別專屬權重能否改善 DR 1、3 被判為 2 的問題？ |

B3、B4 使用相同損失與訓練預算，另列可訓練參數量。交付各組差值、錯誤轉移表與相同影像的注意力示例。注意力圖只供分析。

## Stage 5.1｜分類頭收斂與公平比較

詳見 [Stage 5.1 實驗計畫](16_stage5_1_execution_plan.md)。本階段為獨立探索，沿用 Stage 5 快取及原始紀錄。[Stage 5.1 已結案](19_stage5_1_record.md)，保留 B0。

## Stage 6｜自監督學習與遮罩策略

[Stage 6 結案紀錄](21_stage6_record.md) · 40% 的 A1 達推進門檻，10% 保留 A0。

先用全圖 LP 隔離預訓練效果。凍結教師看完整影像，學生預測被遮位置的教師特徵。以綠色通道與局部背景的差異估計候選區域，將其用於抽樣，並保留隨機成分。未標註池不得使用預算外分級標籤。

| 組別 | 權重與輸入 | 比較目的 |
|---|---|---|
| A0 | 原始權重 | 全圖基準 |
| A1 | 隨機遮罩預訓練 | 單純增加預訓練的效果 |
| A2 | 導向遮罩預訓練 | 固定影像、遮罩率、初始化及步數，對照 A1 |
| A3（條件式） | 通過驗收的預訓練權重與 Stage 5 聚合方法 | 檢查兩種方法能否互補 |

交付遮罩示例、耗時、顯存及配對比較表，明列組合採用 A1 或 A2。

## Stage 6.1｜全圖與局部特徵的選擇性分級修正

詳見 [Stage 6.1 實驗計畫](22_stage6_1_execution_plan.md)。[Stage 6.1 已結案](25_stage6_1_record.md)，保留原決策，Stage 7 暫停。

## Stage 6.2｜哪些分級界線適合共享資訊？

詳見 [Stage 6.2 實驗計畫](26_stage6_2_execution_plan.md)。[6.2 審查完成](29_stage6_2_record.md)。6.3 實作需另行核准，Stage 7 暫停。

## Stage 6.3｜少量標註下的自適應序位分類

詳見 [Stage 6.3 實驗計畫](31_stage6_3_execution_plan.md)。[6.3 已結案](34_stage6_3_record.md)，[清單已完成](35_stage6_3_completed.md)。D6 未通過，Stage 7 暫停。

## Stage 6.4｜少量標註下的類別平衡與空間注意力

詳見 [Stage 6.4 實驗計畫](36_stage6_4_execution_plan.md)。[實驗紀錄](39_stage6_4_record.md) · [完成清單](40_stage6_4_completed.md)。B 經核准延後，A、C、D 技術驗收通過，D 未達提報標準。Stage 7 暫停。

## Stage 6.5｜訓練輪次與正則化

詳見 [Stage 6.5 實驗計畫](41_stage6_5_execution_plan.md)。[實驗紀錄](44_stage6_5_record.md) · [完成清單](45_stage6_5_completed.md)。技術驗收通過，10% 主假設未通過。6.4B 延後，Stage 7 暫停。

## Stage 6.6｜依類別可靠度融合不同訓練輪次

詳見 [Stage 6.6 實驗計畫](46_stage6_6_execution_plan.md)。已完成[驗收與實驗紀錄](49_stage6_6_record.md)及[執行清單](50_stage6_6_completed.md)。10% 主假設未通過。6.4B 延後，Stage 7 暫停。

## Stage 6.7｜改善 D-Count 對 DR 3 的辨識

詳見 [Stage 6.7 實驗計畫](51_stage6_7_execution_plan.md)。[已結案](54_stage6_7_record.md) · [完成清單](55_stage6_7_completed.md)。40% 依 G2 A 停損，10% 完成折外 A–C，驗證未解封，Stage 7 待另行核准。

## Stage 7｜標註效率與穩定性

詳見 [Stage 7 實驗計畫](56_stage7_execution_plan.md)。已完成，見 [實驗紀錄](59_stage7_record.md) 與 [驗收清單](60_stage7_completed.md)。本輪固定 A1＋D-Count＋CATE 為唯一主候選，原始主幹的完整方法對照納入 10% 與 40%。額外種子預設停用。

固定候選方法，補齊 5%、10%、20%、40%、100% 的學習曲線。比較同預算 LP、全標註 LP 與新法，記錄最低觀察追平預算。10% 使用 238 張訓練標註，加驗證共 659 張，約占完整開發集 2,804 張的 23.5%。分層抽樣使用既有標籤，屬模擬預算。

可另報差距縮減比例，計算方式為（新法 − 同預算 LP）／（全標註 LP − 同預算 LP）× 100%，各項均取 Accuracy，分母不為正時不計算。

本輪延後風格實驗。原選配設計使用 APTOS 訓練影像估計頻譜統計，固定相位並輕微擾動低中頻振幅。在驗證集比較翻轉率、Accuracy 與各級 Recall。若確認風格敏感，再比較原訓練、僅增強、增強加預測一致性。此分析與主線分列。

交付學習曲線、各種子結果、標註成本、方法與測試設定鎖定清單。

## Stage 7.1｜模型效率與成本效益分析

詳見 [Stage 7.1 成本效益計畫](61_stage7_1_execution_plan.md)。[結案紀錄](64_stage7_1_record.md)。以 40% 為主，分開評估部署、建置與精簡方案。沿用 Stage 7 鎖定，Stage 8 另行核准。

## Stage 7.2｜M8 與 2×2 消融分析

[計畫](66_stage7_2_execution_plan.md) · [結案](69_stage7_2_record.md)。補齊 M8，保留 M6。

## Stage 8｜最終驗證與結論

一次評估鎖定方案在 APTOS 700 張內測與 IDRiD 103 張外測的表現。兩個資料集各列全標註 LP、同預算 LP 與候選方法，分別呈現 Accuracy、Macro-F1、QWK、各級 Recall 及混淆矩陣。以真實等級分層，在同一批影像上配對重抽 2,000 次，種子共用重抽索引，先平均種子差值再估計 95% 區間。

交付內外測比較表、差值區間、失敗案例與研究限制。區間描述固定模型的影像抽樣不確定性，種子差異另列。

## 兩篇附件的使用界線

1. He 等人，CABNet: Category Attention Block for Imbalanced Diabetic Retinopathy Grading，IEEE TMI 40(1)，附件第 5、7–8 頁，表 I–III。原文分配等量類別通道，訓練時隨機丟棄部分特徵，另有全域注意力。DDR 加劇不平衡時，基準及 CABNet 的 Accuracy 分別下降 2.16 與 1.12 個百分點。B4 將類別專屬設計改到切塊聚合層，不能視為完整復現。若後續測特徵丟棄，必須與無丟棄版本分開比較。
2. Li 等人，Segment Anything Model with Symmetric Spectral Uncertainty Gating for Generalizable Medical Image Segmentation，附件第 3–5、8 頁，表 3。原論文結合頻譜外推、通道閘控與分層一致性。眼底視杯／視盤分割 Dice 由 69.54 到僅加頻譜外推的 72.69，完整模型 78.72。本計畫只借用來源域擾動與一致性對照；分割 Dice 無法推估 DR 分級 Accuracy。
