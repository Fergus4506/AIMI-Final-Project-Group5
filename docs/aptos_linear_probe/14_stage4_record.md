# Stage 4 實驗紀錄｜資料、CPU 基準與 GPU 凍結推論通過

**最終驗收**　2026-12-13，已解除套件阻塞。以下按執行順序保留首次失敗和補救過程。Stage 5 尚未啟動。

2026-12-13，experiment/aptos-linear-probe，本機 477732c。GitHub 分支仍指向 33c4051。兩者相對 7eeb6bb 各有獨立提交。遠端新增 plan.md、ideas.md 的本機 blob 已核對，未合併、未推送。保留本機目標草案和 Stage 3 紀錄。執行前後未改變模型權重或套件。

## 基準結果

固定 APTOS 驗證 421 張。從快取重訓 12 組低預算和 1 組全標註 LP，共 52 個候選。下表 C 的順序為 17、42、2026。全標註只跑一組。

| 預算 | 訓練張數 | 最佳 C | Accuracy | Macro-F1 | 與登錄 Accuracy 差距（百分點，兩位） |
|---|---:|---|---:|---:|---:|
| 5% | 119 | 10 / 0.1 / 0.1 | 75.93% | 45.58% | 0.00 |
| 10% | 238 | 0.1 / 0.1 / 1 | 78.07% | 50.08% | 0.00 |
| 20% | 476 | 1 / 0.1 / 0.1 | 79.89% | 57.11% | 0.00 |
| 40% | 953 | 1 / 1 / 0.1 | 81.55% | 63.29% | 0.00 |
| 100% | 2,383 | 0.1 | 83.37% | 66.73% | 0.00 |

獨立複核 run02 的各候選混淆矩陣、Accuracy、最佳 C、切分及子集巢狀關係。加入路徑限制後再以單執行緒 run03 重算，擬合及驗證 2.895 秒。兩次所有候選的混淆矩陣、Recall、Accuracy、Macro-F1 及選定 C 一致。8 組迭代次數不同，run03 最大梯度無窮範數低於 1e-7。10% 的種子 17、42 仍有 DR 3 零召回。未以內外測成績選模或進行新測試預測。

## 資料與快取

| 切分 | DR 0 | DR 1 | DR 2 | DR 3 | DR 4 | 總數 |
|---|---:|---:|---:|---:|---:|---:|
| 訓練 | 1221 | 230 | 627 | 121 | 184 | 2383 |
| 驗證 | 216 | 40 | 111 | 21 | 33 | 421 |
| 內測 | 359 | 68 | 184 | 35 | 54 | 700 |
| IDRiD 外測 | 34 | 5 | 32 | 19 | 13 | 103 |

前測 stage3、stage4 從舊 worktree 唯讀匯入 artifacts/aptos_lp/pilot_import/。原清單 relative_path 是舊目錄相對路徑，僅供稽核，取圖依 repo 的 data/raw/ 和影像 ID 重建。已驗證三份清單與快取雜湊、特徵形狀及 ID 順序，模型雜湊見 [計畫](11_stage4_8_decision_plan.md)。既有 ViT-S/14 全圖依 EXIF 轉 RGB，不裁黑邊，縮至 392×392，平均池化為 384 維。

透過根目錄 .venv 呼叫 Windows GDI+，抽查 10 張訓練圖與前測 RGB 雜湊一致。對 1,928 張 APTOS test_images 全部解碼並按尺寸與 RGB 位元組計算 SHA-256。沿用已標註切分的前測像素雜湊，未逐張重新解碼所有已標註影像。排除與訓練重複 97、驗證 19、內測 22、外測 0、額外池內重複 6，保留 1,784 張。加上去除標籤欄位的 2,383 張訓練圖，共 4,167 張。只過濾清單，原圖保留。

四個切分兩兩及未標註池對三個保留集的 ID 和像素交集均為 0。與訓練池重疊 2,383 張是設計所需。不能排除同病人或近似影像。內測曾用於前測。池稽核耗時 127.66 秒。依實際張數估算 A1＋A2 共 166,680 次影像處理，若 10–40 張／秒則約 1.16–4.63 小時，尚未量測 GPU。

訓練圖短邊最小／中位／最大為 358／1536／2848，934 張（39.2%）原短邊低於 1176。Stage 5 建議另列這些影像的結果，避免把插值放大當成新增細節。B1–B4 共用裁切規則，僅以訓練圖確認邊界，保留原圖作 B0，裁切參數需於抽取前存檔。

## 鎖定比較協定

- 使用 stage1_venv 的 17、42、2026 巢狀抽樣，每預算共用相同影像。LP 使用原始特徵、含截距、不加類別權重，C 取 0.01、0.1、1、10。L-BFGS 梯度門檻 1e-7，上限 4000 次。驗證 Accuracy 最大者入選，同分取較小 C。品質門檻僅作驗收，不額外限制選模，因此 4.7 不適用。
- 新增的下游注意力頭採相同次數的驗證比較。固定學習率 1e-4，單次訓練只比較第 5、10、15、20 輪，同分選較早者，不另搜參數。初始化與抽樣對應同種子。自監督 A1、A2 均使用第 20 輪，不用保留集選權重。以上為此次補定的輪次設定，變更須在開始前記錄。
- 10% 主分析，40% 可行性。遵循 [驗收標準](12_stage4_8_acceptance_criteria.md)，本次只完成 Stage 4 CPU 與資料部分。

## 首次環境檢查與重現

先執行計畫書的 PowerShell 初始化。根目錄 .venv Python 3.12.14，NumPy 2.3.5，pip check 通過。可用記憶體 15.60 GiB、D 槽 273.87 GiB、RTX 4070 可用 9568 MiB。環境證據位於 artifacts/aptos_lp/stage4/env/run01/。PyPI 和 download.pytorch.org 解析失敗（11001），repo 僅有 NumPy wheel。未改用其他環境。GPU 檢查於匯入前中止，缺 torch、torchvision、timm、Pillow。未驗證 GPU 權重載入、顯存峰值或吞吐量。

以下重跑需使用全新編號。現有結果在 artifacts/aptos_lp/stage4/ 下的 pool/run01/audit.json、pool/run01/pool.csv、pool/run01/excluded.csv、各切分 CSV 和 baseline/run03/metrics.json。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
& $python -B -s scripts/stage4_pool.py run02
if ($LASTEXITCODE) { throw 'Pool audit failed' }
& $python -B -s scripts/stage4_replay.py --output artifacts/aptos_lp/stage4/baseline/run04
if ($LASTEXITCODE) { throw 'LP replay failed' }
& $python -B -s scripts/stage4_gpu_check.py
if ($LASTEXITCODE) { throw 'GPU check incomplete' }
```

補齊套件後，先跑最後一條 GPU 檢查，僅在訓練池做凍結前向並比較快取特徵，再更新驗收。Stage 6 的反向傳播須另行校準。Stage 5 尚未啟動。

## 2026-12-13 套件檢索與驗收續記

Planner 核對分支、版本、官方來源與執行紀錄，Executor 查找本機套件並準備安裝腳本。系統 pip 快取中的 torchvision 0.23.0+cu126 和 Pillow 11.3.0 均為 cp39，與本專案 cp312 不相容。未使用其他專案的 Python。已將 repo 既有 NumPy 2.3.5 wheel 複製到 artifacts/wheels/。

根目錄執行下列程序。第一行僅檢查，第二行在能連線到官方來源時下載並以離線模式安裝。若已備齊相容 wheel 與所有相依套件，第二行只需 -Install。安裝會先模擬解析，再安裝並執行 pip check。

```powershell
& .\scripts\prepare_stage4_packages.ps1
& .\scripts\prepare_stage4_packages.ps1 -Download -Install
& .\.venv\Scripts\python.exe -B -s .\scripts\stage4_gpu_check.py
if ($LASTEXITCODE) { throw 'GPU verification incomplete' }
```

本次實跑官方下載失敗，PyPI 與 PyTorch 網域解析回傳 11001。單獨測試離線安裝時也正確拒絕缺件。前後 pip freeze 一致。紀錄存於 artifacts/aptos_lp/stage4/env/run02/。完整下載、安裝及 GPU 前向成功路徑仍待驗證。P1 已確認本機實驗分支起點 477732c，P2、P3 僅完成 CPU 部分，GPU 未通過前不執行 P4、P5。

## 離線補救與結案

套件檢索找到 Lab 3 的 Python 3.12 Windows x64 安裝紀錄。只讀取分發檔案與 RECORD，不啟動或修改來源環境。依 RECORD 驗證 27 個套件、15,875 個檔案的大小及 SHA-256，正規化斜線後合併 torchvision 重複項。於本 repo 重建離線 wheel，未複製外部啟動器或 pyc。此核對可檢查與本機紀錄是否一致，無法代替官方發行檔身分驗證。重建套件只供本機使用，不納入版本庫。

在 repo 根目錄 .venv 先模擬再離線安裝。保留 NumPy 2.3.5，pip check 通過。完整 [28 項版本清單](requirements-stage4.txt) 再以 --ignore-installed 離線模擬解析成功。驗證環境與產物位於 artifacts/aptos_lp/stage4/env/run02/，含 recovered.json、install.log、verifylock.txt、final.txt、gpu.json 和負載紀錄。官方下載路徑仍受 DNS 限制。

| 驗收 | 實測 |
|---|---|
| 環境 | RTX 4070，CUDA 12.8，torch 2.11.0+cu128、torchvision 0.26.0+cu128、timm 1.0.31、Pillow 13.0.0 |
| 凍結推論 | 嚴格載入原權重。只取訓練池，batch 8，暖機 5 批後計時 50 批。440 筆 384 維特徵皆有限，與快取最低餘弦相似度 0.99999976，高於 0.999 |
| 端到端時間 | 計時 400 張共 182.18 秒，2.20 張／秒。含逐張讀取、縮放、GPU 前向與回傳 |
| 顯存 | PyTorch 峰值配置 218 MiB、保留 278 MiB。整卡 nvidia-smi 前後可用 3,164／3,135 MiB，CUDA 程序內採樣最低可用 10,796 MiB。兩種讀值不同，排程取保守值，執行前重測 |
| 安裝後複驗 | baseline/run04 重跑 4.36 秒。對照 run03，13 組最佳 C 完全相同，52 個候選的 Accuracy、Macro-F1、Recall 與混淆矩陣全部相同 |

此次逐張讀取速度低於前測。若每個視角都重複同等成本，28,040 個視角約需 3.55 小時。此為情境推算，並非十視角實測。Stage 5 確認後優先測試每張原圖只讀一次，切塊後分批推論。Stage 6 教師與學生的顯存及耗時仍須另外校準。
