# APTOS 線性分類｜階段一驗收紀錄

使用前測已去重的 APTOS 清單與 RETFound-Green v0.1 全圖快取。實驗分支為 `experiment/aptos-linear-probe`，執行起點為 `0cac639`。此次使用 Python 3.12.14 與 NumPy 2.3.5。

| APTOS 集合 | 合計 | 第 0 級 | 第 1 級 | 第 2 級 | 第 3 級 | 第 4 級 |
|---|---:|---:|---:|---:|---:|---:|
| 訓練池（100%） | 2,383 | 1,221 | 230 | 627 | 121 | 184 |
| 驗證 | 421 | 216 | 40 | 111 | 21 | 33 |
| 既有內測 | 700 | 359 | 68 | 184 | 35 | 54 |

| 預算 | 每組種子實際張數 | 各級張數 0–4 |
|---|---:|---|
| 5% | 119 | 61 / 12 / 31 / 6 / 9 |
| 10% | 238 | 122 / 23 / 63 / 12 / 18 |
| 20% | 476 | 244 / 46 / 125 / 24 / 37 |
| 40% | 953 | 488 / 92 / 251 / 48 / 74 |

- **A1**　兩份清單、特徵快取、原始標籤與模型權重的雜湊核對通過。快取為 2,804 × 384、700 × 384，無非有限值，影像 ID 順序與清單一致。快取本身儲存 ID 與特徵，等級透過 ID 核對官方標籤。
- **A2**　原 700 張內測的 ID 與順序完整保留。三個集合的影像 ID 和像素雜湊皆無重複。原始標籤僅提供影像 ID 和 DR 等級，病人層級的重疊無法驗證。
- **A3**　三個種子均產生涵蓋五級的巢狀子集。兩次獨立執行產出的 15 份 CSV 和 audit JSON 均有相同 SHA-256。audit 記錄評分與選模規則及輸入、產出雜湊。

使用專案 `.venv\Scripts\python.exe`（Python 3.12.14）重跑，確認 NumPy 2.3.5 從 `.venv` 載入，且 `pip check` 通過。虛擬環境重跑的 16 份輸出位於 `artifacts/aptos_lp/stage1_venv/`，與原執行逐檔 SHA-256 一致。依賴由 [階段一依賴清單](requirements-stage1.txt) 固定。

在 repo 根目錄執行。重跑時使用新的輸出目錄。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python scripts/prepare_aptos_lp_stage1.py --pilot-artifacts .worktrees/retfound-green/artifacts --labels data/raw/aptos2019/train.csv --checkpoint .worktrees/retfound-green/models/retfoundgreen_statedict.pth --output artifacts/aptos_lp/stage1_replay_new
```
