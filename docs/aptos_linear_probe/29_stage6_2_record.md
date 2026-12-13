# Stage 6.2｜方法審查紀錄

2026-12-14（臺灣）。分支 experiment/aptos-linear-probe，起點 754461c，run01。主審決議為技術驗收通過，僅提報 D6 供 [6.3 預註冊](30_stage6_3_preregistration.md)審議。未訓練、未解封驗證真值、未取用測試資料。Stage 7 暫停。

## G0–G1｜切塊能不能改善固定融合？

用 [計畫](26_stage6_2_execution_plan.md)定義的同列、同種子訓練折外機率。C0 是單全圖，C3 加入平衡抽樣的九塊平均，C3-G 改加平衡抽樣全圖。後二者都各半平均。下表為三種子平均百分比。

| 標註 | 模型 | Accuracy | Macro-F1 | DR 3 Recall |
|---|---|---:|---:|---:|
| 10% | C0 | 77.31 | 48.68 | 5.56 |
| 10% | C3 | 76.89 | 49.57 | 5.56 |
| 10% | C3-G | 77.31 | 49.89 | 5.56 |
| 40% | C0 | 81.01 | 60.93 | 24.31 |
| 40% | C3 | 80.76 | 62.79 | 32.64 |
| 40% | C3-G | 80.66 | 62.57 | 33.33 |

| 標註 | 種子 | C0 判對 | C3 判對 | C3-G 判對 | C3 相對 C3-G 的 Macro-F1 差（百分點）| 雙升 |
|---|---:|---:|---:|---:|---:|---|
| 10% | 17 | 195/238 | 197 | 195 | +1.25 | 是 |
| 10% | 42 | 176/238 | 178 | 176 | +0.65 | 是 |
| 10% | 2026 | 181/238 | 174 | 181 | −2.86 | 否 |
| 40% | 17 | 779/953 | 770 | 770 | +0.54 | 否 |
| 40% | 42 | 764/953 | 769 | 763 | +1.18 | 是 |
| 40% | 2026 | 773/953 | 770 | 773 | −1.08 | 否 |

- 10% 符合保留對照條件，但兩次各多判對 2 張抵不過一次少 7 張。相對雙全圖，平均 Accuracy −0.42 點、Macro-F1 −0.32 點。DR 3 三種方法各只對 2/36 次。保留歷史 C3，不再加深融合。
- 40% 僅種子 42 通過。17 的準確率打平，不能計入。C3 相對 C0 的 Macro-F1 增 1.86 點，但 C3-G 也增 1.65 點。停止擴充局部模組。裁切、解析度和抽樣仍影響解釋。
- 同圖可能跨種子重現。這是訓練內的描述性比較，不作獨立病人統計、模型選優或全標註追平判定。歷史驗證結果另見 [6.1](25_stage6_1_record.md)。

[主稽核](../../reports/aptos_linear_probe/stage6_2/run01/audit.json)含來源雜湊、逐級召回、兩向錯誤、救回和改錯。[獨立重算](../../reports/aptos_linear_probe/stage6_2/run01/independent.json)另含混淆矩陣與五折張數。兩份程式分別用 bincount 與 add.at 計數。六組五項互補計數完全符合計畫，18 列離散值相同，浮點差在 1e-6 內。base.npz 的 ids 另附 421 個識別碼，只以開頭 N 個與原抽樣清單逐列對帳。核對 locked 在 sealed 中的雜湊、六份 base 在兩份封存中的雜湊、五折重建及每折訓練與留出 ID 雜湊，未重驗無關模型。合成測試涵蓋兩側改善、方向衝突、零差、極少樣本、極端截斷、缺級、中途與連續違序、同模型及同分。手算 r=1/3、α=0.48 通過。

## G2｜攻防及先例

2026-12-14 檢索 ordinal partial pooling、threshold-specific stacking、classwise calibration、diabetic retinopathy ordinal fusion 等。依可取得的原文段落及摘要比對，範圍不足以證明首創。

| 已有來源與位置 | 最接近的機制 | 對本案的限制與決策 |
|---|---|---|
| [Wurm 等，摘要與模型](https://www.jstatsoft.org/article/view/v099i06) | 平行與非平行斜率及正則化 | 加入 P 固定收縮對照。僅共享方向不能主張創新 |
| [Super Learner，摘要](https://pubmed.ncbi.nlm.nih.gov/17910531/) | 交叉驗證組合預測器 | D3b 單一權重及 D3c 四條各自最小化平方誤差，控制模型數與自由度 |
| [OrdiFuse §3.4](https://www.mdpi.com/2504-4990/8/12/419) | 1[y>k]、單調化、差分及折外堆疊 | 已有相似流程。D6 的可檢驗差異只在相鄰兩側取弱與小樣本收縮 |
| [Kull 等，Dirichlet calibration 摘要](https://arxiv.org/abs/1910.12656) | 多類機率校準 | 依真值兩側估誤差不等同機率已校準。排除校準優越性主張 |
| [Stelter 等，摘要](https://proceedings.mlr.press/v307/stelter26a.html) | 促進 DR 等級分布單峰的損失 | 減少跨級誤差不代表分類準確率提高 |

規劃者列出下列四案，審查者要求排除抽樣、尺度、資料量與模型容量的解釋。主審保留一案。

1. **D6**。僅用相同已標註子集，期望避免 DR 2 的改善掩蓋 DR 3 退步。公式與反證見預註冊。小樣本取最小值可能受噪音支配，投影也可能直接消除某級機率。以 D4、D5、輪移及投影統計逐項否證。若權重相同或判級沒有分歧，撤回自適應提升主張。否決以 40% 為主、混入局部向量、拿 C0 當誤差基準或用已參與估權的折外列驗收等初稿偏差。
2. **原型殘差**。參考 [Prototypical Networks，摘要](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)。只用當折標註，以類別平均向量 μ_g，對 C0 logit 加 n_g/(n_g+20) × cosine(x,μ_g)，期望改善少數級召回。極端樣本易拉偏原型且分數尺度不同。最低成本對照為同向量固定係數、原型單用與加權 CE。不能穩定勝過時淘汰，現列備選。
3. **半監督一致性**。參考 [FixMatch，摘要](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)。標註 CE 加未標註池高信心弱增強偽標籤對強增強的 CE，期望提升低預算準確率。先檢查各級偽標籤覆蓋率，少數級零覆蓋停止。需同增強純監督及普通偽標籤對照，涉及額外影像與 GPU，暫緩。
4. **局部融合**。參考 [DR 全域局部融合 §3.3](https://www.mdpi.com/2313-433X/12/9/412)。同標註下以 C0 和 C2 各半融合，預期救回局部細節。G1 的雙全圖反例已說明無穩定優勢，執行上述分預算決策。

## G3–G4｜環境、重現及結案

- E1–E4。原暫存區空白，既有 11–13、26–28 為核准規劃，排除 ideas.md 與 plan.md。根目錄 .venv Python 3.12.14、NumPy 2.3.5 來自其 Lib/site-packages，關閉全域與使用者套件。無子程序解譯器或套件異動。pip check 通過，freeze 存 artifacts/aptos_lp/stage6_2/run01/env/，SHA-256 為 7b3b1643535cd9abc0945b222889c2c7f3ad6648270277629523f82aa1aba97c。A1 權重、特徵均符合 6.1 鎖定值。
- E5–E7。可用 RAM 14.39 GiB、D 槽約 264.7 GiB、GPU 可用 9,795 MiB、負載 22%。僅 CPU，GPU 計時不適用。兩程式合計複跑約 1 秒，無訓練耗時。首次 PowerShell 初始化因路徑編碼停止，改採已核對的 Git 根目錄，未執行錯誤環境下的分析。
- P1–P3。主審負責來源、主算、公式測試與最終規格，獨立審查者負責第二份程式及結果，規劃者提供初稿。P4–P5 依共用規則以本階段提交及回報為證。完整的推進、回退與預估見預註冊。6.3、7、8 均未啟動。

重現時先執行 [共用 PowerShell 設定](11_stage4_8_decision_plan.md)，在 repo 根目錄依序執行，需保留原本的本機封存檔。

```powershell
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PIP_NO_INDEX='1'
& $python -I -B scripts/verify_stage62_oof.py
if ($LASTEXITCODE) { throw 'Independent check failed' }
& $python -I -B scripts/stage62_audit.py
if ($LASTEXITCODE) { throw 'Audit failed' }
```
