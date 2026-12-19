"""全解凍的 SSUG 版用哪種學習率：比較 full 與 full_llrd 的 APTOS val Macro-F1（兩比例 × 3 seed 平均），不看測試集。"""
import json
import statistics as st
R = "runs/2026-12-12_member/retfound_green_{}_f{}_s{}/metrics.json"
score = {v: st.mean(json.load(open(R.format(v, f, s), encoding="utf-8"))["best_val_f1"]
                    for f in ("0.1", "1") for s in (17, 42, 2026)) for v in ("full", "full_llrd")}
with open("runs/full_lr_choice.json", "w", encoding="utf-8") as f:
    json.dump(score, f)
print(max(score, key=score.get) + "_ssug35")
