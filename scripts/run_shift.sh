#!/bin/bash
# 資料集差異來源分析（configs/member_shift.yaml、src/shift_probe.py）
# 1. smoke：pt3 只跑 20 步 + 分析程式跑一遍，確認流程沒問題（失敗就停）
# 2. 重跑 pt3（2 比例 × 3 seed，保留 best.pt）
# 3. 分析 A（門檻校正）、B（目標資料集上限）、C（風格互換）
export PYTHONIOENCODING=utf-8
PY=C:/anaconda/envs/ssug/python.exe
LOG=runs/member_shift.log
set -o pipefail
echo "===== smoke $(date) =====" >> $LOG
$PY -u -m src.run_all --grid configs/member_shift.yaml --fracs 0.1 --seeds 17 --smoke >> $LOG 2>&1 || exit 1
$PY -u -m src.shift_probe --run_dir runs/2026-12-17_shift_smoke --out results/shift_probe_smoke >> $LOG 2>&1 || exit 1
echo "===== 重跑 pt3 $(date) =====" >> $LOG
$PY -u -m src.run_all --grid configs/member_shift.yaml >> $LOG 2>&1 || exit 1
echo "===== 分析 $(date) =====" >> $LOG
$PY -u -m src.shift_probe >> $LOG 2>&1 || exit 1
echo "===== 完成 $(date) =====" >> $LOG
