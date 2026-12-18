#!/bin/bash
# 全解凍 12 組 → 依 APTOS val 選學習率 → 全解凍 + SSUG 6 組。已完成的會跳過，中斷後直接重跑即可。
set -e
export PYTHONIOENCODING=utf-8
PY=C:/anaconda/envs/ssug/python.exe
$PY -u -m src.run_all --grid configs/member.yaml --variants full full_llrd >> runs/member_full.log 2>&1
V=$($PY scripts/pick_full_lr.py | tr -d '\r')
echo "[選定] $V" >> runs/member_full.log
$PY -u -m src.run_all --grid configs/member.yaml --variants $V >> runs/member_full.log 2>&1
