#!/bin/bash
# 標註量曲線 9 組 + 解凍深度 18 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
PY=C:/anaconda/envs/ssug/python.exe
$PY -u -m src.run_all --grid configs/member.yaml --variants pt3 --fracs 0.05 0.2 0.4 >> runs/member_curve.log 2>&1
$PY -u -m src.run_all --grid configs/member.yaml --variants pt1 pt2 pt6 >> runs/member_depth.log 2>&1
