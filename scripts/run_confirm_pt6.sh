#!/bin/bash
# 解凍 6 個 block 的新 seed 驗證，共 10 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member_confirm.yaml --variants pt6 >> runs/member_confirm_pt6.log 2>&1
