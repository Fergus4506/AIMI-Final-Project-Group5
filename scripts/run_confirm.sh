#!/bin/bash
# CORN 驗證實驗，共 20 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member_confirm.yaml >> runs/member_confirm.log 2>&1
