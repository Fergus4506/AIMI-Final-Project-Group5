#!/bin/bash
# 官方訓練程式的 SME，共 6 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member.yaml --variants pt3_ssug_official >> runs/member_official_sme.log 2>&1
