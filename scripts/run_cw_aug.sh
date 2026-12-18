#!/bin/bash
# 類別加權 × 資料增強，共 18 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member.yaml --variants pt3_cw pt3_aug pt3_cw_aug >> runs/member_cw_aug.log 2>&1
