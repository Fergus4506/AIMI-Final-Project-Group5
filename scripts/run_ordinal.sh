#!/bin/bash
# 有順序的損失函數，共 12 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member.yaml --variants pt3_emd pt3_corn >> runs/member_ordinal.log 2>&1
