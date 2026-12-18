#!/bin/bash
# 提高 HDC 占比（λ=1、10），共 12 組；已完成的會跳過，中斷後直接重跑即可
export PYTHONIOENCODING=utf-8
C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member.yaml --variants pt3_ssug35_hdc1 pt3_ssug35_hdc10 >> runs/member_hdc.log 2>&1
