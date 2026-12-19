#!/bin/bash
# 門控初始值 0.1：先 pt3 再 full_llrd；已完成的會跳過
export PYTHONIOENCODING=utf-8
for V in pt3_ssug35_g01 full_llrd_ssug35_g01; do
  C:/anaconda/envs/ssug/python.exe -u -m src.run_all --grid configs/member.yaml --variants $V >> runs/member_gate01.log 2>&1
done
