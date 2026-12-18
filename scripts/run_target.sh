#!/bin/bash
# 少量目標資料實驗；已完成的會跳過，中斷後直接重跑即可
# 實驗 1：pt3 對照組 + 加入 IDRiD / DDR 影像（42 組）；實驗 2：pt3_ssug35 對照組 + 外部頻譜 SME（42 組）
export PYTHONIOENCODING=utf-8
PY=C:/anaconda/envs/ssug/python.exe
$PY -u -m src.run_all --grid configs/member_target.yaml --variants pt3 pt3_idrid50 pt3_idrid100 pt3_idrid200 pt3_ddr50 pt3_ddr100 pt3_ddr200 >> runs/member_target_add.log 2>&1
[ "$1" = "add_only" ] && exit 0
$PY -u -m src.run_all --grid configs/member_target.yaml --variants pt3_ssug35 ssug_extidrid50 ssug_extidrid100 ssug_extidrid200 ssug_extddr50 ssug_extddr100 ssug_extddr200 >> runs/member_target_sme.log 2>&1
