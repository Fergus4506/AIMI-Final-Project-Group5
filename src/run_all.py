"""依 configs/ablation.yaml 跑完整網格。已有 metrics.json 的組合會自動跳過，中斷後重跑即可續跑。

用法：
  python -m src.run_all                                 # 全部
  python -m src.run_all --backbones resnet18 --fracs 0.05 --seeds 0 --variants baseline ssug
  python -m src.run_all --smoke                         # 每組只跑 20 步，先確認流程沒問題
"""
import argparse
import os
import traceback

from .report import build as build_report
from .train import parse_set, run
from .utils import deep_update, load_yaml


def update_report(run_dir, grid_path, base_path):
    """報告固定以主網格為準；其他 run_group（例如組員協定）由 report.py 另列一節。"""
    main_grid, main_base = "configs/ablation.yaml", "configs/base.yaml"
    main_dir = os.path.join(load_yaml(main_base)["output_root"], load_yaml(main_grid)["run_group"])
    build_report(main_dir, main_grid, main_base, "reports/experiment_results.md", "reports/observations.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="configs/base.yaml")
    ap.add_argument("--grid", default="configs/ablation.yaml")
    ap.add_argument("--backbones", nargs="*")
    ap.add_argument("--fracs", nargs="*", type=float)
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--set", nargs="*", help="套用到所有實驗的覆寫")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    grid = load_yaml(args.grid)
    base = deep_update(deep_update(load_yaml(args.base), grid.get("common") or {}), parse_set(args.set))
    backbones = args.backbones or grid["backbones"]
    fracs = args.fracs or grid["label_fracs"]
    seeds = args.seeds if args.seeds is not None else grid["seeds"]
    all_variants = {**grid["variants"], **(grid.get("extra_variants") or {})}
    variants = args.variants or list(grid["variants"])
    unknown = [v for v in variants if v not in all_variants]
    if unknown:
        raise SystemExit(f"未知的 variant：{unknown}")
    group = grid["run_group"] + ("_smoke" if args.smoke else "")

    jobs = [(b, f, s, v) for b in backbones for f in fracs for s in seeds for v in variants]
    print(f"共 {len(jobs)} 組實驗 → {os.path.join(base['output_root'], group)}")
    failed = []
    for i, (b, f, s, v) in enumerate(jobs, 1):
        exp_id = f"{b}_{v}_f{f:g}_s{s}"
        out = os.path.join(base["output_root"], group, exp_id)
        if os.path.exists(os.path.join(out, "metrics.json")):
            print(f"[{i}/{len(jobs)}] 跳過（已完成）{exp_id}")
            continue
        cfg = deep_update(base, all_variants[v] or {})
        cfg = deep_update(cfg, {"seed": s, "model": {"backbone": b}, "data": {"label_frac": f},
                                "variant": v, "exp_id": exp_id})
        if args.smoke:
            cfg = deep_update(cfg, {"train": {"max_steps": 20, "eval_every": 10, "warmup_steps": 2}})
        print(f"\n[{i}/{len(jobs)}] ===== {exp_id} =====")
        try:
            run(cfg, out)
        except Exception:
            traceback.print_exc()
            failed.append(exp_id)
        if not args.smoke:  # 每跑完一組就更新 reports/experiment_results.md
            try:
                update_report(os.path.join(base["output_root"], group), args.grid, args.base)
            except Exception:
                traceback.print_exc()
    if failed:
        print("\n失敗的實驗：", failed)


if __name__ == "__main__":
    main()
