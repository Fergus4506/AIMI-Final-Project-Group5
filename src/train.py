"""單一實驗的訓練與評估。

用法：
  python -m src.train --config configs/base.yaml --set model.backbone=convnext_tiny sme.enabled=true data.label_frac=0.25
通常由 run_all.py 呼叫 run(cfg, out_dir)。

流程：
  - 只用 APTOS 訓練；以 APTOS val 的 Macro-F1 挑最佳 checkpoint（單一來源泛化：外部資料完全不參與挑模型）。
  - 訓練結束後各評估一次：APTOS test（內部）、IDRiD / DDR（外部）。
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import FundusDataset
from .evaluate import compute_metrics, predict, predict_gated
from .losses import build_criterion
from .model import SSUGClassifier
from .modules import hdc_loss, symmetric_kl
from .sme import SME
from .sme_official import OfficialSME
from .utils import Logger, deep_update, env_info, get_device, load_yaml, save_json, save_yaml, set_seed


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def make_loaders(cfg):
    d = cfg["data"]
    sd = d["splits_dir"]
    train_csv = os.path.join(sd, f"aptos_train_f{d['label_frac']:g}_s{cfg['seed']}.csv")
    if d.get("extra_train"):   # 額外加入的有標籤影像（例如從外部測試集切出的部分），直接接在 APTOS 後面
        train_csv = pd.concat([pd.read_csv(train_csv)] + [pd.read_csv(p) for p in d["extra_train"]], ignore_index=True)
    train_ds = FundusDataset(train_csv, d["img_size"], train=True, augment=d.get("augment", True),
                             rotate_interp=d.get("rotate_interp", "nearest"),
                             rotate_deg=d.get("rotate_deg", 180))
    bs = cfg["train"]["batch_size"]
    kw = dict(num_workers=d["num_workers"], pin_memory=torch.cuda.is_available(),
              persistent_workers=d["num_workers"] > 0)
    g = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, batch_size=min(bs, len(train_ds)), shuffle=True, drop_last=True,
                              generator=g, **kw)
    evals = {"aptos_val": os.path.join(sd, "aptos_val.csv"), "aptos_test": os.path.join(sd, "aptos_test.csv")}
    for name in d.get("external", []):
        p = os.path.join(sd, f"{name}_test.csv")
        if os.path.exists(p):
            evals[name] = p
    # val 每 eval_every 步就用一次 → 常駐 worker；其餘只在最後評估一次 → 不常駐，用完即釋放
    nw_eval = min(4, d["num_workers"])
    eval_loaders = {k: DataLoader(FundusDataset(v, d["img_size"], train=False), batch_size=bs * 2, shuffle=False,
                                  num_workers=nw_eval, pin_memory=kw["pin_memory"],
                                  persistent_workers=nw_eval > 0 and k == "aptos_val")
                    for k, v in evals.items()}
    return train_ds, train_loader, eval_loaders


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def lr_lambda(warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


def run(cfg: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    # 每個 backbone 有自己的輸入尺寸
    cfg["data"]["img_size"] = cfg["backbones"][cfg["model"]["backbone"]]["img_size"]
    save_yaml(cfg, os.path.join(out_dir, "config.yaml"))
    log = Logger(os.path.join(out_dir, "log.txt"))
    set_seed(cfg["seed"])
    device = get_device()
    env = env_info(device)
    log(f"[env] {env}")

    tcfg = cfg["train"]
    amp = tcfg["amp"] and device.type == "cuda"
    train_ds, train_loader, eval_loaders = make_loaders(cfg)
    log(f"[data] train={len(train_ds)} 類別分布={np.bincount(train_ds.labels, minlength=5).tolist()} "
        + " ".join(f"{k}={len(v.dataset)}" for k, v in eval_loaders.items()))

    model = SSUGClassifier(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[model] {cfg['model']['backbone']} stages={len(model.stage_dims)} 可訓練參數={n_train / 1e6:.2f}M "
        f"SME={cfg['sme']['enabled']} USCG={cfg['uscg']['enabled']} HDC={cfg['hdc']['enabled']} "
        f"MixStyle={cfg['mixstyle']['enabled']}")

    sme = None
    if cfg["sme"]["enabled"]:
        s = cfg["sme"]
        if s["mode"] == "official":    # 官方訓練程式的低通替換版，band = 截止半徑範圍（1 = 頻譜角落）
            sme = OfficialSME(cfg["data"]["img_size"], 3, s["n_bins"], s["momentum"], s["band"],
                              s["smooth_band"], s["gamma"]).to(device)
        else:
            sme = SME(cfg["data"]["img_size"], 3, s["n_bins"], s["band"], s["momentum"], s["gamma"], s["smooth"],
                      s["mode"], s["channel_shared"], dc=s.get("dc", "none")).to(device)
            if s["mode"] == "external":   # 外部資料集影像（不用標籤）的頻譜統計量，訓練中固定
                ext = FundusDataset(s["external_csv"], cfg["data"]["img_size"], train=False)
                sme.set_external_stats(torch.stack([ext[i][0] for i in range(len(ext))]).to(device))
                log(f"[sme] external 統計量來自 {s['external_csv']}（{len(ext)} 張，不用標籤）")
    hcfg = cfg["hdc"]
    # uscg.infer=both：同一次訓練同時評估「推論略過門控」與「推論保留門控」，各自挑最佳 checkpoint
    both = cfg["uscg"]["enabled"] and cfg["uscg"].get("infer", "skip") == "both"
    assert not both or sme is not None, "推論保留門控需要 SME"

    weight = class_weights(train_ds.labels, cfg["data"]["num_classes"]).to(device) \
        if tcfg["class_weight"] == "balanced" else None
    criterion = build_criterion(tcfg.get("loss", "ce"), weight, tcfg["label_smoothing"], tcfg.get("emd_lambda", 1.0))
    opt = torch.optim.AdamW(model.param_groups(tcfg["lr"], tcfg["head_lr"], tcfg["weight_decay"],
                                               cfg["uscg"].get("lr"), tcfg.get("layer_decay", 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tcfg["warmup_steps"], tcfg["max_steps"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ---------- 續訓 ----------
    step, best_f1, best_step = 0, -1.0, 0
    last_path, best_path = os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "best.pt")
    best_g_f1, best_g_step, best_g_path = -1.0, 0, os.path.join(out_dir, "best_gate.pt")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if sme is not None and ck.get("sme"):
            sme.load_state_dict(ck["sme"])
        step, best_f1, best_step = ck["step"], ck["best_f1"], ck["best_step"]
        best_g_f1, best_g_step = ck.get("best_g_f1", -1.0), ck.get("best_g_step", 0)
        log(f"[resume] 從 step {step} 繼續（best val F1={best_f1:.4f}）")

    it = infinite(train_loader)
    t0 = time.time()
    model.train()
    if sme is not None:
        sme.train()
    running = {}
    while step < tcfg["max_steps"]:
        x, mask, y = next(it)
        x, mask, y = x.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device.type, enabled=amp):
            if sme is None:
                logits, _ = model(x)
                loss = criterion(logits, y)
                parts = {"ce": loss.item()}
            else:
                x_freq = sme(x, mask)
                out = model.forward_dual(x, x_freq)
                l_init = criterion(out["logits_init"], y)
                l_freq = criterion(out["logits_freq"], y)
                loss = l_init + l_freq
                if cfg["train"].get("dual_ce", "sum") == "mean":  # 讓分類梯度量級與單分支 baseline 相同
                    loss = 0.5 * loss
                parts = {"ce_init": l_init.item(), "ce_freq": l_freq.item()}
                if hcfg["enabled"]:
                    l_emb, l_feat = hdc_loss(out["feats_init"], out["feats_freq"], out["emb_init"], out["emb_freq"])
                    loss = loss + hcfg["lambda"] * (l_emb + l_feat)
                    parts.update(emb=l_emb.item(), feat=l_feat.item())
                if hcfg.get("lambda_logit", 0) > 0:
                    l_kl = symmetric_kl(out["logits_init"].float(), out["logits_freq"].float())
                    loss = loss + hcfg["lambda_logit"] * l_kl
                    parts["kl"] = l_kl.item()
                if out["gate_mean"]:
                    parts["gate"] = float(np.mean(out["gate_mean"]))
                    # 門控強度 sigmoid(θ)：0 = 不作用，1 = 完全依 MLP 輸出壓低通道
                    with torch.no_grad():
                        parts["gate_s"] = float(torch.stack([torch.sigmoid(g.theta) for g in model.gates]).mean())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if tcfg["grad_clip"]:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], tcfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v

        if step % tcfg["eval_every"] == 0 or step == tcfg["max_steps"]:
            n = tcfg["eval_every"] if step % tcfg["eval_every"] == 0 else step % tcfg["eval_every"]
            y_val, lg_val = predict(model, eval_loaders["aptos_val"], device, amp)
            val = compute_metrics(y_val, lg_val)
            improved = val["macro_f1"] > best_f1
            if improved:
                best_f1, best_step = val["macro_f1"], step
                torch.save(model.state_dict(), best_path)
            gate_msg = ""
            if both:
                val_g = compute_metrics(*predict_gated(model, sme, eval_loaders["aptos_val"], device, amp))
                improved_g = val_g["macro_f1"] > best_g_f1
                if improved_g:
                    best_g_f1, best_g_step = val_g["macro_f1"], step
                    torch.save(model.state_dict(), best_g_path)
                gate_msg = f" | 保留門控 F1={val_g['macro_f1']:.4f} QWK={val_g['qwk']:.4f}{' *' if improved_g else ''}"
            log(f"step {step:5d} | " + " ".join(f"{k}={v / n:.4f}" for k, v in running.items())
                + f" | val F1={val['macro_f1']:.4f} QWK={val['qwk']:.4f}{' *' if improved else ''}" + gate_msg
                + f" | {time.time() - t0:.0f}s")
            running = {}
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "sme": sme.state_dict() if sme is not None else None,
                        "step": step, "best_f1": best_f1, "best_step": best_step,
                        "best_g_f1": best_g_f1, "best_g_step": best_g_step}, last_path)
            model.train()
            patience = tcfg.get("patience_steps", 0)
            last_gain = max(best_step, best_g_step)   # both 時兩種評估都沒進步才停
            if patience and step - last_gain >= patience:
                log(f"[early stop] 連續 {step - last_gain} 步 val Macro-F1 沒有進步，於 step {step} 停止")
                break

    # ---------- 最終評估（每個測試集只評估一次） ----------
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    results = {}
    for name, loader in eval_loaders.items():
        y_t, lg = predict(model, loader, device, amp)
        results[name] = compute_metrics(y_t, lg)
        log(f"[final] {name:10s} Macro-F1={results[name]['macro_f1']:.4f} QWK={results[name]['qwk']:.4f} "
            f"recall={[round(v, 3) for v in results[name]['per_class_recall'].values()]}")
    gaps = {f"gap_{k}": results["aptos_test"]["macro_f1"] - results[k]["macro_f1"]
            for k in results if k not in ("aptos_val", "aptos_test")}
    gate_strength = [round(float(torch.sigmoid(g.theta.detach())), 4) for g in model.gates] if model.use_uscg else None
    metrics = {"best_step": best_step, "stopped_step": step, "best_val_f1": best_f1,
               "gate_strength_final": gate_strength, "train_seconds": time.time() - t0,
               "trainable_params": n_train, "env": env, "results": results, **gaps}
    if both:
        # 兩個 checkpoint × 兩種推論；保留門控時 SME 有隨機性，小測試集取 3 個固定 seed 的平均（DDR 張數多，只取 1 次）
        keep = {k for k, p in model.named_parameters() if p.requires_grad}
        infer = {}
        torch.cuda.empty_cache()
        for ck_name, p in (("ckpt_skip", best_path), ("ckpt_gate", best_g_path)):
            sd = torch.load(p, map_location=device, weights_only=True)
            model.load_state_dict(sd)
            torch.save({"trainable": {k: v.cpu() for k, v in sd.items() if k in keep}, "sme": sme.state_dict()},
                       os.path.join(out_dir, f"{ck_name}_head_gates.pt"))
            infer[ck_name] = {"gate_strength": [round(float(torch.sigmoid(g.theta.detach())), 4) for g in model.gates],
                              "skip": {}, "gate": {}}
            for name, loader in eval_loaders.items():
                infer[ck_name]["skip"][name] = results[name] if ck_name == "ckpt_skip" \
                    else compute_metrics(*predict(model, loader, device, amp))
                draws = [compute_metrics(*predict_gated(model, sme, loader, device, amp, seed=r))
                         for r in range(3 if len(loader.dataset) < 1000 else 1)]
                infer[ck_name]["gate"][name] = {
                    **{m: float(np.mean([d[m] for d in draws])) for m in ("macro_f1", "accuracy", "qwk")},
                    "macro_f1_draws": [d["macro_f1"] for d in draws], "draw0": draws[0]}
                log(f"[infer] {ck_name} {name:10s} 略過門控 F1={infer[ck_name]['skip'][name]['macro_f1']:.4f} "
                    f"保留門控 F1={infer[ck_name]['gate'][name]['macro_f1']:.4f}")
        metrics.update(best_gate_step=best_g_step, best_gate_val_f1=best_g_f1, infer_compare=infer)
    save_json(metrics, os.path.join(out_dir, "metrics.json"))

    if not tcfg.get("keep_checkpoints", False):
        for p in (last_path, best_path, best_g_path):
            if os.path.exists(p):
                os.remove(p)
    log.close()
    return metrics


def parse_set(pairs):
    """把 a.b.c=value 轉成巢狀 dict（value 以 YAML 解析，所以 true / 0.25 / [1,2] 都可以）。"""
    import yaml
    out = {}
    for pair in pairs or []:
        key, val = pair.split("=", 1)
        node = out
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", help="覆寫設定，例如 sme.enabled=true data.label_frac=0.05")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = deep_update(load_yaml(args.config), parse_set(args.set))
    out = args.out or os.path.join(cfg["output_root"], "manual",
                                   f"{cfg['model']['backbone']}_f{cfg['data']['label_frac']:g}_s{cfg['seed']}")
    run(cfg, out)


if __name__ == "__main__":
    main()
