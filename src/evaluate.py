"""評估：Macro-F1、各類別 recall、confusion matrix，以及 DR 常用的 quadratic weighted kappa。"""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score

from .losses import corn_to_class_scores

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


@torch.no_grad()
def predict(model, loader, device, amp: bool = True):
    model.eval()  # 關閉 Dropout、BatchNorm 用累積統計量；USCG 在推論時不使用（官方作法）
    ys, logits = [], []
    for x, _, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            out, _ = model(x)
        if getattr(model, "corn", False):
            out = corn_to_class_scores(out)
        logits.append(out.float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(logits).numpy()


@torch.no_grad()
def predict_gated(model, sme, loader, device, amp: bool = True, seed: int = 0):
    """推論時保留門控：門控需要增強圖來算 Δ，所以測試影像也過一次 SME，輸出仍取原圖分支的 logits。

    不更新 EMA 統計量；亂數用獨立的固定 seed，不影響訓練的亂數序列。
    """
    was_training = sme.training
    model.eval()
    sme.eval()
    ys, logits = [], []
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for x, mask, y in loader:
            x, mask = x.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                out = model.forward_dual(x, sme(x, mask))["logits_init"]
            if getattr(model, "corn", False):
                out = corn_to_class_scores(out)
            logits.append(out.float().cpu())
            ys.append(y)
    sme.train(was_training)
    return torch.cat(ys).numpy(), torch.cat(logits).numpy()


def compute_metrics(y_true: np.ndarray, logits: np.ndarray, num_classes: int = 5) -> dict:
    y_pred = logits.argmax(1)
    labels = list(range(num_classes))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "per_class_recall": {CLASSES[i]: float(r) for i, r in enumerate(recalls)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
