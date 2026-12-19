"""考慮等級順序的分類損失（DR 0 < 1 < 2 < 3 < 4）。

  ce      ：一般交叉熵（預設）
  ce_emd  ：CE + λ·EMD²。EMD² = Σ_k (預測累積機率 − 真實累積機率)²，判得越遠罰越重；分類頭與預測方式不變
  corn    ：CORN（Shi et al., 2021）。分類頭改成 K−1 個二元問題「已知 y > k−1，是否 y > k」；
            第 3 級的界線「y > 2」由第 2、3、4 級共同學習，不只靠張數最少的第 3 級
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CEWithEMD(nn.Module):
    def __init__(self, lam: float = 1.0, weight=None, label_smoothing: float = 0.0):
        super().__init__()
        self.lam = lam
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)

    def forward(self, logits, y):
        cdf = logits.float().softmax(1).cumsum(1)
        k = torch.arange(logits.size(1), device=y.device)
        cdf_true = (k[None] >= y[:, None]).float()
        return self.ce(logits, y) + self.lam * ((cdf - cdf_true) ** 2).sum(1).mean()


class CORNLoss(nn.Module):
    """logits: (B, K−1)。每個二元問題只用 y > k−1 的樣本；總和除以所有問題的樣本數（與原作者程式相同）。"""

    def forward(self, logits, y):
        logits = logits.float()
        k = torch.arange(logits.size(1), device=y.device)[None]
        use = (y[:, None] >= k).float()                 # y > k−1
        target = (y[:, None] > k).float()
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return (loss * use).sum() / use.sum()


def corn_to_class_scores(logits):
    """把 CORN 輸出轉成 (B, K) 分數，argmax 等於原作法的等級：P(y>k) 連乘後，數有幾個大於 0.5。"""
    p = torch.sigmoid(logits.float()).cumprod(1)
    rank = (p > 0.5).sum(1, keepdim=True)
    k = torch.arange(logits.size(1) + 1, device=logits.device)[None]
    return -(k - rank).abs().float()


def build_criterion(name: str, weight=None, label_smoothing: float = 0.0, emd_lambda: float = 1.0):
    if name == "ce":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    if name == "ce_emd":
        return CEWithEMD(emd_lambda, weight, label_smoothing)
    if name == "corn":
        assert weight is None and label_smoothing == 0, "CORN 未支援類別加權與 label smoothing"
        return CORNLoss()
    raise ValueError(f"未知的 loss：{name}")
