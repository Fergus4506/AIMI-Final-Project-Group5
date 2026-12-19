"""RET-CLIP（github.com/sStonemason/RET-CLIP，ViT-B/16 + 中文 RoBERTa）接到 SSUGClassifier。

- RetClipVisual：把 RET-CLIP 的 VisualTransformer 包成和 timm ViT 一樣的介面（stem → 12 個 block → pool）。
  原始 block 吃 (L, N, D)；這裡每個 block 外面包一層轉置，讓整個 backbone 都用 (N, L, D)。
  pool = ln_post(CLS)，768 維，與第 1 階段的「pre」特徵相同。
- TextHead：zero-shot 分類器當初始值的分類頭（第 1 階段 zero-shot 的同一套做法）：
    z = v @ P；z_l = norm(M_l z)，z_r = norm(M_r z)；logits = s · (z_l·T_lᵀ + z_r·T_rᵀ) / 2 + b
  P（visual.proj）、M_l / M_r（單眼 feature mapping）、T_l / T_r（5 級中文描述的文字特徵）全部可訓練，s 固定，b 初值 0。
  訓練開始時等於第 1 階段的 zero-shot 分類器。
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RETCLIP_DIR = Path(__file__).resolve().parents[1] / "third_party" / "RET-CLIP"
RETCLIP_NAMES = ["无糖尿病视网膜病变", "轻度非增殖性糖尿病视网膜病变", "中度非增殖性糖尿病视网膜病变",
                 "重度非增殖性糖尿病视网膜病变", "增殖性糖尿病视网膜病变"]
RETCLIP_TEMPLATES = ["{}", "眼底彩照示{}", "诊断：{}", "{}眼底改变"]


def load_retclip(checkpoint: str):
    sys.path.insert(0, str(RETCLIP_DIR))
    from RET_CLIP.clip.utils import create_model
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return create_model("ViT-B-16@RoBERTa-wwm-ext-base-chinese", {"state_dict": sd}).float().eval()


class _NLD(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return self.block(x.transpose(0, 1)).transpose(0, 1)


class RetClipVisual(nn.Module):
    family = "clipvit"

    def __init__(self, clip):
        super().__init__()
        v = clip.visual
        self.conv1, self.class_embedding, self.positional_embedding = v.conv1, v.class_embedding, v.positional_embedding
        self.ln_pre, self.ln_post = v.ln_pre, v.ln_post
        self.blocks = nn.ModuleList([_NLD(b) for b in v.transformer.resblocks])
        self.num_features = v.ln_post.normalized_shape[0]

    def stem(self, x):
        x = self.conv1(x).flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        return self.ln_pre(x)

    def pool(self, x):
        return self.ln_post(x[:, 0])


@torch.no_grad()
def text_embeddings(clip):
    """每一級 4 個描述：各自 L2 正規化後平均，再正規化。回傳 (T_l, T_r)，各 [5, 512]。"""
    from RET_CLIP.clip import tokenize
    tl, tr = [], []
    for name in RETCLIP_NAMES:
        _, l, r = clip.encode_text(tokenize([t.format(name) for t in RETCLIP_TEMPLATES]))
        tl.append(F.normalize(F.normalize(l, dim=-1).mean(0), dim=0))
        tr.append(F.normalize(F.normalize(r, dim=-1).mean(0), dim=0))
    return torch.stack(tl), torch.stack(tr)


class TextHead(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.proj = nn.Parameter(clip.visual.proj.detach().clone())                     # [768, 512]
        self.map_l = nn.Parameter(clip.left_feature_mapping.weight.detach().clone())    # [512, 512]
        self.map_r = nn.Parameter(clip.right_feature_mapping.weight.detach().clone())
        tl, tr = text_embeddings(clip)
        self.text_l, self.text_r = nn.Parameter(tl), nn.Parameter(tr)
        self.bias = nn.Parameter(torch.zeros(len(RETCLIP_NAMES)))
        s = 0.5 * (clip.logit_scale_left.exp() + clip.logit_scale_right.exp())
        self.register_buffer("scale", s.detach().clamp(max=100.0).float())

    def forward(self, v):
        z = v.float() @ self.proj
        zl, zr = F.normalize(z @ self.map_l.T, dim=-1), F.normalize(z @ self.map_r.T, dim=-1)
        tl, tr = F.normalize(self.text_l, dim=-1), F.normalize(self.text_r, dim=-1)
        return self.scale * 0.5 * (zl @ tl.T + zr @ tr.T) + self.bias
