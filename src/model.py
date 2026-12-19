"""SSUG-Cls 模型：把 timm backbone 拆成 stem → 多個 stage → pooling，方便在每個 stage 後插入 USCG。

  ResNet18      ：4 個 stage（layer1~4）
  ConvNeXt-Tiny ：4 個 stage
  ViT（RETFound-Green）：每個 transformer block 為一個 stage（對應論文「每個 block 後插一個 USCG」）
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import timm
from timm.models.convnext import ConvNeXt
from timm.models.resnet import ResNet
from timm.models.vision_transformer import VisionTransformer

from .modules import MixStyle, USCGGate


class StagedBackbone(nn.Module):
    def __init__(self, timm_name: str, pretrained: bool, checkpoint: str = None, img_size: int = 224,
                 global_pool: str = None):
        super().__init__()
        self.clip = None
        if timm_name == "retclip":   # RET-CLIP 的 ViT-B/16（src/retclip_backbone.py）
            from .retclip_backbone import RetClipVisual, load_retclip
            clip = load_retclip(checkpoint)
            self.m = RetClipVisual(clip)
            self.clip = [clip]       # 包在 list 裡：不註冊成子模組，建好分類頭後就丟掉
            self.family = "clipvit"
            self.stages = self.m.blocks
            self.num_features = self.m.num_features
            return
        kwargs = {"num_classes": 0}
        if "vit" in timm_name:
            kwargs["img_size"] = img_size
        self.m = timm.create_model(timm_name, pretrained=pretrained and not checkpoint, **kwargs)
        if checkpoint:
            self.load_checkpoint(checkpoint)
        if global_pool:
            # 照 RETFound-Green 官方作法：建好後才改屬性。
            # 若在 create_model 時傳 global_pool='avg'，timm 會把 norm 換成新的 fc_norm，預訓練的 norm 權重就用不到了。
            self.m.global_pool = global_pool

        if isinstance(self.m, ResNet):
            self.family = "resnet"
            self.stages = nn.ModuleList([self.m.layer1, self.m.layer2, self.m.layer3, self.m.layer4])
        elif isinstance(self.m, ConvNeXt):
            self.family = "convnext"
            self.stages = nn.ModuleList(list(self.m.stages))
        elif isinstance(self.m, VisionTransformer):
            self.family = "vit"
            self.stages = nn.ModuleList(list(self.m.blocks))
        else:
            raise NotImplementedError(f"尚未支援的 backbone：{type(self.m).__name__}")
        self.num_features = self.m.num_features

    def load_checkpoint(self, path: str):
        sd = torch.load(path, map_location="cpu", weights_only=True)  # 只讀張量，不執行 pickle 內的程式碼
        for key in ("model", "state_dict", "teacher", "student"):
            if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        missing, unexpected = self.m.load_state_dict(sd, strict=False)
        print(f"[checkpoint] {path}：missing={len(missing)} unexpected={len(unexpected)}")
        if len(missing) > 10:
            print("  ⚠ 缺少的權重很多，請確認 timm_name 與 checkpoint 是否對應：", missing[:10])

    def stem(self, x):
        m = self.m
        if self.family == "clipvit":
            return m.stem(x)
        if self.family == "resnet":
            return m.maxpool(m.act1(m.bn1(m.conv1(x))))
        if self.family == "convnext":
            return m.stem(x)
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        x = m.patch_drop(x)
        return m.norm_pre(x)

    def pool(self, x):
        if self.family == "clipvit":
            return self.m.pool(x)
        if self.family == "vit":
            x = self.m.norm(x)
        return self.m.forward_head(x, pre_logits=True)


class SSUGClassifier(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        mcfg, bcfg = cfg["model"], cfg["backbones"][cfg["model"]["backbone"]]
        self.backbone = StagedBackbone(bcfg["timm_name"], bcfg["pretrained"], bcfg.get("checkpoint"),
                                       cfg["data"]["img_size"], bcfg.get("global_pool"))
        self.register_buffer("mean", torch.tensor(bcfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(bcfg["std"]).view(1, 3, 1, 1), persistent=False)

        # 用一次假輸入取得每個 stage 的通道數
        with torch.no_grad():
            dims = []
            f = self.backbone.stem(torch.zeros(1, 3, cfg["data"]["img_size"], cfg["data"]["img_size"]))
            for s in self.backbone.stages:
                f = s(f)
                dims.append(f.shape[1] if f.dim() == 4 else f.shape[-1])
        self.stage_dims = dims

        ucfg = cfg["uscg"]
        self.use_uscg = ucfg["enabled"]
        self.uscg_infer = ucfg.get("infer", "skip")
        self.gates = nn.ModuleList([
            USCGGate(c, ucfg["reduction"], ucfg["min_hidden"], ucfg["init_strength"]) for c in dims
        ]) if self.use_uscg else nn.ModuleList()

        ms = cfg["mixstyle"]
        self.mixstyle = MixStyle(ms["p"], ms["alpha"]) if ms["enabled"] else None
        self.mixstyle_after = set(ms.get("after_stages", []))

        # 雙分支訓練時，前 grad_checkpoint 個 stage 不存中間結果、反向時重算：省記憶體，梯度不變
        self.grad_checkpoint = mcfg.get("grad_checkpoint", 0)
        self.dropout = nn.Dropout(mcfg.get("dropout", 0.0))
        self.corn = cfg["train"].get("loss", "ce") == "corn"          # CORN：K−1 個二元輸出
        if mcfg.get("head_init", "random") == "text":   # zero-shot 分類器當初始值（只支援 RET-CLIP）
            assert self.backbone.family == "clipvit" and not self.corn
            from .retclip_backbone import TextHead
            self.head = TextHead(self.backbone.clip[0])
        else:
            self.head = nn.Linear(self.backbone.num_features, cfg["data"]["num_classes"] - int(self.corn))
        self.backbone.clip = None
        self.setup_freezing(mcfg["train_mode"], mcfg.get("unfreeze_last", 1), mcfg.get("unfreeze_blocks"))

    # ---------- 凍結設定 ----------
    def setup_freezing(self, mode: str, unfreeze_last: int, unfreeze_blocks: int = None):
        """lp：backbone 全凍結；partial：只解凍最後 unfreeze_last 個 stage；full：全部訓練。

        ViT 沒有 stage，把 block 每 depth/4 個視為一個 stage（12 個 block、unfreeze_last=1 → 解凍最後 3 個）。
        unfreeze_blocks：只限 ViT，直接指定解凍最後幾個 block，會取代 unfreeze_last。
        """
        assert mode in ("lp", "partial", "full")
        self.train_mode = mode
        bb = self.backbone
        for p in bb.parameters():
            p.requires_grad = mode == "full"
        self.frozen_modules = [] if mode == "full" else [bb]
        if mode == "partial":
            n = len(bb.stages)
            vitlike = bb.family in ("vit", "clipvit")
            k = unfreeze_last if not vitlike else max(unfreeze_last, 1) * max(n // 4, 1)
            if unfreeze_blocks is not None:
                assert vitlike and 1 <= unfreeze_blocks <= n
                k = unfreeze_blocks
            trainable = list(bb.stages[n - k:])
            if bb.family == "vit":
                trainable.append(bb.m.norm)
            elif bb.family == "clipvit":
                trainable.append(bb.m.ln_post)
            elif bb.family == "convnext":
                trainable.append(bb.m.head)  # 含最後的 LayerNorm
            for mod in trainable:
                for p in mod.parameters():
                    p.requires_grad = True
            self.frozen_modules = [s for s in bb.stages[: n - k]]

    def train(self, mode: bool = True):
        """凍結的部分永遠維持 eval（BatchNorm 不更新統計量、Dropout 關閉）。"""
        super().train(mode)
        if mode and self.train_mode != "full":
            if self.train_mode == "lp":
                self.backbone.eval()
            else:
                for mod in self.frozen_modules:
                    mod.eval()
                m = self.backbone.m
                for name in ("conv1", "bn1", "stem", "patch_embed", "norm_pre"):
                    if isinstance(getattr(m, name, None), nn.Module):   # RET-CLIP 的 stem 是方法，不是模組
                        getattr(m, name).eval()
        return self

    def param_groups(self, lr: float, head_lr: float, weight_decay: float, gate_lr: float = None,
                     layer_decay: float = 1.0):
        """分成三組：分類頭、USCG 門控、backbone。

        門控用獨立學習率：θ 初值約 −6.9，lr=1e-4 時 3000 步最多移動約 0.3，門控永遠打不開。
        門控不加 weight decay：AdamW 的 decay 會把 θ 往 0 拉（門控強度 0.5），等於繞過 warm start。
        layer_decay < 1：逐層遞減學習率。最後一個 stage 與最後的 norm 用 lr，每往前一個 stage 乘一次 layer_decay，
        stem（patch embedding、位置編碼等）最小。= 1 時所有 backbone 參數同一組（原本行為）。
        """
        head = list(self.head.parameters())
        gates = [p for p in self.gates.parameters() if p.requires_grad]
        others = [p for n, p in self.named_parameters()
                  if p.requires_grad and not n.startswith("head.") and not n.startswith("gates.")]
        groups = [{"params": head, "lr": head_lr, "weight_decay": weight_decay}]
        if gates:
            groups.append({"params": gates, "lr": gate_lr or lr, "weight_decay": 0.0})
        if others and layer_decay < 1:
            bb, n = self.backbone, len(self.backbone.stages)
            depth = {id(p): n - 1 - i for i, st in enumerate(bb.stages) for p in st.parameters()}
            tail = {"vit": getattr(bb.m, "norm", None), "clipvit": getattr(bb.m, "ln_post", None),
                    "convnext": getattr(bb.m, "head", None)}.get(bb.family)
            if tail is not None:
                depth.update({id(p): 0 for p in tail.parameters()})
            by_depth = {}
            for p in others:
                by_depth.setdefault(depth.get(id(p), n), []).append(p)   # 不屬於任何 stage → stem
            for d in sorted(by_depth):
                groups.append({"params": by_depth[d], "lr": lr * layer_decay ** d, "weight_decay": weight_decay})
        elif others:
            groups.append({"params": others, "lr": lr, "weight_decay": weight_decay})
        return groups

    # ---------- 前向 ----------
    def normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, x):
        """單分支（推論、baseline、MixStyle）。回傳 logits, embedding。"""
        f = self.backbone.stem(self.normalize(x))
        for i, s in enumerate(self.backbone.stages):
            f = s(f)
            if self.mixstyle is not None and i in self.mixstyle_after:
                f = self.mixstyle(f)
        emb = self.backbone.pool(f)
        return self.head(self.dropout(emb)), emb

    def forward_dual(self, x_init, x_freq):
        """雙分支（訓練時使用 SME）。每個 stage 後若啟用 USCG 就用同一個門控校正兩個分支。

        回傳 dict：logits/emb（兩分支）、每層校正後特徵（給 HDC）、每層門控值（記錄用）。
        """
        fi = self.backbone.stem(self.normalize(x_init))
        ff = self.backbone.stem(self.normalize(x_freq))
        feats_i, feats_f, gates = [], [], []
        for i, s in enumerate(self.backbone.stages):
            if self.training and i < self.grad_checkpoint:
                fi, ff = checkpoint(s, fi, use_reentrant=False), checkpoint(s, ff, use_reentrant=False)
            else:
                fi, ff = s(fi), s(ff)
            if self.use_uscg:
                fi, ff, g = self.gates[i](fi, ff)
                gates.append(g.detach().mean().item())
            feats_i.append(fi)
            feats_f.append(ff)
        emb_i, emb_f = self.backbone.pool(fi), self.backbone.pool(ff)
        return {
            "logits_init": self.head(self.dropout(emb_i)), "logits_freq": self.head(self.dropout(emb_f)),
            "emb_init": emb_i, "emb_freq": emb_f,
            "feats_init": feats_i, "feats_freq": feats_f, "gate_mean": gates,
        }
