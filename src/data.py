"""資料前處理與 Dataset。

統一格式：每個 split 是一個 CSV，欄位 path,label（label 為 0~4）。
Dataset 回傳 [0,1] 範圍的影像張量與眼底圓形 mask；
正規化（mean/std）放在模型裡做，因為 SME 必須在 [0,1] 空間做 FFT。
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.v2 as T


def crop_fundus(img: Image.Image, thresh: int = 10) -> Image.Image:
    """裁掉眼底影像周圍的黑邊，並補成正方形（不同資料集黑邊比例差很多，會造成跨域差異）。"""
    arr = np.asarray(img.convert("RGB"))
    gray = arr.mean(axis=2)
    ys, xs = np.where(gray > thresh)
    if len(ys) == 0:
        return img.convert("RGB")
    arr = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = arr.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=arr.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = arr
    return Image.fromarray(out)


def fundus_mask(x: torch.Tensor, thresh: float = 10 / 255) -> torch.Tensor:
    """由影像亮度估計眼底圓形區域，回傳 (1,H,W) 的 0/1 mask。"""
    return (x.mean(dim=0, keepdim=True) > thresh).float()


def build_transforms(img_size: int, train: bool, rotate_interp: str = "nearest",
                     rotate_deg: float = 180):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(rotate_deg, interpolation=T.InterpolationMode(rotate_interp)),
        ])
    return T.Resize((img_size, img_size))


class FundusDataset(Dataset):
    def __init__(self, csv_path: str, img_size: int, train: bool, crop: bool = True,
                 augment: bool = True, rotate_interp: str = "nearest", rotate_deg: float = 180):
        self.df = csv_path if isinstance(csv_path, pd.DataFrame) else pd.read_csv(csv_path)
        self.img_size = img_size
        self.crop = crop
        self.tf = build_transforms(img_size, train and augment, rotate_interp, rotate_deg)
        self.to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.df)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        # prepare_data 的快取已裁過黑邊並補成正方形，跳過可讓讀圖快約 2 倍
        if self.crop and img.width != img.height:
            img = crop_fundus(img)
        x = self.tf(self.to_tensor(img)).clamp(0, 1)
        return x, fundus_mask(x), int(row["label"])
