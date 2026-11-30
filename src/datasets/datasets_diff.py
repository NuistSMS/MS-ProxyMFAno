import glob
import os
import random
import logging
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
import torchvision.transforms.functional as TF

logging.getLogger("PIL").setLevel(logging.WARNING)

IMG_EXTS = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]


def _basename_no_ext(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _collect_files(folder: str):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def _index_by_basename(folder: str):
    """basename -> full path"""
    m = {}
    for p in _collect_files(folder):
        m[_basename_no_ext(p)] = p
    return m


def transform_tensor(resize: int | None, min_max=(-1, 1)):
    """
    PIL(L) -> Tensor[1,H,W] scaled to [min_max]
    """
    lo, hi = min_max
    ops = []
    if isinstance(resize, int):
        ops.append(T.Resize((resize, resize)))
    ops.append(T.ToTensor())  # [0,1]
    ops.append(T.Lambda(lambda x: x * (hi - lo) + lo))
    return T.Compose(ops)


def sr3_transform(
    lr1: Image.Image,
    lr2: Image.Image,
    hr: Image.Image | None,
    data_type: str,
    resize: int | None,
    min_max=(-1, 1),
    hflip_p=0.5,
    rotate_deg=60.0,
):
    # ensure grayscale
    lr1 = lr1.convert("L")
    lr2 = lr2.convert("L")
    if hr is not None:
        hr = hr.convert("L")

    # train augmentation (consistent)
    if data_type == "train":
        if random.random() < hflip_p:
            lr1 = TF.hflip(lr1)
            lr2 = TF.hflip(lr2)
            if hr is not None:
                hr = TF.hflip(hr)

        if rotate_deg and rotate_deg > 0:
            angle = random.uniform(-rotate_deg, rotate_deg)
            lr1 = TF.rotate(lr1, angle, fill=255)
            lr2 = TF.rotate(lr2, angle, fill=255)
            if hr is not None:
                hr = TF.rotate(hr, angle, fill=255)

    tfm = transform_tensor(resize=resize, min_max=min_max)
    lr1_t = tfm(lr1)  # [1,H,W]
    lr2_t = tfm(lr2)  # [1,H,W]
    lr_t = torch.cat([lr1_t, lr2_t], dim=0)  # [2,H,W]

    if hr is None:
        return lr_t

    hr_t = tfm(hr)  # [1,H,W]
    return lr_t, hr_t


class SR3Dataset(Dataset):
    """
    SR3 dataset:
      - LR: concat([LR_scale1_gray, LR_scale2_gray]) -> [2,H,W]
      - HR: original gray image -> [1,H,W]

    Matching: basename (no ext) must exist in all required folders.
    train/val: return LR + HR
    inference: return LR only
    """

    def __init__(
        self,
        data_type: str,
        lr1_dir: str,      # scale 1
        lr2_dir: str,      # scale 2
        hr_dir: str = "",
        resize: int | None = None,   
        min_max: tuple = (-1, 1),
        data_len: int = -1,
        hflip_p: float = 0.5,
        rotate_deg: float = 60.0,
    ):
        if data_type not in ["train", "val", "inference"]:
            raise ValueError(f"Unsupported data_type: {data_type}")

        self.data_type = data_type
        self.lr1_dir = lr1_dir
        self.lr2_dir = lr2_dir
        self.hr_dir = hr_dir
        self.resize = resize
        self.min_max = min_max
        self.data_len = data_len
        self.hflip_p = hflip_p
        self.rotate_deg = rotate_deg

        # index LR by basename
        self.lr1_map = _index_by_basename(lr1_dir)
        self.lr2_map = _index_by_basename(lr2_dir)

        if not self.lr1_map:
            raise FileNotFoundError(f"No images found in lr1_dir: {lr1_dir}")
        if not self.lr2_map:
            raise FileNotFoundError(f"No images found in lr2_dir: {lr2_dir}")

        # file_list driven by lr1
        self.file_list = _collect_files(lr1_dir)

        # HR index for train/val
        self.hr_map = {}
        if self.data_type in ["train", "val"]:
            if not self.hr_dir:
                raise ValueError(f"{self.data_type} mode requires hr_dir")
            self.hr_map = _index_by_basename(hr_dir)
            if not self.hr_map:
                raise FileNotFoundError(f"No images found in hr_dir: {hr_dir}")

        # optionally cap length
        if self.data_len is not None and self.data_len > 0:
            self.file_list = self.file_list[: min(self.data_len, len(self.file_list))]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx: int):
        lr1_path = self.file_list[idx]
        name = _basename_no_ext(lr1_path)

        lr2_path = self.lr2_map.get(name)

        if self.data_type in ["train", "val"]:
            r = np.random.rand()

            if r < 1/3:
                lr1_path = lr1_path.replace("/NORMAL/", "/NORMAL_CNV/")
                lr2_path = lr2_path.replace("/NORMAL/", "/NORMAL_CNV/")
            elif r < 2/3:
                lr1_path = lr1_path.replace("/NORMAL/", "/NORMAL_DME/")
                lr2_path = lr2_path.replace("/NORMAL/", "/NORMAL_DME/")

            lr1 = Image.open(lr1_path)
            lr2 = Image.open(lr2_path)

            hr_path = self.hr_map.get(name)
            if hr_path is None:
                raise FileNotFoundError(f"No matching target image found for: {name}")

            hr = Image.open(hr_path)

            lr_t, hr_t = sr3_transform(
                lr1, lr2, hr,
                data_type=self.data_type,
                resize=self.resize,
                min_max=self.min_max,
                hflip_p=self.hflip_p,
                rotate_deg=self.rotate_deg,
            )

            return {
                "LR": lr_t,           # [2,H,W]
                "HR": hr_t,           # [1,H,W]
                "name": name,
                "lr1_path": lr1_path,
                "lr2_path": lr2_path,
                "hr_path": hr_path,
                "shape": np.asarray(hr.convert("L")).shape,
            }

        if self.data_type == "inference":
            lr1 = Image.open(lr1_path)
            lr2 = Image.open(lr2_path)
        
            lr_t = sr3_transform(
                lr1, lr2, None,
                data_type=self.data_type,
                resize=self.resize,
                min_max=self.min_max,
                hflip_p=self.hflip_p,
                rotate_deg=self.rotate_deg,
            )
            return {
                "LR": lr_t,           # [2,H,W]
                "name": name,
                "lr1_path": lr1_path,
                "lr2_path": lr2_path,
                "shape": np.asarray(lr1.convert("L")).shape,
            }


        raise ValueError(f"Unsupported data_type: {self.data_type}")
if __name__ == "__main__":
    lr1_dir = "/path/to/lr1"   
    lr2_dir = "/path/to/lr2"   
    hr_dir  = "/path/to/hr"    

    resize = 256 

    # ---- train ----
    ds_tr = SR3Dataset(
        data_type="train",
        lr1_dir=lr1_dir,
        lr2_dir=lr2_dir,
        hr_dir=hr_dir,
        resize=resize,
        data_len=1,
    )
    s = ds_tr[0]
    assert "LR" in s and "HR" in s
    assert s["LR"].shape[0] == 2, f"LR channels should be 2, got {s['LR'].shape}"
    assert s["HR"].shape[0] == 1, f"HR channels should be 1, got {s['HR'].shape}"
    if resize is not None:
        assert tuple(s["LR"].shape[-2:]) == (resize, resize)
        assert tuple(s["HR"].shape[-2:]) == (resize, resize)

    # ---- inference ----
    ds_inf = SR3Dataset(
        data_type="inference",
        lr1_dir=lr1_dir,
        lr2_dir=lr2_dir,
        resize=resize,
        data_len=1,
    )
    s2 = ds_inf[0]
    assert "LR" in s2 and "HR" not in s2
    assert s2["LR"].shape[0] == 2

    print("OK")        
