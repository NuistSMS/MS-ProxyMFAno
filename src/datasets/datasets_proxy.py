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


def pad_image(image, target_size=256, padding_value=0):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    width, height = image.size
    if width == target_size and height == target_size:
        return image

    width_height_diff = abs(width - height)
    mode = image.mode

    if mode == "L":
        fill_value = padding_value
    else:
        fill_value = (padding_value,) * len(image.getbands())
    # If one side already equals target and the other is close, pad to target.    
    if max(width, height) == target_size and width_height_diff <= 50:
        padded = Image.new(mode, (target_size, target_size), fill_value)
        padded.paste(image, (0, 0))
        return padded    
    

    # Otherwise center-crop to square then pad into target canvas (though crop is already square).
    if width > height:
        crop_left = (width - height) // 2
        crop_top = 0
        crop_right = crop_left + height
        crop_bottom = height
    else:
        crop_top = (height - width) // 2
        crop_left = 0
        crop_bottom = crop_top + width
        crop_right = width

    cropped = image.crop((crop_left, crop_top, crop_right, crop_bottom))
    padded = Image.new(mode, (target_size, target_size), fill_value)
    paste_position = ((target_size - cropped.width) // 2, (target_size - cropped.height) // 2)
    padded.paste(cropped, paste_position)
    return padded


def build_image_transform(resize: int):
    return T.Compose(
        [
            T.Resize((resize, resize)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def build_label_transform(resize: int):
    return T.Compose(
        [
            T.Resize((resize, resize)),
            T.ToTensor(),
        ]
    )


def img_transform(
    img: Image.Image,
    si_label: Image.Image | None,
    is_size: int,
    resize: int,
    data_type: str,
):
    img = pad_image(img, is_size)
    image_transform = build_image_transform(resize)

    if si_label is None:
        return image_transform(img)  # inference: [-1, 1]

    si_label = pad_image(si_label, is_size)

    if data_type == "train":
        color_jitter = T.ColorJitter(brightness=0.2, contrast=0.1)
        img = color_jitter(img)

        if random.random() > 0.5:
            img = TF.hflip(img)
            si_label = TF.hflip(si_label)

        angle = random.uniform(-15, 15)
        img = TF.rotate(img, angle, expand=False, fill=0)
        si_label = TF.rotate(si_label, angle, expand=False, fill=0)

    label_transform = build_label_transform(resize)

    img_t = image_transform(img)       # [1, H, W], normalized to [-1, 1]
    label_t = label_transform(si_label)  # [1, H, W], kept in [0, 1]
    return img_t, label_t



class OCTDataset(Dataset):
    def __init__(self, data_type: str, input_dir: str, target_dir: str = ""):
        self.data_type = data_type
        self.input_dir = input_dir
        self.target_dir = target_dir

        exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]

        self.file_list = []
        for ext in exts:
            self.file_list.extend(glob.glob(os.path.join(input_dir, ext)))
        self.file_list = sorted(self.file_list)

        self.SI_label_dict = {}
        if self.data_type in ["train", "val"]:
            if not self.target_dir:
                raise ValueError(f"{self.data_type} mode requires target_dir")

            target_files = []
            for ext in exts:
                target_files.extend(glob.glob(os.path.join(target_dir, ext)))
            for p in target_files:
                self.SI_label_dict[os.path.basename(p)] = p

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx: int):
        data_path = self.file_list[idx]
        image = Image.open(data_path).convert("L")

        if self.data_type in ["train", "val"]:
            file_name = os.path.basename(data_path)
            si_label_path = self.SI_label_dict.get(file_name)
            if si_label_path is None:
                print(si_label_path)
                raise FileNotFoundError(f"No matching target image found for: {file_name}")

            si_label = Image.open(si_label_path).convert("L")

            image_tensor, si_label_tensor = img_transform(
                image, si_label, is_size=256, resize=256, data_type=self.data_type
            )

            return {
                "image": image_tensor,
                "SI_label": si_label_tensor,
                "image_path": data_path,
                "SI_label_path": si_label_path,
                "shape": np.asarray(image).shape,
            }

        if self.data_type == "inference":
            image_tensor = img_transform(image, None, is_size=256, resize=256, data_type=self.data_type)
            return {
                "image": image_tensor,
                "image_path": data_path,
                "image_name": os.path.splitext(os.path.basename(data_path))[0],
                "shape": np.asarray(image).shape,
            }

        raise ValueError(f"Unsupported data_type: {self.data_type}")

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(base_dir, 'data', 'inference')
    infer_dataset = OCTDataset(data_type='inference',input_dir=input_dir)
    print(len(infer_dataset))
    
    
    
    
    