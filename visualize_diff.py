#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch image comparison and visualization script.

This script compares paired images from two folders, computes SSIM-based
anomaly maps, generates heatmap overlays, and saves concatenated results.

Outputs include:
    - original image
    - reconstructed/generated image
    - anomaly map
    - heatmap overlay

Example:
    python visualize_diff.py \
        --reference_dir ./data/reference \
        --recon_dir ./data/recon \
        --output_dir ./output
"""

import os
import glob
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms
import torchgeometry as tgm
from matplotlib import cm


def load_font(font_size=20):
    try:
        return ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        return ImageFont.load_default()


def find_common_files(folders, extensions=(".png", ".jpg", ".jpeg")):
    all_files = []
    for folder in folders:
        files = set()
        for ext in extensions:
            pattern = os.path.join(folder, f"*{ext}")
            files.update(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(pattern))
        all_files.append(files)

    if not all_files:
        return set()
    return set.intersection(*all_files)


def find_image_path(folder, file_name, extensions=(".png", ".jpg", ".jpeg")):
    for ext in extensions:
        candidate = os.path.join(folder, file_name + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def compute_anomaly_map(image1, image2, ssim_module):
    transform = transforms.ToTensor()

    img1_tensor = transform(image1).unsqueeze(0)
    img2_tensor = transform(image2).unsqueeze(0)

    dssim = ssim_module(img1_tensor, img2_tensor).mean(1, keepdim=True)
    ssim = 1 - 2 * dssim
    anomaly_map = 1 - ssim

    anomaly_map = anomaly_map.squeeze().cpu().numpy()
    return anomaly_map


def anomaly_to_image(anomaly_map, scale_factor=100):
    anomaly_map = anomaly_map * 255 * scale_factor
    anomaly_map = np.clip(anomaly_map, 0, 255).astype(np.uint8)
    return Image.fromarray(anomaly_map)


def create_heatmap_overlay(base_image, diff_image, alpha=0.5, cmap_name="jet"):
    base_image = base_image.convert("RGB")
    diff_array = np.array(diff_image).astype(np.float32)

    diff_min = diff_array.min()
    diff_max = diff_array.max()

    if diff_max > diff_min:
        diff_normalized = (diff_array - diff_min) / (diff_max - diff_min)
    else:
        diff_normalized = np.zeros_like(diff_array, dtype=np.float32)

    colormap = cm.get_cmap(cmap_name)
    heatmap = (colormap(diff_normalized)[:, :, :3] * 255).astype(np.uint8)

    heatmap_img = Image.fromarray(heatmap).resize(base_image.size, Image.BILINEAR)
    blended_img = Image.blend(base_image, heatmap_img, alpha=alpha)
    return blended_img


def concat_images_with_titles(images, titles, font):
    rgb_images = [img.convert("RGB") if img.mode != "RGB" else img for img in images]

    widths, heights = zip(*(img.size for img in rgb_images))
    total_width = sum(widths)
    max_height = max(heights) + 30

    combined_img = Image.new("RGB", (total_width, max_height), (255, 255, 255))
    draw = ImageDraw.Draw(combined_img)

    x_offset = 0
    for img, title in zip(rgb_images, titles):
        combined_img.paste(img, (x_offset, 0))
        draw.text((x_offset + 10, max_height - 25), title, fill=(0, 0, 0), font=font)
        x_offset += img.width

    return combined_img


def process_images(reference_dir, recon_dir, output_dir, alpha=0.5, scale_factor=100):
    os.makedirs(output_dir, exist_ok=True)
    font = load_font()
    ssim_module = tgm.losses.SSIM(5, max_val=1.0)

    titles = ["ori", "sr", "diff", "heatmap"]
    common_files = find_common_files([reference_dir, recon_dir])

    if not common_files:
        print("No common files found in the specified folders.")
        return

    for file_name in sorted(common_files):
        ref_path = find_image_path(reference_dir, file_name)
        recon_path = find_image_path(recon_dir, file_name)

        if ref_path is None or recon_path is None:
            print(f"Skipping {file_name}: missing file.")
            continue

        try:
            ref_img = Image.open(ref_path).convert("L")
            recon_img = Image.open(recon_path).convert("L")

            anomaly_map = compute_anomaly_map(ref_img, recon_img, ssim_module)
            diff_image = anomaly_to_image(anomaly_map, scale_factor=scale_factor)
            heatmap_image = create_heatmap_overlay(ref_img, diff_image, alpha=alpha)

            images = [ref_img, recon_img, diff_image, heatmap_image]
            combined_img = concat_images_with_titles(images, titles, font)

            save_path = os.path.join(output_dir, file_name + "_combined.png")
            combined_img.save(save_path)
            print(f"Saved: {save_path}")

        except Exception as e:
            print(f"Error processing {file_name}: {e}")

    print("Processing complete.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch visualize image differences with SSIM anomaly map and heatmap overlay."
    )
    parser.add_argument("--reference_dir", type=str, required=True, help="Directory of reference/original images")
    parser.add_argument("--recon_dir", type=str, required=True, help="Directory of reconstructed/generated images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output images")
    parser.add_argument("--alpha", type=float, default=0.5, help="Blend ratio for heatmap overlay")
    parser.add_argument("--scale_factor", type=float, default=100, help="Scale factor for anomaly visualization")
    return parser.parse_args()


def main():
    args = parse_args()
    process_images(
        reference_dir=args.reference_dir,
        recon_dir=args.recon_dir,
        output_dir=args.output_dir,
        alpha=args.alpha,
        scale_factor=args.scale_factor,
    )


if __name__ == "__main__":
    main()
