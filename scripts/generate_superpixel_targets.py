"""
generate_superpixel_targets.py

Generate superpixel-based target images from an input image folder using OpenCV SLIC.
For each image, the script partitions the image into superpixels and replaces each
superpixel region with its mean color, producing a simplified target image that
preserves coarse structure while reducing local texture details.

The script processes all supported image files in the input directory and saves one
output image per input image using the same filename.

Example:
    python scripts/generate_superpixel_targets.py \
        --input_dir datasets/train/NORMAL \
        --output_dir datasets/train/NORMAL_SP \
        --region_size 15 \
        --ruler 20 \
        --iterations 15
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate superpixel target images from input images.'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing input images'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save generated superpixel images'
    )
    parser.add_argument(
        '--region_size',
        type=int,
        default=15,
        help='Region size for SLIC superpixel generation'
    )
    parser.add_argument(
        '--ruler',
        type=float,
        default=20.0,
        help='Ruler parameter for SLIC'
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=15,
        help='Number of SLIC iterations'
    )
    return parser.parse_args()


def process_image(img_path: Path, output_dir: Path, region_size: int, ruler: float, iterations: int):
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f'Failed to read image: {img_path}')

    if not hasattr(cv2, 'ximgproc'):
        raise ImportError(
            'cv2.ximgproc is not available. Please install opencv-contrib-python.'
        )

    slic = cv2.ximgproc.createSuperpixelSLIC(
        img,
        region_size=region_size,
        ruler=ruler
    )
    slic.iterate(iterations)

    labels = slic.getLabels()
    num_superpixels = slic.getNumberOfSuperpixels()

    superpixel_img = np.zeros_like(img)

    for i in range(num_superpixels):
        mask = labels == i
        if np.any(mask):
            mean_color = np.mean(img[mask], axis=0).astype(np.uint8)
            superpixel_img[mask] = mean_color

    save_path = output_dir / img_path.name
    cv2.imwrite(str(save_path), superpixel_img)


def process_folder(input_dir: Path, output_dir: Path, region_size: int, ruler: float, iterations: int):
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted([
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
    ])

    if not image_files:
        print(f'No images found in: {input_dir}')
        return

    print(f'Found {len(image_files)} images in {input_dir}')
    print(f'Saving results to {output_dir}')

    failed_files = []

    for img_path in tqdm(image_files, desc='Generating superpixel targets', unit='image'):
        try:
            process_image(
                img_path=img_path,
                output_dir=output_dir,
                region_size=region_size,
                ruler=ruler,
                iterations=iterations
            )
        except Exception as e:
            failed_files.append((img_path.name, str(e)))

    print('Done.')

    if failed_files:
        print(f'Failed on {len(failed_files)} files:')
        for name, err in failed_files:
            print(f'  - {name}: {err}')


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f'Input directory does not exist: {input_dir}')

    process_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        region_size=args.region_size,
        ruler=args.ruler,
        iterations=args.iterations
    )


if __name__ == '__main__':
    main()
