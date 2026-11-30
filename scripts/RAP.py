"""
RAP.py

Generate a mixed proxy dataset from normal OCT images using three synthetic settings:
1. keep the image normal,
2. synthesize CNV/DME abnormalities by pasting lesion patches,
3. synthesize DRUSEN-like abnormalities by local free-form deformation (FFD).

This script is designed to create proxy targets for downstream training or preprocessing.
For each image in the normal set, the script randomly assigns it as either:
- a normal sample, or
- an abnormal sample.

Among abnormal samples, one lesion type is randomly selected from:
- CNV
- DME
- DRUSEN

Main features:
- keeps the total number of outputs equal to the number of input normal images,
- uses approximately a 1:1 ratio between normal and abnormal samples,
- generates synthetic abnormalities from lesion patches or local deformation,
- runs a trained proxy model on the final image,
- saves the generated proxy image to the target directory.

Expected inputs:
- normal OCT images,
- CNV lesion patch directory,
- DME lesion patch directory,
- trained proxy model checkpoint.

Output:
- one proxy image per input normal image, saved with the same filename.

Example:
    python RAP.py \
        --normal_dir datasets/train/NORMAL \
        --cnv_dir datasets/train/CNV_slice \
        --dme_dir datasets/train/DME_slice \
        --checkpoint checkpoints/proxy_r15.pt \
        --save_dir datasets/train/NORMAL_PROXY_MIXED_r15
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from scipy.interpolate import BSpline
from tqdm import tqdm
from torchvision import transforms as T


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a mixed proxy dataset from normal images, lesion patches, and DRUSEN deformation."
    )
    parser.add_argument(
        "--normal_dir",
        type=str,
        required=True,
        help="Directory containing normal images.",
    )
    parser.add_argument(
        "--cnv_dir",
        type=str,
        required=True,
        help="Directory containing CNV lesion patches.",
    )
    parser.add_argument(
        "--dme_dir",
        type=str,
        required=True,
        help="Directory containing DME lesion patches.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="Directory to save generated proxy images.",
    )
    parser.add_argument(
        "--commitment_cost",
        type=float,
        default=0.25,
        help="Model hyperparameter used to initialize the proxy model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference.",
    )
    parser.add_argument(
        "--drusen_iterations",
        type=int,
        default=4,
        help="Maximum number of DRUSEN deformation attempts.",
    )
    parser.add_argument(
        "--drusen_apply_prob",
        type=float,
        default=0.5,
        help="Probability of applying one DRUSEN deformation in each iteration.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    """Create a directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def is_image_file(path: Path) -> bool:
    """Check whether a file is an image."""
    return path.suffix.lower() in IMG_EXTENSIONS


def list_images(folder: str):
    """List and sort image files in a folder."""
    folder = Path(folder)
    files = sorted([p for p in folder.iterdir() if p.is_file() and is_image_file(p)])
    return files


def load_grayscale_image(image_path: Path) -> Image.Image:
    """Load an image as grayscale PIL image."""
    return Image.open(image_path).convert("L")


def get_tensor_transform():
    """Return grayscale tensor transform normalized to [-1, 1]."""
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5]),
    ])


def save_proxy_tensor(proxy_tensor: torch.Tensor, save_path: str):
    """
    Save a proxy tensor as an 8-bit grayscale image.

    Expected shape:
        - [1, H, W]
        - [B, 1, H, W]
    """
    if proxy_tensor.dim() == 4:
        proxy_tensor = proxy_tensor[0]

    proxy_tensor = proxy_tensor.detach().cpu().float()
    proxy_tensor = (proxy_tensor * 0.5 + 0.5).clamp(0, 1)
    proxy_image = (proxy_tensor.squeeze(0).numpy() * 255.0).astype(np.uint8)

    cv2.imwrite(save_path, proxy_image)


def get_extreme_points(contour):
    """Return the bounding box extremes of a contour."""
    x, y, w, h = cv2.boundingRect(contour)
    return x, x + w, y, y + h


def get_foreground_mask(image):
    """
    Extract a foreground mask from an OCT image.

    The largest connected contour is treated as the foreground.
    Returns a binary mask with values in {0, 1}.
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(image, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(image, dtype=np.uint8)
        cv2.drawContours(mask, [largest_contour], -1, color=1, thickness=cv2.FILLED)
        return mask

    return np.ones_like(image, dtype=np.uint8)


def get_center_from_roi(image):
    """
    Estimate a lesion placement center from a foreground ROI.

    If a bright region is found inside the main foreground, its center is used.
    Otherwise, the image center is returned.
    """
    _, thresh = cv2.threshold(image, 254, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x_min, x_max, y_min, y_max = get_extreme_points(largest_contour)

        mask_roi = np.zeros_like(image, dtype=np.uint8)
        cv2.drawContours(mask_roi, [largest_contour], -1, color=255, thickness=cv2.FILLED)

        roi_gray = cv2.bitwise_and(image, image, mask=mask_roi)
        _, bright_thresh = cv2.threshold(roi_gray, 50, 255, cv2.THRESH_BINARY)

        if len(bright_thresh.shape) == 3:
            bright_thresh = cv2.cvtColor(bright_thresh, cv2.COLOR_BGR2GRAY)

        bright_contours, _ = cv2.findContours(
            bright_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if bright_contours:
            bright_contour = max(bright_contours, key=cv2.contourArea)
            bx_min, bx_max, by_min, by_max = get_extreme_points(bright_contour)

            bx_min = max(bx_min, x_min)
            bx_max = min(bx_max, x_max)
            by_min = max(by_min, y_min)
            by_max = min(by_max, y_max)

            center_x = (bx_min + bx_max) // 2
            center_y = (by_min + by_max) // 2
            return center_x, center_y

    h, w = image.shape[:2]
    return w // 2, h // 2


def estimate_paste_center(image: Image.Image):
    """Estimate the lesion paste center using simple preprocessing and contour analysis."""
    image_np = np.array(image)
    processed = image_np.copy()

    processed[processed > 250] = 0
    processed = Image.fromarray(processed)
    processed = processed.filter(ImageFilter.MinFilter(3))
    processed = ImageEnhance.Contrast(processed).enhance(2)
    processed = np.array(processed)

    if len(processed.shape) == 3 and processed.shape[2] == 3:
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    elif len(processed.shape) == 2:
        gray = processed
    else:
        raise ValueError(f"Unexpected image format with shape {processed.shape}")

    gray = cv2.medianBlur(gray, 5)
    _, gray = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    kernel = np.ones((15, 15), np.uint8)
    closing = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closing.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = image_np.shape[:2]
        return w // 2, h // 2

    largest_contour = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(image_np, dtype=np.uint8)
    cv2.drawContours(mask, [largest_contour], 0, 255, cv2.FILLED)

    roi = cv2.bitwise_and(image_np, mask)
    return get_center_from_roi(roi)


def synthesize_patch_abnormal(healthy_image: Image.Image, lesion_patch: np.ndarray) -> np.ndarray:
    """
    Paste a cropped lesion patch onto a healthy image.

    This function is used for CNV and DME synthesis.
    """
    healthy_np = np.array(healthy_image.convert("L"))
    foreground_mask = get_foreground_mask(healthy_np)
    center_x, center_y = estimate_paste_center(healthy_image)

    image_h, image_w = healthy_np.shape
    lesion_h, lesion_w = lesion_patch.shape

    if lesion_h > 200:
        crop_h = random.randint(max(lesion_h // 4, 1), max(lesion_h // 2, 1))
    else:
        crop_h = lesion_h

    crop_w = random.randint(max(lesion_w // 2, 1), max(lesion_w * 3 // 4, 1))

    crop_h = min(crop_h, lesion_h)
    crop_w = min(crop_w, lesion_w)

    cropped_patch = lesion_patch[
        (lesion_h - crop_h) // 2:(lesion_h - crop_h) // 2 + crop_h,
        (lesion_w - crop_w) // 2:(lesion_w - crop_w) // 2 + crop_w,
    ]

    canvas = np.zeros((image_h, image_w), dtype=np.uint8)

    top = max(center_y - crop_h // 2, 0)
    left = max(center_x - crop_w // 2, 0)
    bottom = min(top + crop_h, image_h)
    right = min(left + crop_w, image_w)

    patch_h = bottom - top
    patch_w = right - left

    canvas[top:bottom, left:right] = cropped_patch[:patch_h, :patch_w]

    lesion_mask = (canvas > 0).astype(np.uint8) * foreground_mask
    lesion_region = canvas * foreground_mask

    synthesized = (1 - lesion_mask) * healthy_np + lesion_region
    synthesized = synthesized * foreground_mask

    return synthesized.astype(np.uint8)


# =========================================================
# DRUSEN synthesis based on local FFD deformation
# =========================================================
def extract_foreground_bbox(image: np.ndarray):
    """
    Extract a foreground bounding box from a grayscale OCT image.

    Returns:
        (top_left, top_right, bottom_left, bottom_right) or None
    """
    if len(image.shape) != 2:
        raise ValueError("extract_foreground_bbox expects a grayscale image.")

    _, thresh = cv2.threshold(image, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    top_left = (x, y)
    top_right = (x + w, y)
    bottom_left = (x, y + h)
    bottom_right = (x + w, y + h)

    return top_left, top_right, bottom_left, bottom_right


def build_knot_vector(n_control: int, degree: int = 3):
    """Build an open uniform knot vector for B-spline interpolation."""
    n_knots = n_control + degree + 1
    knots = np.zeros(n_knots, dtype=np.float32)
    knots[degree:n_knots - degree] = np.linspace(0.0, 1.0, n_knots - 2 * degree)
    knots[n_knots - degree:] = 1.0
    return knots


def cubic_bspline_basis(n_control: int, samples: int, degree: int = 3):
    """
    Generate B-spline basis matrix.

    Returns:
        basis matrix with shape [samples, n_control]
    """
    knots = build_knot_vector(n_control, degree=degree)
    t = np.linspace(0.0, 1.0, samples)
    basis = np.zeros((samples, n_control), dtype=np.float32)

    for i in range(n_control):
        coeff = np.zeros(n_control, dtype=np.float32)
        coeff[i] = 1.0
        spline = BSpline(knots, coeff, degree, extrapolate=False)
        values = spline(t)
        values = np.nan_to_num(values, nan=0.0)
        basis[:, i] = values

    return basis


def init_b_spline_parameters(image: np.ndarray, row_blocks: int, col_blocks: int, min_val: int, max_val: int):
    """
    Initialize random 2D displacement parameters for B-spline FFD.

    Returns:
        control grid with shape [row_blocks + 3, col_blocks + 3, 2]
    """
    control_h = row_blocks + 3
    control_w = col_blocks + 3

    displacement = np.random.randint(
        min_val, max_val + 1, size=(control_h, control_w, 2)
    ).astype(np.float32)

    displacement[0, :, :] = 0
    displacement[-1, :, :] = 0
    displacement[:, 0, :] = 0
    displacement[:, -1, :] = 0

    return displacement


def bspline_ffd(image: np.ndarray, row_blocks: int, col_blocks: int, control_points: np.ndarray):
    """
    Apply B-spline free-form deformation to a grayscale image.

    Args:
        image: Input grayscale image of shape [H, W]
        row_blocks: Number of row blocks
        col_blocks: Number of column blocks
        control_points: Displacement control grid [row_blocks+3, col_blocks+3, 2]

    Returns:
        Deformed image with the same shape as input
    """
    h, w = image.shape

    basis_y = cubic_bspline_basis(row_blocks + 3, h)
    basis_x = cubic_bspline_basis(col_blocks + 3, w)

    disp_y = np.einsum("ik,kld,jl->ij", basis_y, control_points[:, :, 0], basis_x)
    disp_x = np.einsum("ik,kld,jl->ij", basis_y, control_points[:, :, 1], basis_x)

    grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    map_y = (grid_y + disp_y).astype(np.float32)
    map_x = (grid_x + disp_x).astype(np.float32)

    deformed = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    return deformed


def apply_random_ffd(image: np.ndarray):
    """
    Apply one random B-spline FFD deformation.
    """
    row_blocks = random.randint(15, 30)
    col_blocks = random.randint(20, 40)
    max_val = random.randint(5, 20)
    min_val = -max_val

    control_points = init_b_spline_parameters(
        image=image,
        row_blocks=row_blocks,
        col_blocks=col_blocks,
        min_val=min_val,
        max_val=max_val,
    )
    deformed = bspline_ffd(image, row_blocks, col_blocks, control_points)
    return deformed


def overlay_deformed_region(image: np.ndarray):
    """
    Overlay a locally deformed region back onto the original image.

    Deformation steps:
        1. Estimate a foreground region.
        2. Apply FFD to the whole image.
        3. Replace the foreground bounding-box region using the deformed result.

    Returns:
        (updated_image, changed_mask) or None
    """
    bbox = extract_foreground_bbox(image)
    if bbox is None:
        return None

    top_left, top_right, bottom_left, bottom_right = bbox
    x1, y1 = top_left
    x2, y2 = bottom_right

    original_img = image.copy()
    deformed_img = apply_random_ffd(image)

    changed_mask = np.zeros_like(image, dtype=np.uint8)
    changed_mask[y1:y2, x1:x2] = 255

    deformed_region = deformed_img[y1:y2, x1:x2]
    original_img[y1:y2, x1:x2] = deformed_region

    return original_img, changed_mask


def synthesize_drusen_abnormal(image: np.ndarray, iterations: int = 4, apply_prob: float = 0.5):
    """
    Synthesize DRUSEN-like abnormality using repeated local FFD deformation.

    Returns:
        final_image: synthesized grayscale image
        final_mask: binary mask of changed regions
    """
    final_image = image.copy()
    final_mask = np.zeros_like(image, dtype=np.uint8)

    for _ in range(iterations):
        if np.random.rand() < apply_prob:
            result = overlay_deformed_region(final_image)
            if result is not None:
                updated_image, changed_mask = result
                final_image = updated_image
                final_mask = cv2.bitwise_or(final_mask, changed_mask)

    return final_image, final_mask


# =========================================================
# Model
# =========================================================
def build_model(commitment_cost: float):
    """
    Build the proxy model.

    Update this import according to your project structure.
    """
    from src.models.Proxy.Proxy_SI_Model import Model_conv
    return Model_conv(commitment_cost)


def load_model(checkpoint_path: str, commitment_cost: float, device: torch.device):
    """Load model weights from checkpoint."""
    model = build_model(commitment_cost)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_model(model, image: Image.Image, device: torch.device) -> torch.Tensor:
    """
    Run model inference and return the proxy output.

    This function assumes the model returns either:
        - a tensor
        - or a tuple/list where the second item is the proxy
    """
    transform = get_tensor_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)

    outputs = model(input_tensor)

    if isinstance(outputs, (tuple, list)):
        if len(outputs) >= 2:
            proxy = outputs[1]
        else:
            proxy = outputs[0]
    else:
        proxy = outputs

    return proxy


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.save_dir)

    normal_images = list_images(args.normal_dir)
    cnv_patches = list_images(args.cnv_dir)
    dme_patches = list_images(args.dme_dir)

    if len(normal_images) == 0:
        raise ValueError(f"No normal images found in: {args.normal_dir}")
    if len(cnv_patches) == 0:
        raise ValueError(f"No CNV patches found in: {args.cnv_dir}")
    if len(dme_patches) == 0:
        raise ValueError(f"No DME patches found in: {args.dme_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = load_model(args.checkpoint, args.commitment_cost, device)

    lesion_pools = {
        "CNV": cnv_patches,
        "DME": dme_patches,
    }
    lesion_types = ["CNV", "DME", "DRUSEN"]

    total_count = len(normal_images)
    normal_count = total_count // 2
    abnormal_count = total_count - normal_count

    shuffled_indices = list(range(total_count))
    random.shuffle(shuffled_indices)

    normal_indices = set(shuffled_indices[:normal_count])
    abnormal_indices = set(shuffled_indices[normal_count:])

    print(f"Found {total_count} normal images.")
    print(f"Normal samples to keep   : {len(normal_indices)}")
    print(f"Abnormal samples to make : {len(abnormal_indices)}")
    print(f"Saving proxies to        : {args.save_dir}")

    lesion_type_counter = {"CNV": 0, "DME": 0, "DRUSEN": 0}

    for idx, image_path in enumerate(
        tqdm(normal_images, desc="Generating mixed proxy dataset", ncols=100)
    ):
        image_name = image_path.name
        save_path = os.path.join(args.save_dir, image_name)

        healthy_image = load_grayscale_image(image_path)

        if idx in normal_indices:
            final_image = healthy_image
        else:
            lesion_type = random.choice(lesion_types)
            lesion_type_counter[lesion_type] += 1

            if lesion_type in ["CNV", "DME"]:
                lesion_path = random.choice(lesion_pools[lesion_type])
                lesion_patch = cv2.imread(str(lesion_path), cv2.IMREAD_GRAYSCALE)
                if lesion_patch is None:
                    raise ValueError(f"Failed to read lesion patch: {lesion_path}")

                synthesized = synthesize_patch_abnormal(healthy_image, lesion_patch)
                final_image = Image.fromarray(synthesized)

            elif lesion_type == "DRUSEN":
                healthy_np = np.array(healthy_image.convert("L"))
                synthesized, _ = synthesize_drusen_abnormal(
                    healthy_np,
                    iterations=args.drusen_iterations,
                    apply_prob=args.drusen_apply_prob,
                )
                final_image = Image.fromarray(synthesized)

            else:
                raise ValueError(f"Unsupported lesion type: {lesion_type}")

        proxy = run_model(model, final_image, device)
        save_proxy_tensor(proxy, save_path)

    print("Finished.")
    print("Lesion type distribution among abnormal samples:")
    for lesion_type, count in lesion_type_counter.items():
        print(f"  {lesion_type}: {count}")


if __name__ == "__main__":
    main()
