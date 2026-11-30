"""
Test / Inference script for Proxy_SI (Model_conv VQ-VAE).
Loads a trained checkpoint and generates reconstructed SI (superpixel) images
from input OCT images.
"""

import os
import argparse
import logging

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src.datasets.datasets_proxy import OCTDataset
from src.models.Proxy.Proxy_SI_Model import Model_conv


def ensure_dir_exists(path):
    os.makedirs(path, exist_ok=True)


def setup_logging(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        ensure_dir_exists(os.path.dirname(log_file))
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers
    )

#Optovue_OCTA500
#Spectralis_OCT5K
#Cirrus_OCTID    
data_type = 'normal' # 'normal' or 'amd'
platform = 'Optovue_OCTA500'
Scale = 5
#E:\MsProxyAno\outputs\Proxy_SI\Spectralis_OCT5K\normal\train_SI_3\checkpoints
pt = 'step_26000'
def parse_args():
    parser = argparse.ArgumentParser(description="Test Proxy_SI model — generate reconstructed SI images")
    #oct data\normal_dataset_roi_256\platform_Spectralis_OCT5K
    parser.add_argument("--input_dir", type=str,  default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/{data_type}_dataset_roi_256/platform_{platform}/images",
                        help="Directory containing input OCT images (256x256)")
    parser.add_argument("--checkpoint", type=str, default=f"/mnt/e/MsProxyAno/outputs/Proxy_SI/Spectralis_OCT5K/normal/train_SI_{Scale}/checkpoints/step_12000.pt",
                        help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--out_dir", type=str,  default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/{data_type}_dataset_roi_256/platform_{platform}/reconstructions/SI_{Scale}",
                        help="Directory to save reconstructed SI images")

    parser.add_argument("--batch_size", type=int, default=16,
                        help="Inference batch size")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of dataloader workers")

    return parser.parse_args()


@torch.no_grad()
def run_inference(model, data_loader, out_dir, device):
    model.eval()
    ensure_dir_exists(out_dir)

    for data in tqdm(data_loader, desc="Inference"):
        images = data['image'].to(device, non_blocking=True)
        image_names = data['image_name']

        # Forward: model returns (vq_loss, recon_SI, perplexity)
        _, recon_SI, _ = model(images)

        for j, name in enumerate(image_names):
            # Denormalize: Normalize(0.5, 0.5) → inverse = (x * 0.5) + 0.5
            recon = recon_SI[j]
            # Clamp to [0, 1] for safe saving
            #recon = torch.clamp(recon, 0.0, 1.0)

            save_path = os.path.join(out_dir, f"{name}.png")
            save_image(recon, save_path)

    logging.info(f"Inference done. {len(data_loader.dataset)} images saved to {out_dir}")


def main():
    args = parse_args()

    setup_logging(os.path.join(args.out_dir, "test_proxy.log"))

    logging.info("Test configuration:")
    for k, v in vars(args).items():
        logging.info(f"  {k}: {v}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Dataset (inference mode: no target_dir needed)
    dataset = OCTDataset("inference", input_dir=args.input_dir)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    logging.info(f"Dataset size: {len(dataset)}")

    # Load model
    model = Model_conv(commitment_cost=0.25).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    # Handle both full checkpoint dict and state_dict-only files
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        logging.info(f"Loaded checkpoint (step={checkpoint.get('step', 'N/A')}, "
                     f"epoch={checkpoint.get('epoch', 'N/A')})")
    else:
        model.load_state_dict(checkpoint)
        logging.info("Loaded state_dict checkpoint")

    run_inference(model, data_loader, args.out_dir, device)


if __name__ == "__main__":
    main()
