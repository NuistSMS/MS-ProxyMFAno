"""
Build final_with_A_stats.pt from an existing trained checkpoint.

Usage:
    python make_final_with_A_stats.py \
        --checkpoint /path/to/best_perplexity.pt \
        --train_input /path/to/A_train/images \
        --out_checkpoint /path/to/final_with_A_stats.pt

This script:
1. Loads trained CrossDeviceProxy checkpoint.
2. Runs A-platform training images through encoder -> pre_vq_conv -> pre_vq_bn.
3. Computes channel-wise mean/std.
4. Writes them into model buffers:
       A_pre_vq_mean
       A_pre_vq_std
       has_A_adain_stats
5. Saves final_with_A_stats.pt.
"""

import os
import argparse
import logging

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.datasets_proxy import OCTDataset
from src.models.Proxy.CrossDeviceProxy import Model_conv


def ensure_dir_exists(path):
    if path is not None and path != "":
        os.makedirs(path, exist_ok=True)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )


@torch.no_grad()
def collect_A_pre_vq_stats_fixed(model, dataloader, device, eps=1e-8):
    """
    兼容 OCTDataset 返回 dict 的 A stats 统计函数。

    统计位置：
        image -> encoder -> pre_vq_conv -> pre_vq_bn

    要求 CrossDeviceProxy.Model_conv 里有：
        model.encode_pre_vq(x)
    """

    model.eval()

    old_use_adain = None
    if hasattr(model, "use_adain"):
        old_use_adain = model.use_adain
        model.use_adain = False

    sum_ = None
    sum_sq = None
    count = 0

    for data in tqdm(dataloader, desc="Collecting A pre_vq stats"):
        if isinstance(data, dict):
            x = data["image"]
        elif isinstance(data, (list, tuple)):
            x = data[0]
        else:
            x = data

        x = x.to(device, non_blocking=True)

        # 这里必须是 VQ 前、AdaIN 前的 latent
        z = model.encode_pre_vq(x)  # [B, C, H, W]
        z = z.float()

        batch_sum = z.sum(dim=(0, 2, 3))
        batch_sum_sq = (z ** 2).sum(dim=(0, 2, 3))
        batch_count = z.shape[0] * z.shape[2] * z.shape[3]

        if sum_ is None:
            sum_ = batch_sum
            sum_sq = batch_sum_sq
        else:
            sum_ += batch_sum
            sum_sq += batch_sum_sq

        count += batch_count

    if count == 0:
        raise RuntimeError("Dataloader is empty. Cannot collect A stats.")

    mean = sum_ / count
    var = sum_sq / count - mean ** 2
    std = torch.sqrt(var.clamp_min(eps))

    if old_use_adain is not None:
        model.use_adain = old_use_adain

    return mean.detach(), std.detach()


def set_A_adain_stats_fixed(model, mean, std):
    """
    Set A-platform statistics through the model method when available,
    otherwise write them directly to the registered buffers.
    """

    if hasattr(model, "set_A_adain_stats"):
        model.set_A_adain_stats(mean, std)
        return

    if not hasattr(model, "A_pre_vq_mean"):
        raise RuntimeError("model does not have A_pre_vq_mean buffer.")

    if not hasattr(model, "A_pre_vq_std"):
        raise RuntimeError("model does not have A_pre_vq_std buffer.")

    if not hasattr(model, "has_A_adain_stats"):
        raise RuntimeError("model does not have has_A_adain_stats buffer.")

    mean = mean.detach().to(model.A_pre_vq_mean.device).float()
    std = std.detach().to(model.A_pre_vq_std.device).float().clamp_min(1e-6)

    if mean.shape != model.A_pre_vq_mean.shape:
        raise ValueError(
            f"mean shape mismatch: got {mean.shape}, "
            f"expected {model.A_pre_vq_mean.shape}"
        )

    if std.shape != model.A_pre_vq_std.shape:
        raise ValueError(
            f"std shape mismatch: got {std.shape}, "
            f"expected {model.A_pre_vq_std.shape}"
        )

    model.A_pre_vq_mean.copy_(mean)
    model.A_pre_vq_std.copy_(std)
    model.has_A_adain_stats.fill_(True)

# Mixture: Proxy/Mixture_train/images       [3,5,7,10,13,15,20,25]
# OCT5K:   Proxy/OCT5K_train/images         [3,5,7,10,13,15,20,30]
# OCTA500: Proxy/OCTA500_train/images       [3,7,10,13,15,17,25,30]
TRAIN_DATASET = 'OCT5K'
Scale=10
def parse_args():
    parser = argparse.ArgumentParser(
        description="Create final_with_A_stats.pt from trained CrossDeviceProxy checkpoint"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=f"/mnt/e/MsProxyAno/outputs/Cross_Proxy_SI/Spectralis_OCT5K/normal/train_SI_{Scale}_OCT5K/checkpoints/best_perplexity.pt",
        help="Path to trained checkpoint, e.g. best_perplexity.pt or best_loss.pt or step_xxx.pt"
    )

    parser.add_argument(
        "--train_input",
        type=str,
        default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_train/images",
        help="A-platform train image directory used for training"
    )

    parser.add_argument(
        "--train_target",
        type=str,
        default=None,
        help="A-platform train target directory. Optional. Not used for stats but OCTDataset train mode may require it."
    )

    parser.add_argument(
        "--out_checkpoint",
        type=str,
        default=f"/mnt/e/MsProxyAno/outputs/Cross_Proxy_SI/Spectralis_OCT5K/normal/train_SI_{Scale}_{TRAIN_DATASET}/checkpoints/final_with_A_stats.pt",
        help="Output path for final_with_A_stats.pt"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for collecting A stats"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader workers"
    )

    # 如果 checkpoint 里面有 config，会自动覆盖下面这些默认值
    parser.add_argument(
        "--commitment_cost",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--num_embeddings",
        type=int,
        default=128
    )

    parser.add_argument(
        "--embedding_dim",
        type=int,
        default=64
    )

    parser.add_argument(
        "--decay",
        type=float,
        default=0.99
    )

    parser.add_argument(
        "--adain_strength",
        type=float,
        default=0.5
    )

    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    logging.info(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    if isinstance(checkpoint, dict) and "config" in checkpoint:
        config = checkpoint["config"]
        logging.info("Config found in checkpoint:")
        for k, v in config.items():
            logging.info(f"  {k}: {v}")
    else:
        config = {}
        logging.warning("No config found in checkpoint. Using args/default config.")

    commitment_cost = config.get("commitment_cost", args.commitment_cost)
    num_embeddings = config.get("num_embeddings", args.num_embeddings)
    embedding_dim = config.get("embedding_dim", args.embedding_dim)
    decay = config.get("decay", args.decay)
    adain_strength = config.get("adain_strength", args.adain_strength)

    logging.info("Model config:")
    logging.info(f"  commitment_cost: {commitment_cost}")
    logging.info(f"  num_embeddings: {num_embeddings}")
    logging.info(f"  embedding_dim: {embedding_dim}")
    logging.info(f"  decay: {decay}")
    logging.info(f"  adain_strength: {adain_strength}")

    model = Model_conv(
        commitment_cost=commitment_cost,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        decay=decay,
        use_adain=False,
        adain_strength=adain_strength,
    ).to(device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    missing_keys, unexpected_keys = model.load_state_dict(
        state_dict,
        strict=False
    )

    if len(missing_keys) > 0:
        logging.warning(f"Missing keys when loading model: {missing_keys}")

    if len(unexpected_keys) > 0:
        logging.warning(f"Unexpected keys when loading model: {unexpected_keys}")

    logging.info(
        f"Loaded checkpoint step={checkpoint.get('step', 'N/A') if isinstance(checkpoint, dict) else 'N/A'}, "
        f"epoch={checkpoint.get('epoch', 'N/A') if isinstance(checkpoint, dict) else 'N/A'}"
    )

    # =====================================================
    # Dataset
    # =====================================================
    # 推荐用 train 模式，因为你的训练数据就是 OCTDataset("train", input_dir, target_dir)
    # 如果 train_target 没传，尝试 inference 模式。
    if args.train_target is not None and args.train_target != "":
        dataset = OCTDataset(
            "train",
            input_dir=args.train_input,
            target_dir=args.train_target
        )
    else:
        logging.warning(
            "train_target not provided. Using OCTDataset('inference'). "
            "If your dataset class requires target in train mode, this is okay."
        )
        dataset = OCTDataset(
            "inference",
            input_dir=args.train_input
        )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    logging.info(f"A-platform dataset size: {len(dataset)}")

    # =====================================================
    # Collect A stats
    # =====================================================
    model.eval()
    model.use_adain = False

    A_mean, A_std = collect_A_pre_vq_stats_fixed(
        model=model,
        dataloader=dataloader,
        device=device
    )

    set_A_adain_stats_fixed(model, A_mean, A_std)

    logging.info("A stats collected and written into model buffers.")
    logging.info(f"  A_pre_vq_mean shape: {tuple(model.A_pre_vq_mean.shape)}")
    logging.info(f"  A_pre_vq_std shape: {tuple(model.A_pre_vq_std.shape)}")
    logging.info(f"  has_A_adain_stats: {bool(model.has_A_adain_stats.item())}")
    logging.info(f"  A mean first 5: {model.A_pre_vq_mean[:5].detach().cpu().numpy()}")
    logging.info(f"  A std first 5: {model.A_pre_vq_std[:5].detach().cpu().numpy()}")

    # =====================================================
    # Save final checkpoint
    # =====================================================
    ensure_dir_exists(os.path.dirname(args.out_checkpoint))

    final_ckpt = {
        "model_state_dict": model.state_dict(),

        # 如果原 checkpoint 里面有这些，就保留；没有就 None
        "optimizer_state_dict": checkpoint.get("optimizer_state_dict", None) if isinstance(checkpoint, dict) else None,
        "scheduler_state_dict": checkpoint.get("scheduler_state_dict", None) if isinstance(checkpoint, dict) else None,

        "epoch": checkpoint.get("epoch", None) if isinstance(checkpoint, dict) else None,
        "step": checkpoint.get("step", None) if isinstance(checkpoint, dict) else None,
        "best_loss": checkpoint.get("best_loss", None) if isinstance(checkpoint, dict) else None,
        "best_perplexity": checkpoint.get("best_perplexity", None) if isinstance(checkpoint, dict) else None,

        "config": {
            "commitment_cost": commitment_cost,
            "num_embeddings": num_embeddings,
            "embedding_dim": embedding_dim,
            "decay": decay,

            # final checkpoint 是给 B/C 跨设备推理用的
            "use_adain": True,
            "adain_strength": adain_strength,
        }
    }

    torch.save(final_ckpt, args.out_checkpoint)

    logging.info(f"Saved final checkpoint with A stats to:")
    logging.info(f"  {args.out_checkpoint}")


if __name__ == "__main__":
    main()
