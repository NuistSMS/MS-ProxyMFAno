"""
Test / Inference script for Proxy_SI CrossDeviceProxy.

Loads a trained A-platform checkpoint with:
- VQ-VAE weights
- codebook
- BN running stats
- A_pre_vq_mean / A_pre_vq_std

Then generates reconstructed SI images from B/C platform OCT images.

For cross-device inference:
    use_adain=True
    checkpoint should be final_with_A_stats.pt
"""

import os
import argparse
import logging

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src.datasets.datasets_proxy import OCTDataset

from src.models.Proxy.CrossDeviceProxy import Model_conv


def ensure_dir_exists(path):
    if path is not None and path != "":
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


# =========================================================
# 配置
# =========================================================

# Optovue_OCTA500
# Spectralis_OCT5K
# Cirrus_OCTID
data_type = 'normal'  # 'normal' or 'amd'

# 当前要推理的平台，通常是 B/C 平台
platform = 'Optovue_OCTA500'

Scale = 7

# 推荐使用训练结束保存的 final_with_A_stats.pt
# 不推荐用 step_xxx.pt 做跨设备 AdaIN 推理
pt = 'final_with_A_stats'
TRAIN_DATASET = 'OCT5K'
DATA_TYPE = 'NORMAL'#NORMAL_CNV  NORMAL_DME
def parse_args():
    parser = argparse.ArgumentParser(
        description="Test Proxy_SI CrossDeviceProxy — generate reconstructed SI images"
    )
    
    #f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_val/{DATA_TYPE}"
    #f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/amd_dataset_roi_256/platform_Optovue_OCTA500/images"
    parser.add_argument(
        "--input_dir",
        type=str,
        default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_train/{DATA_TYPE}",
        help="Directory containing input OCT images"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=f"/mnt/e/MsProxyAno/outputs/Cross_Proxy_SI/Spectralis_OCT5K/normal/train_SI_{Scale}_OCT5K/checkpoints/final_with_A_stats.pt",
        help="Path to trained CrossDeviceProxy checkpoint, recommended: final_with_A_stats.pt"
    )
    #f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_val/Cross_Proxy_at_{Scale}_scale/{DATA_TYPE}"
    #f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/amd_dataset_roi_256/platform_Optovue_OCTA500/Cross_Proxy_at_{Scale}_scales"
    parser.add_argument(
        "--out_dir",
        type=str,
        default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_train/Cross_Proxy_at_{Scale}_scale/{DATA_TYPE}",
        help="Directory to save reconstructed SI images"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Inference batch size"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of dataloader workers"
    )

    # =====================================================
    # Cross-device / AdaIN 参数
    # =====================================================

    parser.add_argument(
        "--use_adain",
        action="store_true",
        default=True,
        help="Use AdaIN with A-platform pre_vq statistics. Recommended True for B/C inference."
    )

    parser.add_argument(
        "--no_adain",
        action="store_true",
        help="Disable AdaIN. Use this if testing on A platform or old checkpoint."
    )

    parser.add_argument(
        "--adain_strength",
        type=float,
        default=None,
        help="AdaIN strength. If None, read from checkpoint config or use 0.5."
    )

    # 下面这些参数如果 checkpoint 里有 config，会自动从 checkpoint config 读取；
    # 如果没有 config，则使用这里的默认值。
    parser.add_argument(
        "--commitment_cost",
        type=float,
        default=0.25,
        help="Commitment cost for VQ model"
    )

    parser.add_argument(
        "--num_embeddings",
        type=int,
        default=128,
        help="Number of VQ embeddings"
    )

    parser.add_argument(
        "--embedding_dim",
        type=int,
        default=64,
        help="VQ embedding dimension"
    )

    parser.add_argument(
        "--decay",
        type=float,
        default=0.99,
        help="EMA decay for VectorQuantizerEMA"
    )

    return parser.parse_args()


@torch.no_grad()
def run_inference(model, data_loader, out_dir, device):
    model.eval()
    ensure_dir_exists(out_dir)

    for data in tqdm(data_loader, desc="Inference"):
        images = data['image'].to(device, non_blocking=True)
        image_names = data['image_name']

        # Forward:
        # model returns (vq_loss, recon_SI, perplexity)
        _, recon_SI, _ = model(images)

        for j, name in enumerate(image_names):
            recon = recon_SI[j]

            # Optional clipping for decoder outputs outside [0, 1].
            # recon = torch.clamp(recon, 0.0, 1.0)

            save_path = os.path.join(out_dir, f"{name}.png")
            save_image(recon, save_path)

    logging.info(
        f"Inference done. {len(data_loader.dataset)} images saved to {out_dir}"
    )


def load_cross_device_model(args, device):
    """
    加载 CrossDeviceProxy 模型。

    推荐 checkpoint 格式：
        {
            'model_state_dict': ...,
            'config': {
                'commitment_cost': ...,
                'num_embeddings': ...,
                'embedding_dim': ...,
                'decay': ...,
                'use_adain': True,
                'adain_strength': ...
            },
            ...
        }

    也兼容纯 state_dict，但纯 state_dict 时需要手动提供模型结构参数。
    """

    checkpoint = torch.load(args.checkpoint, map_location=device)

    # =====================================================
    # 读取 config
    # =====================================================
    if isinstance(checkpoint, dict) and 'config' in checkpoint:
        config = checkpoint['config']
        logging.info("Loaded config from checkpoint:")
        for k, v in config.items():
            logging.info(f"  {k}: {v}")
    else:
        config = {}
        logging.warning(
            "No config found in checkpoint. "
            "Using command-line/default model hyperparameters."
        )

    commitment_cost = config.get(
        'commitment_cost',
        args.commitment_cost
    )

    num_embeddings = config.get(
        'num_embeddings',
        args.num_embeddings
    )

    embedding_dim = config.get(
        'embedding_dim',
        args.embedding_dim
    )

    decay = config.get(
        'decay',
        args.decay
    )

    if args.adain_strength is not None:
        adain_strength = args.adain_strength
    else:
        adain_strength = config.get('adain_strength', 0.5)

    # --no_adain 优先级最高
    if args.no_adain:
        use_adain = False
    else:
        use_adain = args.use_adain

    logging.info("Model initialization:")
    logging.info(f"  commitment_cost: {commitment_cost}")
    logging.info(f"  num_embeddings: {num_embeddings}")
    logging.info(f"  embedding_dim: {embedding_dim}")
    logging.info(f"  decay: {decay}")
    logging.info(f"  use_adain: {use_adain}")
    logging.info(f"  adain_strength: {adain_strength}")

    # =====================================================
    # 初始化模型
    # =====================================================
    model = Model_conv(
        commitment_cost=commitment_cost,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        decay=decay,
        use_adain=use_adain,
        adain_strength=adain_strength,
    ).to(device)

    # =====================================================
    # 加载权重
    # =====================================================
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        step = checkpoint.get('step', 'N/A')
        epoch = checkpoint.get('epoch', 'N/A')
    else:
        state_dict = checkpoint
        step = 'N/A'
        epoch = 'N/A'

    missing_keys, unexpected_keys = model.load_state_dict(
        state_dict,
        strict=False
    )

    if len(missing_keys) > 0:
        logging.warning(f"Missing keys when loading model: {missing_keys}")

    if len(unexpected_keys) > 0:
        logging.warning(f"Unexpected keys when loading model: {unexpected_keys}")

    logging.info(
        f"Loaded checkpoint from {args.checkpoint}, "
        f"step={step}, epoch={epoch}"
    )

    # =====================================================
    # 检查 AdaIN 统计量
    # =====================================================
    if use_adain:
        if not hasattr(model, "has_A_adain_stats"):
            raise RuntimeError(
                "Model does not have has_A_adain_stats. "
                "Please make sure you imported Model_conv from CrossDeviceProxy."
            )

        has_stats = bool(model.has_A_adain_stats.item())

        logging.info(f"has_A_adain_stats: {has_stats}")

        if not has_stats:
            raise RuntimeError(
                "use_adain=True, but checkpoint does not contain valid A AdaIN stats.\n"
                "Please use checkpoint:\n"
                "    final_with_A_stats.pt\n"
                "or run inference with:\n"
                "    --no_adain\n"
                "if you only want normal same-platform inference."
            )

        logging.info(
            f"A_pre_vq_mean shape: {tuple(model.A_pre_vq_mean.shape)}"
        )
        logging.info(
            f"A_pre_vq_std shape: {tuple(model.A_pre_vq_std.shape)}"
        )
        logging.info(
            f"A_pre_vq_mean first 5: {model.A_pre_vq_mean[:5].detach().cpu().numpy()}"
        )
        logging.info(
            f"A_pre_vq_std first 5: {model.A_pre_vq_std[:5].detach().cpu().numpy()}"
        )

    model.eval()
    return model


def main():
    args = parse_args()

    ensure_dir_exists(args.out_dir)
    setup_logging(os.path.join(args.out_dir, "test_proxy.log"))

    logging.info("Test configuration:")
    for k, v in vars(args).items():
        logging.info(f"  {k}: {v}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Dataset, inference mode: no target_dir needed
    dataset = OCTDataset(
        "inference",
        input_dir=args.input_dir
    )

    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    logging.info(f"Dataset size: {len(dataset)}")

    # Load CrossDeviceProxy model
    model = load_cross_device_model(args, device)

    # Run inference
    run_inference(
        model=model,
        data_loader=data_loader,
        out_dir=args.out_dir,
        device=device
    )


if __name__ == "__main__":
    main()
