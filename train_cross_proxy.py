"""
Train Proxy_SI (PyTorch): predict SI_label from OCT image using Model_conv (VQ-based).
Features: AMP, TensorBoard logging, periodic eval, checkpointing, resume support.

Cross-device version:
- Train on A platform with use_adain=False.
- After training, collect A pre-VQ latent statistics in eval mode.
- Save final checkpoint with A_pre_vq_mean / A_pre_vq_std for B/C inference.
"""

import os
import argparse
import logging
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import PolynomialLR
from torchvision.utils import save_image
from tqdm import tqdm

from src.datasets.datasets_proxy import OCTDataset

from src.models.Proxy.CrossDeviceProxy import Model_conv, collect_A_pre_vq_stats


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


def set_loss(loss_type):
    if loss_type == 'l1':
        return nn.L1Loss(reduction='sum')
    elif loss_type == 'l2':
        return nn.MSELoss(reduction='sum')
    else:
        raise NotImplementedError(f"Unsupported loss type: {loss_type}")


def Denormalization(img):
    # 反归一化: [-1, 1] -> [0, 1]
    img = img * 0.5 + 0.5

    # 裁剪，防止有少量越界值
    img = torch.clamp(img, 0, 1)

    return img


def save_images(image, SI_label, recon_SI, save_path, step, num_samples=1):
    ensure_dir_exists(save_path)

    n = min(num_samples, image.size(0))
    for i in range(n):
        combined_image = torch.cat(
            [
                Denormalization(image[i]),
                SI_label[i],
                recon_SI[i]
            ],
            dim=2
        )

        save_image(
            combined_image,
            os.path.join(save_path, f"step_{step}_sample_{i}.png")
        )

    logging.info(f"Saved {n} images at step {step} in {save_path}")


def print_metrics(
    step,
    ema_loss,
    train_res_recon_error,
    train_vq_error,
    train_res_perplexity,
    lr
):
    recon_mean = np.mean(train_res_recon_error) if len(train_res_recon_error) > 0 else 0.0
    vq_mean = np.mean(train_vq_error) if len(train_vq_error) > 0 else 0.0
    perplexity_mean = np.mean(train_res_perplexity) if len(train_res_perplexity) > 0 else 0.0

    print(
        f"Step {step}: EMA Loss: {ema_loss:.4f}, "
        f"Recon Loss: {recon_mean:.4f}, "
        f"VQ Loss: {vq_mean:.4f}, "
        f"Perplexity: {perplexity_mean:.4f}, "
        f"Learning Rate: {lr:.6f}"
    )


def write_log(
    step,
    ema_loss,
    train_res_recon_error,
    train_vq_error,
    train_res_perplexity,
    lr,
    writer=None
):
    if writer is None:
        return

    recon_mean = np.mean(train_res_recon_error) if len(train_res_recon_error) > 0 else 0.0
    vq_mean = np.mean(train_vq_error) if len(train_vq_error) > 0 else 0.0
    perplexity_mean = np.mean(train_res_perplexity) if len(train_res_perplexity) > 0 else 0.0

    writer.add_scalar("Train/EMA_Loss", ema_loss, step)
    writer.add_scalar("Train/Recon_Loss", recon_mean, step)
    writer.add_scalar("Train/VQ_Loss", vq_mean, step)
    writer.add_scalar("Train/Perplexity", perplexity_mean, step)
    writer.add_scalar("Train/Learning_Rate", lr, step)


def evaluate(model, eval_loader, loss_func, device, use_amp=True):
    model.eval()

    total_loss = 0.0
    total_recon_loss = 0.0
    total_perplexity = 0.0
    total_vq_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for data in tqdm(eval_loader, desc="Evaluating", leave=True):
            image = data['image'].to(device, non_blocking=True)
            SI_label = data['SI_label'].to(device, non_blocking=True)

            with autocast(enabled=use_amp and device.type == "cuda"):
                vq_loss, recon_SI, perplexity = model(image)
                recon_loss = loss_func(SI_label, recon_SI) / image.numel()
                loss = recon_loss + vq_loss

            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_vq_loss += vq_loss.item()
            total_perplexity += perplexity.item()
            num_batches += 1

    if num_batches == 0:
        logging.warning("Evaluation loader is empty.")
        return float("inf"), 0.0

    eval_avg_loss = total_loss / num_batches
    eval_avg_recon_loss = total_recon_loss / num_batches
    eval_avg_vq_loss = total_vq_loss / num_batches
    eval_avg_perplexity = total_perplexity / num_batches

    print("\nEvaluation Results:")
    print(f"  Avg Eval Loss: {eval_avg_loss:.4f}")
    print(f"  Avg Recon Loss: {eval_avg_recon_loss:.4f}")
    print(f"  Avg VQ Loss: {eval_avg_vq_loss:.4f}")
    print(f"  Avg Perplexity: {eval_avg_perplexity:.4f}")

    return eval_avg_loss, eval_avg_perplexity


def save_training_checkpoint(
    save_file,
    model,
    optimizer,
    scheduler,
    epoch,
    step,
    loss,
    best_loss,
    best_perplexity,
    config=None
):
    ckpt = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
        'best_loss': best_loss,
        'best_perplexity': best_perplexity,
    }

    if config is not None:
        ckpt['config'] = config

    torch.save(ckpt, save_file)


def collect_and_save_final_A_stats(
    model,
    optimizer,
    scheduler,
    train_dataset,
    save_path,
    device,
    batch_size,
    num_workers,
    global_step,
    best_loss,
    best_perplexity,
    commitment_cost,
    num_embeddings,
    embedding_dim,
    decay,
    adain_strength,
):
    """
    训练结束后，用 model.eval() 重新跑 A 平台训练集，
    统计 pre_vq_bn 后的 latent mean/std，写入模型 buffer，并保存最终模型。
    """

    logging.info("Collecting A pre_vq AdaIN statistics in eval mode...")

    # 关键：统计 A 统计量时不要启用 AdaIN
    model.eval()
    model.use_adain = False

    stat_data_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    A_mean, A_std = collect_A_pre_vq_stats(
        model=model,
        dataloader=stat_data_loader,
        device=device
    )

    model.set_A_adain_stats(A_mean, A_std)

    logging.info(
        f"A AdaIN stats collected successfully. "
        f"A_pre_vq_mean shape={tuple(model.A_pre_vq_mean.shape)}, "
        f"A_pre_vq_std shape={tuple(model.A_pre_vq_std.shape)}, "
        f"has_A_adain_stats={bool(model.has_A_adain_stats.item())}"
    )

    logging.info(
        f"A mean first 5: {model.A_pre_vq_mean[:5].detach().cpu().numpy()}"
    )
    logging.info(
        f"A std first 5: {model.A_pre_vq_std[:5].detach().cpu().numpy()}"
    )

    final_model_path = os.path.join(
        save_path,
        'checkpoints',
        "final_with_A_stats.pt"
    )

    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': None,
            'step': global_step,
            'best_loss': best_loss,
            'best_perplexity': best_perplexity,
            'config': {
                'commitment_cost': commitment_cost,
                'num_embeddings': num_embeddings,
                'embedding_dim': embedding_dim,
                'decay': decay,

                # 这个 checkpoint 主要用于 B/C 推理，
                # 所以 config 里标记 use_adain=True。
                # 注意：state_dict 不保存 use_adain 这个 Python 属性。
                'use_adain': True,
                'adain_strength': adain_strength,
            }
        },
        final_model_path
    )

    logging.info(f"Final model with A stats saved to: {final_model_path}")

    return final_model_path


def train(
    model,
    optimizer,
    train_dataset,
    eval_dataset,
    num_epoch,
    loss_type,
    log_step_interval,
    save_step_interval,
    eval_step_interval,
    save_path,
    device,
    train_batch_size=16,
    val_batch_size=8,
    num_workers=0,
    resume="",
    clip_grad_norm=None,
    writer=None,
    use_amp=True,

    # Model parameters stored in the training configuration.
    commitment_cost=0.25,
    num_embeddings=128,
    embedding_dim=64,
    decay=0.99,
    adain_strength=0.5,
):
    train_data_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    eval_data_loader = DataLoader(
        eval_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    scaler = GradScaler(enabled=use_amp and device.type == "cuda")
    loss_func = set_loss(loss_type)

    start_epoch = 0
    best_loss = float("inf")
    best_perplexity = 0.0
    ema_loss = 0.0
    alpha = 0.1

    scheduler = PolynomialLR(
        optimizer,
        total_iters=num_epoch,
        power=2
    )

    if resume:
        logging.info(f"Loading checkpoint from {resume}")
        checkpoint = torch.load(resume, map_location=device)

        # Load the model configuration from the checkpoint when available.
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint['model_state_dict'],
            strict=False
        )

        if len(missing_keys) > 0:
            logging.warning(f"Missing keys when loading model: {missing_keys}")

        if len(unexpected_keys) > 0:
            logging.warning(f"Unexpected keys when loading model: {unexpected_keys}")

        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logging.info("Optimizer state loaded from checkpoint.")

        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logging.info("Scheduler state loaded from checkpoint.")

        start_epoch = checkpoint.get('epoch', 0) + 1

        if 'best_loss' in checkpoint:
            best_loss = checkpoint['best_loss']

        if 'best_perplexity' in checkpoint:
            best_perplexity = checkpoint['best_perplexity']

        logging.info(f"Resumed training from epoch {start_epoch}")

    ensure_dir_exists(os.path.join(save_path, 'checkpoints'))
    ensure_dir_exists(os.path.join(save_path, 'sample_image'))

    global_step = 0
    if start_epoch > 0:
        global_step = start_epoch * len(train_data_loader)

    # A 平台训练阶段：不使用 AdaIN
    model.use_adain = False
    model.train()

    for epoch in range(start_epoch, num_epoch):
        epoch_progress = tqdm(
            enumerate(train_data_loader),
            total=len(train_data_loader),
            desc=f"Epoch {epoch + 1}/{num_epoch}"
        )

        train_res_recon_error = []
        train_vq_error = []
        train_res_perplexity = []

        for batch_idx, data in epoch_progress:
            image = data['image'].to(device, non_blocking=True)
            SI_label = data['SI_label'].to(device, non_blocking=True)
            step = global_step

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp and device.type == "cuda"):
                vq_loss, recon_SI, perplexity = model(image)
                recon_loss = loss_func(SI_label, recon_SI) / image.numel()
                loss = recon_loss + vq_loss

            if torch.isnan(loss):
                logging.error(f"NaN detected at step {step}, saving images...")
                save_images(
                    image,
                    SI_label,
                    recon_SI,
                    os.path.join(save_path, "nan_results"),
                    step
                )
                global_step += 1
                continue

            scaler.scale(loss).backward()

            if clip_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=clip_grad_norm
                )

            scaler.step(optimizer)
            scaler.update()

            ema_loss = alpha * loss.item() + (1 - alpha) * ema_loss

            train_res_recon_error.append(recon_loss.item())
            train_vq_error.append(vq_loss.item())
            train_res_perplexity.append(perplexity.item())

            current_lr = optimizer.param_groups[0]['lr']

            epoch_progress.set_postfix(
                ema_loss=f"{ema_loss:.4f}",
                recon_loss=f"{recon_loss.item():.4f}",
                vq_loss=f"{vq_loss.item():.4f}",
                perplexity=f"{perplexity.item():.4f}",
                lr=f"{current_lr:.6f}"
            )

            if step % log_step_interval == 0:
                print_metrics(
                    step,
                    ema_loss,
                    train_res_recon_error,
                    train_vq_error,
                    train_res_perplexity,
                    current_lr
                )

                write_log(
                    step,
                    ema_loss,
                    train_res_recon_error,
                    train_vq_error,
                    train_res_perplexity,
                    current_lr,
                    writer
                )

                save_images(
                    image,
                    SI_label,
                    recon_SI,
                    os.path.join(save_path, 'sample_image'),
                    step
                )

                train_res_recon_error = []
                train_vq_error = []
                train_res_perplexity = []

            if step >= 10000 and step % save_step_interval == 0:
                save_file = os.path.join(
                    save_path,
                    'checkpoints',
                    f"step_{step}.pt"
                )

                save_training_checkpoint(
                    save_file=save_file,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    step=step,
                    loss=loss.item(),
                    best_loss=best_loss,
                    best_perplexity=best_perplexity,
                    config={
                        'commitment_cost': commitment_cost,
                        'num_embeddings': num_embeddings,
                        'embedding_dim': embedding_dim,
                        'decay': decay,
                        'use_adain': False,
                        'adain_strength': adain_strength,
                    }
                )

                logging.info(f"Checkpoint saved at {save_file}")

                checkpoint_image_dir = os.path.join(
                    save_path,
                    'checkpoint_samples'
                )
                ensure_dir_exists(checkpoint_image_dir)

                save_images(
                    image,
                    SI_label,
                    recon_SI,
                    checkpoint_image_dir,
                    step
                )

            if step != 0 and step % eval_step_interval == 0:
                logging.info("Evaluation started.")

                # A 平台训练/验证时仍然不使用 AdaIN
                model.use_adain = False

                eval_loss, eval_perplexity = evaluate(
                    model,
                    eval_data_loader,
                    loss_func,
                    device,
                    use_amp=use_amp
                )

                model.use_adain = False
                model.train()

                if writer is not None:
                    writer.add_scalar("Eval/Loss", eval_loss, step)
                    writer.add_scalar("Eval/Perplexity", eval_perplexity, step)

                if eval_loss < best_loss:
                    best_loss = eval_loss
                    best_loss_path = os.path.join(
                        save_path,
                        'checkpoints',
                        "best_loss.pt"
                    )

                    torch.save(
                        {
                            'model_state_dict': model.state_dict(),
                            'best_loss': best_loss,
                            'step': step,
                            'epoch': epoch,
                            'config': {
                                'commitment_cost': commitment_cost,
                                'num_embeddings': num_embeddings,
                                'embedding_dim': embedding_dim,
                                'decay': decay,
                                'use_adain': False,
                                'adain_strength': adain_strength,
                            }
                        },
                        best_loss_path
                    )

                    logging.info(
                        f"New best loss checkpoint saved to {best_loss_path}"
                    )

                if eval_perplexity > best_perplexity:
                    best_perplexity = eval_perplexity
                    best_perp_path = os.path.join(
                        save_path,
                        'checkpoints',
                        "best_perplexity.pt"
                    )

                    torch.save(
                        {
                            'model_state_dict': model.state_dict(),
                            'best_perplexity': best_perplexity,
                            'step': step,
                            'epoch': epoch,
                            'config': {
                                'commitment_cost': commitment_cost,
                                'num_embeddings': num_embeddings,
                                'embedding_dim': embedding_dim,
                                'decay': decay,
                                'use_adain': False,
                                'adain_strength': adain_strength,
                            }
                        },
                        best_perp_path
                    )

                    logging.info(
                        f"New best perplexity checkpoint saved to {best_perp_path}"
                    )

            global_step += 1

        scheduler.step()

    logging.info("Training finished.")

    # =====================================================
    # 训练结束后，统计 A 平台 latent mean/std，并保存最终跨设备模型
    # =====================================================
    final_model_path = collect_and_save_final_A_stats(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_dataset=train_dataset,
        save_path=save_path,
        device=device,
        batch_size=val_batch_size,
        num_workers=num_workers,
        global_step=global_step,
        best_loss=best_loss,
        best_perplexity=best_perplexity,
        commitment_cost=commitment_cost,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        decay=decay,
        adain_strength=adain_strength,
    )

    if writer is not None:
        writer.add_text(
            "Final/Checkpoint",
            final_model_path,
            global_step
        )

    logging.info("All done.")


Scale = 7

# Mixture: Proxy/Mixture_train/images       [3,5,7,10,13,15,20,25]
# OCT5K:   Proxy/OCT5K_train/images         [3,5,7,10,13,15,20,30]
# OCTA500: Proxy/OCTA500_train/images       [3,7,10,13,15,17,25,30]
TRAIN_DATASET = 'OCT5K'


def parse_args():
    parser = argparse.ArgumentParser(description="Train Proxy_SI model")

    parser.add_argument(
        "--train_input",
        type=str,
        default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_train/NORMAL",
        help="Train input directory"
    )

    parser.add_argument(
        "--train_target",
        type=str,
        default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/Proxy/{TRAIN_DATASET}_train/superpixel_mean/NORMAL/region_{Scale}",
        help="Train target directory"
    )

    parser.add_argument(
        "--val_input",
        type=str,
        default="/mnt/d/Oct_dataset/0_Data For Proxy/oct data/normal_dataset_roi_256/platform_Spectralis_OCT5K/NORMAL",
        help="Validation input directory"
    )

    parser.add_argument(
        "--val_target",
        type=str,
        default=f"/mnt/d/Oct_dataset/0_Data For Proxy/oct data/normal_dataset_roi_256/platform_Spectralis_OCT5K/superpixel_mean/NORMAL/region_{Scale}",
        help="Validation target directory"
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=f"/mnt/e/MsProxyAno/outputs/Cross_Proxy_SI/Spectralis_OCT5K/normal/train_SI_{Scale}_{TRAIN_DATASET}",
        help="Output directory"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to checkpoint to resume from"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=65,
        help="Number of training epochs"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate"
    )

    parser.add_argument(
        "--loss_type",
        type=str,
        default="l2",
        choices=["l1", "l2"],
        help="Loss type"
    )

    parser.add_argument(
        "--commitment_cost",
        type=float,
        default=0.25,
        help="Commitment cost for VQ model"
    )

    # CrossDeviceProxy and vector-quantization parameters.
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

    parser.add_argument(
        "--adain_strength",
        type=float,
        default=0.5,
        help="AdaIN strength for B/C inference config"
    )

    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=16,
        help="Training batch size"
    )

    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=8,
        help="Validation batch size"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of dataloader workers"
    )

    parser.add_argument(
        "--log_step_interval",
        type=int,
        default=100,
        help="Logging interval in steps"
    )

    parser.add_argument(
        "--save_step_interval",
        type=int,
        default=2000,
        help="Checkpoint save interval in steps"
    )

    parser.add_argument(
        "--eval_step_interval",
        type=int,
        default=2000,
        help="Evaluation interval in steps"
    )

    parser.add_argument(
        "--clip_grad_norm",
        type=float,
        default=None,
        help="Gradient clipping max norm"
    )

    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable AMP mixed precision"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    ensure_dir_exists(args.out_dir)
    ensure_dir_exists(os.path.join(args.out_dir, "checkpoints"))
    ensure_dir_exists(os.path.join(args.out_dir, "sample_image"))

    setup_logging(os.path.join(args.out_dir, "train.log"))

    logging.info("Training configuration:")
    for k, v in vars(args).items():
        logging.info(f"  {k}: {v}")

    training_data = OCTDataset(
        "train",
        input_dir=args.train_input,
        target_dir=args.train_target
    )

    val_data = OCTDataset(
        "val",
        input_dir=args.val_input,
        target_dir=args.val_target
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # =====================================================
    # A 平台训练模型：
    # use_adain=False
    # 训练阶段不要对 A 自己做 AdaIN
    # =====================================================
    model = Model_conv(
        commitment_cost=args.commitment_cost,
        num_embeddings=args.num_embeddings,
        embedding_dim=args.embedding_dim,
        decay=args.decay,
        use_adain=False,
        adain_strength=args.adain_strength,
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        amsgrad=False
    )

    writer = SummaryWriter(
        log_dir=os.path.join(args.out_dir, "write_log")
    )

    try:
        train(
            model=model,
            optimizer=optimizer,
            train_dataset=training_data,
            eval_dataset=val_data,
            num_epoch=args.epochs,
            loss_type=args.loss_type,
            log_step_interval=args.log_step_interval,
            save_step_interval=args.save_step_interval,
            eval_step_interval=args.eval_step_interval,
            save_path=args.out_dir,
            device=device,
            train_batch_size=args.train_batch_size,
            val_batch_size=args.val_batch_size,
            num_workers=args.num_workers,
            resume=args.resume,
            clip_grad_norm=args.clip_grad_norm,
            writer=writer,
            use_amp=not args.no_amp,

            commitment_cost=args.commitment_cost,
            num_embeddings=args.num_embeddings,
            embedding_dim=args.embedding_dim,
            decay=args.decay,
            adain_strength=args.adain_strength,
        )
    finally:
        writer.close()


if __name__ == "__main__":
    main()
