## Script Header Description

"""
Inference script for the ProxyMF reconstruction stage of MS-ProxyMFAno.

This script loads a trained ProxyMF model, builds an inference dataloader
from the configuration file, and generates reconstruction results for all
samples in the specified inference dataset. The inference dataset is expected
to provide two proxy inputs (`lr1` and `lr2`) as conditional images, and may
optionally include ground-truth images for evaluation.

For each sample, the script saves the reconstructed result and, when available,
the corresponding ground-truth and input images. It can also optionally save
the one-step reconstruction process and compute PSNR/SSIM metrics if GT images are
provided.

Main features:
- load inference settings from a JSON config file
- run batch inference with a trained ProxyMF model (1-NFE)
- save reconstructed images to a user-defined directory
- optionally save the full sampling process
- optionally compute PSNR/SSIM during inference

Example:
    python infer_diff.py \
        -c configs/sr_sr3_16_256.json \
        --save_dir results/inference \
        --calc_metrics
"""

import argparse
import logging
import os

import torch
from torch.utils.data import DataLoader

from src.datasets.datasets_diff import SR3Dataset
from src.models import Diff as Model
from src.core import logger as Logger
from src.core import metrics as Metrics


def parse_args():
    parser = argparse.ArgumentParser(description='ProxyMF inference for MS-ProxyMFAno (1-NFE)')
    parser.add_argument('-c', '--config', type=str, default='configs/sr_sr3_16_256.json', help='Path to configuration JSON file')
    parser.add_argument( '-p', '--phase', type=str, default='inference', choices=['train', 'val', 'test', 'inference'],  help='Running phase')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None, help='GPU ids, e.g. "0" or "0,1"')
    parser.add_argument('--save_dir', type=str, default="/mnt/d/Oct_dataset/0_Data For Proxy/oct data/amd_dataset_roi_256/platform_Optovue_OCTA500/ProxyMF_SI_7_10_infer", help='Directory to save inference results')
    parser.add_argument( '--save_process', action='store_true', help='Save the proxy and one-step reconstruction')
    parser.add_argument('--enable_wandb', action='store_true', help='Enable Weights & Biases logging')
    parser.add_argument('-d', '--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--calc_metrics', action='store_true',help='Calculate PSNR/SSIM if GT is available')
    return parser.parse_args()


def setup_environment(opt):
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(
        None, opt['path']['log'], 'infer',
        level=logging.INFO, screen=True
    )
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    return logger


def create_infer_loader(opt):
    if 'inference' not in opt['datasets']:
        raise ValueError('Inference requires a "inference" dataset configuration in the config file.')

    dataset_opt = opt['datasets']['inference']
    resize = dataset_opt.get('resize', None)
    if resize == 0:
            resize = None
    infer_set = SR3Dataset(
                data_type='inference',
                lr1_dir=dataset_opt['lr1_dir'],
                lr2_dir=dataset_opt['lr2_dir'],
                resize=resize,
            )
    infer_loader = DataLoader(
                infer_set,
                batch_size=dataset_opt.get('batch_size', 1),
                shuffle=False,
                num_workers=dataset_opt.get('num_workers', 0),
                pin_memory=dataset_opt.get('pin_memory', True),
                drop_last=dataset_opt.get('drop_last', False),        
            )
    return infer_set, infer_loader


def run_inference(diffusion, infer_loader, save_dir, logger, save_process=False, calc_metrics=False):
    os.makedirs(save_dir, exist_ok=True)

    current_step = diffusion.begin_step
    current_epoch = diffusion.begin_epoch

    logger.info('Begin inference.')

    avg_psnr = 0.0
    avg_ssim = 0.0
    sample_count = 0
    metric_count = 0

    for infer_data in infer_loader:
        diffusion.feed_data(infer_data)
        diffusion.test(continuous=save_process)
        visuals = diffusion.get_current_visuals()
        batch_size = infer_data['LR'].shape[0]
        # A pMF process has two frames per sample: proxy, then reconstruction.
        final_batch = visuals['SR'][-batch_size:] if save_process else visuals['SR']
        for batch_idx in range(batch_size):
            sample_count += 1
            idx = sample_count
            if save_process:
                frames = visuals['SR'][batch_idx::batch_size]
                # Grayscale frame batches need RGB channels for tensor2img
                # to interpret them as an image grid.
                if frames.shape[1] == 1:
                    frames = frames.repeat(1, 3, 1, 1)
                sr_process_img = Metrics.tensor2img(frames)
                Metrics.save_img(
                    sr_process_img,
                    os.path.join(save_dir, f'{current_step}_{idx}_sr_process.png')
                )

            sr_final = Metrics.tensor2img(final_batch[batch_idx])
            Metrics.save_img(
                sr_final,
                os.path.join(save_dir, f'{current_step}_{idx}_sr.png')
            )
            if 'HR' in visuals:
                hr_img = Metrics.tensor2img(visuals['HR'][batch_idx])
                Metrics.save_img(
                    hr_img,
                    os.path.join(save_dir, f'{current_step}_{idx}_hr.png')
                )
            else:
                hr_img = None

            if calc_metrics and hr_img is not None:
                eval_psnr = Metrics.calculate_psnr(sr_final, hr_img)
                eval_ssim = Metrics.calculate_ssim(sr_final, hr_img)
                avg_psnr += eval_psnr
                avg_ssim += eval_ssim
                metric_count += 1
                logger.info(
                    f'<epoch:{current_epoch:3d}, iter:{current_step:8,d}, sample:{idx:4d}> '
                    f'psnr: {eval_psnr:.4e}, ssim: {eval_ssim:.4e}'
                )
            else:
                logger.info(f'Saved inference result for sample {idx}')

    if calc_metrics and metric_count > 0:
        avg_psnr /= metric_count
        avg_ssim /= metric_count
        logger.info(f'# Inference # Average PSNR: {avg_psnr:.4e}')
        logger.info(f'# Inference # Average SSIM: {avg_ssim:.4e}')
    elif calc_metrics:
        logger.info('No HR supplied by the inference dataset; PSNR/SSIM not computed.')

    logger.info('Inference completed.')


def main():
    args = parse_args()
    opt = Logger.parse(args)
    opt['phase'] = 'val'
    opt = Logger.dict_to_nonedict(opt)

    logger = setup_environment(opt)

    infer_set, infer_loader = create_infer_loader(opt)
    logger.info(f'Inference set size: {len(infer_set)}')

    proxymf = Model.create_model(opt)
    logger.info('Model loaded successfully.')

    proxymf.set_new_noise_schedule(
        opt['model']['beta_schedule']['val'],
        schedule_phase='val'
    )

    run_inference(
        diffusion=proxymf,
        infer_loader=infer_loader,
        save_dir=args.save_dir,
        logger=logger,
        save_process=args.save_process,
        calc_metrics=args.calc_metrics
    )


if __name__ == '__main__':
    main()
