# MS-ProxyMFAno

**MS-ProxyMFAno: A Multiscale Superpixel Proxy-guided Conditional Mean Flow Framework for Anomaly Detection in Retinal OCT Images**

MS-ProxyMFAno is a reconstruction-based anomaly detection framework for retinal OCT that learns only from normal images. It uses multiscale superpixel proxy targets to reduce identity mapping, a Proxy-guided Mean Flow (ProxyMF) model based on conditional Pixel MeanFlow (pMF) to generate pseudo-healthy reconstructions, and a random anomaly perturbation strategy to improve robustness to diverse lesion patterns.

<p align="center">
  <img src="assets/framework.png" alt="Framework" width="900"/>
</p>
<p align="center">
  <em>Overall framework of MS-ProxyMFAno.</em>
</p>
## Qualitative Results
<p align="center">
  <img src="assets/results.png" alt="Results" width="900"/>
</p>
## Pipeline

The framework includes four main stages:

1. **Superpixel target generation**: build structure-preserving proxy targets from normal OCT images.
2. **Proxy model training**: train a proxy network to predict multiscale proxy images from OCT inputs.
3. **RAP stage**: synthesize pseudo-abnormal training samples and generate corresponding proxy conditions.
4. **ProxyMF training**: train the conditional Mean Flow model with multiscale proxy inputs for pseudo-healthy reconstruction.

We also provide scripts for **ProxyMF one-step inference** and **difference visualization**.
## Datasets

This project uses the following public retinal OCT datasets:

- **OCT2017**: https://data.mendeley.com/datasets/rscbjbr9sj/2  
- **OCT-C8**: https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8  
- **OCT5K**: https://doi.org/10.5522/04/22128671  

## Project Structure

```text
MS-ProxyMFAno/
├── configs/                    # Configuration files for ProxyMF training/inference
├── scripts/                    # Data preprocessing and auxiliary scripts
│   ├── generate_superpixel_targets.py
│   └── RAP.py
├── src/                        # Core source code
│   ├── datasets/               # Dataset definitions
│   ├── models/                 # Model implementations
│   └── core/                   # Logger, metrics, and utility functions
├── train_proxy.py              # Train the proxy model
├── train_diff.py               # Train the ProxyMF model
├── infer_diff.py               # Run ProxyMF one-step inference
├── visualize_diff.py           # Visualize reconstruction differences
└── README.md
```

## Usage

### 1. Generate superpixel targets
```bash
python scripts/generate_superpixel_targets.py \
    --input_dir datasets/train/NORMAL \
    --output_dir datasets/train/NORMAL_SP \
    --region_size 5
```

### 2. Train the proxy model
```bash
python train_proxy.py \
  --train_input data/train/NORMAL \
  --train_target data/train/NORMAL_SI_5 \
  --val_input data/val/NORMAL \
  --val_target data/val/NORMAL_SI_5 \
  --out_dir outputs/Proxy_SI/train_SI_5
```

### 3. Generate RAP-based proxy data
```bash
python scripts/RAP.py \
    --normal_dir datasets/train/NORMAL \
    --cnv_dir datasets/train/CNV_slice \
    --dme_dir datasets/train/DME_slice \
    --checkpoint checkpoints/proxy_5.pt \
    --save_dir datasets/train/NORMAL_RAP_5
```

### 4. Train the ProxyMF model
```bash
python train_diff.py -c configs/sr_sr3_16_256.json
```

### 5. Run ProxyMF inference
```bash
python infer_diff.py \
    -c configs/sr_sr3_16_256.json \
    --save_dir results/inference \
    --calc_metrics
```

### 6. Visualize reconstruction differences
```bash
python visualize_diff.py \
    --reference_dir ./data/reference \
    --recon_dir ./data/recon \
    --output_dir ./outputs \
    --alpha 0.5 \
    --scale_factor 100
```

## Notes

- The framework is named `MS-ProxyMFAno`; its stages are `MS-Proxy` and `ProxyMF`. `pMF` / `PixelMeanFlow` denotes the underlying Pixel MeanFlow algorithm.
- Set `model.which_model_G` to `proxymf` to use the conditional Pixel MeanFlow model.
- Set `path.resume_state` to the checkpoint prefix when resuming training or running inference.
- Images are matched by filename across folders.
- Different proxy scales can be used by changing the corresponding target folders.
- The visualization script computes grayscale SSIM-based difference maps.


## Citation

If you find this repository useful, please cite our work.

## License

This project is released for academic research and educational use only.
Commercial use is not allowed without prior written permission from the author(s).

See the `LICENSE` file for details. Third-party components are covered by the notices in `THIRD_PARTY_LICENSES.txt`.