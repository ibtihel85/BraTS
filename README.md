# Swin UNETR for BraTS 2020 Brain Tumor Segmentation

Brain tumor segmentation from multi-modal MRI using Swin UNETR with MC-Dropout uncertainty estimation and a compound loss combining Dice-Focal and distance-based boundary terms.

## Problem

Segment three overlapping tumor sub-regions from 4-channel MRI volumes:
- **WT** — Whole Tumor
- **TC** — Tumor Core
- **ET** — Enhancing Tumor

The dataset has severe class imbalance (background > 90% of voxels), which motivates the compound loss design.

## Method

- **Architecture**: Swin UNETR (Swin Transformer encoder + CNN decoder)
- **Loss**: DiceFocal + Distance Boundary Loss (weighted MSE near GT boundaries)
- **Uncertainty**: MC-Dropout with T=10 forward passes at inference
- **Training**: AdamW + cosine annealing with linear warmup, AMP, gradient clipping
- **Augmentation**: random flip, rotate, affine, Gaussian noise/smoothing, intensity jitter

## Dataset

BraTS 2020 Training Set — available on Kaggle:
[awsaf49/brats20-dataset-training-validation](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)

Download and place under:
```
data/raw/brats2020/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/
```

Each patient folder should contain:
```
BraTS20_Training_001/
  BraTS20_Training_001_flair.nii
  BraTS20_Training_001_t1.nii
  BraTS20_Training_001_t1ce.nii
  BraTS20_Training_001_t2.nii
  BraTS20_Training_001_seg.nii
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Start training (end-to-end: EDA → train → evaluate → visualize)
python train.py
```

All outputs (checkpoints, plots, metrics CSV) go to `results/`.

To change hyperparameters, edit `configs/config.py`.

## Results

Single training run: 50 epochs on a Tesla T4 (about 7.3 h), 313 training / 55 validation cases (`VAL_SPLIT=0.15`, seed 42), best checkpoint at epoch 44. Metrics are on the 55 validation cases, from [`notebooks/brats_swin_unetr.ipynb`](notebooks/brats_swin_unetr.ipynb):

| Region | Dice (mean ± std) | IoU | Sensitivity | Specificity |
|--------|------|-----|-------------|-------------|
| WT | 0.917 ± 0.054 | 0.851 | 0.922 | 0.998 |
| TC | 0.864 ± 0.153 | 0.785 | 0.869 | 0.999 |
| ET | 0.738 ± 0.261 | 0.635 | 0.770 | 0.999 |
| **Mean Dice** | **0.840** | | | |

Notes:

- **Region labels corrected.** MONAI's `ConvertToMultiChannelBasedOnBratsClasses` outputs channels as `[TC, WT, ET]`, while this code named them `[WT, TC, ET]`. The notebook run therefore printed the WT and TC rows swapped. The table above shows them under the correct names, and `src/transforms.py` now reorders the channels so future runs are labelled correctly.
- The checkpoint was selected on the same validation split that is reported, and there is no separate test set, so these numbers are slightly optimistic.
- ET has the highest variance (± 0.261). Cases with very small or absent enhancing tumour dominate the low end.

## Project Structure

```
.
├── configs/
│   └── config.py          # all hyperparameters and paths
├── src/
│   ├── data_utils.py      # case discovery, split, datalist
│   ├── transforms.py      # MONAI transform pipelines
│   ├── model.py           # Swin UNETR + MC-Dropout wrapper
│   ├── losses.py          # CompoundSegLoss (DiceFocal + Boundary)
│   ├── trainer.py         # train_one_epoch, validate, MetricTracker
│   ├── evaluate.py        # per-case metric computation
│   └── visualization.py   # all plotting functions
├── notebooks/             # Kaggle notebook
├── train.py               # main entry point
└── requirements.txt
```

## Notes

- Requires a GPU with at least 16GB VRAM for batch_size=1 with ROI (96,96,96)
- On a T4 (16GB), CACHE_RATE=0.25 and NUM_WORKERS=2 are stable

## Limitations

- One run, one split. Cross-validation or a held-out test set would give a more reliable estimate.
- MC-Dropout with `DROPOUT=0.1` produced almost no spread (max voxel-wise uncertainty 0.037), so the uncertainty maps are not yet informative. A higher dropout rate or test-time augmentation would be the next thing to try.
- Training takes about 7 hours on a T4; there is no inference script for new cases yet.

## License

MIT, see [LICENSE](LICENSE).
