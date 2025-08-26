# Benchmarking Diffusion Models Against State-of-the-Art Architectures for OCT Fluid Biomarker Segmentation

This repository provides benchmarking experiments for **Optical Coherence Tomography (OCT) fluid biomarker segmentation**, comparing **diffusion-based models** with established deep learning architectures such as **nnU-Net**, **Nested U-Net**, **TransUNet**, and **Swin-UNet**.

The goal of this work is to systematically evaluate how emerging **diffusion models** perform against **state-of-the-art transformer and convolutional architectures** in medical image segmentation, particularly for detecting retinal fluid biomarkers.

---

## 📌 Architectures Benchmarked

### 1. nnU-Net

* Repository: [nnUNet](https://github.com/MIC-DKFZ/nnUNet)
* Citation:
  *Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature methods, 18(2), 203-211.*

---

### 2. Nested U-Net

* Full custom implementation included in this repo.
* Based on the concept of nested skip connections for improved feature aggregation.

---

### 3. TransUNet

* Repository: [TransUNet](https://github.com/Beckschen/TransUNet)
* Citation:

  ```bibtex
  @article{chen2021transunet,
    title={TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation},
    author={Chen, Jieneng and Lu, Yongyi and Yu, Qihang and Luo, Xiangde and Adeli, Ehsan and Wang, Yan and Lu, Le and Yuille, Alan L., and Zhou, Yuyin},
    journal={arXiv preprint arXiv:2102.04306},
    year={2021}
  }
  ```

---

### 4. Swin-UNet

* Repository: [Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet)
* Citations:

  ```bibtex
  @InProceedings{swinunet,
    author = {Hu Cao and Yueyue Wang and Joy Chen and Dongsheng Jiang and Xiaopeng Zhang and Qi Tian and Manning Wang},
    title = {Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation},
    booktitle = {Proceedings of the European Conference on Computer Vision Workshops(ECCVW)},
    year = {2022}
  }

  @misc{cao2021swinunet,
    title={Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation}, 
    author={Hu Cao and Yueyue Wang and Joy Chen and Dongsheng Jiang and Xiaopeng Zhang and Qi Tian and Manning Wang},
    year={2021},
    eprint={2105.05537},
    archivePrefix={arXiv},
    primaryClass={eess.IV}
  }
  ```

---

### 5. Diffusion Models

* Repositories:

  * [lucidrains/med-seg-diff-pytorch](https://github.com/lucidrains/med-seg-diff-pytorch)
  * [SuperMedIntel/MedSegDiff](https://github.com/SuperMedIntel/MedSegDiff)
* Citation:

  ```bibtex
  @article{Wu2022MedSegDiffMI,
    title   = {MedSegDiff: Medical Image Segmentation with Diffusion Probabilistic Model},
    author  = {Junde Wu and Huihui Fang and Yu Zhang and Yehui Yang and Yanwu Xu},
    journal = {ArXiv},
    year    = {2022},
    volume  = {abs/2211.00611}
  }
  ```

---

## 🚀 Features

* Unified training and evaluation pipelines for multiple segmentation architectures.
* Custom scripts for **Nested U-Net** implementation.
* Comparisons across **CNNs, Transformers, and Diffusion Models**.
* Support for OCT biomarker segmentation tasks.

---

## 📂 Repository Structure

```
├── data/               # Dataset preparation scripts (not included here)
├── nnunet/             # nnUNet setup (linked)
├── nested_unet/        # Custom Nested U-Net implementation
├── transunet/          # TransUNet scripts (cloned from repo)
├── swinunet/           # Swin-UNet scripts (cloned from repo)
├── diffusion/          # Diffusion-based models (MedSegDiff + adaptations)
├── configs/            # Configuration files
├── utils/              # Preprocessing, augmentation, evaluation utils
├── train.py            # Unified training script
├── eval.py             # Unified evaluation script
└── README.md
```

---

## ⚙️ Installation

```bash
# Clone this repo
git clone https://github.com/your-username/oct-fluid-benchmark.git
cd oct-fluid-benchmark

# Create environment (example with conda)
conda create -n oct-benchmark python=3.9
conda activate oct-benchmark

# Install dependencies
pip install -r requirements.txt
```

Dependencies include:

* PyTorch ≥ 1.11
* MONAI
* SimpleITK
* torchvision
* timm
* einops
* numpy, scipy, scikit-learn, scikit-image
* matplotlib, seaborn

---

## 🧪 Usage

### Training

```bash
# Example: Train TransUNet
python train.py --model transunet --data_path ./data --epochs 200 --batch_size 8
```

### Evaluation

```bash
python eval.py --model diffusion --data_path ./data --checkpoint ./checkpoints/diffusion.pth
```

---

## 📊 Evaluation Metrics

* Dice Coefficient (DSC)
* Intersection over Union (IoU)
* Hausdorff Distance
* Precision / Recall

---

## 📜 Citation

If you use this repository or parts of it in your work, please cite the original papers linked above as well as this repository.

---

## 🤝 Acknowledgements

This work builds on contributions from:

* [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
* [TransUNet](https://github.com/Beckschen/TransUNet)
* [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet)
* [MedSegDiff](https://github.com/SuperMedIntel/MedSegDiff)
* [lucidrains/med-seg-diff-pytorch](https://github.com/lucidrains/med-seg-diff-pytorch)

