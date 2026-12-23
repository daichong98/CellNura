Official implementation from [GaoLab-BioAI](https://github.com/GaoLab-BioAI) ([GitHub Organization](https://github.com/GaoLab-BioAI)), Center for Immune Ageing and Rejuvenation, The First Affiliated Hospital of Chongqing Medical University.

# CellNura

A nucleus representation-aware deep learning framework for nucleus classification in histopathology.

## Introduction
CellNura classifies nuclei in histopathology images from an instance segmentation. The classifier combines:

<img width="4086" height="1926" alt="Figure1" src="https://github.com/user-attachments/assets/7126c8ed-8949-46e3-bba8-5689fd400970" />

- **Global visual features.** A frozen Swin-Base backbone, reads a 384-pixel input and produces a 1024-dimensional embedding.
- **Local visual features.** A frozen MobileViT-XS backbone produces the nucleus-level embedding.
- **Gated cross-scale fusion.** A trained gate injects the global tissue context into the nucleus representation.
- **Morphological features.** Seventeen geometric descriptors of each nucleus.
- **Chromatin ring features.** Thirty-six radial chromatin measurements.
- **Graph features.** A graph attention network summarizes the spatial neighborhood of each nucleus.
- **MLP classifier.** The concatenated representation is classified by an MLP.

The pipeline is segmentation followed by classification. Instance segmentation isolates each nucleus. The feature module then builds the visual, morphological, chromatin, and neighborhood representation. The MLP assigns the nucleus class.

## Installation

Use Python 3.10 or newer and install a compatible pair of PyTorch and torchvision packages for your hardware. From the repository root, install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

## Datasets

The images and official nucleus annotations are not in this repository. Use the dataset owners’ access procedures.

- [PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/)
- [CoNSeP](https://github.com/vqdang/hover_net)
- [CRCHisto](https://warwick.ac.uk/fac/sci/dcs/research/tia/data/)

## Pretrained encoders

Download the two pretrained encoders and place them at the paths below.

| Encoder | Default path |
| --- | --- |
| [Swin-Base, ImageNet-22K](https://github.com/microsoft/Swin-Transformer) | `weights/swin_base_patch4_window12_384_22k.pth` |
| [MobileViT-XS](https://huggingface.co/apple/mobilevit-x-small) | `weights/mobilevitv3_xs/` |

## Citation

If you use CellNura or the code in this repository in your research, please cite our paper.

>Dai, C., Wang, Q., Shang, X., Wang, J., Cao, Z., & Gao, J. (2027). CellNura: Nucleus representation-aware deep learning for cell classification in histopathological images. *Machine Learning with Applications, 27*, Article 101091. [https://doi.org/10.1016/j.mlwa.2026.101091](https://doi.org/10.1016/j.mlwa.2026.101091)
