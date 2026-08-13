# ADA-CS: Active Domain Adaptation under Concept Shift

Official implementation of **Active Domain Adaptation under Concept Shift**.

> This repository is being prepared for public release. Installation instructions, dataset preparation, and reproducible experiment commands will be added progressively.

## Abstract

Active Domain Adaptation (ADA) enhances transfer learning by selecting the most informative samples from the target domain for annotation. The source-free variant, ASFDA, operates using only a pre-trained source model and unlabeled target data. However, existing approaches typically assume that distribution shift arises solely from changes in the feature or label distribution, thereby neglecting concept shift (the divergence of $p(y|x)$ across domains). In this paper, we propose **ADA-CS**, a plug-and-play module compatible with any ADA or ASFDA framework. Without requiring access to source data, ADA-CS isolates concept shift from other forms of shifts. The concept shift severity is quantified to prioritize samples exhibiting the largest discrepancy in $p(y|x)$ for annotation. We further introduce a CSS metric to quantify the Concept Shift Severity across domains, revealing that non-negligible concept shift exists in many transfer tasks. Extensive experiments on four vision benchmarks (Office-31, Digits, DomainNet, and Office-Home RSUT) and one large-scale tabular dataset (USAccident) show that ADA-CS improves performance when combined with a wide range of active learning, ADA, and ASFDA strategies. Moreover, the rapid decline of CSS during adaptation provides direct evidence of our approach's effectiveness in identifying and correcting concept shift.

## Environment

The accepted-paper code was developed and validated with the following environment:

- Python 3.8.20
- PyTorch 2.4.1 with CUDA 12.1 (`torch==2.4.1+cu121`)
- torchvision 0.19.1
- NVIDIA driver 580.159.03
- Two NVIDIA GeForce RTX 4090 D GPUs

The package versions in `requirements.txt` reproduce the Python environment used for the final experiments. A GPU-specific PyTorch build should be selected according to the local CUDA and driver setup. For the environment above, it can be installed with:

```bash
conda create -n ada-cs python=3.8.20
conda activate ada-cs
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The second `pip` command will keep the already installed compatible PyTorch build and install the remaining pinned dependencies.

## Release Status

The codebase is currently being organized for reproducible public use. Datasets, checkpoints, and experiment logs are not included in the repository.
