# ADA-CS: Active Domain Adaptation under Concept Shift

Official implementation of **Active Domain Adaptation under Concept Shift**.

> This repository is being prepared for public release. Installation instructions, dataset preparation, and reproducible experiment commands will be added progressively.

## Abstract

Active Domain Adaptation (ADA) enhances transfer learning by selecting the most informative samples from the target domain for annotation. The source-free variant, ASFDA, operates using only a pre-trained source model and unlabeled target data. However, existing approaches typically assume that distribution shift arises solely from changes in the feature or label distribution, thereby neglecting concept shift (the divergence of $p(y|x)$ across domains). In this paper, we propose **ADA-CS**, a plug-and-play module compatible with any ADA or ASFDA framework. Without requiring access to source data, ADA-CS isolates concept shift from other forms of shifts. The concept shift severity is quantified to prioritize samples exhibiting the largest discrepancy in $p(y|x)$ for annotation. We further introduce a CSS metric to quantify the Concept Shift Severity across domains, revealing that non-negligible concept shift exists in many transfer tasks. Extensive experiments on four vision benchmarks (Office-31, Digits, DomainNet, and Office-Home RSUT) and one large-scale tabular dataset (USAccident) show that ADA-CS improves performance when combined with a wide range of active learning, ADA, and ASFDA strategies. Moreover, the rapid decline of CSS during adaptation provides direct evidence of our approach's effectiveness in identifying and correcting concept shift.

## Environment

- Python 3.8.20
- PyTorch 2.4.1 (CUDA 12.1)
- torchvision 0.19.1

Other dependencies are listed in `requirements.txt`.

```bash
conda create -n ada-cs python=3.8.20
conda activate ada-cs
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Dataset Preparation

Place datasets under `data/` so that their paths match the image lists included in this repository. MNIST and SVHN are downloaded automatically by torchvision. Detailed download links, directory layouts, and the required USAccident format are provided in [`docs/DATASETS.md`](docs/DATASETS.md).

## Quick Start

Dataset-specific experiment settings are provided in `configs/`. The following example runs ADA-CS on the Office-31 W$\rightarrow$A task with MME, random query selection, and one random seed:

```bash
python main.py \
  --cfg configs/office31.yaml \
  --gpu 0 \
  --log log/office31/quickstart \
  ADA.TASKS "[['webcam','amazon']]" \
  SEED "[0]"
```

The complete configuration still uses the accepted-paper settings: a 5% annotation budget, five selection rounds, and an equal split between the base query strategy and ADA-CS. Dataset paths are configured through `DATASET.ROOT` in the corresponding YAML file.

Examples for all supported datasets, DA methods, and query strategies are collected in `scripts/run_examples.sh`. For example:

```bash
bash scripts/run_examples.sh office31 mme entropy 0
bash scripts/run_examples.sh office31 dann CLUE 1
```

## Acknowledgements

Parts of the code organization and experimental pipeline were adapted from the open-source implementation of [LADA](https://github.com/tsun/LADA). We thank the authors for making their code publicly available.

## Release Status

The codebase is currently being organized for reproducible public use. Datasets, checkpoints, and experiment logs are not included in the repository.
