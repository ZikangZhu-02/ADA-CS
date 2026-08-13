# ADA-CS: Active Domain Adaptation under Concept Shift

Official implementation of **Active Domain Adaptation under Concept Shift**.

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

Source-model checkpoints are stored under `checkpoints/source/`. If the expected checkpoint is absent, the source model is trained and saved automatically; subsequent runs reuse it when `TRAINER.LOAD_FROM_CHECKPOINT` is enabled. Text logs are written under the directory passed through `--log`. The checkpoint and log directories are included only as empty placeholders, and generated files are excluded from Git.

The image backbones use torchvision's ImageNet-pretrained weights. On the first run, the corresponding weights must therefore be available in the local PyTorch cache or downloadable from the internet.

Examples for all supported datasets, DA methods, and query strategies are collected in `scripts/run_examples.sh`. For example:

```bash
bash scripts/run_examples.sh office31 mme entropy 0
bash scripts/run_examples.sh office31 dann CLUE 1
```

## Code Structure

```text
ADA-CS/
|-- active/          # active query strategies and ADA-CS sample selection
|-- config/          # configuration defaults
|-- configs/         # dataset-specific experiment configurations
|-- data/image_list/ # image-list files used by the vision benchmarks
|-- dataset/         # dataset loaders, splits, and transformations
|-- model/           # backbone and adaptation model definitions
|-- solver/          # domain-adaptation training solvers
|-- scripts/         # runnable command examples
|-- tools/           # standalone data-preparation utilities
`-- main.py          # experiment entry point
```

## Acknowledgements

Parts of the code organization and experimental pipeline were adapted from the open-source implementation of [LADA](https://github.com/tsun/LADA). We thank the authors for making their code publicly available.
