# Dataset Preparation

The default configuration files use paths relative to the repository root. Unless `DATASET.ROOT` is overridden, arrange the datasets as follows:

```text
data/
|-- image_list/                 # included in this repository
|   |-- domainnet/
|   |-- office31/
|   `-- officehome_RSUT/
|-- office31/
|   |-- amazon/images/
|   |-- dslr/images/
|   `-- webcam/images/
|-- office-home/images/
|   |-- Art/
|   |-- Clipart/
|   |-- Product/
|   `-- Real_World/
|-- domainnet/
|   |-- clipart/
|   |-- painting/
|   |-- real/
|   `-- sketch/
`-- USAccident/preprocessed/
    |-- CA.npz
    |-- OR.npz
    |-- TN.npz
    `-- NC.npz
```

The paths stored in `data/image_list/` are relative to `DATASET.ROOT`. If datasets are stored elsewhere, either preserve the same internal layout or override the root from the command line, for example:

```bash
python main.py --cfg configs/office31.yaml DATASET.ROOT /path/to/data
```

## Office-31

Obtain the Office-31 images from the Office entry in the [project page's Downloads section](https://faculty.cc.gatech.edu/~judy/domainadapt/#datasets_code), extract them, and arrange the three domains under `data/office31/`. The included lists expect paths such as:

```text
data/office31/amazon/images/calculator/frame_0001.jpg
data/office31/dslr/images/calculator/frame_0001.jpg
data/office31/webcam/images/calculator/frame_0001.jpg
```

## Digits

No manual download is required. The MNIST and SVHN loaders use `download=True` and store the downloaded files under the root specified by `configs/digits.yaml` (by default, `data/`). Internet access is therefore required on the first run.

## DomainNet

Download DomainNet from the [M3SDA dataset page](http://ai.bu.edu/M3SDA/) and extract the required `clipart`, `painting`, `real`, and `sketch` domain archives under `data/domainnet/`. The train/test lists are already included in `data/image_list/domainnet/`.

For example:

```text
data/domainnet/clipart/aircraft_carrier/clipart_001_000005.jpg
data/domainnet/painting/aircraft_carrier/painting_001_000002.jpg
```

## Office-Home RSUT

Download the original [Office-Home](https://www.hemanthdv.org/officeHomeDataset.html) images. ADA-CS uses the RSUT subsets defined by the six list files included in `data/image_list/officehome_RSUT/`; no separate RSUT image archive is required.

Place the original images under `data/office-home/images/` and use the domain directory names shown below. In particular, rename the original `Real World` directory to `Real_World` if necessary.

```text
data/office-home/images/Art/
data/office-home/images/Clipart/
data/office-home/images/Product/
data/office-home/images/Real_World/
```

## USAccident

The experiments use the [US Accidents (2016--2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data) data. The current training loader reads preprocessed state-level NumPy archives rather than the raw CSV directly. Prepare the four files below:

```text
data/USAccident/preprocessed/CA.npz
data/USAccident/preprocessed/OR.npz
data/USAccident/preprocessed/TN.npz
data/USAccident/preprocessed/NC.npz
```

Each archive must contain:

- `X`: a two-dimensional `float32` array with 45 processed features;
- `y`: a one-dimensional integer array of binary labels (`0` or `1`) with the same number of rows as `X`.

The raw CSV and all generated archives are excluded from Git and should not be committed. Generate the archives from the repository root with:

```bash
python tools/preprocess_usaccident.py \
  --input-csv data/USAccident/US_Accidents_March23.csv \
  --output-dir data/USAccident/preprocessed \
  --states CA,OR,TN,NC
```

The script follows the preprocessing used for the reported experiments: it cleans and balances the complete dataset before separating states, and then standardizes continuous features within each state. Because the complete CSV is loaded into memory, this preprocessing step can take substantial time and memory.
