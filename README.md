# SIWNet

Implementation of SIWNet from the paper "Enhanced Winter Road Surface Condition Monitoring with Computer Vision".

## Installation

Run the script with:
```
pip3 install -r src/requirements.txt
```

To activate the local virtual environment:
```bash
. src/fri_env/bin/activate
```

## Usage

To train and validate, run:
```
python3 train.py -p <path-to-params> -tr <path-to-train-csv> -v <path-to-val-csv> -s <path-to-save-directory> -n <name-of-run>
```
To train and test, run:
```
python3 train.py -p <path-to-params> -tr <path-to-train-csv> -v <path-to-val-csv> -te <path-to-test-csv> -s <path-to-save-directory> -n <name-of-run>
```
For 4-GPU training, run:
```bash
torchrun --nproc_per_node=4 train.py -p <path-to-params> -tr <path-to-train-csv> -v <path-to-val-csv> -te <path-to-test-csv> -s <path-to-save-directory> -n <name-of-run>
```
For inference, run:
```
python3 inference.py -wb <path-to-basenet-weights> -wp <path-to-pihead-weights>  -i <path-to-image>
```

For testing, the model is trained with both training and validation data.

Example of the parameter format is provided in `params/example_params.json`.

## .csv data format
The training/validation/testing data should be provided as a .csv-files, which are formatted as
```
<path-to-image>, <grip-factor-value>
```

## RSCD CSV Generation
If you want to generate training CSV files from the RSCD dataset, we provide a helper script under `tool/`.
It converts the RSCD label combinations into continuous friction targets using a simple rule-based mapping.
The script writes `train.csv`, `val.csv`, and `test.csv` into the output directory.

Run it with:
```bash
python3 tool/generate_rscd_csv.py --dataset-root /path/to/RSCD --output-dir ./data_csv
```

You can also increase or decrease the jitter used for training labels:
```bash
python3 tool/generate_rscd_csv.py --dataset-root /path/to/RSCD --output-dir ./data_csv --train-jitter 0.01 --seed 1
```
