# FRESCO Early Job Failure Prediction

This repository contains an end-to-end Machine Learning pipeline developed for the IEEE FRESCO Early Job Failure Prediction Challenge. The goal of this project is to accurately predict if an HPC (High Performance Computing) job will fail or timeout based on continuous time-series sensor data from nodes.

## Pipeline Architecture

The solution is divided into three main scripts:

### 1. Data Preprocessing (`preprocess_data.py`)
Because the raw dataset consists of over 46,000 Parquet files spanning gigabytes of data, processing it entirely in memory is not feasible. This script uses `joblib` for parallel processing to chunk and aggregate the dataset.
- **Aggregations**: Computes `max`, `min`, `mean`, and `std` for CPU utilization, memory usage, NFS (Network File System) activity, and block I/O.
- **Output**: Generates condensed, job-level feature CSV files (`train_agg.csv`, `val_agg.csv`, `judge_agg.csv`).

### 2. Model Training (`train_model.py`)
- **Algorithm**: LightGBM Classifier.
- **Handling Imbalance**: The dataset is heavily imbalanced with far more successful jobs than failures. We use `is_unbalance=True` along with carefully tuned hyperparameters (e.g. `colsample_bytree`, `subsample`, `max_depth`) to prevent overfitting.
- **Evaluation**: Validates on a holdout dataset to monitor ROC AUC and Precision/Recall.

### 3. Inference (`generate_submission.py`)
- Loads the unlabelled `judge_agg.csv` data and uses the saved LightGBM model to output probability predictions for each unique `row_id`.
- Formats the predictions into the required Kaggle `submission.csv` format (654,156 rows).

## Running the Pipeline

1. **Install Dependencies**:
   ```bash
   pip install pandas pyarrow scikit-learn lightgbm numpy joblib
   ```
2. **Execute Scripts** (in order):
   ```bash
   python preprocess_data.py
   python train_model.py
   python generate_submission.py
   ```

## Results
The model generates `submission.csv` containing failure probabilities for 654,155 judging dataset jobs.

*Developed by Antigravity*
