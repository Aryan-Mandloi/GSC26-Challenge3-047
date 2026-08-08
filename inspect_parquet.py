import pandas as pd
import sys

filepath = r"c:\Users\DELL\Desktop\chalenge 3\fresco-early-job-failure-prediction-challenge\training_data_bundle\training_data\2013-02\2013-02-12-00_S.parquet"
try:
    df = pd.read_parquet(filepath)
    print("Columns:", df.columns.tolist())
    print("\nHead:")
    print(df.head())
    print("\nInfo:")
    df.info()
except Exception as e:
    print(f"Error: {e}")
