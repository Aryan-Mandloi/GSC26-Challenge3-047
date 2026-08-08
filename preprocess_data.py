import os
import pandas as pd
import numpy as np
from pathlib import Path
from joblib import Parallel, delayed
import gc

def get_cluster(filename):
    if filename.endswith('_S.parquet'):
        return 'S'
    elif filename.endswith('_C.parquet'):
        return 'C'
    else:
        return 'Anvil'

def get_target(exitcode):
    if pd.isna(exitcode):
        return 0
    exitcode = str(exitcode).upper()
    if exitcode in ['FAILED', 'TIMEOUT', 'NODE_FAIL']:
        return 1
    return 0

def process_file(filepath, is_test):
    try:
        cols_to_read = [
            'jid', 'nhosts', 'ncores', 'timelimit', 
            'value_cpuuser', 'value_memused', 'value_nfs', 'value_block'
        ]
        if not is_test:
            cols_to_read.append('exitcode')
            
        df = pd.read_parquet(filepath, columns=cols_to_read)
        
        cluster = get_cluster(filepath.name)
        df['row_id'] = cluster + '_' + df['jid'].astype(str)
        
        # Aggregate per file
        agg_dict = {
            'nhosts': 'max',
            'ncores': 'max',
            'timelimit': 'max',
            'value_cpuuser': ['mean', 'max', 'min', 'std'],
            'value_memused': ['mean', 'max', 'min', 'std'],
            'value_nfs': ['mean', 'max', 'std'],
            'value_block': ['mean', 'max', 'std']
        }
        if not is_test:
            agg_dict['exitcode'] = 'last'
            
        agg = df.groupby('row_id').agg(agg_dict)
        agg.columns = ['_'.join(col).strip() if col[1] else col[0] for col in agg.columns.values]
        agg = agg.reset_index()
        return agg
    except Exception as e:
        print(f"Error reading {filepath}: {e}", flush=True)
        return None

def aggregate_directory(input_dir, output_csv, is_test=False, max_files=None):
    files = list(Path(input_dir).rglob('*.parquet'))
    if max_files and len(files) > max_files:
        files = files[:max_files]
        
    print(f"Found {len(files)} parquet files in {input_dir}. Processing in parallel...", flush=True)
    
    # Process files in parallel
    results = Parallel(n_jobs=-1, batch_size=100)(
        delayed(process_file)(f, is_test) for f in files
    )
    
    aggregated_dfs = [r for r in results if r is not None]
    
    if not aggregated_dfs:
        print("No data found!", flush=True)
        return
        
    print("Concatenating all files...", flush=True)
    full_df = pd.concat(aggregated_dfs, ignore_index=True)
    
    print("Final aggregation across all time chunks...", flush=True)
    # Jobs can span multiple files, so we group by row_id again
    final_agg_dict = {
        'nhosts_max': 'max',
        'ncores_max': 'max',
        'timelimit_max': 'max',
        
        'value_cpuuser_mean': 'mean',
        'value_cpuuser_max': 'max',
        'value_cpuuser_min': 'min',
        'value_cpuuser_std': 'mean', # Average of stds is an approximation
        
        'value_memused_mean': 'mean',
        'value_memused_max': 'max',
        'value_memused_min': 'min',
        'value_memused_std': 'mean',
        
        'value_nfs_mean': 'mean',
        'value_nfs_max': 'max',
        'value_nfs_std': 'mean',
        
        'value_block_mean': 'mean',
        'value_block_max': 'max',
        'value_block_std': 'mean'
    }
    if not is_test:
        final_agg_dict['exitcode_last'] = 'last'
        
    final_agg = full_df.groupby('row_id').agg(final_agg_dict).reset_index()
    
    if not is_test:
        final_agg['target'] = final_agg['exitcode_last'].apply(get_target)
        
    print(f"Saving {len(final_agg)} rows to {output_csv}", flush=True)
    final_agg.to_csv(output_csv, index=False)
    del full_df, final_agg, aggregated_dfs, results
    gc.collect()

if __name__ == '__main__':
    base_dir = r"c:\Users\DELL\Desktop\chalenge 3\fresco-early-job-failure-prediction-challenge"
    
    # Validation data
    val_dir = os.path.join(base_dir, 'validation_labeled_bundle')
    aggregate_directory(val_dir, r"c:\Users\DELL\Desktop\chalenge 3\val_agg.csv", is_test=False)
    
    # Process training data (capping at 15000 files for speed/accuracy tradeoff)
    train_dir = os.path.join(base_dir, 'training_data_bundle')
    aggregate_directory(train_dir, r"c:\Users\DELL\Desktop\chalenge 3\train_agg.csv", is_test=False, max_files=15000)
    
    # Process judge data
    judge_dir = os.path.join(base_dir, 'unlabeled_judge_data_bundle')
    aggregate_directory(judge_dir, r"c:\Users\DELL\Desktop\chalenge 3\judge_agg.csv", is_test=True)
