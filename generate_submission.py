import pandas as pd
import lightgbm as lgb
import os

def load_data(csv_path):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    df = df.fillna(0)
    features = [c for c in df.columns if c not in ['row_id', 'exitcode_last', 'target']]
    return df, features

if __name__ == '__main__':
    base_dir = r"c:\Users\DELL\Desktop\chalenge 3"
    
    # Load judge data
    judge_df, features = load_data(os.path.join(base_dir, 'judge_agg.csv'))
    
    # Load the model
    model_path = os.path.join(base_dir, 'lgb_model.txt')
    print(f"Loading model from {model_path}...")
    booster = lgb.Booster(model_file=model_path)
    
    # Predict failure probability
    print("Generating predictions...")
    X_judge = judge_df[features]
    
    # Booster's predict returns probabilities
    probs = booster.predict(X_judge)
    
    # Create submission dataframe
    submission = pd.DataFrame({
        'row_id': judge_df['row_id'],
        'failure_probability': probs
    })
    
    out_path = os.path.join(base_dir, 'submission.csv')
    print(f"Saving submission to {out_path}...")
    submission.to_csv(out_path, index=False)
    
    print(f"Done! Created {len(submission)} rows.")
