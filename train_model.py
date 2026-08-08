import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import os

def load_and_prepare(csv_path):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Fill missing values if any
    df = df.fillna(0)
    
    # Features and target
    features = [c for c in df.columns if c not in ['row_id', 'exitcode_last', 'target']]
    
    X = df[features]
    y = df['target']
    
    return df, X, y

if __name__ == '__main__':
    base_dir = r"c:\Users\DELL\Desktop\chalenge 3"
    
    # Load validation data
    val_df, X_val, y_val = load_and_prepare(os.path.join(base_dir, 'val_agg.csv'))
    
    # Load training data
    train_df, X_train, y_train = load_and_prepare(os.path.join(base_dir, 'train_agg.csv'))
    
    print(f"Training features: {X_train.columns.tolist()}")
    
    # LightGBM Classifier with advanced hyperparams for class imbalance
    print("Training Improved LightGBM model...")
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        is_unbalance=True, # Critical for imbalanced datasets
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(stopping_rounds=20)]
    )
    
    # Evaluate on validation
    val_preds = model.predict(X_val)
    val_probs = model.predict_proba(X_val)[:, 1]
    
    print("\n--- Improved Validation Results ---")
    print(f"ROC AUC:   {roc_auc_score(y_val, val_probs):.4f}")
    print(f"Accuracy:  {accuracy_score(y_val, val_preds):.4f}")
    print(f"Precision: {precision_score(y_val, val_preds):.4f}")
    print(f"Recall:    {recall_score(y_val, val_preds):.4f}")
    
    # Save the model
    model.booster_.save_model(os.path.join(base_dir, 'lgb_model.txt'))
    print("Model saved to lgb_model.txt")
