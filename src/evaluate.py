import os
import json
import numpy as pd
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from config import REPORTS_DIR
from src.logger import get_logger

logger = get_logger(__name__)

def evaluate_models(trained_models: dict, X_test, y_test) -> pd.DataFrame:
    """
    Evaluates all trained models on the test set.
    Returns a DataFrame containing the evaluation metrics.
    """
    results = []
    
    for name, model in trained_models.items():
        logger.info(f"Evaluating {name}...")
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        # Save classification report
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_path = os.path.join(REPORTS_DIR, f"{name.lower()}_report.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
            
    results_df = pd.DataFrame(results)
    
    # Save results to CSV
    results_path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    results_df.to_csv(results_path, index=False)
    logger.info(f"Model comparison saved to {results_path}")
    
    return results_df

def get_best_model_name(results_df: pd.DataFrame, metric: str = 'F1-Score') -> str:
    """
    Determines the best model based on a specified metric.
    """
    best_row = results_df.loc[results_df[metric].idxmax()]
    best_model = best_row['Model']
    logger.info(f"Best model based on {metric} is {best_model} with score {best_row[metric]:.4f}")
    return best_model
