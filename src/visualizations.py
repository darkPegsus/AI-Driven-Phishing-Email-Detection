import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from config import CONFUSION_MATRIX_DIR, FEATURE_IMPORTANCE_DIR, ROC_CURVES_DIR, GRAPHS_DIR
from src.logger import get_logger

logger = get_logger(__name__)

def plot_confusion_matrix(y_true, y_pred, model_name: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legitimate', 'Phishing'], yticklabels=['Legitimate', 'Phishing'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    path = os.path.join(CONFUSION_MATRIX_DIR, f"{model_name.lower()}_cm.png")
    plt.savefig(path)
    plt.close()
    logger.info(f"Saved confusion matrix for {model_name} at {path}")

def plot_roc_curve(y_true, y_prob, model_name: str):
    if y_prob is None:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(ROC_CURVES_DIR, f"{model_name.lower()}_roc.png")
    plt.savefig(path)
    plt.close()
    logger.info(f"Saved ROC curve for {model_name} at {path}")

def plot_feature_importance(model, feature_names, model_name: str, top_n: int = 20):
    if not hasattr(model, 'feature_importances_'):
        logger.info(f"Model {model_name} does not have feature_importances_ attribute.")
        return
        
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.title(f'Top {top_n} Feature Importances - {model_name}')
    plt.bar(range(top_n), importances[indices], align="center")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlim([-1, top_n])
    plt.tight_layout()
    path = os.path.join(FEATURE_IMPORTANCE_DIR, f"{model_name.lower()}_importance.png")
    plt.savefig(path)
    plt.close()
    logger.info(f"Saved feature importance for {model_name} at {path}")

def generate_all_visualizations(trained_models, X_test, y_test, feature_names=None):
    import numpy as np
    global np
    import numpy as np
    
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        plot_confusion_matrix(y_test, y_pred, name)
        
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            plot_roc_curve(y_test, y_prob, name)
            
        if feature_names is not None and hasattr(model, 'feature_importances_'):
            plot_feature_importance(model, feature_names, name)
