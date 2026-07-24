import os
import joblib
import pandas as pd
from src.logger import get_logger

logger = get_logger(__name__)

def save_model(model, path: str):
    """
    Saves a trained model to a specific path using joblib.
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(model, path)
        logger.info(f"Model successfully saved at {path}")
    except Exception as e:
        logger.error(f"Error saving model at {path}: {e}")
        raise e

def load_model(path: str):
    """
    Loads a trained model from a specific path.
    """
    try:
        model = joblib.load(path)
        logger.info(f"Model successfully loaded from {path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model from {path}: {e}")
        raise e

def load_data(path: str) -> pd.DataFrame:
    """
    Loads dataset from the given CSV path and normalizes text column.
    """
    try:
        df = pd.read_csv(path)
        logger.info(f"Data successfully loaded from {path}. Shape: {df.shape}")
        
        # 3. Automatically normalize common dataset columns
        rename_map = {}
        common_names = ['text_combined', 'text', 'Email Text', 'email', 'message']
        
        for col in df.columns:
            if col in common_names:
                rename_map[col] = 'email_text'
        
        if rename_map:
            df = df.rename(columns=rename_map)
            logger.info(f"Normalized columns: {rename_map}")
            
        return df
    except Exception as e:
        logger.error(f"Error loading data from {path}: {e}")
        raise e

def download_sample_dataset(target_path: str):
    """
    Helper function to download a sample phishing dataset if not present.
    We will use a popular Kaggle Enron dataset mapped to github raw for immediate execution.
    """
    import urllib.request
    logger.info("Downloading sample phishing dataset...")
    # This is a sample Enron dataset with labels (0: ham, 1: spam)
    url = "https://raw.githubusercontent.com/X-zhang1/Phishing-Email-Detection/master/spam_ham_dataset.csv"
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        urllib.request.urlretrieve(url, target_path)
        logger.info(f"Dataset downloaded successfully to {target_path}")
        
        # Load and rename columns to standardize it
        df = pd.read_csv(target_path)
        if 'text' in df.columns and 'label_num' in df.columns:
            df = df.rename(columns={'text': 'email_text', 'label_num': 'label'})
            df.to_csv(target_path, index=False)
            logger.info("Dataset formatted to 'email_text' and 'label' columns.")
            
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise e

def highlight_keywords(text: str) -> str:
    import re
    suspicious_keywords = [
        'urgent', 'verify', 'account', 'update', 'password', 'bank', 
        'suspended', 'locked', 'winner', 'lottery', 'prize', 'click here',
        'login', 'secure', 'billing', 'limited time', 'alert'
    ]
    
    highlighted_text = text
    for keyword in suspicious_keywords:
        pattern = re.compile(f"({keyword})", re.IGNORECASE)
        highlighted_text = pattern.sub(r'<span class="highlight">\1</span>', highlighted_text)
    
    return highlighted_text

def extract_sender_info(text: str) -> str:
    import re
    match = re.search(r'From:\s*(.*<[\w\.-]+@[\w\.-]+>|[\w\.-]+@[\w\.-]+)', text)
    if match:
        return match.group(1)
    return "Unknown"
