import os
import shutil
from src.utils import load_model
from config import BEST_MODEL_PATH, TFIDF_VECTORIZER_PATH, MODELS_DIR
from src.logger import get_logger
import pandas as pd
from src.preprocess import clean_text
from src.metadata_features import extract_metadata_features
from scipy.sparse import hstack

logger = get_logger(__name__)

class PhishingDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self._load_artifacts()
        
    def _load_artifacts(self):
        if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(TFIDF_VECTORIZER_PATH):
            logger.error("Best model or vectorizer not found. Please train models first.")
            return
            
        self.model = load_model(BEST_MODEL_PATH)
        self.vectorizer = load_model(TFIDF_VECTORIZER_PATH)
        logger.info("Successfully loaded best model and vectorizer.")
        
    def predict(self, text: str) -> dict:
        if self.model is None or self.vectorizer is None:
            return {"error": "Models not loaded. Train models first."}
            
        # 1. Preprocess
        cleaned_text = clean_text(text)
        
        # 2. Extract Metadata Features
        df_temp = pd.DataFrame({'email_text': [text]})
        meta_features = extract_metadata_features(df_temp)
        
        # 3. TF-IDF Transform
        tfidf_features = self.vectorizer.transform([cleaned_text])
        
        # 4. Combine
        combined_features = hstack([tfidf_features, meta_features.values])
        
        # 5. Predict
        prediction = self.model.predict(combined_features)[0]
        
        # 6. Probability
        probability = None
        if hasattr(self.model, 'predict_proba'):
            prob = self.model.predict_proba(combined_features)[0]
            probability = prob[1] # Probability of being phishing (assuming 1 is phishing)
        else:
            # For models like LinearSVC without predict_proba by default
            if hasattr(self.model, 'decision_function'):
                # pseudo probability
                dist = self.model.decision_function(combined_features)[0]
                import numpy as np
                probability = 1 / (1 + np.exp(-dist))
                
        is_phishing = bool(prediction == 1)
        
        return {
            "prediction": is_phishing,
            "probability": float(probability) if probability is not None else None,
            "metadata": meta_features.to_dict(orient='records')[0],
            "cleaned_text": cleaned_text
        }
