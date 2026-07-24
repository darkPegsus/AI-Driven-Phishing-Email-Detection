import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from src.logger import get_logger

logger = get_logger(__name__)

class FeatureEngineer:
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=self.max_features)
        
    def fit_transform(self, df_train: pd.DataFrame, text_col: str, meta_features: pd.DataFrame) -> tuple:
        """
        Fits the TF-IDF vectorizer on training data and combines with metadata features.
        Returns the combined feature matrix and the vectorizer.
        """
        logger.info(f"Fitting TF-IDF Vectorizer with max_features={self.max_features}...")
        tfidf_matrix = self.vectorizer.fit_transform(df_train[text_col])
        
        logger.info("Combining TF-IDF features with metadata features...")
        # Combine sparse TF-IDF matrix with dense metadata features
        combined_features = hstack([tfidf_matrix, meta_features.values])
        logger.info(f"Combined features shape: {combined_features.shape}")
        
        return combined_features, self.vectorizer

    def transform(self, df_test: pd.DataFrame, text_col: str, meta_features: pd.DataFrame) -> tuple:
        """
        Transforms test data using the fitted TF-IDF vectorizer and combines with metadata features.
        """
        logger.info("Transforming text with fitted TF-IDF Vectorizer...")
        tfidf_matrix = self.vectorizer.transform(df_test[text_col])
        
        logger.info("Combining TF-IDF features with metadata features...")
        combined_features = hstack([tfidf_matrix, meta_features.values])
        logger.info(f"Combined features shape: {combined_features.shape}")
        
        return combined_features
