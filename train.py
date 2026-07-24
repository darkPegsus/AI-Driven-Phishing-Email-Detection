import os
import shutil
from src.logger import get_logger
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH, TEST_SIZE, RANDOM_STATE, TFIDF_VECTORIZER_PATH, BEST_MODEL_PATH, MODELS_DIR
from src.utils import load_data, download_sample_dataset, save_model
from src.preprocess import preprocess_dataset
from src.metadata_features import extract_metadata_features
from src.feature_engineering import FeatureEngineer
from src.train_models import train_and_save_models
from src.evaluate import evaluate_models, get_best_model_name
from src.visualizations import generate_all_visualizations
from sklearn.model_selection import train_test_split
import pandas as pd

logger = get_logger(__name__)

def main():
    logger.info("Starting training pipeline...")
    
    # 1. Load Data
    if not os.path.exists(RAW_DATA_PATH):
        logger.warning(f"Data not found at {RAW_DATA_PATH}.")
        download_sample_dataset(RAW_DATA_PATH)
        
    df = load_data(RAW_DATA_PATH)
    
    if 'email_text' not in df.columns or 'label' not in df.columns:
        logger.error("Dataset must contain 'email_text' and 'label' columns.")
        return
        
    # Drop NAs and duplicates
    df = df.dropna(subset=['email_text', 'label']).drop_duplicates()
    
    # 2. Preprocess Data
    logger.info("Preprocessing text data...")
    df = preprocess_dataset(df, text_col='email_text')
    
    # 6. Validate dataframe schema
    print("--- Validation: DataFrame Columns Before Training ---")
    print(df.columns)
    
    # Save cleaned data
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Cleaned dataset saved to {PROCESSED_DATA_PATH}")
    
    # 3. Split Data (Stratified to maintain class balance)
    logger.info("Splitting dataset...")
    X = df[['email_text', 'cleaned_text']]
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # 4. Extract Metadata Features
    logger.info("Extracting metadata features for Train and Test sets...")
    meta_train = extract_metadata_features(X_train, text_col='email_text')
    meta_test = extract_metadata_features(X_test, text_col='email_text')
    
    # 5. Feature Engineering (TF-IDF)
    logger.info("Performing feature engineering...")
    fe = FeatureEngineer(max_features=5000)
    
    X_train_final, vectorizer = fe.fit_transform(X_train, text_col='cleaned_text', meta_features=meta_train)
    X_test_final = fe.transform(X_test, text_col='cleaned_text', meta_features=meta_test)
    
    # Save vectorizer
    save_model(vectorizer, TFIDF_VECTORIZER_PATH)
    
    # 6. Train Models
    logger.info("Training machine learning models...")
    trained_models = train_and_save_models(X_train_final, y_train)
    
    # 7. Evaluate Models
    logger.info("Evaluating models...")
    results_df = evaluate_models(trained_models, X_test_final, y_test)
    logger.info(f"\n{results_df.to_string()}")
    
    # 8. Determine Best Model
    best_model_name = get_best_model_name(results_df, metric='F1-Score')
    best_model = trained_models[best_model_name]
    
    # Save the best model as best_model.pkl
    best_model_src = os.path.join(MODELS_DIR, f"{best_model_name.lower()}.pkl")
    shutil.copy(best_model_src, BEST_MODEL_PATH)
    logger.info(f"Best model '{best_model_name}' copied to {BEST_MODEL_PATH}")
    
    # 9. Visualizations
    logger.info("Generating visualizations...")
    # For feature names, it's complex because we have TF-IDF + Metadata. 
    # Metadata names:
    meta_cols = meta_train.columns.tolist()
    tfidf_cols = vectorizer.get_feature_names_out().tolist()
    feature_names = tfidf_cols + meta_cols
    
    generate_all_visualizations(trained_models, X_test_final, y_test, feature_names=feature_names)
    
    logger.info("Training pipeline completed successfully.")

if __name__ == "__main__":
    main()
