import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from config import MODELS_DIR
from src.logger import get_logger
from src.utils import save_model

logger = get_logger(__name__)

def get_models():
    """
    Returns a dictionary of uninitialized models to train.
    """
    models = {
        'Logistic_Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Naive_Bayes': MultinomialNB(),
        'Linear_SVM': LinearSVC(random_state=42, max_iter=2000),
        'Neural_Network': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
    }
    return models

def train_and_save_models(X_train, y_train):
    """
    Trains all models and saves them to disk.
    Returns a dictionary of trained models.
    """
    models = get_models()
    trained_models = {}
    
    for name, model in models.items():
        logger.info(f"Training {name}...")
        try:
            model.fit(X_train, y_train)
            trained_models[name] = model
            # Save the trained model
            model_path = os.path.join(MODELS_DIR, f"{name.lower()}.pkl")
            save_model(model, model_path)
            logger.info(f"{name} trained and saved successfully.")
        except Exception as e:
            logger.error(f"Error training {name}: {e}")
            
    return trained_models
