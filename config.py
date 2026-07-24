import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data Paths
DATA_DIR = os.path.join(BASE_DIR, 'dataset')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, 'phishing_emails.csv')
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, 'cleaned_dataset.csv')

# Model Paths
MODELS_DIR = os.path.join(BASE_DIR, 'models')
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.pkl')
TFIDF_VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')

# Output Paths
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
CONFUSION_MATRIX_DIR = os.path.join(OUTPUTS_DIR, 'confusion_matrices')
FEATURE_IMPORTANCE_DIR = os.path.join(OUTPUTS_DIR, 'feature_importance')
ROC_CURVES_DIR = os.path.join(OUTPUTS_DIR, 'roc_curves')
REPORTS_DIR = os.path.join(OUTPUTS_DIR, 'reports')
GRAPHS_DIR = os.path.join(OUTPUTS_DIR, 'graphs')

# Model Training Config
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Preprocessing Config
ENABLE_LEMMATIZATION = False
MAX_TEXT_LENGTH = 100000

# Ensure directories exist
DIRS_TO_CREATE = [
    RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR,
    CONFUSION_MATRIX_DIR, FEATURE_IMPORTANCE_DIR,
    ROC_CURVES_DIR, REPORTS_DIR, GRAPHS_DIR
]

for d in DIRS_TO_CREATE:
    os.makedirs(d, exist_ok=True)
