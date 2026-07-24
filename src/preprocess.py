import re
import os
import pandas as pd
from bs4 import BeautifulSoup
from src.logger import get_logger
from config import ENABLE_LEMMATIZATION, MAX_TEXT_LENGTH
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import nltk
from nltk.corpus import stopwords
import spacy

logger = get_logger(__name__)

# Download stopwords if not present
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    logger.info("Downloading NLTK stopwords...")
    import ssl
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

# Pre-compile regex for performance
URL_PATTERN = re.compile(r'http\S+|www\.\S+')
EMAIL_PATTERN = re.compile(r'\S+@\S+')
DIGIT_PATTERN = re.compile(r'\d+')
PUNCT_PATTERN = re.compile(r'[^\w\s]')
WHITESPACE_PATTERN = re.compile(r'\s+')

def clean_text_regex(text: str) -> str:
    """
    Fast Regex preprocessing optimized for scale.
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    # Safely truncate abnormally large emails
    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]

    try:
        # HTML tag removal
        text = BeautifulSoup(text, "html.parser").get_text()
    except Exception:
        text = re.sub(r'<[^>]+>', ' ', text)
    
    text = text.lower()
    text = URL_PATTERN.sub(' ', text)
    text = EMAIL_PATTERN.sub(' ', text)
    text = PUNCT_PATTERN.sub(' ', text)
    text = DIGIT_PATTERN.sub(' ', text)
    
    # Regex tokenization and stopword removal
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words and len(word) > 1]
    
    text = " ".join(tokens)
    text = WHITESPACE_PATTERN.sub(' ', text).strip()
    
    return text

def _process_batch(texts):
    return [clean_text_regex(t) for t in texts]

def clean_text(text: str) -> str:
    """
    Perform complete NLP preprocessing on a single text string.
    Keeps compatibility with predict_model.py and app.py for single inference.
    """
    text = clean_text_regex(text)
    if not text:
        return ""
        
    if ENABLE_LEMMATIZATION:
        try:
            nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
        except OSError:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
            
        doc = nlp(text)
        tokens = [
            token.lemma_ for token in doc 
            if not token.is_stop and not token.is_punct and len(token.text) > 1
        ]
        text = " ".join(tokens)
        
    return text

def preprocess_dataset(df: pd.DataFrame, text_col: str = 'email_text') -> pd.DataFrame:
    """
    Applies robust cleaning and efficient parallel batch processing to the dataset.
    """
    logger.info("Starting robust dataset preprocessing...")
    
    original_size = len(df)
    logger.info(f"Original dataset size: {original_size}")
    
    if text_col not in df.columns:
        raise ValueError(f"Dataset must contain '{text_col}' column. Found: {df.columns.tolist()}")
    
    # Pre-processing robust filters
    initial_count = len(df)
    
    # Handle Null values
    df = df.dropna(subset=[text_col])
    nulls_removed = initial_count - len(df)
    
    # Convert to string
    df[text_col] = df[text_col].astype(str)
    
    # Remove extremely small text (<10 characters)
    pre_small = len(df)
    df = df[df[text_col].str.len() >= 10]
    small_removed = pre_small - len(df)
    
    # Remove duplicate emails
    pre_dup = len(df)
    df = df.drop_duplicates(subset=[text_col])
    dup_removed = pre_dup - len(df)
    
    logger.info(f"Rows removed - Nulls: {nulls_removed}, Small (<10 chars): {small_removed}, Duplicates: {dup_removed}")
    
    oversized_count = (df[text_col].str.len() > MAX_TEXT_LENGTH).sum()
    logger.info(f"Oversized emails identified and truncated (>{MAX_TEXT_LENGTH} chars): {oversized_count}")
    
    logger.info("Applying fast Regex parallel preprocessing...")
    texts = df[text_col].tolist()
    
    # Parallel processing setup
    num_cores = max(1, os.cpu_count() - 1)
    batch_size = max(1, len(texts) // (num_cores * 4))
    
    # Split texts into chunks
    chunks = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    
    cleaned_texts_raw = []
    # Using parallel ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        results = list(tqdm(executor.map(_process_batch, chunks), total=len(chunks), desc="Regex Preprocessing"))
        for res in results:
            cleaned_texts_raw.extend(res)
            
    if ENABLE_LEMMATIZATION:
        logger.info("Starting efficient spaCy batch processing (nlp.pipe)...")
        try:
            nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
        except OSError:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
            
        final_cleaned_texts = []
        for doc in tqdm(nlp.pipe(cleaned_texts_raw, batch_size=2000, n_process=num_cores), total=len(cleaned_texts_raw), desc="spaCy Lemmatization"):
            tokens = [
                token.lemma_ for token in doc 
                if not token.is_stop and not token.is_punct and len(token.text) > 1
            ]
            final_cleaned_texts.append(" ".join(tokens))
    else:
        logger.info("Lemmatization is disabled. Skipping spaCy...")
        final_cleaned_texts = cleaned_texts_raw
        
    df['cleaned_text'] = final_cleaned_texts
    
    final_size = len(df)
    logger.info(f"Preprocessing complete. Final dataset size: {final_size}")
    
    return df
