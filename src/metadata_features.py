import re
import pandas as pd
from urllib.parse import urlparse
from urlextract import URLExtract
from src.logger import get_logger

logger = get_logger(__name__)

extractor = URLExtract()

def count_urls(text: str) -> int:
    urls = extractor.find_urls(text)
    return len(urls)

def count_suspicious_domains(text: str) -> int:
    urls = extractor.find_urls(text)
    suspicious_count = 0
    for url in urls:
        try:
            parsed = urlparse(url)
            # If netloc contains ip address or suspicious TLDs
            if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", parsed.netloc):
                suspicious_count += 1
            elif parsed.netloc.endswith(('.xyz', '.top', '.win', '.click')):
                suspicious_count += 1
        except:
            pass
    return suspicious_count

def has_ip_url(text: str) -> int:
    urls = extractor.find_urls(text)
    for url in urls:
        try:
            parsed = urlparse(url)
            if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", parsed.netloc):
                return 1
        except:
            pass
    return 0

def extract_metadata_features(df: pd.DataFrame, text_col: str = 'email_text') -> pd.DataFrame:
    """
    Extracts handcrafted cybersecurity features from the email text.
    """
    logger.info("Extracting metadata features...")
    features = pd.DataFrame()
    
    # Text length and words
    features['char_count'] = df[text_col].apply(lambda x: len(str(x)))
    features['word_count'] = df[text_col].apply(lambda x: len(str(x).split()))
    features['avg_word_length'] = features['char_count'] / (features['word_count'] + 1e-5)
    
    # URL counts
    features['url_count'] = df[text_col].apply(lambda x: count_urls(str(x)))
    features['has_hyperlink'] = (features['url_count'] > 0).astype(int)
    features['suspicious_domains_count'] = df[text_col].apply(lambda x: count_suspicious_domains(str(x)))
    features['has_ip_url'] = df[text_col].apply(lambda x: has_ip_url(str(x)))
    
    # Email addresses
    features['email_addresses_count'] = df[text_col].apply(lambda x: len(re.findall(r'[\w\.-]+@[\w\.-]+', str(x))))
    
    # HTML presence
    features['has_html'] = df[text_col].apply(lambda x: int(bool(re.search(r'<[^>]+>', str(x)))))
    
    # Punctuation & Special characters
    features['exclamation_count'] = df[text_col].apply(lambda x: str(x).count('!'))
    features['question_count'] = df[text_col].apply(lambda x: str(x).count('?'))
    features['special_char_count'] = df[text_col].apply(lambda x: len(re.findall(r'[^a-zA-Z0-9\s]', str(x))))
    
    # Ratio features
    features['uppercase_ratio'] = df[text_col].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1e-5)
    )
    features['digit_ratio'] = df[text_col].apply(
        lambda x: sum(1 for c in str(x) if c.isdigit()) / (len(str(x)) + 1e-5)
    )
    
    # Suspicious keywords
    suspicious_keywords = [
        'urgent', 'verify', 'account', 'update', 'password', 'bank', 
        'suspended', 'locked', 'winner', 'lottery', 'prize', 'click here',
        'login', 'secure', 'billing', 'limited time', 'alert'
    ]
    
    features['suspicious_keywords_count'] = df[text_col].apply(
        lambda x: sum(1 for word in suspicious_keywords if word in str(x).lower())
    )
    
    logger.info(f"Extracted {features.shape[1]} metadata features.")
    return features
