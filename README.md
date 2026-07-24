# 🛡️ AI-Driven Phishing Email Detection

A comprehensive, production-ready Machine Learning pipeline to detect phishing emails using advanced NLP and Cybersecurity Metadata Feature Extraction.

![App Screenshot Placeholder](https://via.placeholder.com/1000x500.png?text=Streamlit+App+Dashboard)

## 📌 Features

- **Advanced Text Preprocessing**: Automated cleaning, URL extraction, punctuation removal, tokenization, and lemmatization using spaCy.
- **Cybersecurity Metadata Extraction**: Extracts 15+ custom features (URL counts, IP-based domains, suspicious keywords, uppercase ratios, HTML presence, etc.).
- **Multiple ML Models**: Compares Logistic Regression, Random Forest, Naive Bayes, LinearSVC, and Neural Networks.
- **Automated Model Selection**: Automatically picks the best-performing model based on F1-Score.
- **Rich Visualizations**: Generates Confusion Matrices, ROC curves, and Feature Importance graphs automatically.
- **Premium Web Dashboard**: A modern, sleek Streamlit interface with probability gauges, keyword highlighting, and reason breakdowns.

## 📂 Folder Structure

```text
AI-Phishing-Email-Detection/
│
├── dataset/
│   ├── raw/                  # Place your phishing_emails.csv here (or let train.py download a sample)
│   └── processed/            # Cleaned data is saved here
│
├── models/                   # Trained .pkl models are stored here
│
├── outputs/                  # Auto-generated graphs and evaluation reports
│
├── src/                      # Source code modules
│   ├── preprocess.py         # NLP cleaning (spaCy, BeautifulSoup)
│   ├── metadata_features.py  # Regex-based feature extraction
│   ├── feature_engineering.py# TF-IDF + Metadata combination
│   ├── train_models.py       # Scikit-learn model training
│   ├── evaluate.py           # Evaluation metrics logic
│   ├── visualizations.py     # Matplotlib/Seaborn plots
│   └── utils.py              # I/O and utility helpers
│
├── app.py                    # Streamlit Web Dashboard
├── train.py                  # Main Training Pipeline execution script
├── predict.py                # Command Line Prediction script
├── config.py                 # Centralized path/variable configuration
└── requirements.txt          # Python dependencies
```

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/AI-Phishing-Email-Detection.git
   cd AI-Phishing-Email-Detection
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If the `en_core_web_sm` spaCy model fails to download automatically during runtime, you can install it manually:*
   ```bash
   python -m spacy download en_core_web_sm
   ```

## 🛠️ Usage

### 1. Training the Models

You can run the complete pipeline with a single command. If you do not have a dataset, the script will automatically download a sample spam/ham dataset to get you started!

```bash
python train.py
```

This script will:
- Download the dataset (if missing).
- Preprocess the text.
- Extract features.
- Train 5 different models.
- Evaluate them, generate plots in the `outputs/` folder, and save the best model.

### 2. Running the Streamlit App

Once the model is trained, you can launch the premium UI dashboard:

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` to use the detector.

### 3. Command Line Prediction

You can also run a quick prediction from your terminal:

```bash
python predict.py --text "URGENT: Your bank account is locked. Click here to verify your identity."
```

## 📊 Model Comparison (Sample)

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | 0.98     | 0.97      | 0.98   | 0.97     |
| Random Forest       | 0.99     | 0.99      | 0.98   | 0.98     |
| LinearSVC           | 0.99     | 0.98      | 0.99   | 0.99     |
| Naive Bayes         | 0.92     | 0.95      | 0.85   | 0.89     |
| Neural Network      | 0.98     | 0.98      | 0.98   | 0.98     |

*(Note: Actual metrics will vary based on the dataset used).*

## 🔮 Future Improvements

- Add BERT or Word2Vec embeddings for deeper semantic understanding.
- Integrate real-time email parsing via IMAP.
- Add SHAP values for more robust model explainability.
- Deploy the Streamlit app to AWS/GCP or Streamlit Cloud.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
