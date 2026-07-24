import argparse
from src.predict_model import PhishingDetector

def main():
    parser = argparse.ArgumentParser(description="Predict if an email is phishing or legitimate.")
    parser.add_argument('--text', type=str, required=True, help="The raw email text to classify.")
    args = parser.parse_args()
    
    detector = PhishingDetector()
    result = detector.predict(args.text)
    
    if "error" in result:
        print(f"Error: {result['error']}")
    else:
        print("\n--- Prediction Results ---")
        print(f"Prediction: {'Phishing' if result['prediction'] else 'Legitimate'}")
        if result['probability'] is not None:
            print(f"Probability of Phishing: {result['probability']:.4f}")
        print(f"Cleaned Text: {result['cleaned_text']}")
        print("Metadata extracted:")
        for k, v in result['metadata'].items():
            print(f"  - {k}: {v}")

if __name__ == "__main__":
    main()
