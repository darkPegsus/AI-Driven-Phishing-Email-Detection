import streamlit as st
import time
import pandas as pd
from src.predict_model import PhishingDetector
from src.logger import get_logger
from src.utils import highlight_keywords, extract_sender_info
import re

logger = get_logger(__name__)

st.set_page_config(
    page_title="AI Phishing Email Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Light Theme SaaS UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
        font-family: 'Inter', sans-serif;
    }
    
    /* Text Area */
    .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
        padding: 15px !important;
        font-size: 15px !important;
    }
    .stTextArea textarea:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 1px #3B82F6 !important;
    }

    /* Primary Button */
    .stButton>button[kind="primary"] {
        background: linear-gradient(180deg, #3B82F6 0%, #2563EB 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        font-size: 16px;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
        transition: all 0.2s;
        width: 100%;
    }
    .stButton>button[kind="primary"]:hover {
        box-shadow: 0 6px 8px -1px rgba(37, 99, 235, 0.3);
        transform: translateY(-1px);
        color: white;
    }

    /* Secondary Buttons */
    .stButton>button[kind="secondary"] {
        background: #FFFFFF;
        color: #1E293B;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        border-radius: 8px;
        font-size: 14px;
        font-weight: 500;
        padding: 8px 12px;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton>button[kind="secondary"]:hover {
        background: #F1F5F9;
        border-color: #CBD5E1;
        color: #1E293B;
    }

    /* Stat Cards */
    .stat-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    .stat-value {
        font-size: 28px;
        font-weight: 700;
        color: #1E293B;
    }
    .stat-title {
        font-size: 13px;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    /* Result Cards */
    .result-card-green {
        background: #F0FDF4;
        border: 2px solid #16A34A;
        border-radius: 16px;
        padding: 30px;
        box-shadow: 0 10px 15px -3px rgba(22, 163, 74, 0.1);
        text-align: center;
    }
    .result-card-red {
        background: #FEF2F2;
        border: 2px solid #DC2626;
        border-radius: 16px;
        padding: 30px;
        box-shadow: 0 10px 15px -3px rgba(220, 38, 38, 0.1);
        text-align: center;
    }
    .result-title {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 15px;
    }
    .result-title.green { color: #16A34A; }
    .result-title.red { color: #DC2626; }
    
    .result-metric {
        font-size: 16px;
        color: #475569;
        margin: 8px 0;
        font-weight: 500;
    }
    .result-value {
        font-weight: 700;
        color: #1E293B;
    }

    /* Findings Cards */
    .finding-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #DC2626;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        font-weight: 500;
        color: #1E293B;
    }
    .finding-card.safe {
        border-left-color: #16A34A;
    }

    /* Highlights */
    .highlight {
        background-color: #FEE2E2;
        color: #DC2626;
        padding: 2px 6px;
        border-radius: 6px;
        font-weight: 700;
    }
    
    /* Document Display Box */
    .doc-box {
        background-color: #FFFFFF;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 2px 0 rgba(0,0,0,0.05);
        color: #334155;
        line-height: 1.6;
        white-space: pre-wrap;
    }

    /* Footer */
    .footer {
        text-align: center;
        font-size: 13px;
        color: #94A3B8;
        margin-top: 60px;
        padding-top: 20px;
        border-top: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# Examples
EXAMPLES = {
    "legit_amazon": "From: orders@amazon.com\nSubject: Your Amazon.com order of 'Bluetooth Headphones'\n\nHello,\nYour order has shipped. You can track your package on Amazon.com.\nThank you for shopping with us!",
    "legit_bank": "From: alerts@chase.com\nSubject: Your Monthly Bank Statement is Ready\n\nDear Customer,\nYour monthly statement for account ending in 1234 is now available online. Log in to your Chase app to view it.",
    "phish_amazon": "From: security-alert@amzon-support.net\nSubject: URGENT: Your Amazon account has been locked\n\nDear Customer,\nWe detected unusual activity on your Amazon account. Your account has been temporarily suspended.\nClick here to verify your identity and restore access immediately: http://amzon-support.net/login\nIf you do not verify within 24 hours, your account will be permanently deleted.",
    "phish_hr": "From: hr@company-benefits-update.com\nSubject: URGENT: Salary Increment and Bonus Update\n\nDear Employee,\nPlease review the attached document regarding your upcoming salary increment and bonus for this quarter.\nClick here to securely view the document.\nPassword to open: 1234"
}

if 'email_input' not in st.session_state:
    st.session_state['email_input'] = ""

def set_example(key):
    st.session_state['email_input'] = EXAMPLES[key]

@st.cache_resource
def load_detector():
    return PhishingDetector()

def render_confidence_bar(prob: float, is_phishing: bool):
    percentage = int(prob * 100)
    color = "#DC2626" if is_phishing else "#16A34A"
    bg_color = "#FEE2E2" if is_phishing else "#F0FDF4"
    
    html = f"""
    <div style="margin-top: 20px;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
            <span style="font-weight: 600; font-size: 14px; color: #475569;">Confidence Score</span>
            <span style="font-weight: 700; font-size: 14px; color: {color};">{percentage}%</span>
        </div>
        <div style="background-color: #E2E8F0; border-radius: 999px; height: 12px; width: 100%; overflow: hidden;">
            <div style="background-color: {color}; height: 12px; border-radius: 999px; width: {percentage}%; transition: width 0.5s ease-in-out;"></div>
        </div>
    </div>
    """
    return html

def main():
    # Hero Section
    st.markdown("<h1 style='text-align: center; color: #0F172A; font-weight: 800; margin-bottom: 0;'>🛡 AI-Driven Phishing Email Detection</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #64748B; font-size: 18px; margin-top: 10px; margin-bottom: 40px;'>Detect phishing emails using Machine Learning, NLP and Metadata Analysis.</p>", unsafe_allow_html=True)
    
    # Stat Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown("<div class='stat-card'><div class='stat-value'>98.35%</div><div class='stat-title'>Accuracy</div></div>", unsafe_allow_html=True)
    with c2: st.markdown("<div class='stat-card'><div class='stat-value'>82,000+</div><div class='stat-title'>Emails Trained</div></div>", unsafe_allow_html=True)
    with c3: st.markdown("<div class='stat-card'><div class='stat-value'>Random Forest</div><div class='stat-title'>Best Model</div></div>", unsafe_allow_html=True)
    with c4: st.markdown("<div class='stat-card'><div class='stat-value'><0.3 sec</div><div class='stat-title'>Detection Speed</div></div>", unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("<h3 style='color: #0F172A;'>Project Information</h3>", unsafe_allow_html=True)
        st.markdown("""
        **Model:** Random Forest  
        **Accuracy:** 98.35%  
        **Dataset:** 82K Emails
        """)
        
        st.markdown("<hr style='border-color: #E2E8F0;'>", unsafe_allow_html=True)
        
        st.markdown("<h3 style='color: #0F172A;'>Technology</h3>", unsafe_allow_html=True)
        st.markdown("""
        - Python
        - Scikit-learn
        - TF-IDF
        - NLP
        - Streamlit
        - Metadata Analysis
        """)

    detector = load_detector()
    if getattr(detector, 'model', None) is None:
        st.error("Model not found! Please run `python train.py` first to train and save the model.")
        return

    # Input Section
    st.markdown("<h3 style='color: #1E293B; margin-top: 20px;'>Paste your email below</h3>", unsafe_allow_html=True)
    
    email_input = st.text_area("Email Content", value=st.session_state['email_input'], height=220, label_visibility="collapsed")
    
    st.markdown("<p style='font-size: 12px; color: #64748B; margin-top: 15px; margin-bottom: 10px; font-weight: 700; letter-spacing: 0.5px;'>OR TRY AN EXAMPLE</p>", unsafe_allow_html=True)
    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)
    with btn_col1:
        if st.button("🟢 Legitimate Amazon Email"): set_example("legit_amazon"); st.rerun()
    with btn_col2:
        if st.button("🟢 Bank Statement"): set_example("legit_bank"); st.rerun()
    with btn_col3:
        if st.button("🔴 Amazon Phishing"): set_example("phish_amazon"); st.rerun()
    with btn_col4:
        if st.button("🔴 HR Salary Scam"): set_example("phish_hr"); st.rerun()

    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)
    
    # Analyze Button
    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        analyze_clicked = st.button("🔍 Analyze Email", type="primary")

    # Results Section
    if analyze_clicked:
        if not email_input.strip():
            st.warning("Please enter some text to analyze.")
            return
            
        with st.spinner("Analyzing email features..."):
            start_time = time.time()
            result = detector.predict(email_input)
            end_time = time.time()
            processing_time = end_time - start_time
            
            if "error" in result:
                st.error(result["error"])
                return
                
            prediction = result['prediction']
            prob = result['probability'] if result['probability'] is not None else (0.99 if prediction else 0.01)
            # If legitimate, probability of being phishing is low. We want confidence of the predicted class.
            confidence = prob if prediction else (1 - prob)
            
            metadata = result['metadata']
            
            st.markdown("<hr style='border-color: #E2E8F0; margin: 40px 0;'>", unsafe_allow_html=True)
            
            res_col1, res_col2 = st.columns([1, 1.8])
            
            with res_col1:
                if prediction:
                    st.markdown(f"""
                    <div class="result-card-red">
                        <div class="result-title red">⚠ PHISHING DETECTED</div>
                        <div class="result-metric">Risk Level <br><span class="result-value" style="color:#DC2626; font-size: 20px;">HIGH</span></div>
                        <div class="result-metric" style="margin-top: 15px;">Detection Time <br><span class="result-value">{processing_time:.2f} sec</span></div>
                        {render_confidence_bar(confidence, True)}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card-green">
                        <div class="result-title green">✅ LEGITIMATE EMAIL</div>
                        <div class="result-metric">Risk Level <br><span class="result-value" style="color:#16A34A; font-size: 20px;">LOW</span></div>
                        <div class="result-metric" style="margin-top: 15px;">Detection Time <br><span class="result-value">{processing_time:.2f} sec</span></div>
                        {render_confidence_bar(confidence, False)}
                    </div>
                    """, unsafe_allow_html=True)
                    
                st.markdown("<h3 style='color: #1E293B; margin-top: 30px; font-size: 18px;'>Key Findings</h3>", unsafe_allow_html=True)
                
                findings = []
                if metadata.get('url_count', 0) > 3:
                    findings.append(f"⚠ High number of URLs ({metadata['url_count']})")
                if metadata.get('suspicious_domains_count', 0) > 0:
                    findings.append(f"⚠ Suspicious or Fake Domain")
                if metadata.get('has_ip_url', 0) > 0:
                    findings.append("⚠ IP-based URL Detected")
                if metadata.get('suspicious_keywords_count', 0) > 0:
                    findings.append("⚠ Suspicious Keywords & Urgent Language")
                if metadata.get('uppercase_ratio', 0) > 0.3:
                    findings.append("⚠ Unusually high uppercase usage")
                
                if findings:
                    for f in findings:
                        st.markdown(f"<div class='finding-card'>{f}</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='finding-card safe'>✅ No suspicious patterns detected</div>", unsafe_allow_html=True)

            with res_col2:
                st.markdown("<h3 style='color: #1E293B; font-size: 18px; margin-bottom: 15px;'>Highlighted Content</h3>", unsafe_allow_html=True)
                highlighted = highlight_keywords(email_input)
                st.markdown(f"<div class='doc-box'>{highlighted}</div>", unsafe_allow_html=True)
                
                st.markdown("<h3 style='color: #1E293B; font-size: 18px; margin-top: 30px; margin-bottom: 15px;'>Metadata Analysis</h3>", unsafe_allow_html=True)
                
                m1, m2, m3, m4 = st.columns(4)
                with m1: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{metadata.get('word_count',0)}</div><div class='stat-title' style='font-size:11px;'>Words</div></div>", unsafe_allow_html=True)
                with m2: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{metadata.get('url_count',0)}</div><div class='stat-title' style='font-size:11px;'>URLs</div></div>", unsafe_allow_html=True)
                with m3: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{metadata.get('email_addresses_count',0)}</div><div class='stat-title' style='font-size:11px;'>Emails</div></div>", unsafe_allow_html=True)
                with m4: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{int(metadata.get('uppercase_ratio',0)*100)}%</div><div class='stat-title' style='font-size:11px;'>Uppercase</div></div>", unsafe_allow_html=True)
                
                m5, m6, m7, m8 = st.columns(4)
                with m5: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{metadata.get('special_char_count',0)}</div><div class='stat-title' style='font-size:11px;'>Special Chars</div></div>", unsafe_allow_html=True)
                with m6: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{metadata.get('suspicious_keywords_count',0)}</div><div class='stat-title' style='font-size:11px;'>Keywords</div></div>", unsafe_allow_html=True)
                with m7: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{int(metadata.get('digit_ratio',0)*100)}%</div><div class='stat-title' style='font-size:11px;'>Digit Ratio</div></div>", unsafe_allow_html=True)
                with m8: st.markdown(f"<div class='stat-card' style='padding:15px;'><div class='stat-value' style='font-size:20px;'>{metadata.get('suspicious_domains_count',0)}</div><div class='stat-title' style='font-size:11px;'>Fake Domain</div></div>", unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class="footer">
        <b>AI-Driven Phishing Email Detection</b><br>
        Built using Python, Scikit-learn, Streamlit and Natural Language Processing
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
