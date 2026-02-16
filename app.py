import streamlit as st
import pandas as pd
from utils import load_data, preprocess_data
from eda import show_eda_page
from model import show_model_page

# Set page configuration
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Premium Custom CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown label,
    section[data-testid="stSidebar"] .stRadio label {
        color: #e0e0e0 !important;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 16px 20px;
        color: white !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    div[data-testid="stMetric"] label {
        color: rgba(255,255,255,0.85) !important;
        font-weight: 500;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: white !important;
        font-weight: 700;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 24px;
        font-weight: 600;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 28px;
        font-weight: 600;
        font-size: 15px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.45);
    }

    /* DataFrame styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 600;
        font-size: 16px;
    }

    /* Hero section */
    .hero-container {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-radius: 20px;
        padding: 60px 40px;
        text-align: center;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.15);
    }
    .hero-container h1 {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 10px;
        background: linear-gradient(to right, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-container p {
        font-size: 1.15rem;
        color: rgba(255,255,255,0.75);
        max-width: 700px;
        margin: 0 auto;
        line-height: 1.8;
    }

    /* Feature cards */
    .feature-card {
        background: white;
        border-radius: 16px;
        padding: 30px 24px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.06);
        transition: all 0.3s ease;
        border: 1px solid #f0f0f0;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.15);
    }
    .feature-card .icon {
        font-size: 2.5rem;
        margin-bottom: 12px;
    }
    .feature-card h3 {
        font-weight: 600;
        color: #302b63;
        margin-bottom: 8px;
    }
    .feature-card p {
        font-size: 0.92rem;
        color: #666;
        line-height: 1.6;
    }

    /* Info box */
    .info-box {
        background: linear-gradient(135deg, #e8eaf6 0%, #f3e5f5 100%);
        border-left: 5px solid #764ba2;
        border-radius: 10px;
        padding: 20px;
        margin: 20px 0;
    }
    .info-box h4 { color: #302b63; margin-bottom: 6px; }
    .info-box p { color: #555; font-size: 0.95rem; }

    /* Footer */
    .footer {
        text-align: center;
        color: #999;
        font-size: 0.83rem;
        padding: 30px 0 10px 0;
        border-top: 1px solid #eee;
        margin-top: 60px;
    }
</style>
""", unsafe_allow_html=True)


def show_home(df):
    """Renders the premium Home page."""

    # Hero section
    st.markdown("""
    <div class="hero-container">
        <h1>🏦 Loan Default Prediction</h1>
        <p>
            An interactive analytics platform for exploring loan data,
            uncovering risk patterns, and predicting defaults with machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="icon">📊</div>
            <h3>Exploratory Analysis</h3>
            <p>Dive deep into the dataset with interactive histograms, box plots,
            scatter plots, correlation heatmaps and more.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="icon">🤖</div>
            <h3>ML Modeling</h3>
            <p>Train a Random Forest classifier, evaluate with confusion matrix,
            ROC curve, and see feature importances.</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="icon">🔮</div>
            <h3>Risk Prediction</h3>
            <p>Enter applicant details and get an instant default-risk
            prediction with probability scores.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick dataset stats
    st.markdown("""
    <div class="info-box">
        <h4>📋 About the Dataset</h4>
        <p>This dataset contains loan applicant information including demographics,
        financial metrics, employment details, and loan characteristics.
        The target variable <b>Default</b> indicates whether the borrower defaulted (1) or not (0).</p>
    </div>
    """, unsafe_allow_html=True)

    # Quick stats row
    total = len(df)
    defaults = df['Default'].sum()
    cols = df.shape[1]
    st.markdown("### 📈 Dataset Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{total:,}")
    c2.metric("Features", f"{cols}")
    c3.metric("Default Cases", f"{defaults:,}")
    c4.metric("Default Rate", f"{defaults/total*100:.1f}%")

    # Footer
    st.markdown("""
    <div class="footer">
        Built with ❤️ using Streamlit &bull; Loan Default Prediction App &bull; 2026
    </div>
    """, unsafe_allow_html=True)


def main():
    # Sidebar
    st.sidebar.markdown("## 🏦 Navigation")
    page = st.sidebar.radio(
        "Choose a page",
        ["🏠 Home", "📊 Exploratory Analysis", "🤖 ML Modeling"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<p style='text-align:center;color:#aaa;font-size:0.8rem;'>"
        "Loan Default Prediction<br>v1.0</p>",
        unsafe_allow_html=True,
    )

    data_path = "Loan_default.csv"

    # Load data
    df = load_data(data_path)

    if df is not None:
        df = preprocess_data(df)

        if page == "🏠 Home":
            show_home(df)
        elif page == "📊 Exploratory Analysis":
            show_eda_page(df)
        elif page == "🤖 ML Modeling":
            show_model_page(df)
    else:
        st.error("Could not load data. Make sure `Loan_default.csv` is in the same directory as the app.")


if __name__ == "__main__":
    main()
