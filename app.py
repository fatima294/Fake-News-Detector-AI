import nltk
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from groq import Groq

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

# Page config
st.set_page_config(
    page_title="Fake News Detector AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }

    /* Title styling */
    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #f093fb, #f5576c, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
        margin-bottom: 0.5rem;
    }

    .subtitle {
        text-align: center;
        color: #a0aec0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Cards */
    .stat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        backdrop-filter: blur(10px);
    }

    /* Result boxes */
    .fake-result {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(255,65,108,0.4);
    }

    .real-result {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(17,153,142,0.4);
    }

    .ai-box {
        background: rgba(79, 172, 254, 0.1);
        border: 1px solid rgba(79, 172, 254, 0.3);
        border-radius: 16px;
        padding: 1.5rem;
        color: #e2e8f0;
        margin: 1rem 0;
        font-size: 1rem;
        line-height: 1.7;
    }

    /* Text area */
    .stTextArea textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 12px !important;
        color: Black !important;
        font-size: 1rem !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #f093fb, #f5576c) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(240,147,251,0.4) !important;
    }

    /* Sidebar */
    .css-1d391kg {
        background: rgba(15, 12, 41, 0.9) !important;
    }

    /* Section headers */
    .section-header {
        color: #f093fb;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 0.5rem 0;
        border-bottom: 2px solid rgba(240,147,251,0.3);
        padding-bottom: 0.5rem;
    }

    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Download stopwords
nltk.download('stopwords', quiet=True)

# Load and process data
@st.cache_data
def load_and_process_data(sample_size=5000):
    dataframe_fake = pd.read_csv("Fake.csv")
    dataframe_true = pd.read_csv("True.csv")
    dataframe_fake['label'] = 1
    dataframe_true['label'] = 0
    news_dataframe = pd.concat([
        dataframe_fake.sample(sample_size),
        dataframe_true.sample(sample_size)
    ], axis=0).reset_index(drop=True)
    return news_dataframe

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stem_content(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower().split()
    stemmed_content = [ps.stem(word) for word in stemmed_content if word not in stop_words]
    return ' '.join(stemmed_content)

@st.cache_data
def vectorize_data(news_dataframe):
    news_dataframe['content'] = news_dataframe['text'].apply(stem_content)
    vectorizer = TfidfVectorizer(max_features=500)
    X = vectorizer.fit_transform(news_dataframe['content'])
    y = news_dataframe['label'].values
    return X, y, vectorizer

@st.cache_data
def train_model(_X, y):
    X_train, X_test, y_train, y_test = train_test_split(_X, y, test_size=0.2, stratify=y, random_state=2)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    return model, accuracy

def get_ai_explanation(news_text, result):
    try:
        if result == "Fake":
            prompt = f"This news article was detected as FAKE. In 2-3 simple sentences, explain why it might be fake or misleading: {news_text[:500]}"
        else:
            prompt = f"This news article was detected as REAL. In 2-3 simple sentences, explain why it appears credible: {news_text[:500]}"
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"AI explanation unavailable: {str(e)}"

# Load data
news_dataframe = load_and_process_data()
X, y, vectorizer = vectorize_data(news_dataframe)
model, accuracy = train_model(X, y)

# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("## 🔍 Fake News Detector")
    st.markdown("---")

    st.markdown("### 📊 Model Stats")
    st.metric("Accuracy", f"{accuracy:.2%}", delta="Logistic Regression")
    st.metric("Dataset Size", "2,000 articles")
    st.metric("AI Model", "LLaMA 3.3 70B")

    st.markdown("---")
    st.markdown("### 👩‍💻 About")
    st.markdown("""
    **Developer:** Fatima Iqbal  
    **University:** Punjab Tianjin University of Technology  
    **Year:** 2026  
    
    **Tech Stack:**
    - 🐍 Python & Streamlit
    - 🧠 NLP + Logistic Regression  
    - 🤖 Groq LLaMA 3.3 AI
    - 📊 Plotly Charts
    
    **Data:** Kaggle Fake & Real News Dataset
    """)

    st.markdown("---")
    if st.button("🔄 Reload Model"):
        st.cache_data.clear()
        st.rerun()

# ===== MAIN PAGE =====
st.markdown('<div class="main-title">🔍 Fake News Detector AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by Machine Learning + Groq LLaMA 3 • Detect misinformation instantly</div>', unsafe_allow_html=True)

# Stats row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<div class="stat-card"><h2 style="color:#f093fb">94%+</h2><p style="color:#a0aec0">Accuracy</p></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="stat-card"><h2 style="color:#4facfe">10,000</h2><p style="color:#a0aec0">Articles Trained</p></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="stat-card"><h2 style="color:#38ef7d">NLP</h2><p style="color:#a0aec0">Technology</p></div>', unsafe_allow_html=True)
with col4:
    st.markdown('<div class="stat-card"><h2 style="color:#f5576c">AI</h2><p style="color:#a0aec0">Explanation</p></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Input section
st.markdown('<div class="section-header">📝 Enter News Article</div>', unsafe_allow_html=True)
input_text = st.text_area("", height=200, placeholder="Paste any news article here and click Analyze...")

uploaded_file = st.file_uploader("Or upload a .txt file", type=["txt"])
if uploaded_file is not None:
    input_text = uploaded_file.read().decode("utf-8")

col_btn1, col_btn2 = st.columns([3, 1])
with col_btn1:
    analyze_btn = st.button("🔍 Analyze News")
with col_btn2:
    clear_btn = st.button("🗑️ Clear")

if clear_btn:
    st.rerun()

# ===== RESULTS =====
if analyze_btn:
    if input_text.strip():
        with st.spinner('🔄 Analyzing article...'):
            input_data = vectorizer.transform([input_text])
            pred = model.predict(input_data)[0]
            confidence = model.predict_proba(input_data)[0][pred]
            prob_fake = model.predict_proba(input_data)[0][1]
            prob_real = model.predict_proba(input_data)[0][0]
            result_label = 'Fake' if pred == 1 else 'Real'

        st.markdown('<div class="section-header">📊 Analysis Results</div>', unsafe_allow_html=True)

        # Result display
        if result_label == 'Fake':
            st.markdown(f'<div class="fake-result">🚨 FAKE NEWS DETECTED!</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="real-result">✅ NEWS APPEARS REAL!</div>', unsafe_allow_html=True)

        # Charts row
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            # Confidence Gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence * 100,
                title={'text': "Confidence Score", 'font': {'color': 'white', 'size': 16}},
                number={'suffix': "%", 'font': {'color': 'white', 'size': 36}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': "white"},
                    'bar': {'color': "#f5576c" if result_label == "Fake" else "#38ef7d"},
                    'bgcolor': "rgba(0,0,0,0)",
                    'bordercolor': "rgba(255,255,255,0.1)",
                    'steps': [
                        {'range': [0, 50], 'color': 'rgba(255,255,255,0.05)'},
                        {'range': [50, 75], 'color': 'rgba(255,255,255,0.1)'},
                        {'range': [75, 100], 'color': 'rgba(255,255,255,0.15)'}
                    ],
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': 'white'},
                height=280,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_chart2:
            # Pie chart
            fig_pie = go.Figure(go.Pie(
                labels=['Fake', 'Real'],
                values=[prob_fake * 100, prob_real * 100],
                hole=0.5,
                marker=dict(
                    colors=['#f5576c', '#38ef7d'],
                    line=dict(color='rgba(0,0,0,0)', width=0)
                ),
                textfont=dict(color='white', size=14),
                hovertemplate="<b>%{label}</b><br>Probability: %{value:.1f}%<extra></extra>"
            ))
            fig_pie.update_layout(
                title={'text': 'Fake vs Real Probability', 'font': {'color': 'white', 'size': 16}},
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': 'white'},
                legend=dict(font=dict(color='white')),
                height=280,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Key features bar chart
        st.markdown('<div class="section-header">🔑 Key Influencing Words</div>', unsafe_allow_html=True)
        feature_names = vectorizer.get_feature_names_out()
        coefficients = model.coef_[0]
        sorted_indices = coefficients.argsort()
        if pred == 1:
            top_indices = sorted_indices[:10]
        else:
            top_indices = sorted_indices[-10:]
        top_features = [feature_names[i] for i in top_indices]
        top_scores = [abs(coefficients[i]) for i in top_indices]

        fig_bar = px.bar(
            x=top_scores,
            y=top_features,
            orientation='h',
            color=top_scores,
            color_continuous_scale=['#4facfe', '#f093fb', '#f5576c'],
            labels={'x': 'Importance Score', 'y': 'Word'}
        )
        fig_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'},
            coloraxis_showscale=False,
            height=320,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(gridcolor='rgba(255,255,255,0.1)', color='white'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.1)', color='white')
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # AI Explanation
        st.markdown('<div class="section-header">🤖 AI Explanation (Groq LLaMA 3)</div>', unsafe_allow_html=True)
        with st.spinner('🤖 Getting AI explanation...'):
            explanation = get_ai_explanation(input_text, result_label)
        st.markdown(f'<div class="ai-box">💡 {explanation}</div>', unsafe_allow_html=True)

    else:
        st.error("⚠️ Please enter some news text to analyze!")
