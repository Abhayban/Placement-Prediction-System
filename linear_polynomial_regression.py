import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import requests
from pypdf import PdfReader
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Placement Predictor Pro", layout="wide")

st.markdown("""
<style>
section[data-testid="stSidebarNav"] {display:none !important;}
button[kind="header"] {display:none !important;}
section[data-testid="stSidebar"] {
    min-width:0px !important;
    max-width:0px !important;
}
[data-testid="collapsedControl"] {display:none !important;}
</style>
""", unsafe_allow_html=True)

# ---------------- CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #fbc2eb, #a6c1ee);
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: darkred;
    margin-top: 20px;
    text-shadow: 2px 2px 5px white;
}

.sub-title {
    text-align: center;
    font-size: 24px;
    color: #333333;
    margin-bottom: 50px;
}

div.stButton > button:first-child {
    background-color: #6a11cb;
    color: white;
    font-size: 20px;
    font-weight: bold;
    height: 65px;
    width: 100%;
    border-radius: 15px;
    border: none;
    box-shadow: 0px 6px 12px rgba(0,0,0,0.3);
    margin-bottom: 15px;
    transition: 0.3s;
}

div.stButton > button:hover {
    background-color: #2575fc;
    color: yellow;
    transform: scale(1.02);
}

.footer {
    text-align: center;
    margin-top: 60px;
    font-size: 18px;
    color: black;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📈 Linear / Polynomial Regression</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Placement Package Prediction Using Supervised Learning</div>', unsafe_allow_html=True)

# ---------------- HELPERS ----------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content: text += content
    return text

def ats_extractor_ollama(resume_text):
    prompt = f"""
    Analyze the resume and return ONLY a JSON object. 
    Keys: "CGPA", "Data Structures and Algorithms", "Operating Systems", "Database Management Systems", "Computer Networks", "Object Oriented Programming", "C++", "Java", "Python", "JavaScript", "SQL", "Machine Learning", "Deep Learning", "Web Development", "Android Development", "Cloud Computing", "Cybersecurity", "Experience", "Communication Skills", "Extracurricular Activities".
    Values: 0-10 integers. CGPA is 0-10 float.
    SCORING GUIDELINES:

    1. Core CS Subjects:
    - If mentioned once → integer value of cgpa
    - Use grades, coursework, certifications, or strong project relevance.
    - If no explicit or implicit evidence → 0

    2. Technical Skills:
    - 0 = Not mentioned
    - 2–4 = Basic mention
    - 5–7 = Used in projects/internships
    - 8–10 = Strong expertise, multiple projects, or achievements

    3. Experience (Internships / Work Experience):
    Evaluate based on:
    - Number of internships/jobs
    - Company quality (startup / reputed company / MNC)
    - Paid vs unpaid (paid preferred)
    - Role relevance (technical roles weighted higher)
    - Work description (real impact vs generic tasks)

    Scoring:
    - 0 = No experience
    - 2–3 = Basic/unpaid internship with little detail
    - 4–6 = 1–2 internships with moderate relevance
    - 7–8 = Good internships with strong technical contribution
    - 9–10 = Multiple high-quality internships / top companies / impactful work

    4. Communication Skills:
    - Based on roles (leadership, presentations, debates, etc.)
    - Clubs, public speaking, teamwork increase score

    5. Extracurricular Activities:
    - Based on participation in clubs, competitions, volunteering, sports, etc.
    
    Resume: {resume_text}
    """
    try:
        response = requests.post("http://localhost:11434/api/generate", 
                                 json={"model": "llama3", "prompt": prompt, "stream": False})
        raw_res = response.json().get("response", "")
        # Extract JSON using regex
        match = re.search(r'\{.*\}', raw_res, re.DOTALL)
        return json.loads(match.group()) if match else None
    except Exception as e:
        st.error(f"Ollama Error: {e}")
        return None

# ---------------- DATA LOADING ----------------
@st.cache_data
def load_data():
    # Attempt to load, otherwise create dummy for structure demonstration
    df = pd.read_csv("student_placement.csv")
    return df

df = load_data()
feature_columns = [col for col in df.columns if col not in ["filename", "Package"]]
X = df[feature_columns]
y = df["Package"]

# ---------------- TRAINING SECTION ----------------
st.header("⚙️ Model Configuration")
test_size = st.slider("Test Split %", 10, 50, 20)
degree = st.selectbox("Polynomial Degree", list(range(1, 7)))

if st.button("🚀 Train Model", use_container_width=True):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)
    
    if degree == 1:
        model = LinearRegression()
        model.fit(X_train, y_train)
        st.session_state['poly'] = None
    else:
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly.fit_transform(X_train)
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        st.session_state['poly'] = poly
    
    st.session_state['model'] = model
    st.session_state['trained'] = True
    st.session_state['features'] = feature_columns

    # Metrics
    y_train_pred = model.predict(poly.transform(X_train) if degree > 1 else X_train)
    y_test_pred = model.predict(poly.transform(X_test) if degree > 1 else X_test)
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <h3 style='color:#8B0000;'>
        📊 Training Metrics
        </h3>
        """, unsafe_allow_html=True)
        st.write(f"R²: {r2_score(y_train, y_train_pred):.4f}")
        st.write(f"MAE: {mean_absolute_error(y_train, y_train_pred):.4f}")
        st.write(f"MSE: {mean_squared_error(y_train, y_train_pred):.4f}")
        st.write(f"RMSE: {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}")

    with c2:
        st.markdown("""
        <h3 style='color:#8B0000;'>
        📊 Testing Metrics
        </h3>
        """, unsafe_allow_html=True)
        st.write(f"R²: {r2_score(y_test, y_test_pred):.4f}")
        st.write(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")
        st.write(f"MSE: {mean_squared_error(y_test, y_test_pred):.4f}")
        st.write(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")

    # Coefficients
    st.markdown("""
        <h3 style='color:#8B0000;'>
        📌 Feature Coefficients
        </h3>
        """, unsafe_allow_html=True)
    names = poly.get_feature_names_out(feature_columns) if degree > 1 else feature_columns
    coef_df = pd.DataFrame({"Feature": names, "Weight": model.coef_})
    st.dataframe(coef_df, use_container_width=True)
    st.write(f"Intercept Value: {model.intercept_:.4f}")

# ---------------- PREDICTION SECTION ----------------
st.divider()
st.markdown("""
<h2 style='color:#8B0000;'>
🎯 Predict Your Package
</h2>
""", unsafe_allow_html=True)

if 'trained' not in st.session_state:
    st.info("Please configure and train the model first!")
else:
    tab1, tab2 = st.tabs(["Resume Upload", "Manual Entry"])

    with tab1:
        uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")
        if uploaded_file and st.button("Extract & Predict"):
            with st.spinner("Ollama is analyzing your resume..."):
                text = extract_text_from_pdf(uploaded_file)
                extracted_values = ats_extractor_ollama(text)
                
                if extracted_values:
                    st.json(extracted_values)
                    # Prepare data for prediction (handle missing keys)
                    ordered_input = [float(extracted_values.get(col, 0)) for col in feature_columns]
                    input_arr = np.array(ordered_input).reshape(1, -1)
                    
                    if st.session_state['poly']:
                        input_arr = st.session_state['poly'].transform(input_arr)
                    
                    prediction = st.session_state['model'].predict(input_arr)[0]
                    st.success(f"### Predicted Package: {prediction:.2f} LPA")
                else:
                    st.error("Failed to parse resume. Ensure Ollama is running Llama3 locally.")
                    
    with tab2:
        with st.form("manual_form"):
            st.write("Enter scores (0-10):")
            input_data = {}
            cols = st.columns(3)
            for i, col in enumerate(feature_columns):
                input_data[col] = cols[i % 3].number_input(col, 0.0, 10.0, 7.0, step=0.1)
            
            submit = st.form_submit_button("Predict Package")
            if submit:
                input_df = pd.DataFrame([input_data])
                if st.session_state['poly']:
                    input_df = st.session_state['poly'].transform(input_df)
                prediction = st.session_state['model'].predict(input_df)[0]
                st.success(f"### Predicted Package: {prediction:.2f} LPA")

