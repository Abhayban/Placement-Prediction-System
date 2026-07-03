import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import requests
from pypdf import PdfReader

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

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
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📊 Stacking Ensemble Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Placement Package Category Prediction</div>', unsafe_allow_html=True)

# ---------------- HELPERS ----------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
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

@st.cache_data
def load_data():
    df = pd.read_csv("student_placement.csv")
    return df

df = load_data()

def convert_package_to_class(x):
    if x < 6:
        return "Very Low (0 - 6)"
    elif x < 12:
        return "Low (6 - 12)"
    elif x < 18:
        return "Moderate (12 - 18)"
    elif x < 24:
        return "High (18 - 24)"
    else:
        return "Very High (24+)"

df["Placement_Class"] = df["Package"].apply(convert_package_to_class)

label_encoder = LabelEncoder()
df["Placement_Label"] = label_encoder.fit_transform(df["Placement_Class"])

feature_columns = [col for col in df.columns if col not in ["filename", "Package", "Placement_Class", "Placement_Label"]]
X = df[feature_columns]
y = df["Placement_Label"]

# ---------------- TRAINING SECTION ----------------
st.header("⚙️ Model Configuration")

test_size = st.slider("Test Split %", 10, 50, 20)
cv_val = st.selectbox("Cross Validation Folds", [3, 5, 10])
passthrough = st.selectbox("Passthrough", [True, False])

stack_option = st.selectbox("Base Estimators", [
    "RF + XGB",
    "RF + SVC",
    "RF + XGB + MLP"
])

final_estimator_option = st.selectbox("Final Estimator", [
    "LogisticRegression",
    "RandomForestClassifier",
    "XGBClassifier"
])

if st.button("🚀 Train Stacking Model", use_container_width=True):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size/100, random_state=42, stratify=y
    )

    estimators = []

    if stack_option == "RF + XGB":
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
            ('xgb', XGBClassifier(n_estimators=200, eval_metric='mlogloss', random_state=42))
        ]

    elif stack_option == "RF + SVC":
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
            ('svc', SVC(probability=True, random_state=42))
        ]

    elif stack_option == "RF + XGB + MLP":
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
            ('xgb', XGBClassifier(n_estimators=200, eval_metric='mlogloss', random_state=42)),
            ('mlp', MLPClassifier(max_iter=500, random_state=42))
        ]

    if final_estimator_option == "LogisticRegression":
        final_estimator = LogisticRegression(max_iter=500)

    elif final_estimator_option == "RandomForestClassifier":
        final_estimator = RandomForestClassifier(n_estimators=100, random_state=42)

    else:
        final_estimator = XGBClassifier(n_estimators=100, eval_metric='mlogloss', random_state=42)

    model = StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=cv_val,
        passthrough=passthrough
    )

    model.fit(X_train, y_train)

    st.session_state['model'] = model
    st.session_state['trained'] = True
    st.session_state['features'] = feature_columns

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    precision = precision_score(y_test, y_test_pred, average='weighted')
    recall = recall_score(y_test, y_test_pred, average='weighted')
    f1 = f1_score(y_test, y_test_pred, average='weighted')

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<h3 style='color:#8B0000;'>📊 Accuracy Measures</h3>", unsafe_allow_html=True)
        st.write(f"Training Accuracy Score: {train_acc:.4f}")
        st.write(f"Testing Accuracy Score: {test_acc:.4f}")
        st.write(f"Testing Precision Score: {precision:.4f}")
        st.write(f"Testing Recall Score: {recall:.4f}")
        st.write(f"Testing F1 Score: {f1:.4f}")

    with c2:
        st.markdown("<h3 style='color:#8B0000;'>📌 Confusion Matrix</h3>", unsafe_allow_html=True)
        cm = confusion_matrix(y_test, y_test_pred)
        class_names = label_encoder.classes_
        st.dataframe(pd.DataFrame(cm, index=class_names, columns=class_names), use_container_width=True)

    st.markdown("<h3 style='color:#8B0000;'>📑 Classification Report</h3>", unsafe_allow_html=True)
    report = classification_report(y_test, y_test_pred, target_names=label_encoder.classes_, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

    st.markdown("<h3 style='color:#8B0000;'>📌 Ensemble Details</h3>", unsafe_allow_html=True)
    st.write(f"Base Models Used: {stack_option}")
    st.write(f"Meta Learner Used: {final_estimator_option}")
    st.write(f"Cross Validation Folds: {cv_val}")

# ---------------- PREDICTION SECTION ----------------
st.divider()
st.markdown("""
<h2 style='color:#8B0000;'>
🎯 Predict Your Placement Category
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
                    ordered_input = [float(extracted_values.get(col, 0)) for col in feature_columns]
                    input_arr = np.array(ordered_input).reshape(1, -1)

                    pred_num = st.session_state['model'].predict(input_arr)[0]
                    probability = st.session_state['model'].predict_proba(input_arr)[0]
                    prediction = label_encoder.inverse_transform([pred_num])[0]

                    st.success(f"### Predicted Placement Category: {prediction}")

                    prob_df = pd.DataFrame({
                        "Category": label_encoder.classes_,
                        "Probability": probability
                    })
                    st.dataframe(prob_df, use_container_width=True)

    with tab2:
        with st.form("manual_form"):
            st.write("Enter scores (0-10):")
            input_data = {}
            cols = st.columns(3)

            for i, col in enumerate(feature_columns):
                input_data[col] = cols[i % 3].number_input(col, 0.0, 10.0, 7.0, step=0.1)

            submit = st.form_submit_button("Predict Placement Category")

            if submit:
                input_df = pd.DataFrame([input_data])

                pred_num = st.session_state['model'].predict(input_df)[0]
                probability = st.session_state['model'].predict_proba(input_df)[0]
                prediction = label_encoder.inverse_transform([pred_num])[0]

                st.success(f"### Predicted Placement Category: {prediction}")

                prob_df = pd.DataFrame({
                    "Category": label_encoder.classes_,
                    "Probability": probability
                })
                st.dataframe(prob_df, use_container_width=True)