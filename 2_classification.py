import streamlit as st

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Classification Methods",
    layout="wide"
)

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

# ---------------- Custom CSS ----------------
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

# ---------------- Heading ----------------
st.markdown('<div class="main-title">📈 Classification Supervised Learning Methods</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Select Any Classification Model For Placement Class Prediction</div>', unsafe_allow_html=True)

# ---------------- Buttons ----------------
methods = [
    "1. Logistic Regression",
    "2. K Nearest Neighbors (KNN) Classifier",
    "3. Decision Tree Classifier",
    "4. Random Forest Classifier",
    "5. AdaBoost Classifier",
    "6. Gradient Boosting Classifier",
    "7. XGBoost Classifier",
    "8. Support Vector Classifier (SVC)",
    "9. Gaussian Naive Bayes",
    "10. Multilayer Perceptron (MLP) Classifier",
    "11. Stacking Classifier"
]

col1, col2, col3 = st.columns([1, 3, 1])

map_page = {
    "1. Logistic Regression": "pages/logistic_regression.py",
    "2. K Nearest Neighbors (KNN) Classifier": "pages/knn_classifier.py",
    "3. Decision Tree Classifier": "pages/decision_tree_classifier.py",
    "4. Random Forest Classifier": "pages/random_forest_classifier.py",
    "5. AdaBoost Classifier": "pages/adaboost_classifier.py",
    "6. Gradient Boosting Classifier": "pages/gradient_boosting_classifier.py",
    "7. XGBoost Classifier": "pages/xgboost_classifier.py",
    "8. Support Vector Classifier (SVC)": "pages/svc.py",
    "9. Gaussian Naive Bayes": "pages/gaussian_naive_bayes.py",
    "10. Multilayer Perceptron (MLP) Classifier": "pages/mlp_classifier.py",
    "11. Stacking Classifier": "pages/stacking_classifier.py"
}

with col2:
    for method in methods:
        if st.button(method, use_container_width=True):
            st.switch_page(map_page[method])

# ---------------- Footer ----------------
st.markdown('<div class="footer">Classification Model Selection</div>', unsafe_allow_html=True)