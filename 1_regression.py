import streamlit as st

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Regression Methods",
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
st.markdown('<div class="main-title">📈 Regression Supervised Learning Methods</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Select Any Regression Model For Placement Package Prediction</div>', unsafe_allow_html=True)

# ---------------- Buttons ----------------
methods = [
    "1. Linear / Polynomial Regression",
    "2. Ridge Regression",
    "3. Lasso Regression",
    "4. KNeighbors Regressor",
    "5. Decision Tree Regressor",
    "6. Random Forest Regressor",
    "7. AdaBoost Regressor",
    "8. Gradient Boosting Regressor",
    "9. XGBoost Regressor",
    "10. MLP Regressor",
    "11. Stacking Regressor"
]

col1, col2, col3 = st.columns([1, 3, 1])

map_page = {
    "1. Linear / Polynomial Regression": "pages/linear_polynomial_regression.py",
    "2. Ridge Regression": "pages/ridge_regression.py",
    "3. Lasso Regression": "pages/lasso_regression.py",
    "4. KNeighbors Regressor": "pages/knn_regression.py",
    "5. Decision Tree Regressor": "pages/decision_tree_regression.py",
    "6. Random Forest Regressor": "pages/random_forest_regression.py",
    "7. AdaBoost Regressor": "pages/adaboost_regression.py",
    "8. Gradient Boosting Regressor": "pages/gradient_boosting_regression.py",
    "9. XGBoost Regressor": "pages/xgboost_regression.py",
    "10. MLP Regressor": "pages/mlp_regression.py",
    "11. Stacking Regressor": "pages/stacking_regression.py"
}

with col2:
    for method in methods:
        if st.button(method, use_container_width=True):
            st.switch_page(map_page[method])

# ---------------- Footer ----------------
st.markdown('<div class="footer">Regression Model Selection</div>', unsafe_allow_html=True)