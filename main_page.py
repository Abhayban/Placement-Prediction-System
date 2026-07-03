import streamlit as st

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Placement Prediction System",
    layout="centered"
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

# ---------------- Main Heading ----------------
st.markdown(
    '<div class="main-title">Placement Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">By Abhay Bansal & Ankit Singh</div>',
    unsafe_allow_html=True
)

# ---------------- Space ----------------
st.write("")
st.write("")
st.write("")

# ---------------- Buttons ----------------
col1, col2, col3 = st.columns([1,2,1])

with col2:
    if st.button("Regression", use_container_width=True):
        st.switch_page("pages/1_regression.py")

    st.write("")

    if st.button("Classification", use_container_width=True):
        st.switch_page("pages/2_classification.py")

st.markdown('<div class="footer">Placement Prediction using Machine Learning</div>', unsafe_allow_html=True)