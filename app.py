import streamlit as st
import pandas as pd
import joblib

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Bank Insight | Subscription Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================================================
# 2. CUSTOM STYLES
# ==================================================

st.html("""
<style>
.stApp {
    background-color: #F3F6FA !important;
    color: #243B53 !important;
    color-scheme: light;
}

/* Keep headings and ordinary text readable on the light background */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp p,
.stApp span,
.stApp label,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] {
    color: #243B53 !important;
}

/* Make all form field labels clearly visible */
.stApp [data-testid="stWidgetLabel"] *,
.stApp .stSelectbox label *,
.stApp .stNumberInput label *,
.stApp .stTextInput label *,
.stApp .stRadio label *,
.stApp .stCheckbox label * {
    color: #243B53 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* White input surfaces with dark readable values */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    color: #243B53 !important;
}

/* Keep placeholder text readable */
.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #829AB1 !important;
    opacity: 1 !important;
}

/* Maintain white text on the green prediction button */
.stApp .stFormSubmitButton button,
.stApp .stFormSubmitButton button *,
.stApp button[kind="primary"],
.stApp button[kind="primary"] * {
    color: #FFFFFF !important;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.header-container {
    background: linear-gradient(120deg, #102A43, #174A70);
    padding: 35px 40px;
    border-radius: 15px;
    margin-bottom: 30px;
}

.header-container h1 {
    color: #FFFFFF !important;
    font-size: 34px;
    font-weight: 700;
    margin: 0 0 10px 0;
}

.header-container p {
    color: #F1F7FC !important;
    font-size: 16px;
    margin: 5px 0;
}

.section-heading {
    color: #102A43;
    font-size: 21px;
    font-weight: 700;
    margin: 12px 0 20px 0;
}

[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 25px;
    border: 1px solid #DCE5EE;
    border-radius: 12px;
}

.stFormSubmitButton > button {
    background-color: #176B50;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    min-height: 48px;
    font-weight: 600;
    font-size: 16px;
}

.stFormSubmitButton > button:hover {
    background-color: #10533D;
    color: #FFFFFF;
    border: none;
}

.result-card {
    background-color: #FFFFFF;
    padding: 30px;
    border-radius: 15px;
    border: 1px solid #DCE5EE;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #627D98;
    font-size: 14px;
    font-weight: 600;
    text-transform: uppercase;
}

.result-score {
    color: #176B50;
    font-size: 44px;
    font-weight: 800;
    margin: 12px 0;
}

.footer {
    text-align: center;
    color: #829AB1;
    font-size: 13px;
    padding: 25px 0 10px 0;
}
</style>
""")

# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load("models/bank_subscription_model.joblib")


try:
    artifacts = load_model()
    model = artifacts["model"]
    feature_columns = artifacts["feature_columns"]
    category_options = artifacts["category_options"]
    numeric_defaults = artifacts["numeric_defaults"]
except FileNotFoundError:
    st.error(
        "Model file not found. Place bank_subscription_model.joblib "
        "in the same folder as app.py."
    )
    st.stop()

# ==================================================
# 4. HEADER
# ==================================================

st.html("""
<div class="header-container">
    <h1>🏦 Bank Insight</h1>
    <p>Intelligent Bank Term Deposit Subscription Prediction</p>
    <p>Machine Learning Powered Customer Analysis</p>
</div>
""")

# ==================================================
# 5. INTRODUCTION
# ==================================================

st.markdown("## Customer Prediction")
st.write(
    "Analyse potential customer subscription behaviour using machine learning. "
    "Enter customer, campaign and economic information to generate a prediction."
)
st.divider()

# ==================================================
# 6. CUSTOMER INPUT FORM
# ==================================================

with st.form("customer_prediction_form"):

    st.html(
        '<div class="section-heading">👤 Customer Information</div>'
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Customer Age", min_value=17, max_value=100, value=35
        )
        job = st.selectbox("Job", category_options["job"])
        marital = st.selectbox(
            "Marital Status", category_options["marital"]
        )

    with col2:
        education = st.selectbox(
            "Education", category_options["education"]
        )
        default = st.selectbox(
            "Credit in Default", category_options["default"]
        )
        housing = st.selectbox(
            "Housing Loan", category_options["housing"]
        )

    with col3:
        loan = st.selectbox(
            "Personal Loan", category_options["loan"]
        )

    st.divider()

    st.html(
        '<div class="section-heading">📞 Marketing Campaign Information</div>'
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        contact = st.selectbox(
            "Contact Communication Type", category_options["contact"]
        )
        month = st.selectbox(
            "Last Contact Month", category_options["month"]
        )

    with col2:
        day_of_week = st.selectbox(
            "Last Contact Day", category_options["day_of_week"]
        )
        campaign = st.number_input(
            "Contacts During Current Campaign", min_value=1, value=1
        )

    with col3:
        pdays = st.number_input(
            "Days Since Previous Contact",
            min_value=0,
            max_value=999,
            value=999,
            help="999 means the customer was not previously contacted."
        )
        previous = st.number_input(
            "Previous Contacts", min_value=0, value=0
        )

    poutcome = st.selectbox(
        "Previous Campaign Outcome", category_options["poutcome"]
    )

    st.divider()

    st.html(
        '<div class="section-heading">📊 Economic Indicators</div>'
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        emp_var_rate = st.number_input(
            "Employment Variation Rate",
            value=float(numeric_defaults["emp.var.rate"]),
            format="%.3f"
        )

    with col2:
        cons_price_idx = st.number_input(
            "Consumer Price Index",
            value=float(numeric_defaults["cons.price.idx"]),
            format="%.3f"
        )

    with col3:
        cons_conf_idx = st.number_input(
            "Consumer Confidence Index",
            value=float(numeric_defaults["cons.conf.idx"]),
            format="%.3f"
        )

    col1, col2 = st.columns(2)

    with col1:
        euribor3m = st.number_input(
            "Euribor 3-Month Rate",
            value=float(numeric_defaults["euribor3m"]),
            format="%.3f"
        )

    with col2:
        nr_employed = st.number_input(
            "Number of Employees",
            value=float(numeric_defaults["nr.employed"]),
            format="%.3f"
        )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Customer Subscription",
        use_container_width=True
    )

# ==================================================
# 7. PREDICTION AND RESULTS
# ==================================================

if submitted:

    customer_data = {
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "day_of_week": day_of_week,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
        "emp.var.rate": emp_var_rate,
        "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx,
        "euribor3m": euribor3m,
        "nr.employed": nr_employed
    }

    input_df = pd.DataFrame(
        [customer_data],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]
    score = model.predict_proba(input_df)[0][1]

    st.divider()
    st.markdown("## Prediction Results")

    if prediction == 1:
        result_text = "Likely to Subscribe"
        result_color = "#176B50"
        st.success(
            "The model predicts that this customer is likely to subscribe."
        )
    else:
        result_text = "Unlikely to Subscribe"
        result_color = "#B45309"
        st.warning(
            "The model predicts that this customer is unlikely to subscribe."
        )

    st.html(f"""
    <div class="result-card">
        <div class="result-label">
            Customer Subscription Prediction
        </div>
        <div style="
            color: {result_color};
            font-size: 27px;
            font-weight: 700;
            margin-top: 15px;
        ">
            {result_text}
        </div>
        <div class="result-score">
            {score * 100:.2f}%
        </div>
        <div class="result-label">
            Model Subscription Score
        </div>
    </div>
    """)

    st.progress(float(score))

    st.caption(
        "This score is generated by the trained Logistic Regression model. "
        "It is an estimate, not a guarantee of actual customer behaviour. "
        "The model was developed using historical Portuguese bank marketing data."
    )

# ==================================================
# 8. FOOTER
# ==================================================

st.html("""
<hr>
<div class="footer">
    <p><strong>Bank Insight</strong> | Machine Learning Academic Project</p>
    <p>Developed using Python, Scikit-learn and Streamlit</p>
    <p>Dataset: UCI Bank Marketing Dataset</p>
</div>
""")
