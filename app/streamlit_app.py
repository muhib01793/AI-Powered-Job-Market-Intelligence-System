
# PURPOSE: Create a complete Streamlit application for job salary prediction

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI-Powered Job Market Intelligence System",
    page_icon="💼",
    layout="wide"
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "final_random_forest_pipeline.joblib"
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("💼 AI-Powered Job Market Intelligence System")

st.subheader("Job Salary Prediction")

st.write(
    "This application predicts estimated job salaries "
    "using a trained Machine Learning model."
)

st.divider()

# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.header("Enter Job Information")

st.info(
    "Enter the encoded category values used during model training. "
    "These are numeric codes, not actual city or category names."
)

with st.form("salary_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Job Categories")

        pay_period = st.number_input(
            "Pay Period Code",
            value=4.0
        )

        job_city = st.number_input(
            "Job City Code",
            value=597.0
        )

        experience_category = st.number_input(
            "Experience Category Code",
            value=6.0
        )

        job_state = st.number_input(
            "Job State Code",
            value=49.0
        )

        work_type_category = st.number_input(
            "Work Type Category Code",
            value=1.0
        )

        title_seniority = st.number_input(
            "Title Seniority Code",
            value=2.0
        )

    with col2:

        st.subheader("Job Description Details")

        description_word_count = st.number_input(
            "Description Word Count",
            min_value=0,
            value=200
        )

        description_sentence_count = st.number_input(
            "Description Sentence Count",
            min_value=0,
            value=10
        )

        title_word_count = st.number_input(
            "Title Word Count",
            min_value=0,
            value=3
        )

        posting_day = st.number_input(
            "Posting Day",
            min_value=1,
            max_value=31,
            value=15
        )

        avg_words_per_sentence = st.number_input(
            "Average Words Per Sentence",
            min_value=0.0,
            value=20.0
        )

        title_description_ratio = st.number_input(
            "Title Description Ratio",
            min_value=0.0,
            value=0.015
        )

    submitted = st.form_submit_button(
        "Predict Salary",
        type="primary",
        width="stretch"
    )

# --------------------------------------------------
# MAKE SALARY PREDICTION
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame([{

        "pay_period": pay_period,
        "job_city": job_city,
        "experience_category": experience_category,
        "description_word_count": description_word_count,
        "job_state": job_state,
        "work_type_category": work_type_category,
        "description_sentence_count": description_sentence_count,
        "title_seniority": title_seniority,
        "title_word_count": title_word_count,
        "posting_day": posting_day,
        "avg_words_per_sentence": avg_words_per_sentence,
        "title_description_ratio": title_description_ratio

    }])

    try:

        prediction = model.predict(input_data)[0]

        st.success(
            "Salary Prediction Completed Successfully!"
        )

        st.metric(
            label="Estimated Salary",
            value=f"{prediction:,.2f}"
        )

        st.caption(
            "This is an estimated prediction generated "
            "by the trained Random Forest model."
        )

        with st.expander("View Input Details"):

            st.dataframe(
                input_data,
                width="stretch"
            )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Job Market Intelligence System | "
    "Machine Learning Internship Project"
)
