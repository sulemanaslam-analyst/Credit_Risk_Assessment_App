
import streamlit as st
import joblib
import pandas as pd


# Page configuration
st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="wide"
)

# Professional UI Styling
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    section[data-testid="stSidebar"] {
        background-color: #10243A;
    }

    section[data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px;
        border-radius: 8px;
    }

    h1, h2, h3 {
        color: #172B4D;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5EAF1;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(16, 36, 58, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B;
    }

    div[data-testid="stMetricValue"] {
        color: #10243A;
        font-weight: 700;
    }

    .stButton > button {
        background-color: #0F9D91;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #0B8178;
        color: white;
        border: none;
    }

    div[data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E5EAF1;
        border-radius: 10px;
    }

    hr {
        border-color: #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("💳 Credit Risk AI")
st.sidebar.caption("Loan Default Prediction System")

page = st.sidebar.radio(
    "Navigation",
    [
    "Dashboard",
    "Risk Assessment",
    "Model Performance",
    "Explainable AI",
    "About"
]
)

# Dashboard
if page == "Dashboard":

    st.title("Credit Risk Dashboard")
    st.write("AI-powered loan default risk monitoring")

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Applicants", "32,411")
    col2.metric("Default Rate", "21.87%")
    col3.metric("Model Accuracy", "92.57%")
    col4.metric("ROC-AUC", "0.9268")

    st.divider()

    st.subheader("Model Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.info("**Model:** Random Forest Classifier")

    with col2:
        st.info("**Decision Threshold:** 40%")

    st.subheader("Project Information")

    st.write(
        "This application uses machine learning to estimate "
        "the probability of loan default based on applicant "
        "financial and credit-related information."
    )



# Risk Assessment
elif page == "Risk Assessment":

    import os
    import re
    import pandas as pd
    from datetime import datetime

    st.title("Loan Risk Assessment")
    st.write("Enter applicant information to assess credit default risk.")

    # Load model
    model = joblib.load("models/random_forest_model.pkl")
    threshold = joblib.load("models/best_threshold.pkl")

    st.divider()

    with st.form("applicant_form"):

        # Applicant information
        st.subheader("Applicant Information")

        col1, col2 = st.columns(2)

        with col1:
            applicant_name = st.text_input(
                "Applicant Name",
                placeholder="Enter full name"
            )

        with col2:
            phone_number = st.text_input(
                "Phone Number",
                placeholder="Enter phone number"
            )

        st.divider()

        # Personal information
        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Applicant Age", 18, 100, 25)

            income = st.number_input(
                "Annual Income", 1, 10000000, 60000
            )

            home = st.selectbox(
                "Home Ownership",
                ["RENT", "MORTGAGE", "OWN", "OTHER"]
            )

            employment = st.number_input(
                "Employment Length (Years)", 0.0, 100.0, 2.0
            )

        with col2:
            intent = st.selectbox(
                "Loan Intent",
                [
                    "EDUCATION", "MEDICAL", "VENTURE",
                    "PERSONAL", "DEBTCONSOLIDATION",
                    "HOMEIMPROVEMENT"
                ]
            )

            grade = st.selectbox(
                "Loan Grade",
                ["A", "B", "C", "D", "E", "F", "G"]
            )

            loan_amount = st.number_input(
                "Loan Amount", 500, 1000000, 10000
            )

        st.divider()

        # Credit information
        st.subheader("Credit Information")

        col1, col2 = st.columns(2)

        with col1:
            interest_rate = st.number_input(
                "Interest Rate (%)", 0.0, 50.0, 11.5
            )

            credit_history = st.number_input(
                "Credit History Length (Years)", 0, 50, 3
            )

        with col2:
            previous_default = st.selectbox(
                "Previous Default on File", ["N", "Y"]
            )

        st.divider()

        submitted = st.form_submit_button(
            "Assess Credit Risk",
            use_container_width=True
        )

    # Process assessment
    if submitted:

        # Validate applicant information
        if not applicant_name.strip():
            st.error("Please enter applicant name.")

        elif not phone_number.strip():
            st.error("Please enter phone number.")

        elif not re.fullmatch(r"[0-9+\-\s()]{7,20}", phone_number.strip()):
            st.error("Please enter a valid phone number.")

        else:

            # Calculate loan-to-income ratio
            loan_percent_income = loan_amount / income

            # Prepare applicant data
            applicant = pd.DataFrame([{
                "person_age": age,
                "person_income": income,
                "person_home_ownership": home,
                "person_emp_length": employment,
                "loan_intent": intent,
                "loan_grade": grade,
                "loan_amnt": loan_amount,
                "loan_int_rate": interest_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": previous_default,
                "cb_person_cred_hist_length": credit_history
            }])

            # Predict default probability
            probability = model.predict_proba(applicant)[0][1]

            prediction = int(probability >= threshold)

            if probability < 0.20:
                risk_category = "Low Risk"
            elif probability < threshold:
                risk_category = "Medium Risk"
            else:
                risk_category = "High Risk"

            prediction_result = (
                "Likely to Default" if prediction == 1
                else "Not Likely to Default"
            )

            # Store applicant for Explainable AI
            st.session_state["last_applicant"] = applicant.copy()

            # Save assessment record
            record = {
                "Assessment Date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Applicant Name": applicant_name.strip(),
                "Phone Number": phone_number.strip(),
                "Age": age,
                "Annual Income": income,
                "Home Ownership": home,
                "Employment Length": employment,
                "Loan Intent": intent,
                "Loan Grade": grade,
                "Loan Amount": loan_amount,
                "Interest Rate": interest_rate,
                "Loan-to-Income Ratio": loan_percent_income,
                "Credit History": credit_history,
                "Previous Default": previous_default,
                "Default Probability (%)": round(probability * 100, 2),
                "Prediction": prediction_result,
                "Risk Category": risk_category
            }

            os.makedirs("data", exist_ok=True)

            file_path = "data/assessment_records.csv"

            record_df = pd.DataFrame([record])

            if os.path.exists(file_path):
                record_df.to_csv(
                    file_path,
                    mode="a",
                    header=False,
                    index=False
                )
            else:
                record_df.to_csv(
                    file_path,
                    index=False
                )

            # Display results
            st.divider()
            st.subheader("Credit Risk Assessment Result")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Default Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Risk Category",
                    risk_category
                )

            with col3:
                st.metric(
                    "Prediction",
                    prediction_result
                )

            if risk_category == "Low Risk":
                st.success("This applicant has a relatively low predicted default risk.")

            elif risk_category == "Medium Risk":
                st.warning("This applicant has a moderate predicted default risk.")

            else:
                st.error("This applicant has a high predicted default risk.")

            st.info(
                "Assessment saved successfully."
            )

            st.caption(
                "This prediction is an estimate from a machine learning model, "
                "not an actual loan approval decision."
            )


    # Process assessment
    if submitted:

        if income <= 0:
            st.error("Annual income must be greater than zero.")

        else:
            loan_percent_income = loan_amount / income

            applicant = pd.DataFrame([{
                "person_age": age,
                "person_income": income,
                "person_home_ownership": home,
                "person_emp_length": employment,
                "loan_intent": intent,
                "loan_grade": grade,
                "loan_amnt": loan_amount,
                "loan_int_rate": interest_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": previous_default,
                "cb_person_cred_hist_length": credit_history
            }])

            probability = model.predict_proba(applicant)[0][1]
            st.session_state["last_applicant"] = applicant.copy()
            prediction = int(probability >= threshold)

            st.divider()
            st.subheader("Assessment Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Default Probability",
                f"{probability:.2%}"
            )

            col2.metric(
                "Decision Threshold",
                f"{threshold:.0%}"
            )

            # Risk categorization
            if probability < 0.20:
                risk_level = "Low Risk"
                st.success("LOW RISK")

            elif probability < threshold:
                risk_level = "Medium Risk"
                st.warning("MEDIUM RISK")

            else:
                risk_level = "High Risk"
                st.error("HIGH RISK")

            # Prediction result
            st.write(
                f"**Model Prediction:** "
                f"{'Default' if prediction == 1 else 'No Default'}"
            )

            st.write(f"**Risk Category:** {risk_level}")

            st.progress(float(probability))

            st.caption(
                "Risk categories are illustrative probability bands. "
                "The model's default prediction uses the 40% threshold."
            )

            st.info(
                "This is an educational model prediction, "
                "not an actual loan approval decision."
            )



elif page == "Model Performance":

    import plotly.express as px

    st.title("Model Performance")
    st.write("Random Forest Classifier Evaluation")

    st.divider()

    # Performance metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "92.57%")
    col2.metric("ROC-AUC", "0.9268")
    col3.metric("Default Precision", "89.73%")
    col4.metric("Default Recall", "74.54%")

    st.divider()

    # Model comparison
    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Accuracy": [87.04, 92.57],
        "ROC-AUC": [0.8668, 0.9268]
    })

    fig = px.bar(
        comparison,
        x="Model",
        y="Accuracy",
        color="Model",
        title="Model Accuracy Comparison",
        text="Accuracy"
    )

    fig.update_layout(
        yaxis_title="Accuracy (%)",
        xaxis_title="",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Confusion matrix
    st.subheader("Random Forest Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[4944, 121], [361, 1057]],
        index=["Actual No Default", "Actual Default"],
        columns=["Predicted No Default", "Predicted Default"]
    )

    st.dataframe(confusion_matrix, use_container_width=True)

    st.caption(
        "Confusion matrix uses the original 0.5 classification threshold."
    )


# Explainable AI
elif page == "Explainable AI":

    import shap
    import numpy as np
    import matplotlib.pyplot as plt

    st.title("Explainable AI - SHAP")
    st.write("Understand the factors influencing loan default predictions.")

    st.divider()

    if "last_applicant" not in st.session_state:

        st.warning(
            "Please complete a Risk Assessment first, "
            "then return to this page."
        )

    else:

        # Load saved model
        model = joblib.load("models/random_forest_model.pkl")

        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        applicant = st.session_state["last_applicant"]

        # Transform applicant data
        transformed = preprocessor.transform(applicant)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        feature_names = preprocessor.get_feature_names_out()

        # SHAP explanation
        explainer = shap.TreeExplainer(classifier)
        raw_values = explainer.shap_values(transformed)

        # Extract SHAP values for Default (class 1)
        if isinstance(raw_values, list):
            values = raw_values[1][0]

        else:
            raw_values = np.asarray(raw_values)

            if raw_values.ndim == 3:
                values = raw_values[0, :, 1]
            else:
                values = raw_values[0]

        # Extract expected value for Default
        base_values = np.asarray(explainer.expected_value)

        if base_values.ndim > 0:
            base_value = base_values[1]
        else:
            base_value = base_values.item()

        # Create SHAP explanation
        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            data=transformed[0],
            feature_names=feature_names
        )

        
        
        # User-friendly explanation
        st.subheader("Understanding Your Risk Assessment")

        def friendly_feature_name(feature):
            feature = feature.replace("num__", "").replace("cat__", "")

            numeric_names = {
                "person_age": "Applicant Age",
                "person_income": "Annual Income",
                "person_emp_length": "Employment Length",
                "loan_amnt": "Loan Amount",
                "loan_int_rate": "Loan Interest Rate",
                "loan_percent_income": "Loan Amount as % of Income",
                "cb_person_cred_hist_length": "Credit History Length",
            }

            if feature in numeric_names:
                return numeric_names[feature]

            prefixes = {
                "person_home_ownership_": "Home Ownership: ",
                "loan_intent_": "Loan Purpose: ",
                "loan_grade_": "Loan Grade: ",
                "cb_person_default_on_file_": "Previous Default Record: ",
            }

            for prefix, label in prefixes.items():
                if feature.startswith(prefix):
                    value = feature.replace(prefix, "")
                    if prefix == "cb_person_default_on_file_":
                        value = "Yes" if value == "Y" else "No"
                    return label + value

            return feature

        
        # Simple explanation for each feature
        def explain_feature(feature):
            feature = feature.replace("num__", "").replace("cat__", "")

            # Get applicant values from saved DataFrame
            applicant_data = st.session_state["last_applicant"].iloc[0]

            age = applicant_data["person_age"]
            income = applicant_data["person_income"]
            employment = applicant_data["person_emp_length"]
            loan_amount = applicant_data["loan_amnt"]
            interest_rate = applicant_data["loan_int_rate"]
            loan_percent_income = applicant_data["loan_percent_income"]
            credit_history = applicant_data["cb_person_cred_hist_length"]

            explanations = {
                "person_age":
                    f"The applicant is {age} years old. "
                    "Age is considered by the model when assessing risk.",

                "person_income":
                    f"The applicant's annual income is {income:,.0f}. "
                    "Income helps the model evaluate financial capacity.",

                "person_emp_length":
                    f"The applicant has {employment} years of employment history. "
                    "Employment length provides information about work stability.",

                "loan_amnt":
                    f"The requested loan amount is {loan_amount:,.0f}. "
                    "The model considers the size of the requested loan.",

                "loan_int_rate":
                    f"The loan interest rate is {interest_rate}%. "
                    "The model considers the interest rate when estimating risk.",

                "loan_percent_income":
                    f"The loan amount represents {loan_percent_income:.1%} "
                    "of annual income. A larger loan relative to income "
                    "may create greater repayment pressure.",

                "cb_person_cred_hist_length":
                    f"The applicant has {credit_history} years of credit history. "
                    "The model considers the length of credit history.",
            }

            if feature in explanations:
                return explanations[feature]

            prefixes = {
                "person_home_ownership_": (
                    "The applicant's home ownership category is {}. "
                    "The model considers home ownership as one of its risk indicators."
                ),
                "loan_intent_": (
                    "The loan purpose is {}. "
                    "The model considers the intended use of the loan."
                ),
                "loan_grade_": (
                    "The applicant's loan grade is {}. "
                    "Loan grade is one of the model's risk indicators."
                ),
                "cb_person_default_on_file_": (
                    "Previous default recorded: {}. "
                    "The model considers previous default history."
                ),
            }

            for prefix, explanation in prefixes.items():
                if feature.startswith(prefix):
                    value = feature.replace(prefix, "")

                    if prefix == "cb_person_default_on_file_":
                        value = "Yes" if value == "Y" else "No"

                    return explanation.format(value)

            return "This information contributes to the model's prediction."

            if feature in explanations:
                return explanations[feature]

            prefixes = {
                "person_home_ownership_": (
                    "The applicant's home ownership category is {}. "
                    "The model considers home ownership as one of its risk indicators."
                ),
                "loan_intent_": (
                    "The loan purpose is {}. "
                    "The model considers the intended use of the loan."
                ),
                "loan_grade_": (
                    "The applicant's loan grade is {}. "
                    "Loan grade is one of the model's risk indicators."
                ),
                "cb_person_default_on_file_": (
                    "Previous default recorded: {}. "
                    "The model considers previous default history."
                ),
            }

            for prefix, explanation in prefixes.items():
                if feature.startswith(prefix):
                    value = feature.replace(prefix, "")

                    if prefix == "cb_person_default_on_file_":
                        value = "Yes" if value == "Y" else "No"

                    return explanation.format(value)

            return "This information contributes to the model's prediction."

        
        # Group one-hot encoded categorical features
        applicant_data = st.session_state["last_applicant"].iloc[0]

        categorical_groups = {
            "person_home_ownership": "person_home_ownership_",
            "loan_intent": "loan_intent_",
            "loan_grade": "loan_grade_",
            "cb_person_default_on_file": "cb_person_default_on_file_"
        }

        grouped_contributions = {}
        processed_features = set()

        for feature, value in zip(feature_names, values):

            clean_feature = feature.replace("num__", "").replace("cat__", "")

            matched = False

            for column, prefix in categorical_groups.items():

                if clean_feature.startswith(prefix):

                    # Keep only the applicant's actual category
                    actual_category = str(applicant_data[column])
                    feature_category = clean_feature.replace(prefix, "")

                    if feature_category == actual_category:
                        grouped_contributions[feature] = value

                    processed_features.add(feature)
                    matched = True
                    break

            if not matched:
                grouped_contributions[feature] = value

        contributions = list(grouped_contributions.items())

        increasing_risk = sorted(
            [item for item in contributions if item[1] > 0],
            key=lambda item: item[1],
            reverse=True
        )[:4]

        reducing_risk = sorted(
            [item for item in contributions if item[1] < 0],
            key=lambda item: item[1]
        )[:4]


        increasing_risk = sorted(
            [item for item in contributions if item[1] > 0],
            key=lambda item: item[1],
            reverse=True
        )[:4]

        reducing_risk = sorted(
            [item for item in contributions if item[1] < 0],
            key=lambda item: item[1]
        )[:4]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🔴 Increasing Predicted Risk")

            if increasing_risk:
                for feature, value in increasing_risk:
                    with st.container(border=True):
                        st.markdown(
                            f"**{friendly_feature_name(feature)}**"
                        )
                        st.write(explain_feature(feature))
            else:
                st.success("No factors are increasing predicted risk.")

        with col2:
            st.markdown("### 🟢 Reducing Predicted Risk")

            if reducing_risk:
                for feature, value in reducing_risk:
                    with st.container(border=True):
                        st.markdown(
                            f"**{friendly_feature_name(feature)}**"
                        )
                        st.write(explain_feature(feature))
            else:
                st.info("No factors are reducing predicted risk.")

        st.info(
            "These explanations show how applicant information influences "
            "the model's prediction. They do not prove that a factor causes "
            "loan default."
        )

        st.divider()

        # Technical SHAP explanation
        st.subheader("Detailed Feature Impact (SHAP)")

        fig, ax = plt.subplots(figsize=(10, 7))

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False
        )

        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        st.caption(
            "SHAP values explain how individual features contribute "
            "to the model's output relative to its baseline."
        )

# About
elif page == "About":

    st.title("About Credit Risk Assessment AI")

    st.write(
        """
        An AI-powered application that predicts the likelihood
        of loan default using applicant financial and personal information.

        This project demonstrates how machine learning can support
        credit risk analysis and help understand the factors associated
        with loan default.
        """
    )

    st.divider()

    st.subheader("Project Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Dataset Size", "32,411 Applicants")
        st.metric("Default Rate", "21.87%")

    with col2:
        st.metric("Model Accuracy", "92.57%")
        st.metric("ROC-AUC Score", "0.9268")

    st.divider()

    st.subheader("Machine Learning Model")

    st.write(
        """
        **Random Forest Classifier**

        The application uses a trained Random Forest model
        to estimate the probability of loan default.

        A 40% classification threshold is used to classify
        applicants as likely to default or not.
        """
    )

    st.divider()

    st.subheader("Application Features")

    st.markdown(
        """
        - **Dashboard:** Overview of credit risk statistics.
        - **Risk Assessment:** Predict an applicant's default risk.
        - **Model Performance:** Evaluate model performance.
        - **Explainable AI:** Understand factors influencing predictions.
        """
    )

    st.divider()

    st.subheader("Technologies Used")

    st.markdown(
        """
        - Python
        - Streamlit
        - Pandas and NumPy
        - Scikit-learn
        - Matplotlib
        - SHAP
        - Joblib
        """
    )

    st.divider()

    st.subheader("Important Disclaimer")

    st.warning(
        """
        This application is an educational and portfolio project.
        Predictions are estimates generated by a machine learning model.
        They should not be used as the sole basis for actual loan
        approval, rejection, or financial decisions.
        """
    )

    st.divider()

    st.caption(
        "AI-Powered Credit Risk Assessment | Machine Learning Portfolio Project"
    )

