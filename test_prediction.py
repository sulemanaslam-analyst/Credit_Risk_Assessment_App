import joblib
import pandas as pd

# Load model and threshold
model = joblib.load("models/random_forest_model.pkl")
threshold = joblib.load("models/best_threshold.pkl")

# Sample loan applicant
applicant = pd.DataFrame([{
    "person_age": 25,
    "person_income": 60000,
    "person_home_ownership": "RENT",
    "person_emp_length": 2.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.17,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 3
}])

# Predict default probability
probability = model.predict_proba(applicant)[0][1]

# Apply selected threshold
prediction = int(probability >= threshold)

print("CREDIT RISK ASSESSMENT")
print("----------------------")
print(f"Default Probability: {probability:.2%}")
print(f"Threshold: {threshold}")
print(f"Prediction: {'Default' if prediction == 1 else 'No Default'}")