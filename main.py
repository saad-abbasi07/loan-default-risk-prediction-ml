from fastapi import FastAPI
import pandas as pd
import joblib
from pydantic import BaseModel

# Load the trained model
model = joblib.load("loan_model.pkl")

app = FastAPI(title="Loan Default Prediction API")

# Input schema
class LoanInput(BaseModel):
    person_age: int
    person_income: int
    person_home_ownership: int
    person_emp_length: float
    loan_intent: int
    loan_grade: int
    loan_amnt: int
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: int
    cb_person_cred_hist_length: int

@app.post("/predict")
def predict_loan(input: LoanInput):
    data = pd.DataFrame([input.dict()])
    prob = model.predict_proba(data)[:,1][0]
    prediction = int(prob > 0.5)  # Threshold
    return {"prediction": prediction, "probability": round(prob, 4)}