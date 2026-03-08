# Loan Default Prediction API

Predict loan default risk using a trained XGBoost model.

## Endpoints
- POST `/predict` → send loan info in JSON, get prediction.

## Example Request
```json
{
  "person_age": 25,
  "person_income": 60000,
  "person_home_ownership": 3,
  "person_emp_length": 4,
  "loan_intent": 3,
  "loan_grade": 2,
  "loan_amnt": 35000,
  "loan_int_rate": 15.0,
  "loan_percent_income": 0.55,
  "cb_person_default_on_file": 0,
  "cb_person_cred_hist_length": 3
}