import streamlit as st
import pandas as pd
import joblib

# Load trained model
data = joblib.load('model/churn_model.pkl')
model = data['model']
model_columns = data['columns']

st.title("📊 Customer Churn Prediction App")
st.write("Enter customer details below to predict if they will leave the service.")

# User Inputs
tenure = st.slider("Tenure (Months with company)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=70.0)
total_charges = st.number_input("Total Charges ($)", min_value=10.0, max_value=10000.0, value=840.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

if st.button("Predict Churn"):
    # Prepare input dataframe
    input_dict = {
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'Contract': [contract],
        'InternetService': [internet]
    }
    input_df = pd.DataFrame(input_dict)
    input_encoded = pd.get_dummies(input_df)
    
    # Align columns with training data
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # Predict
    prediction = model.predict(input_encoded)[0]
    prob = model.predict_proba(input_encoded)[0][1]
    
    if prediction == 1:
        st.error(f"⚠️ High Risk! Customer is likely to CHURN (Probability: {prob:.1%})")
    else:
        st.success(f"✅ Safe! Customer is likely to STAY (Churn Risk: {prob:.1%})")