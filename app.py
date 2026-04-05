import streamlit as st
import pandas as pd
import joblib
import numpy as np

model   = joblib.load('churn_model.pkl')
scaler  = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.title("Customer Churn Predictor")
st.write("Enter customer details below to predict if they will churn.")
st.divider()

st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    age              = st.number_input("Age",              min_value=18,  max_value=65,   value=30)
    tenure           = st.number_input("Tenure (months)",  min_value=1,   max_value=60,   value=12)
    usage_frequency  = st.number_input("Usage Frequency",  min_value=1,   max_value=30,   value=10)
    total_spend      = st.number_input("Total Spend ($)",  min_value=100, max_value=1000, value=400)

with col2:
    support_calls    = st.number_input("Support Calls",    min_value=0,  max_value=10,  value=3)
    payment_delay    = st.number_input("Payment Delay",    min_value=0,  max_value=30,  value=5)
    last_interaction = st.number_input("Last Interaction", min_value=1,  max_value=30,  value=10)

st.divider()

gender            = st.selectbox("Gender",            ["Male", "Female"])
subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
contract_length   = st.selectbox("Contract Length",   ["Monthly", "Quarterly", "Annual"])

st.divider()

if st.button("Predict Churn"):

    raw_input = {
        'Age':             age,
        'Tenure':          tenure,
        'Usage Frequency': usage_frequency,
        'Support Calls':   support_calls,
        'Payment Delay':   payment_delay,
        'Total Spend':     total_spend,
        'Last Interaction':last_interaction,
        'Gender_Female':   1 if gender == "Female" else 0,
        'Gender_Male':     1 if gender == "Male"   else 0,
        'Subscription Type_Basic':    1 if subscription_type == "Basic"    else 0,
        'Subscription Type_Premium':  1 if subscription_type == "Premium"  else 0,
        'Subscription Type_Standard': 1 if subscription_type == "Standard" else 0,
        'Contract Length_Annual':     1 if contract_length == "Annual"     else 0,
        'Contract Length_Monthly':    1 if contract_length == "Monthly"    else 0,
        'Contract Length_Quarterly':  1 if contract_length == "Quarterly"  else 0,
    }

    input_df = pd.DataFrame([raw_input])

    num_cols = ['Age', 'Tenure', 'Usage Frequency',
                'Support Calls', 'Payment Delay',
                'Total Spend', 'Last Interaction']
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    input_df = input_df[columns]

    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("This customer is LIKELY TO CHURN!")
        st.metric("Churn Probability", f"{probability[1]*100:.1f}%")
    else:
        st.success("This customer is NOT likely to churn.")
        st.metric("Stay Probability", f"{probability[0]*100:.1f}%")