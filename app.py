import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Telecom Customer Churn Predictor', page_icon='📱', layout='centered'
)

# 1. Load saved model from model.py
if not os.path.exists('churn_model.pkl'):
  st.error(
      "Model file 'churn_model.pkl' not found! Please run 'python model.py' first."
  )
  st.stop()

saved_data = joblib.load('churn_model.pkl')
best_model = saved_data['best_model']
predictive_columns = saved_data['predictive_columns']
default_values = saved_data['default_values']

st.title('📱 Telecom Customer Churn Predictor')
st.write(
    'Enter customer usage and account details below to check whether the '
    'customer is likely to **Stay** or **Leave (Churn)**.'
)

st.divider()

# 2. User input controls
st.subheader('Customer Usage & Account Details')
col1, col2 = st.columns(2)

with col1:
  complains_label = st.selectbox('Customer Raised Complaint?', ['No', 'Yes'])
  call_failure = st.slider('Failed Calls Count', 0, 35, 2)
  sub_length = st.slider('Subscription Length (Months)', 3, 48, 32)
  minutes_of_use = st.slider('Total Call Duration (Minutes)', 0, 300, 60, step=5)
  freq_of_use = st.slider('Total Calls Made', 0, 250, 50, step=5)

with col2:
  freq_of_sms = st.slider('Total SMS Sent', 0, 500, 20, step=5)
  distinct_numbers = st.slider('Unique Contacts Called', 0, 100, 18)
  monthly_spend_inr = st.slider('Monthly Recharge / Bill (₹)', 100, 2500, 499, step=50)
  tariff_label = st.selectbox(
      'Plan Type', ['Prepaid (Pay as you go)', 'Postpaid (Contractual)']
  )
  status_label = st.selectbox('SIM / Account Status', ['Active', 'Inactive'])

# 3. Map user inputs to exact model columns
input_dict = default_values.copy()
input_dict['Complains'] = 1 if complains_label == 'Yes' else 0
input_dict['Call  Failure'] = call_failure
input_dict['Subscription  Length'] = sub_length
input_dict['Seconds of Use'] = minutes_of_use * 60
input_dict['Frequency of use'] = freq_of_use
input_dict['Frequency of SMS'] = freq_of_sms
input_dict['Distinct Called Numbers'] = distinct_numbers
input_dict['Charge  Amount'] = min(10, max(0, int((monthly_spend_inr - 100) / 240)))
input_dict['Tariff Plan'] = 1 if 'Prepaid' in tariff_label else 2
input_dict['Status'] = 1 if status_label == 'Active' else 2
input_dict['Customer Value'] = round(
    (minutes_of_use * 1.5) + (freq_of_sms * 2.0) + (monthly_spend_inr * 0.2), 2
)

input_df = pd.DataFrame([input_dict])[predictive_columns]

# 4. Predict button
if st.button('Check Churn Risk', type='primary', use_container_width=True):
  prediction = best_model.predict(input_df)[0]
  churn_prob = best_model.predict_proba(input_df)[0][1] * 100

  st.divider()
  res1, res2 = st.columns(2)

  if prediction == 1:
    res1.metric('Customer Status', 'High Risk (Will Churn)')
    res2.metric('Churn Probability', f'{churn_prob:.1f}%')
  else:
    res1.metric('Customer Status', 'Safe (Will Stay)')
    res2.metric('Retention Confidence', f'{100 - churn_prob:.1f}%')
