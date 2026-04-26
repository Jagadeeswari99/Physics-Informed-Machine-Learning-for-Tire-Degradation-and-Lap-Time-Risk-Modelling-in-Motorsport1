"""
Streamlit dashboard for exploring final models (TASK 8 optional)
Run with: streamlit run app.py

- Loads models from models/final/
- Uses X_final statistics to scale inputs consistently with training
- Displays predicted lap time and risk class
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title='Tire Degradation Explorer', layout='centered')

# Paths
FEATURES_PATH = os.path.join('data', 'features', 'X_final.csv')
MODELS_DIR = os.path.join('models', 'final')

# Load dataset for normalization references
X_ref = pd.read_csv(FEATURES_PATH)
feature_cols = X_ref.columns.tolist()  # includes one-hot columns

# Columns original before scaling were: tyre_life, mean_speed, brake_events, throttle_variance, lateral_load_proxy,
# tire_degradation_index, aggressiveness_score, speed_loss_rate, fatigue_proxy, compound_Soft, compound_Medium, compound_Hard
raw_inputs = ['tyre_life', 'mean_speed', 'brake_events', 'throttle_variance', 'lateral_load_proxy']

# Load models
models = {}
for name in ['LinearRegression','RandomForestRegressor','LogisticRegression','RandomForestClassifier']:
    path = os.path.join(MODELS_DIR, f'{name}.pkl')
    try:
        with open(path,'rb') as f:
            models[name] = pickle.load(f)
    except Exception:
        models[name] = None

# Fit scaler on reference X to match standardization used in final feature script
scaler = StandardScaler()
# Note: X_ref in 04_feature_engineering_final was already standardized then saved; here it is saved standardized.
# However to be robust, fit scaler on X_ref continuous columns only (first 9 columns before compounds)
cont_cols = ['tyre_life','mean_speed','brake_events','throttle_variance','lateral_load_proxy','tire_degradation_index','aggressiveness_score','speed_loss_rate','fatigue_proxy']
scaler.fit(X_ref[cont_cols])

st.title('Tire Degradation & Lap Time Explorer')
st.markdown('Interactive playground: adjust inputs to see predicted lap time and risk level.')

# Sidebar inputs
st.sidebar.header('Driver/Session Inputs')
with st.sidebar.form('input_form'):
    tyre_life = st.number_input('Tyre life (laps)', value=50, min_value=1, max_value=500)
    mean_speed = st.number_input('Mean speed (km/h)', value=300.0, min_value=200.0, max_value=330.0)
    brake_events = st.number_input('Brake events (count)', value=30, min_value=0, max_value=150)
    throttle_variance = st.number_input('Throttle variance (%)', value=8.0, min_value=0.0, max_value=50.0)
    lateral_load = st.number_input('Lateral load proxy', value=10.0, min_value=0.1, max_value=30.0)
    compound = st.selectbox('Compound', ['Soft','Medium','Hard'])
    # Optional manual inputs
    speed_loss_rate = st.number_input('Speed loss rate (? over 3 laps)', value=0.0, min_value=-50.0, max_value=50.0)
    submitted = st.form_submit_button('Predict')

# Compute derived features using same logic as final feature script
# For normalization components we use min/max from the refined dataset saved earlier
# Load refined dataset to get min/max
refined = pd.read_csv(os.path.join('data','processed','synthetic_lap_data_refined.csv'))

# normalize tyre_life by min-max of refined dataset
def minmax_norm(val, series):
    if series.max() == series.min():
        return 0.0
    return (val - series.min()) / (series.max() - series.min())

norm_tyre = minmax_norm(tyre_life, refined['tyre_life'])
compound_weights = {'Soft':1.2,'Medium':1.0,'Hard':0.8}
tire_degradation_index = norm_tyre * compound_weights[compound]

# Aggressiveness: normalize components by min/max from refined dataset
br_norm = minmax_norm(brake_events, refined['brake_events'])
th_norm = minmax_norm(throttle_variance, refined['throttle_variance'])
lat_norm = minmax_norm(lateral_load, refined['lateral_load_proxy'])
aggressiveness_score = 0.4*br_norm + 0.3*th_norm + 0.3*lat_norm

fatigue_proxy = (brake_events * tyre_life) / 100.0

# Build feature vector
compound_onehots = {'compound_Soft':0,'compound_Medium':0,'compound_Hard':0}
compound_onehots[f'compound_{compound}'] = 1

raw_feat = {
    'tyre_life': tyre_life,
    'mean_speed': mean_speed,
    'brake_events': brake_events,
    'throttle_variance': throttle_variance,
    'lateral_load_proxy': lateral_load,
    'tire_degradation_index': tire_degradation_index,
    'aggressiveness_score': aggressiveness_score,
    'speed_loss_rate': speed_loss_rate,
    'fatigue_proxy': fatigue_proxy,
}

row = [raw_feat[c] for c in cont_cols]
row += [compound_onehots['compound_Soft'], compound_onehots['compound_Medium'], compound_onehots['compound_Hard']]

# Scale continuous cols with scaler fitted on X_ref
row_cont = scaler.transform([row[:9]])[0].tolist()
row_scaled = row_cont + row[9:]

X_input = pd.DataFrame([row_scaled], columns=cont_cols + ['compound_Soft','compound_Medium','compound_Hard'])

if submitted:
    st.header('Predictions')
    # Regression predictions
    if models['LinearRegression'] is not None:
        y_lr = models['LinearRegression'].predict(X_input)[0]
        st.subheader('Linear Regression')
        st.write(f'Predicted lap time: {y_lr:.2f} s')
    if models['RandomForestRegressor'] is not None:
        y_rf = models['RandomForestRegressor'].predict(X_input)[0]
        st.subheader('Random Forest Regressor')
        st.write(f'Predicted lap time: {y_rf:.2f} s')

    # Classification predictions
    if models['LogisticRegression'] is not None:
        cls_lr = models['LogisticRegression'].predict(X_input)[0]
        st.subheader('Logistic Regression (risk)')
        st.write(f'Predicted risk level: {cls_lr}')
    if models['RandomForestClassifier'] is not None:
        cls_rf = models['RandomForestClassifier'].predict(X_input)[0]
        st.subheader('Random Forest Classifier (risk)')
        st.write(f'Predicted risk level: {cls_rf}')

    # Show feature importance for RF
    if models['RandomForestRegressor'] is not None:
        st.subheader('Feature importance (RF reg)')
        importances = models['RandomForestRegressor'].feature_importances_
        imp_df = pd.DataFrame({'feature': cont_cols + ['compound_Soft','compound_Medium','compound_Hard'], 'importance': importances})
        st.bar_chart(imp_df.sort_values('importance', ascending=False).set_index('feature'))

    st.markdown('---')
    st.caption('Models loaded from models/final. Predictions reflect models trained on standardized inputs.')

else:
    st.write('Adjust inputs in the sidebar and press Predict')
