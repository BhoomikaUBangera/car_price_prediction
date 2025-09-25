import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Set a title for the app
st.title('Car Price Prediction App')
st.markdown('Enter the details of the car to get a predicted price.')
st.write('All prices are in Lakhs.')

# Get the directory of the script to load the model file
# In a real-world scenario, the model would be in the same directory or a specified path
# For this example, we'll assume the model is saved as a pickle file named `ridge_model.pkl`.
try:
    # Load the trained model from the pickle file
    model = pickle.load(open('random_forest_regression_model.pkl', 'rb'))
except FileNotFoundError:
    st.error('The model file `random_forest_regression_model.pkl` was not found. Please ensure it is in the same directory as the script.')
    st.stop()
except Exception as e:
    st.error(f'An error occurred while loading the model: {e}')
    st.stop()

# Get user input for features
present_price = st.number_input('Present Price (in Lakhs)', min_value=0.0, step=0.01, format="%.2f")
kms_driven = st.number_input('Kms Driven', min_value=0, step=100)
owner = st.number_input('Number of Owners', min_value=0, max_value=3, step=1)
no_year = st.number_input('Number of Years Since Purchase', min_value=0, step=1)
fuel_type = st.selectbox('Fuel Type', ('Petrol', 'Diesel', 'CNG'))
seller_type = st.selectbox('Seller Type', ('Dealer', 'Individual'))
transmission = st.selectbox('Transmission', ('Manual', 'Automatic'))

# Create a prediction button
if st.button('Predict Price'):
    try:
        # Preprocess the input data to match the model's training data format
        # The model was trained with one-hot encoded categorical variables.
        # We need to recreate the same feature vector.
        fuel_type_diesel = 0
        fuel_type_petrol = 0
        if fuel_type == 'Diesel':
            fuel_type_diesel = 1
        elif fuel_type == 'Petrol':
            fuel_type_petrol = 1

        seller_type_individual = 0
        if seller_type == 'Individual':
            seller_type_individual = 1

        transmission_manual = 0
        if transmission == 'Manual':
            transmission_manual = 1

        # The order of features must be consistent with the model's training data.
        # Based on the notebook, the order is:
        # ['Present_Price', 'Kms_Driven', 'Owner', 'No_Year',
        # 'Fuel_Type_Diesel', 'Fuel_Type_Petrol', 'Seller_Type_Individual', 'Transmission_Manual']
        input_data = np.array([
            present_price,
            kms_driven,
            owner,
            no_year,
            fuel_type_diesel,
            fuel_type_petrol,
            seller_type_individual,
            transmission_manual
        ]).reshape(1, -1)
        
        # Make the prediction
        predicted_price = model.predict(input_data)[0]

        # Display the prediction to the user
        st.success(f'The predicted selling price is **{predicted_price:.2f} Lakhs**')
    except Exception as e:
        st.error(f'An error occurred during prediction: {e}')