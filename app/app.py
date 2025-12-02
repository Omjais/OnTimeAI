# -------------------------------
# Amazon Delivery Time Prediction - Streamlit App
# -------------------------------

import streamlit as st
import joblib
import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2
import pandas as pd


# Load the trained model
model = joblib.load("C:/Users/omj48/OneDrive/Desktop/Labmentix projects/OnTimeAI/model/best_delivery_time_model.pkl")

# App title
st.title("📦 Amazon Delivery Time Prediction")
st.markdown("Predict delivery time based on order details, traffic, and agent information.")

# -------------------------------
# User Inputs
# -------------------------------

st.header("Enter Order Details:")

agent_age = st.number_input("Agent Age", min_value=18, max_value=65, value=30)
agent_rating = st.slider("Agent Rating", min_value=1.0, max_value=5.0, step=0.1, value=4.5)

# Function to compute haversine distance
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c


# Coordinates (for simplicity let users input directly)
store_lat = st.number_input("Store Latitude", value=28.7041)
store_lon = st.number_input("Store Longitude", value=77.1025)
drop_lat = st.number_input("Drop Latitude", value=28.5355)
drop_lon = st.number_input("Drop Longitude", value=77.3910)

weather = st.selectbox("Weather Condition", ['Sunny', 'Stormy', 'Sandstorms', 'Cloudy', 'Fog', 'Windy'])
traffic = st.selectbox("Traffic Condition", ['High', 'Jam', 'Low', 'Medium'])
vehicle = st.selectbox("Vehicle Type", ['motorcycle ', 'scooter ', 'van'])
area = st.selectbox("Delivery Area", ['Urban ', 'Metropolitian ', 'Semi-Urban ', 'Other'])
category = st.selectbox("Product Category", ['Clothing', 'Electronics', 'Sports', 'Cosmetics', 'Toys', 'Snacks',
       'Shoes', 'Apparel', 'Jewelry', 'Outdoors', 'Grocery', 'Books',
       'Kitchen', 'Home', 'Pet Supplies', 'Skincare'])

# Pickup delay
time_to_pickup_min = st.number_input("Time to Pickup (minutes)", min_value=0, max_value=120, value=10)

# In your prediction block:
if st.button("Predict Delivery Time"):
    # Build dataframe from inputs
    input_data = pd.DataFrame({
        "Agent_Age": [agent_age],
        "Agent_Rating": [agent_rating],
        "Store_Latitude": [store_lat],
        "Store_Longitude": [store_lon],
        "Drop_Latitude": [drop_lat],
        "Drop_Longitude": [drop_lon],
        "Weather": [weather],
        "Traffic": [traffic],
        "Vehicle": [vehicle],
        "Area": [area],
        "Category": [category],
        "time_to_pickup_min": [time_to_pickup_min],
        "Order_Date": [pd.Timestamp.today().date()],  # dummy date
        "Order_Time": [pd.Timestamp.now().time()]     # dummy time
    })

    # === Feature Engineering (match training) ===
    input_data["distance_km"] = input_data.apply(
        lambda row: haversine(row["Store_Latitude"], row["Store_Longitude"],
                              row["Drop_Latitude"], row["Drop_Longitude"]), axis=1)

    # Extract order features
    input_data["order_hour"] = pd.to_datetime(input_data["Order_Time"].astype(str)).dt.hour
    input_data["order_dayofweek"] = pd.to_datetime(input_data["Order_Date"].astype(str)).dt.dayofweek

    # Drop raw order date/time if not used in training
    input_data = input_data.drop(columns=["Order_Date","Order_Time"])

    # Predict
    prediction = model.predict(input_data)[0]

    st.success(f"⏱️ Estimated Delivery Time: {prediction:.2f} hours")