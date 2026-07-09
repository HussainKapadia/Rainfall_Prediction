import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Rain Prediction", page_icon="🌧️")

st.title("🌧️ Rain Prediction App")

# -----------------------
# Load Dataset
# -----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("usa_rain_prediction_dataset_2024_2025.csv")

    # Convert Date
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df.drop("Date", axis=1, inplace=True)

    # One-hot encode Location
    df = pd.get_dummies(df, columns=["Location"])

    return df

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------
# Train Model
# -----------------------
X = df.drop("Rain Tomorrow", axis=1)
y = df["Rain Tomorrow"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

st.success(f"Model Accuracy: {accuracy*100:.2f}%")

# -----------------------
# Prediction Form
# -----------------------
st.header("Predict Rain")

temperature = st.number_input("Temperature", value=25.0)
humidity = st.number_input("Humidity", value=60.0)
wind = st.number_input("Wind Speed", value=10.0)
precipitation = st.number_input("Precipitation", value=0.0)
cloud = st.number_input("Cloud Cover", value=50.0)
pressure = st.number_input("Pressure", value=1013.0)

year = st.number_input("Year", value=2025)
month = st.number_input("Month", value=1)
day = st.number_input("Day", value=1)

location = st.selectbox(
    "Location",
    [
        col.replace("Location_", "")
        for col in X.columns
        if col.startswith("Location_")
    ]
)

if st.button("Predict"):

    # Create input row
    input_data = pd.DataFrame(0, index=[0], columns=X.columns)

    input_data["Temperature"] = temperature
    input_data["Humidity"] = humidity
    input_data["Wind Speed"] = wind
    input_data["Precipitation"] = precipitation
    input_data["Cloud Cover"] = cloud
    input_data["Pressure"] = pressure
    input_data["Year"] = year
    input_data["Month"] = month
    input_data["Day"] = day

    location_column = "Location_" + location

    if location_column in input_data.columns:
        input_data[location_column] = 1

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction")

    if prediction == 1:
        st.error("🌧️ Rain Tomorrow")
    else:
        st.success("☀️ No Rain Tomorrow")

    st.write(f"Probability of Rain: **{probability[1]*100:.2f}%**")