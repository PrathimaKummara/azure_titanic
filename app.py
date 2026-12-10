import streamlit as st
import pandas as pd
import joblib  # Use pickle if you saved your model with pickle

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

# 1. Load your trained model (update the filename if yours is different)
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# 2. User Inputs (matching your current app UI)
pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["male", "female"], index=0)
age = st.slider("Age", min_value=0.0, max_value=80.0, value=28.0, step=0.5)
embarked_label = st.selectbox(
    "Embarkation Port",
    ["Southampton", "Cherbourg", "Queenstown"],
    index=0
)
fare = st.number_input("Fare Paid ($)", min_value=0.0, value=15.0, step=1.0)
sibsp = st.number_input("Siblings / Spouses aboard", min_value=0, max_value=10, value=0, step=1)
parch = st.number_input("Parents / Children aboard", min_value=0, max_value=10, value=0, step=1)

# Map Embarkation Port full name to standard Titanic dataset codes ('S', 'C', 'Q')
embarked_map = {
    "Southampton": "S",
    "Cherbourg": "C",
    "Queenstown": "Q"
}
embarked = embarked_map[embarked_label]

# 3. Predict when button is clicked
if st.button("Predict Survival"):
    # Build raw DataFrame using standard Titanic column names
    raw_input = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    # Check if the model is a Pipeline (handles encoding internally)
    # or a standalone classifier (expects one-hot encoded columns)
    if hasattr(model, "named_steps"):
        input_df = raw_input
    else:
        # One-hot encode categorical columns and align to exact training columns
        input_encoded = pd.get_dummies(raw_input)
        if hasattr(model, "feature_names_in_"):
            input_df = input_encoded.reindex(columns=model.feature_names_in_, fill_value=0)
        else:
            input_df = input_encoded

    prediction = model.predict(input_df)[0]

    # Display result
    if prediction == 1:
        st.success("🎉 Prediction: **Survived**")
    else:
        st.error("💀 Prediction: **Did Not Survive**")

    # Optional: Show survival probability if supported by the model
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(input_df)[0][1]
        st.info(f"Survival Probability: **{prob:.1%}**")
