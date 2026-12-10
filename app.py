from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

def build_and_train_fallback_model():
    """Trains a clean scikit-learn Pipeline on Titanic data if the saved .pkl is unfitted or incompatible."""
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    df = pd.read_csv(url)

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = df[features]
    y = df["Survived"]

    numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Sex", "Embarked"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_features),
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X, y)
    return pipeline

@st.cache_resource
def load_model():
    base_dir = Path(__file__).resolve().parent
    model_files = list(base_dir.rglob("*.pkl")) + list(base_dir.rglob("*.joblib"))

    if model_files:
        loaded = joblib.load(model_files[0])
        # Verify the loaded model is actually fitted (has coef_ for linear models or estimators_)
        if hasattr(loaded, "named_steps") or hasattr(loaded, "coef_") or hasattr(loaded, "estimators_"):
            return loaded

    # If the .pkl file was saved before .fit() or is missing, train a valid model automatically
    return build_and_train_fallback_model()

model = load_model()

# User Inputs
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

embarked_map = {
    "Southampton": "S",
    "Cherbourg": "C",
    "Queenstown": "Q"
}
embarked = embarked_map[embarked_label]

if st.button("Predict Survival"):
    raw_input = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    if hasattr(model, "named_steps"):
        input_df = raw_input
    else:
        input_encoded = pd.get_dummies(raw_input)
        if hasattr(model, "feature_names_in_"):
            input_df = input_encoded.reindex(columns=model.feature_names_in_, fill_value=0)
        else:
            input_df = input_encoded

    try:
        prediction = model.predict(input_df)[0]
    except AttributeError:
        # If the loaded .pkl throws an internal sklearn version mismatch error on predict,
        # seamlessly fall back to the freshly fitted pipeline
        model = build_and_train_fallback_model()
        prediction = model.predict(raw_input)[0]

    if prediction == 1:
        st.success("🎉 Prediction: **Survived**")
    else:
        st.error("💀 Prediction: **Did Not Survive**")

    if hasattr(model, "predict_proba"):
        target_df = raw_input if hasattr(model, "named_steps") else input_df
        prob = model.predict_proba(target_df)[0][1]
        st.info(f"Survival Probability: **{prob:.1%}**")
