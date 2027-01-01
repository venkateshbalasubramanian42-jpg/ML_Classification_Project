import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Heart Disease Risk", layout="wide")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framingham_heart_disease.csv")


@st.cache_resource
def train():
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.lower()
    X = df.drop(columns=["education", "tenyearchd"])
    y = df["tenyearchd"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Reg. (balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10,
            class_weight="balanced_subsample", random_state=42),
    }
    median_cols = ["cigsperday", "totchol", "bmi", "heartrate", "glucose"]
    pipes, rows = {}, []
    for name, model in models.items():
        impute = ColumnTransformer(
            [("median", SimpleImputer(strategy="median"), median_cols),
             ("mode", SimpleImputer(strategy="most_frequent"), ["bpmeds"])],
            remainder="passthrough")
        pipe = Pipeline([("impute", impute), ("scale", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        pipes[name] = pipe
        rows.append({"Model": name,
                     "Accuracy": round(accuracy_score(y_test, pred), 3),
                     "Recall (CHD)": round(recall_score(y_test, pred), 3)})
    return pipes, pd.DataFrame(rows), X_test, y_test, list(X.columns)


st.title("10-Year Heart Disease Risk Prediction")
st.caption("Student project on the Framingham dataset. Not medical advice.")

if not os.path.exists(DATA):
    st.error("framingham_heart_disease.csv is missing. Upload it to the repository next to app.py.")
    st.stop()

pipes, results, X_test, y_test, columns = train()
predict_tab, compare_tab = st.tabs(["Predict", "Compare models"])

with predict_tab:
    name = st.selectbox("Model", list(pipes))
    a, b, c = st.columns(3)
    yes_no = lambda col, label: int(col.checkbox(label))
    values = {
        "sex": 1 if a.selectbox("Sex", ["Female", "Male"]) == "Male" else 0,
        "age": a.number_input("Age", 30, 80, 50),
        "cigsperday": a.number_input("Cigarettes per day", 0, 70, 0),
        "bpmeds": yes_no(a, "On BP medication"),
        "prevalentstroke": yes_no(a, "Had a stroke"),
        "prevalenthyp": yes_no(a, "Hypertension"),
        "diabetes": yes_no(a, "Diabetes"),
        "totchol": b.number_input("Total cholesterol", 100, 700, 230),
        "sysbp": b.number_input("Systolic BP", 80, 300, 130),
        "diabp": b.number_input("Diastolic BP", 40, 150, 80),
        "bmi": c.number_input("BMI", 15.0, 60.0, 25.0),
        "heartrate": c.number_input("Heart rate", 40, 150, 75),
        "glucose": c.number_input("Glucose", 40, 400, 80),
    }
    values["currentsmoker"] = int(values["cigsperday"] > 0)
    if st.button("Predict", type="primary"):
        patient = pd.DataFrame([values])[columns]
        risk = pipes[name].predict_proba(patient)[0, 1]
        st.metric("Model score for 10-year CHD", f"{risk:.1%}")
        if "balanced" in name:
            st.info("Balanced models give inflated scores. Do not read this as a real probability.")

with compare_tab:
    st.dataframe(results, hide_index=True)
    st.write("About 85% of patients have no CHD, so accuracy alone is misleading. "
             "Recall shows how many real CHD cases each model catches.")
    chosen = st.selectbox("Confusion matrix for", list(pipes))
    fig, ax = plt.subplots(figsize=(4, 3))
    ConfusionMatrixDisplay.from_estimator(
        pipes[chosen], X_test, y_test, display_labels=["No CHD", "CHD"],
        cmap="Blues", colorbar=False, ax=ax)
    st.pyplot(fig, width="content")
    plt.close(fig)
