from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance_demo.csv"
MODEL_PATH = ROOT / "models" / "student_performance_model.joblib"
METRICS_PATH = ROOT / "outputs" / "model_metrics.json"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

FEATURES = [
    "study_hours", "attendance_percentage", "previous_score",
    "assignment_score", "sleep_hours"
]
LABELS = {
    "study_hours": "Study hours per day",
    "attendance_percentage": "Attendance (%)",
    "previous_score": "Previous exam score",
    "assignment_score": "Assignment score",
    "sleep_hours": "Sleep hours per day"
}

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        from train_model import main
        main()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

st.title("🎓 Student Academic Performance Prediction")
st.caption("A beginner-friendly Data Science and Machine Learning project")

with st.sidebar:
    st.header("About this project")
    st.write("This application estimates a student's final score from academic and routine-related inputs.")
    st.info("The included dataset is synthetic demonstration data. Predictions are for educational demonstration, not real academic decisions.")

model = load_model()
if model is None:
    st.warning("The trained model was not found. Run `python train_model.py` in the project folder, then refresh this page.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Predict performance", "Explore dataset", "Model evaluation"])

with tab1:
    st.subheader("Enter student details")
    c1, c2 = st.columns(2)
    with c1:
        study_hours = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
        attendance = st.slider("Attendance percentage", 0.0, 100.0, 80.0, 1.0)
        previous = st.slider("Previous exam score", 0.0, 100.0, 65.0, 1.0)
    with c2:
        assignment = st.slider("Assignment score", 0.0, 100.0, 70.0, 1.0)
        sleep = st.slider("Sleep hours per day", 0.0, 12.0, 7.0, 0.5)
        st.write("")
        st.write("Select **Predict score** to run the trained model.")

    if st.button("Predict score", type="primary", use_container_width=True):
        student = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance_percentage": attendance,
            "previous_score": previous,
            "assignment_score": assignment,
            "sleep_hours": sleep
        }])
        prediction = float(model.predict(student)[0])
        prediction = float(np.clip(prediction, 0, 100))
        st.success(f"Estimated final score: {prediction:.1f} / 100")
        st.caption("This is a model estimate, not a guaranteed result. Actual performance depends on many factors.")

with tab2:
    st.subheader("Dataset overview")
    data = load_data()
    st.write("Included demo dataset: 1,000 generated sample records.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Student records", f"{len(data):,}")
    m2.metric("Input features", len(FEATURES))
    m3.metric("Average final score", f"{data['final_score'].mean():.1f}")

    st.dataframe(data.head(20), use_container_width=True)
    st.subheader("Distribution of final scores")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data["final_score"], bins=20, kde=True, ax=ax)
    ax.set_xlabel("Final score")
    ax.set_ylabel("Number of students")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Relationship between study hours and final score")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=data, x="study_hours", y="final_score", alpha=0.55, ax=ax)
    ax.set_xlabel("Study hours per day")
    ax.set_ylabel("Final score")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    st.subheader("Model performance")
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.write(f"Selected model: **{metrics['best_model']}**")
        st.write(f"Training records: {metrics['training_rows']} | Testing records: {metrics['testing_rows']}")
        results = pd.DataFrame(metrics["results"])
        st.dataframe(results, use_container_width=True)
        st.caption("MAE and RMSE: lower is better. R²: closer to 1 is generally better.")
        st.bar_chart(results.set_index("model")[["MAE", "RMSE"]])
    else:
        st.info("Metrics file not found. Run `python train_model.py` first.")
