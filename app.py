import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Spam Detection", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


# ===== Data Loading =====
@st.cache_data(show_spinner="Loading dataset...")
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_URL, sep="\t", header=None, names=["label", "message"])


# ===== Model Training & Evaluation =====
@st.cache_resource(show_spinner="Training model...")
def train_model(data: pd.DataFrame):
    """Trains the model once and keeps it in memory across reruns."""
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"],
        test_size=0.2, random_state=42, stratify=data["label"],
    )

    # The pipeline fits TF-IDF on the training data only (no data leakage)
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        # Spam is rare (~13%), "balanced" weights it higher: spam recall 80% -> 93%
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    report = classification_report(y_test, y_pred, output_dict=True)
    return model, cm, report


try:
    data = load_data()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

model, cm, report = train_model(data)

# ===== Streamlit Dashboard =====
st.title("📧 Spam Detection")
st.markdown(
    "ML model to classify messages as spam or ham using TF-IDF and Logistic Regression "
    "(trained on the SMS Spam Collection dataset)"
)
st.markdown("---")

tab1, tab2 = st.tabs(["📊 Model Performance", "✍️ Try It Yourself"])

# ===== Tab 1: Model Performance =====
with tab1:
    st.subheader("Model Performance Metrics")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Accuracy", value=f"{report['accuracy']:.1%}")

    with col2:
        st.metric(label="Spam Precision", value=f"{report['spam']['precision']:.1%}")

    with col3:
        st.metric(label="Spam Recall", value=f"{report['spam']['recall']:.1%}")

    st.markdown("---")

    st.subheader("Confusion Matrix")

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Ham", "Actual Spam"],
        columns=["Predicted Ham", "Predicted Spam"],
    )

    st.dataframe(cm_df, width="stretch")

    st.markdown("---")

    st.subheader("Detailed Classification Report")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format("{:.2f}"), width="stretch")

# ===== Tab 2: Interactive Prediction =====
with tab2:
    st.subheader("Test the Spam Detector")

    with st.expander("📝 Example Messages to Try"):
        st.write("**Spam Examples:**")
        st.code("CONGRATULATIONS! You won $1000! Click here NOW!")
        st.code("FREE entry to win a new iPhone! Text WIN to 80086 now!")

        st.write("**Ham Examples:**")
        st.code("Hey, are we still meeting tomorrow at 3pm?")
        st.code("Can you send me the report when you have time?")

    user_input = st.text_area("Enter your message:", height=150)

    if st.button("Detect"):
        if user_input.strip():
            # The pipeline applies the same TF-IDF transformation automatically
            prediction = model.predict([user_input])[0]
            proba = dict(zip(model.classes_, model.predict_proba([user_input])[0]))

            if prediction == "spam":
                st.error(f"🚨 This is probably SPAM! (Confidence: {proba['spam']:.1%})")
            else:
                st.success(f"✅ This is probably HAM (not spam) (Confidence: {proba['ham']:.1%})")
        else:
            st.warning("⚠️ Please enter a message first!")
