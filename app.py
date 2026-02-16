import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(layout="wide")

# ===== Data Loading =====
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
data = pd.read_csv(url, sep="\t", header=None, names=["label", "message"])

# ===== Data Preparation =====
X = data["message"]  # Text messages
y = data["label"]    # Labels (spam/ham)

# ===== Text Preprocessing =====
# Convert text to numerical features using TF-IDF
vectorizer = TfidfVectorizer()
X_transformed = vectorizer.fit_transform(X)

# ===== Model Training =====
X_train, X_test, y_train, y_test = train_test_split(
    X_transformed, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ===== Model Evaluation =====
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

# ===== Streamlit Dashboard =====
st.title("📧 Email Spam Detection")
st.markdown("ML model to classify messages as spam or ham using Logistic Regression")
st.markdown("---")

tab1, tab2 = st.tabs(["📊 Model Performance", "✍️ Try It Yourself"])

# ===== Tab 1: Model Performance =====
with tab1:
    st.subheader("Model Performance Metrics")
    
    # Display key metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Accuracy",
            value=f"{report['accuracy']:.1%}"
        )

    with col2:
        st.metric(
            label="Spam Precision",
            value=f"{report['spam']['precision']:.1%}"
        )

    with col3:
        st.metric(
            label="Spam Recall",
            value=f"{report['spam']['recall']:.1%}"
        )

    st.markdown("---")
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    
    cm_df = pd.DataFrame(
        cm,
        index=['Actual Ham', 'Actual Spam'],
        columns=['Predicted Ham', 'Predicted Spam']
    )
    
    st.dataframe(cm_df, use_container_width=True)
    
    st.markdown("---")
    
    # Detailed Classification Report
    st.subheader("Detailed Classification Report")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)

# ===== Tab 2: Interactive Prediction =====
with tab2:
    st.subheader("Test the Spam Detector")
    
    # Example messages
    with st.expander("📝 Example Messages to Try"):
        st.write("**Spam Examples:**")
        st.code("CONGRATULATIONS! You won $1000! Click here NOW!")
        st.code("FREE iPhone! Limited time offer! Act now!")
        
        st.write("**Ham Examples:**")
        st.code("Hey, are we still meeting tomorrow at 3pm?")
        st.code("Can you send me the report when you have time?")
    
    # User input
    user_input = st.text_area("Enter your message:", height=150)

    if st.button("Detect"):
        if user_input.strip():
            # Transform user input using the same vectorizer
            input_transformed = vectorizer.transform([user_input])
            
            # Make prediction
            prediction = model.predict(input_transformed)[0]
            
            # Get confidence scores
            proba = model.predict_proba(input_transformed)[0]
            ham_prob = proba[0] * 100
            spam_prob = proba[1] * 100

            # Display result
            if prediction == "spam":
                st.error(f"🚨 This is probably SPAM! (Confidence: {spam_prob:.1f}%)")
            else:
                st.success(f"✅ This is probably HAM (not spam) (Confidence: {ham_prob:.1f}%)")
        else:
            st.warning("⚠️ Please enter a message first!")