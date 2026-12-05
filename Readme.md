# 📧 Email Spam Detection

A machine learning classification project that identifies spam messages using Logistic Regression and TF-IDF text vectorization. Built with scikit-learn and deployed as an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Table of Contents

- [About the Project](#about-the-project)
- [Features](#features)
- [Demo](#demo)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Technologies](#technologies)
- [Project Structure](#project-structure)
- [Dataset Information](#dataset-information)
- [How It Works](#how-it-works)
- [Learnings](#learnings)
- [Possible Extensions](#possible-extensions)
- [License](#license)

## 🎯 About the Project

This project demonstrates **text classification** using machine learning. It classifies SMS messages as either spam or ham (not spam) using Logistic Regression with TF-IDF text vectorization. The model achieves 98.4% accuracy and is deployed as an interactive web application where users can test their own messages.

## ✨ Features

- 🤖 **Logistic Regression Classifier** - 98.4% accuracy on test data
- 📊 **Interactive Dashboard** - Test messages in real-time
- 📈 **Model Evaluation** - Confusion matrix, precision, recall metrics
- 💬 **Text Preprocessing** - TF-IDF vectorization for text analysis
- 🎯 **Confidence Scores** - See how certain the model is
- 📝 **Example Messages** - Pre-made spam and ham examples to try

## 🖼️ Demo

### Model Performance Dashboard
![Overview](email-spam-detection-dashboard-overview.png)

### Interactive Spam Detector
Users can input any message and receive instant classification with confidence scores.

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python Package Manager)
- Git (optional)

### Step-by-Step Guide

1. **Clone the repository** (or download as ZIP):
   ```bash
   git clone https://github.com/Ni-o-iN/email-spam-detection.git
   cd spam-detection
   ```

2. **Create a virtual environment** (recommended):
   
   **Windows:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   
   **Mac/Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the dashboard:**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser:**
   - The dashboard will open automatically at `http://localhost:8501`
   - If not, open the link manually in your browser

## 💡 Usage

### Tab 1: Model Performance

**Key Metrics:**
- **Accuracy**: Overall correctness of predictions
- **Spam Precision**: Of all messages predicted as spam, how many are actually spam?
- **Spam Recall**: Of all actual spam messages, how many did we catch?

**Confusion Matrix:**
Shows the breakdown of correct and incorrect predictions:
- True Positives: Spam correctly identified
- True Negatives: Ham correctly identified
- False Positives: Ham incorrectly marked as spam
- False Negatives: Spam that slipped through

**Classification Report:**
Detailed metrics for both spam and ham classes including F1-scores.

### Tab 2: Try It Yourself

1. **Enter a message** in the text area (or use example messages)
2. **Click "Detect"** to classify
3. **View result** with confidence score

**Example Messages to Try:**

**Spam:**
```
CONGRATULATIONS! You won $1000! Click here NOW!
FREE entry to win a new iPhone! Text WIN to 80086 now!
```

**Ham:**
```
Hey, are we still meeting tomorrow at 3pm?
Can you send me the report when you have time?
```

## 📊 Model Performance

### Key Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | 98.4% |
| **Spam Precision** | 95.2% |
| **Spam Recall** | 92.6% |
| **Ham Precision** | 98.9% |
| **Ham Recall** | 99.3% |

### Confusion Matrix Analysis

```
                Predicted
             Ham    Spam
Actual Ham   959      7      ← Only 7 of 966 ham messages marked as spam
     Spam     11    138      ← 11 spam messages missed
```

**Key Insights:**
- ✅ **93% of spam caught** - 138 out of 149 spam messages detected
- ✅ **Very few false positives** - 7 legitimate messages (0.7%) marked as spam
- 💡 **Trade-off**: Slightly more false positives in exchange for catching far more spam

### Why This Performance?

**Imbalanced Dataset:**
- 86.6% Ham (4,825 messages)
- 13.4% Spam (747 messages)

Without countermeasures, the model learns ham patterns better because it sees far more examples. The first version had zero false positives but missed 27% of all spam. Two changes improved this:
1. **`class_weight="balanced"`** - Spam examples get a higher weight during training, raising spam recall from 80% to 93%
2. **Stratified train/test split** - Both sets keep the same spam/ham ratio

**No data leakage:** TF-IDF and the classifier are combined in a scikit-learn `Pipeline`, so the vectorizer is fitted on the training data only.

**Limitation:** The model is trained on SMS messages, so typical email marketing spam is recognized less reliably than SMS-style spam (prize notifications, "text WIN to ...").

## 🛠️ Technologies

| Technology | Usage |
|------------|-------|
| **Python 3.10+** | Programming language |
| **scikit-learn** | Machine learning library |
| **Streamlit** | Web dashboard framework |
| **Pandas** | Data manipulation |
| **TF-IDF Vectorizer** | Text to numerical features |

## 📁 Project Structure

```
spam-detection/
│
├── app.py                                      # Main Streamlit application
├── requirements.txt                            # Python dependencies
└── email-spam-detection-dashboard-overview.png # Dashboard Overview
```

## 📊 Dataset Information

### SMS Spam Collection Dataset

- **Source**: UCI Machine Learning Repository
- **Total Messages**: 5,572
- **Spam**: 747 (13.4%)
- **Ham**: 4,825 (86.6%)
- **Language**: English
- **Format**: TSV (tab-separated values)

### Data Structure

| Column | Description | Values |
|--------|-------------|--------|
| **label** | Message classification | `spam` or `ham` |
| **message** | Text content | SMS message text |

**Example:**
```
label: spam
message: "WINNER!! You have won a prize of £1000! Call now!"

label: ham
message: "Hey, are you free for coffee tomorrow?"
```

## 🔬 How It Works

### 1. Text Preprocessing (TF-IDF)

**Problem:** Machine learning models need numbers, not text!

**Solution:** TF-IDF (Term Frequency-Inverse Document Frequency)

```
"Free iPhone now!" 
    ↓ TF-IDF
[0.0, 0.8, 0.9, 0.3, ...]  (8,713 numbers)
```

**How TF-IDF Works:**
- Counts word frequency in each message
- Weights words by importance (common words like "the" get low scores)
- Creates a numerical vector for each message

**Result:** 5,572 messages → 5,572 vectors of 8,713 features

### 2. Logistic Regression

**Why Logistic Regression?**
- ✅ Simple and interpretable
- ✅ Fast to train
- ✅ Works well with text data
- ✅ Provides probability scores (confidence)

**How It Works:**
- Learns which words correlate with spam ("free", "win", "click")
- Learns which words correlate with ham ("meeting", "tomorrow", "thanks")
- Calculates probability: spam or ham?

### 3. Classification Process

```
User Input: "Win free money now!"
    ↓
TF-IDF Vectorization
    ↓
[0.1, 0.9, 0.8, 0.7, ...]
    ↓
Logistic Regression Model
    ↓
Prediction: SPAM (98.5% confidence)
```

## 🎓 Why Logistic Regression?

**Comparison with other approaches:**

| Approach | Pros | Cons |
|----------|------|------|
| **Logistic Regression** | Simple, fast, interpretable | Limited to linear patterns |
| **Naive Bayes** | Very fast, works with small data | Strong independence assumption |
| **Random Forest** | Handles non-linear patterns | Slower, less interpretable |
| **Neural Networks** | Best performance | Needs lots of data, slow to train |

For this project, Logistic Regression provides the best balance of simplicity, speed, and performance.

## 📝 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.