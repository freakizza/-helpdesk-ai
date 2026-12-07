
from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="centered"
)


# --------------------------------------------------
# APP TITLE AND INTRODUCTION
# --------------------------------------------------

st.title("🎧 HelpDesk AI")

st.write(
    """
    Welcome to HelpDesk AI!

    This beginner-friendly AI application uses machine learning
    to automatically categorize customer support requests.

    Enter a support request below, and the AI will predict whether
    it belongs to Technology, Billing, or Account Access.
    """
)

st.divider()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):
    from io import StringIO
    return pd.read_csv(StringIO(csv_contents))


if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()


try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_data(csv_contents)

except Exception:
    st.error(
        "Unable to read tickets.csv. Please check that "
        "the file is a valid CSV file."
    )
    st.stop()


# --------------------------------------------------
# VALIDATE DATASET
# --------------------------------------------------

required_columns = ["request", "category"]

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset: The CSV must contain "
        "'request' and 'category' columns."
    )
    st.stop()


if df[required_columns].isnull().any().any():
    st.error(
        "Invalid dataset: Missing values were found "
        "in the request or category columns."
    )
    st.stop()


if df["request"].astype(str).str.strip().eq("").any():
    st.error(
        "Invalid dataset: Some support requests are blank."
    )
    st.stop()


if df["category"].astype(str).str.strip().eq("").any():
    st.error(
        "Invalid dataset: Some categories are blank."
    )
    st.stop()


if len(df) != 90:
    st.error(
        f"Invalid dataset: Expected exactly 90 requests, "
        f"but found {len(df)}."
    )
    st.stop()


actual_counts = df["category"].value_counts().to_dict()

if actual_counts != expected_counts:
    st.error(
        "Invalid dataset: Expected exactly 30 Technology, "
        "30 Billing, and 30 Account Access requests."
    )
    st.stop()


# --------------------------------------------------
# DISPLAY DATASET INFORMATION
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

st.write(
    "The AI model uses 90 fictional support requests "
    "divided equally among three categories."
)

counts = df["category"].value_counts()

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.divider()


# --------------------------------------------------
# TRAIN AND EVALUATE MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    # Split data into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using unseen testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.subheader("🤖 Model Performance")

metric1, metric2 = st.columns(2)

metric1.metric(
    "Test Accuracy",
    f"{accuracy * 100:.2f}%"
)

metric2.metric(
    "Test Examples",
    test_examples
)

st.caption(
    """
    Accuracy measures how often the model correctly classified
    the fictional test requests that were held back during training.
    It does not measure confidence in an individual prediction.
    """
)

st.divider()


# --------------------------------------------------
# CLASSIFY SUPPORT REQUESTS
# --------------------------------------------------

st.subheader("💬 Classify a Support Request")

st.write(
    "Enter a customer support request below to predict its category."
)

user_request = st.text_area(
    "Enter your support request:",
    height=160,
    placeholder=(
        "Example: My laptop keeps crashing whenever "
        "I open multiple applications."
    )
)

if st.button(
    "🔍 Classify Request",
    type="primary",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Prediction Result")

        if prediction == "Technology":
            st.success(
                f"💻 Predicted Category: {prediction}"
            )

        elif prediction == "Billing":
            st.success(
                f"💳 Predicted Category: {prediction}"
            )

        elif prediction == "Account Access":
            st.success(
                f"🔐 Predicted Category: {prediction}"
            )

        st.caption(
            "This prediction is generated by the trained "
            "machine learning model."
        )


st.divider()


# --------------------------------------------------
# EXAMPLE SUPPORT REQUESTS
# --------------------------------------------------

st.subheader("📝 Example Support Requests")

st.write(
    "Try entering one of these example requests "
    "into the classification box."
)

st.markdown(
    """
    **Example 1 – Technology**

    My computer keeps restarting whenever I open applications.

    **Example 2 – Billing**

    I was charged twice for my monthly subscription.

    **Example 3 – Account Access**

    I forgot my password and cannot sign in to my account.
    """
)

st.divider()


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.subheader("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset Loading**

    The application loads 90 fictional support requests
    from the existing `tickets.csv` file.

    **2. Data Validation**

    It checks the required columns, missing values,
    blank entries, total records, and category counts.

    **3. Training and Testing**

    The dataset is divided into:
    - 80% training data (72 requests).
    - 20% testing data (18 requests).

    **4. Text Processing**

    TF-IDF converts written support requests into
    numerical features that the machine learning
    algorithm can understand.

    **5. Machine Learning**

    Logistic Regression learns patterns from the
    training requests and their categories.

    **6. Prediction**

    When a new request is entered, the model predicts
    one of the three support categories.
    """
)

st.divider()


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)

st.caption(
    "HelpDesk AI | Beginner Machine Learning Project"
)
