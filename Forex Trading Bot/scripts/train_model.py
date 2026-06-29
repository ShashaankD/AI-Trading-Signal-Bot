import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================
# PATH SETUP
# ==========================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_FOLDER = os.path.join(
    BASE_DIR,
    "processed_data"
)

MODEL_FOLDER = os.path.join(
    BASE_DIR,
    "model"
)

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)


# ==========================
# LOAD ALL PROCESSED DATA
# ==========================

dataframes = []

for file in os.listdir(DATA_FOLDER):

    if file.endswith(".csv"):

        path = os.path.join(
            DATA_FOLDER,
            file
        )

        df = pd.read_csv(path)

        dataframes.append(df)

        print(f"Loaded {file}: {len(df)} rows")


df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nTotal dataset size:", len(df))


# ==========================
# FEATURES
# ==========================

FEATURES = [
    "ema9",
    "ema20",
    "ema50",
    "ema200",
    "ema_gap",

    "rsi7",
    "rsi14",
    "rsi_change",

    "macd",
    "macd_signal",
    "macd_diff",

    "bb_high",
    "bb_low",
    "bb_width",
    "atr",

    "body",
    "range",
    "upper_wick",
    "lower_wick",
    "pct_change",

    "close_prev",
    "body_prev",
    "rsi_prev"
]


X = df[FEATURES]
y = df["target"]


# ==========================
# TIME BASED SPLIT
# ==========================

split_index = int(
    len(df) * 0.8
)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================
# RANDOM FOREST V3.5
# ==========================

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)


print("\nTraining AI model...")

model.fit(
    X_train,
    y_train
)


# ==========================
# EVALUATION
# ==========================

predictions = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    predictions
)


print("\n======================")
print(" V3.5 AI RESULTS ")
print("======================")

print(
    f"Accuracy: {accuracy*100:.2f}%"
)


print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)


# ==========================
# FEATURE IMPORTANCE
# ==========================

importance = pd.DataFrame(
    {
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }
)

importance = importance.sort_values(
    by="Importance",
    ascending=False
)


print("\nTop AI Features:")
print(
    importance
)


# ==========================
# SAVE MODEL
# ==========================

MODEL_PATH = os.path.join(
    MODEL_FOLDER,
    "forex_model_v35.pkl"
)

joblib.dump(
    model,
    MODEL_PATH
)


print(
    "\nModel saved successfully!"
)

print(
    "Location:",
    MODEL_PATH
)