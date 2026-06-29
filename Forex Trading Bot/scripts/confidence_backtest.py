import os
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score


# ==========================
# PATHS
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

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "forex_model_v35.pkl"
)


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


# ==========================
# LOAD DATA
# ==========================

dataframes = []

for file in os.listdir(DATA_FOLDER):

    if file.endswith(".csv"):
        path = os.path.join(DATA_FOLDER, file)
        df = pd.read_csv(path)
        dataframes.append(df)


df = pd.concat(
    dataframes,
    ignore_index=True
)

print(
    "Total candles:",
    len(df)
)


# ==========================
# SAME SPLIT AS TRAINING
# ==========================

split_index = int(
    len(df) * 0.8
)


test_data = df.iloc[split_index:]

print(
    "Testing candles:",
    len(test_data)
)


X_test = test_data[FEATURES]

y_test = test_data["target"]


# ==========================
# LOAD MODEL
# ==========================

model = joblib.load(
    MODEL_PATH
)


# Probabilities
probabilities = model.predict_proba(
    X_test
)


# Highest probability
confidence = probabilities.max(
    axis=1
)


predictions = model.predict(
    X_test
)


# ==========================
# TEST THRESHOLDS
# ==========================

thresholds = [
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]


print("\n==============================")
print("REAL CONFIDENCE BACKTEST")
print("==============================")


for threshold in thresholds:

    mask = confidence >= threshold


    total = mask.sum()


    print(
        f"\nThreshold: {threshold*100:.0f}%"
    )


    if total == 0:
        print("No signals")
        continue


    accuracy = accuracy_score(
        y_test[mask],
        predictions[mask]
    )


    print(
        f"Signals: {total}"
    )

    print(
        f"Win rate: {accuracy*100:.2f}%"
    )


# ==========================
# OVERALL RESULT
# ==========================

overall = accuracy_score(
    y_test,
    predictions
)


print("\n==============================")
print("OVERALL MODEL PERFORMANCE")
print("==============================")

print(
    f"All signals accuracy: {overall*100:.2f}%"
)