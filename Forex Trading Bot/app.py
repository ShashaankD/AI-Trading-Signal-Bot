from flask import Flask, render_template
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import requests
import joblib
import os
from datetime import datetime, timedelta
import threading
import time
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import (
    BollingerBands,
    AverageTrueRange
)


# ==================================
# FLASK APP
# ==================================

app = Flask(__name__)


# ==================================
# PATHS
# ==================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "forex_model_v35.pkl"
)


# ==================================
# LOAD AI MODEL
# ==================================

model = joblib.load(MODEL_PATH)


print("Forex AI Pro V3.7 loaded successfully!")


# ==================================
# TWELVE DATA API
# ==================================

API_KEY = "3ffb544819324a3f8b5bdded8db14304"


# ==================================
# FOREX PAIRS
# ==================================

PAIRS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CAD"
]


# ==================================
# SIGNAL STORAGE
# ==================================

signals = []

# Live dashboard data
latest_signals = []
last_scan = "Waiting..."

# Prevent two threads from writing simultaneously
signal_lock = threading.Lock()


# ==================================
# DOWNLOAD MARKET DATA
# ==================================

def get_market_data(pair):

    url = (
        "https://api.twelvedata.com/time_series?"
        f"symbol={pair}"
        "&interval=1min"
        "&outputsize=250"
        f"&apikey={API_KEY}"
    )


    try:

        response = requests.get(
            url,
            timeout=10
        )


        data = response.json()


        if "values" not in data:

            print(
                f"API error for {pair}:",
                data
            )

            return None


        df = pd.DataFrame(
            data["values"]
        )


        # Oldest to newest
        df = df.iloc[::-1]


        # Convert prices
        for column in [
            "open",
            "high",
            "low",
            "close"
        ]:

            df[column] = pd.to_numeric(
                df[column]
            )


        print(
            f"{pair}: Downloaded {len(df)} candles"
        )


        return df


    except Exception as e:

        print(
            f"Connection error for {pair}: {e}"
        )

        return None
# ==================================
# CREATE AI FEATURES
# ==================================

def create_features(df):

    try:

        # ---------- TREND ----------

        df["ema9"] = EMAIndicator(
            df["close"],
            window=9
        ).ema_indicator()


        df["ema20"] = EMAIndicator(
            df["close"],
            window=20
        ).ema_indicator()


        df["ema50"] = EMAIndicator(
            df["close"],
            window=50
        ).ema_indicator()


        df["ema200"] = EMAIndicator(
            df["close"],
            window=200
        ).ema_indicator()


        df["ema_gap"] = (
            df["ema9"]
            -
            df["ema50"]
        )


        # ---------- MOMENTUM ----------

        df["rsi7"] = RSIIndicator(
            df["close"],
            window=7
        ).rsi()


        df["rsi14"] = RSIIndicator(
            df["close"],
            window=14
        ).rsi()


        df["rsi_change"] = (
            df["rsi14"].diff()
        )


        macd = MACD(df["close"])


        df["macd"] = macd.macd()

        df["macd_signal"] = (
            macd.macd_signal()
        )

        df["macd_diff"] = (
            macd.macd_diff()
        )


        # ---------- VOLATILITY ----------

        bb = BollingerBands(
            df["close"]
        )


        df["bb_high"] = (
            bb.bollinger_hband()
        )

        df["bb_low"] = (
            bb.bollinger_lband()
        )

        df["bb_width"] = (
            df["bb_high"]
            -
            df["bb_low"]
        )


        atr = AverageTrueRange(
            df["high"],
            df["low"],
            df["close"]
        )


        df["atr"] = (
            atr.average_true_range()
        )


        # ---------- PRICE ACTION ----------

        df["body"] = (
            df["close"]
            -
            df["open"]
        )


        df["range"] = (
            df["high"]
            -
            df["low"]
        )


        df["upper_wick"] = (
            df["high"]
            -
            df[
                ["open", "close"]
            ].max(axis=1)
        )


        df["lower_wick"] = (
            df[
                ["open", "close"]
            ].min(axis=1)
            -
            df["low"]
        )


        df["pct_change"] = (
            df["close"]
            .pct_change()
        )


        # ---------- MEMORY ----------

        df["close_prev"] = (
            df["close"]
            .shift(1)
        )


        df["body_prev"] = (
            df["body"]
            .shift(1)
        )


        df["rsi_prev"] = (
            df["rsi14"]
            .shift(1)
        )


        # Remove NaN rows

        df.dropna(
            inplace=True
        )


        return df


    except Exception as e:

        print(
            "Feature error:",
            e
        )

        return None



# ==================================
# ANALYZE FOREX PAIR
# ==================================

def analyze_pair(pair, scan_time=None):

    if scan_time is None:
        scan_time = datetime.now()

    df = get_market_data(pair)


    if df is None:
        return {
            "pair": pair,
            "signal": "NO DATA",
            "color": "gray"
        }


    df = create_features(df)


    if df is None or df.empty:

        return {
            "pair": pair,
            "signal": "NOT ENOUGH DATA",
            "color": "gray"
        }


    # AI feature list

    features = [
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


    latest = df.iloc[-1]


    X = pd.DataFrame(
        [latest[features]]
    )


    # AI prediction

    probabilities = model.predict_proba(X)[0]


    up_probability = probabilities[1] * 100
    down_probability = probabilities[0] * 100


    confidence = max(
        up_probability,
        down_probability
    )


    # Default values

    signal = "NO PREDICTION"
    mode = "-"
    color = "gray"


    # V3.6 optimized thresholds

    if confidence >= 75:

        mode = "🔥 SNIPER"


    elif confidence >= 65:

        mode = "🟢 NORMAL"


    if confidence >= 65:

        if up_probability > down_probability:

            signal = "BUY 🔼"
            color = "green"

        else:

            signal = "SELL 🔽"
            color = "red"


    # Time calculation

    entry = (scan_time+ timedelta(minutes=1)).strftime(
        "%H:%M"
    )

    gale1 = (
        scan_time + timedelta(minutes=2)
    ).strftime("%H:%M")

    gale2 = (
        scan_time + timedelta(minutes=3)
    ).strftime("%H:%M")
    show_times = signal.startswith(("BUY", "SELL"))
    return {

        "pair": pair,

        "price": round(
            latest["close"],
            5
        ),

        "confidence": round(
            confidence,
            2
        ),

        "up": round(
            up_probability,
            2
        ),

        "down": round(
            down_probability,
            2
        ),

        "signal": signal,

        "mode": mode,

        "entry": entry,

        "gale1": gale1,

        "gale2": gale2,

        "show_times": show_times,

        "color": color
    }
# ==================================
# HOME PAGE
# ==================================

def background_scanner():

    global latest_signals
    global last_scan

    print("Background scanner started...")

    while True:

        now = datetime.now()

        # Wait until second 2 of every minute
        if now.second == 2:

            print("\n============================")
            print("LIVE AI SCAN")
            print("============================")

            scan_time = datetime.now()

            with ThreadPoolExecutor(max_workers=len(PAIRS)) as executor:
                futures = [
                    executor.submit(analyze_pair, pair, scan_time)
                    for pair in PAIRS
                ]

                new_signals = []

                for future in futures:
                    try:
                        result = future.result()
                        new_signals.append(result)
                        print(
                            result["pair"],
                            "->",
                            result["signal"]
                        )
                    except Exception as e:
                        print("Thread Error:", e)

            with signal_lock:
                latest_signals = new_signals
                last_scan = datetime.now().strftime("%H:%M:%S")

            print("Scan Finished:", last_scan)

            # Prevent duplicate scans
            time.sleep(2)

        time.sleep(0.5)


@app.route("/")
def home():

    with signal_lock:

        current = latest_signals.copy()
        scan = last_scan

    return render_template(

        "index.html",

        signals=current,

        last_scan=scan,

        current_time=datetime.now().strftime(
            "%d %B %Y | %H:%M:%S"
        ),

        version="V3.8 Live AI"
    )


# ==================================
# START APPLICATION
# ==================================

if __name__ == "__main__":

    scanner = threading.Thread(
        target=background_scanner,
        daemon=True
    )

    scanner.start()

    print("\n============================")
    print("FOREX AI PRO V3.8 STARTED")
    print("============================")

    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        use_reloader=False
    )