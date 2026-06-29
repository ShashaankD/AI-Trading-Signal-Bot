import pandas as pd
import os

from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import (
    BollingerBands,
    AverageTrueRange
)


# =============================
# PATHS
# =============================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_FOLDER = os.path.join(
    BASE_DIR,
    "data"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "processed_data"
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# =============================
# PROCESS EACH FILE
# =============================

for file in os.listdir(DATA_FOLDER):

    if not file.endswith(".csv"):
        continue

    print(f"\nProcessing {file}")


    path = os.path.join(
        DATA_FOLDER,
        file
    )


    df = pd.read_csv(path)


    # Convert prices to numbers
    price_columns = [
        "open",
        "high",
        "low",
        "close"
    ]

    for col in price_columns:
        df[col] = pd.to_numeric(
            df[col]
        )


    # =============================
    # TREND FEATURES
    # =============================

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


    # =============================
    # MOMENTUM FEATURES
    # =============================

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


    # =============================
    # VOLATILITY
    # =============================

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


    # =============================
    # PRICE ACTION
    # =============================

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
        df[[
            "open",
            "close"
        ]].max(axis=1)
    )


    df["lower_wick"] = (
        df[[
            "open",
            "close"
        ]].min(axis=1)
        -
        df["low"]
    )


    df["pct_change"] = (
        df["close"]
        .pct_change()
    )


    # =============================
    # MEMORY FEATURES
    # =============================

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


    # =============================
    # TARGET
    # =============================

    df["target"] = (
        df["close"]
        .shift(-1)
        >
        df["close"]
    ).astype(int)


    # Remove rows with NaN
    before = len(df)

    df.dropna(
        inplace=True
    )

    after = len(df)


    print(
        f"Rows before: {before}"
    )

    print(
        f"Rows after: {after}"
    )


    # Save processed file
    output_path = os.path.join(
        OUTPUT_FOLDER,
        file
    )


    df.to_csv(
        output_path,
        index=False
    )


    print(
        f"Saved to {output_path}"
    )


print("\nAll files processed successfully!")