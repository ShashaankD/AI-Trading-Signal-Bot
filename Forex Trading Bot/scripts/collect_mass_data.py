from twelvedata import TDClient
import pandas as pd
import os
import time


# ======================
# CONFIGURATION
# ======================

API_KEY = "YOUR_API_KEY"


PAIRS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CAD"
]


OUTPUT_SIZE = 500


# ======================
# CONNECT API
# ======================

td = TDClient(
    apikey=API_KEY
)


# ======================
# PATH
# ======================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


DATA_FOLDER = os.path.join(
    BASE_DIR,
    "data"
)


os.makedirs(
    DATA_FOLDER,
    exist_ok=True
)


# ======================
# DOWNLOAD DATA
# ======================

for pair in PAIRS:

    print("\n===================")
    print(f"Downloading {pair}")

    try:

        data = (
            td.time_series(
                symbol=pair,
                interval="1min",
                outputsize=OUTPUT_SIZE
            )
            .as_pandas()
        )

        data = data.sort_index()
        data = data.astype(float)


        filename = pair.replace("/", "")
        filepath = os.path.join(
            DATA_FOLDER,
            f"{filename}.csv"
        )


        # If old file exists
        if os.path.exists(filepath):

            old_data = pd.read_csv(
                filepath,
                index_col=0
            )


            combined = pd.concat(
                [
                    old_data,
                    data
                ]
            )


            combined = combined[
                ~combined.index.duplicated(
                    keep="last"
                )
            ]


        else:

            combined = data


        combined.to_csv(
            filepath
        )


        print(
            f"Saved {len(combined)} candles"
        )


        # small delay
        time.sleep(2)


    except Exception as e:

        print(
            f"Error: {e}"
        )


print("\nData collection completed!")