import numpy as np
import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

  #conversão t/h
    df["hour"] = (
        df["Time"] // 3600
    ) % 24

 #night transactions
    df["night_transaction"] = (
        (df["hour"] >= 0) &
        (df["hour"] <= 5)
    ).astype(int)

  #logtransaction
    df["amount_log"] = np.log1p(
        df["Amount"]
    )

   #high transaction
    mean_amount = df["Amount"].mean()

    df["high_amount"] = (
        df["Amount"] > mean_amount
    ).astype(int)

    return df