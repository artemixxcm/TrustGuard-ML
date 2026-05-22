import pandas as pd


def balance_dataset(df: pd.DataFrame) -> pd.DataFrame:

    # ==============================
    # Separar classes
    # ==============================
    fraud_df = df[df["Class"] == 1]

    normal_df = df[df["Class"] == 0]

    # ==============================
    # UnderSampling
    # ==============================
    normal_sample = normal_df.sample(
        n=len(fraud_df),
        random_state=42
    )

    # ==============================
    # Juntar datasets
    # ==============================
    balanced_df = pd.concat(
        [normal_sample, fraud_df]
    )

    # ==============================
    # Embaralhar
    # ==============================
    balanced_df = balanced_df.sample(
        frac=1,
        random_state=42
    )

    return balanced_df