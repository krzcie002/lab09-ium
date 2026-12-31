import os

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import (
    DATA_PATH,
    RANDOM_SEED,
    load_data,
    split_data,
)

load_dotenv()

MODEL_TYPE = os.getenv("MODEL_TYPE", "logistic_regression")
MODEL_MAX_ITER = int(os.getenv("MODEL_MAX_ITER", "1000"))
MODEL_C = float(os.getenv("MODEL_C", "1.0"))
MODEL_SOLVER = os.getenv("MODEL_SOLVER", "lbfgs")
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")


def train_model():
    """Trenuje model na wcześniej przygotowanych danych."""

    if MODEL_TYPE != "logistic_regression":
        raise ValueError(f"Nieobsługiwany typ modelu: {MODEL_TYPE}")

    # Wczytanie przygotowanego zbioru treningowego
    if os.path.exists("prepared/train.csv"):
        train_df = pd.read_csv("prepared/train.csv")

        X_train = train_df.drop(columns=["target"])
        y_train = train_df["target"]

        print("Wczytano wcześniej przygotowane dane treningowe.")

    else:
        # Alternatywnie wykorzystanie oryginalnego zbioru danych
        df = load_data(DATA_PATH)

        X_train, _, y_train, _ = split_data(
            df,
            seed=RANDOM_SEED,
        )

    # Przygotowanie pipeline'u
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=MODEL_MAX_ITER,
                    C=MODEL_C,
                    solver=MODEL_SOLVER,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    # Trenowanie modelu
    model.fit(X_train, y_train)

    # Zapis modelu
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("Trenowanie modelu zakończone.")
    print(f"Parametr C: {MODEL_C}")
    print(f"Model zapisano w: {MODEL_PATH}")
    print(f"Liczba próbek treningowych: {len(X_train)}")

    return model


if __name__ == "__main__":
    train_model()
