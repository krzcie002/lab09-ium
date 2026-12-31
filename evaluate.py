import argparse
import json
import os

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import (
    DATA_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    load_data,
    split_data,
)

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
RESULTS_PATH = os.getenv("RESULTS_PATH", "results/wyniki.txt")
METRICS_PATH = os.getenv("METRICS_PATH", "metrics.json")


def evaluate_model(min_accuracy=0.8):
    """Ocenia model i sprawdza minimalny próg accuracy."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Nie znaleziono modelu: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    # Wczytanie przygotowanych danych testowych
    if os.path.exists("prepared/test.csv"):
        test_df = pd.read_csv("prepared/test.csv")

        X_test = test_df.drop(columns=["target"])
        y_test = test_df["target"]

        print("Wczytano przygotowane dane testowe.")

    else:
        # Alternatywnie podział oryginalnego zbioru
        df = load_data(DATA_PATH)

        _, X_test, _, y_test = split_data(
            df,
            test_size=TEST_SIZE,
            seed=RANDOM_SEED,
        )

    # Predykcja
    y_pred = model.predict(X_test)

    # Obliczenie metryk
    accuracy = float(accuracy_score(y_test, y_pred))

    report_text = classification_report(y_test, y_pred)
    report_dict = classification_report(
        y_test,
        y_pred,
        output_dict=True,
    )

    # Przygotowanie katalogu wynikowego
    os.makedirs(os.path.dirname(RESULTS_PATH) or ".", exist_ok=True)

    # Zapis raportu tekstowego
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write(report_text)

    # Zapis metryk do JSON
    metrics = {
        "accuracy": accuracy,
        "min_accuracy": min_accuracy,
        "classification_report": report_dict,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print("\nWyniki ewaluacji")
    print("================")
    print(f"Accuracy: {accuracy:.4f}")
    print(report_text)

    print(f"Metryki zapisano w: {METRICS_PATH}")

    # Sprawdzenie progu jakości
    if accuracy < min_accuracy:
        raise SystemExit(
            f"Model nie osiągnął wymaganego progu! "
            f"Accuracy: {accuracy:.4f}, wymagane: {min_accuracy:.4f}"
        )

    print("Model spełnia wymagany próg jakości.")

    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=float(os.getenv("MIN_ACCURACY", "0.8")),
        help="Minimalna wymagana dokładność modelu",
    )

    args = parser.parse_args()

    evaluate_model(args.min_accuracy)
