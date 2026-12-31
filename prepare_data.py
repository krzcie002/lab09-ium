import os

from data_prep import (
    DATA_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    load_data,
    split_data,
)


def prepare_data():
    """Przygotowuje i zapisuje zbiory treningowy oraz testowy."""

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = split_data(
        df,
        test_size=TEST_SIZE,
        seed=RANDOM_SEED,
    )

    # Utworzenie katalogu na przygotowane dane
    os.makedirs("prepared", exist_ok=True)

    # Połączenie cech i etykiet
    train_df = X_train.copy()
    train_df["target"] = y_train

    test_df = X_test.copy()
    test_df["target"] = y_test

    # Zapisanie danych do plików CSV
    train_df.to_csv("prepared/train.csv", index=False)
    test_df.to_csv("prepared/test.csv", index=False)

    print("Przygotowanie danych zakończone.")
    print(f"Dane treningowe: {train_df.shape}")
    print(f"Dane testowe: {test_df.shape}")


if __name__ == "__main__":
    prepare_data()
