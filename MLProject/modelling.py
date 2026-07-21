"""
modelling.py
Kriteria 2 - Membangun Model Machine Learning (Basic)

Melatih model klasifikasi (Scikit-Learn) menggunakan dataset hasil
preprocessing, dengan tracking eksperimen ke MLflow Tracking UI lokal
menggunakan mlflow.sklearn.autolog() (TANPA hyperparameter tuning).

Cara menjalankan:
    1. Jalankan MLflow Tracking Server secara lokal di terminal lain:
         mlflow ui --port 5000
       (atau: mlflow server --host 127.0.0.1 --port 5000)
    2. Pastikan file dataset 'data_penjualan_preprocessing.csv' berada
       di folder yang sama dengan script ini (atau sesuaikan DATASET_PATH).
    3. Jalankan:
         python modelling.py
    4. Buka http://127.0.0.1:5000 di browser untuk melihat hasil tracking.
"""

import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ------------------------------------------------------------------
# 1. Konfigurasi dasar
# ------------------------------------------------------------------
DATASET_PATH = os.getenv(
    "DATASET_PATH",
    os.path.join(os.path.dirname(__file__), "data_penjualan_preprocessing.csv"),
)
TARGET_COLUMN = "high_value_order"

# Tracking URI lokal (sesuai ketentuan kriteria 2 - Basic)
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Prediksi Penjualan Bernilai Tinggi")

# Autolog: otomatis mencatat parameter, metrik, dan model ke MLflow
# Tracking UI tanpa perlu logging manual (ketentuan Basic).
mlflow.sklearn.autolog()


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def main():
    df = load_data(DATASET_PATH)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="random_forest_basic"):
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
        )
        model.fit(X_train, y_train)

        # autolog otomatis menghitung & mencatat accuracy, precision,
        # recall, f1, confusion matrix, serta menyimpan model sebagai
        # artefak ke MLflow Tracking UI.
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)

        print(f"Train accuracy: {train_score:.4f}")
        print(f"Test accuracy : {test_score:.4f}")
        print("Selesai. Cek hasil tracking di http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
