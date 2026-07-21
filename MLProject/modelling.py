"""
modelling.py
Kriteria 2 - Membangun Model Machine Learning (Basic)

Melatih model klasifikasi Scikit-Learn menggunakan dataset hasil
preprocessing dan mencatat eksperimen menggunakan MLflow autolog
tanpa hyperparameter tuning.

Cara menjalankan secara lokal:
    1. Jalankan MLflow UI:
         mlflow ui --port 5000

    2. Jalankan training:
         python modelling.py

    3. Buka:
         http://127.0.0.1:5000
"""

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# ------------------------------------------------------------------
# 1. Konfigurasi dasar
# ------------------------------------------------------------------

DATASET_PATH = os.getenv(
    "DATASET_PATH",
    os.path.join(
        os.path.dirname(__file__),
        "data_penjualan_preprocessing.csv",
    ),
)

TARGET_COLUMN = "high_value_order"
EXPERIMENT_NAME = "Prediksi Penjualan Bernilai Tinggi"
RUN_NAME = "random_forest_basic"

# Lokal menggunakan MLflow Server.
# GitHub Actions menggunakan MLFLOW_TRACKING_URI dari ci.yml.
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

mlflow.set_tracking_uri(TRACKING_URI)

# Autolog otomatis mencatat parameter, metrik, dan artefak model.
mlflow.sklearn.autolog()


def load_data(path: str) -> pd.DataFrame:
    """Membaca dataset hasil preprocessing."""

    return pd.read_csv(path)


def main():
    """Menjalankan training Random Forest dan MLflow Tracking."""

    df = load_data(DATASET_PATH)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Saat dijalankan melalui `mlflow run`, MLflow sudah membuat run.
    # Script cukup melanjutkan run tersebut agar tidak terjadi konflik.
    project_run_id = os.getenv("MLFLOW_RUN_ID")

    if project_run_id:
        run_context = mlflow.start_run(
            run_id=project_run_id,
        )
    else:
        # Digunakan saat menjalankan langsung: python modelling.py
        mlflow.set_experiment(EXPERIMENT_NAME)

        run_context = mlflow.start_run(
            run_name=RUN_NAME,
        )

    with run_context:
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
        )

        model.fit(X_train, y_train)

        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)

        print(f"Tracking URI  : {mlflow.get_tracking_uri()}")
        print(f"Train accuracy: {train_score:.4f}")
        print(f"Test accuracy : {test_score:.4f}")
        print("Training dan MLflow Tracking selesai.")


if __name__ == "__main__":
    main()