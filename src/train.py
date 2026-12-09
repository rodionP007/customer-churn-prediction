import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

import mlflow
from time import perf_counter

from src.tracking import (
    setup_tracking,
    log_parameters,
    log_metrics,
    log_artifact,
    log_figure,
    log_model
)

from src.visualization import (
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_confusion_matrix
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from .config import (
    DATA_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    ID_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    MODEL_NAME,
    MODEL_PARAMS,
    EXCLUDED_FEATURES,
    MODEL_FEATURE_COLUMNS,
    CLASSIFICATION_THRESHOLD,
    MODEL_CONFIG_PATH,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from .preprocessing import (
    prepare_features,
    build_preprocessor
)

def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the dataset and separate features and target."""

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN])

    y = df[TARGET_COLUMN].map({
        "No": 0,
        "Yes": 1
    })

    if y.isna().any():
        raise ValueError("Target contains missing or unexpected values.")
    if X.isna().all().any():
        raise ValueError("Some features contain only missing values.")
    
    return X, y

def split_data(X, y):
    """Split data into training and test sets."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


def build_pipeline(model_params: dict, excluded_features: list[str]) -> Pipeline:
    """Build the model training pipeline."""

    return Pipeline(
        steps=[
            (
                "cleaning",
                FunctionTransformer(prepare_features)
            ),
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features=NUMERIC_FEATURES,
                    categorical_features=CATEGORICAL_FEATURES,
                    excluded_features=excluded_features
                )
            ),
            (
                "model",
                CatBoostClassifier(**model_params)
            )
        ]
    )

def train_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Train the model pipeline."""

    pipeline.fit(X_train, y_train)

    return pipeline


def select_threshold(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> float:
    """Select the classification threshold using OOF predictions."""
    
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    oof_proba = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    thresholds = np.arange(10, 91) / 100

    scores = []

    for threshold in thresholds:

        y_pred = (oof_proba >= threshold).astype(int)

        score = f1_score(y_train, y_pred)

        scores.append(score)

    best_threshold = thresholds[np.argmax(scores)]

    return float(best_threshold)


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> dict:
    """Evaluate the model on the test dataset."""

    y_proba = pipeline.predict_proba(X_test)[:, 1]

    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "average_precision": average_precision_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }

    return metrics, y_proba, y_pred

def save_model(pipeline: Pipeline, threshold: float, metrics: dict) -> None:
    """Save the trained model and its metadata."""

    model_bundle = {
        "model_name": MODEL_NAME,
        "pipeline": pipeline,
        "threshold": threshold,
        "metrics": metrics,
        "features": MODEL_FEATURE_COLUMNS,
        "excluded_features": EXCLUDED_FEATURES,
        "model_params": MODEL_PARAMS
    }

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model_bundle, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")

    return model_bundle

def main() -> None:
    """Run the full model training workflow."""

    setup_tracking()
    with mlflow.start_run(run_name=MODEL_NAME):
        log_parameters({
            "model_name": MODEL_NAME,
            "threshold": CLASSIFICATION_THRESHOLD,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "excluded_features": EXCLUDED_FEATURES,
            **MODEL_PARAMS
        })

        X, y = load_data()

        X_train, X_test, y_train, y_test = split_data(X, y)

        log_parameters({
            "train_size": len(X_train),
            "test_samples": len(X_test),
            "n_features": len(MODEL_FEATURE_COLUMNS)
        })

        pipeline = build_pipeline(
            MODEL_PARAMS,
            EXCLUDED_FEATURES
        )

        threshold = CLASSIFICATION_THRESHOLD

        ######
        start_time = perf_counter()

        pipeline = train_model(
            pipeline,
            X_train,
            y_train
        )

        training_time = perf_counter() - start_time
        ###########


        mlflow.log_metric("training_time", training_time)


        metrics, y_proba, y_pred = evaluate_model(
            pipeline,
            X_test,
            y_test,
            threshold
        )

        log_metrics(metrics)

        log_figure(
            plot_roc_curve(y_test, y_proba),
            "plots/roc_curve.png"
        )

        log_figure(
            plot_precision_recall_curve(y_test, y_proba),
            "plots/precision_recall_curve.png"
        )

        log_figure(
            plot_confusion_matrix(y_test, y_pred),
            "plots/confusion_matrix.png"
        )
        print(f"Model: {MODEL_NAME}")
        print(f"Threshold: {threshold:.2f}")

        for name, value in metrics.items():
            print(f"{name}: {value}")

        model_bundle = save_model(pipeline, threshold, metrics)

        X_sample = X_train[MODEL_FEATURE_COLUMNS].head(5)

        model_info = log_model(model_bundle, X_sample)

        print(f"Model URI: {model_info.model_uri}")

        log_artifact(MODEL_PATH)
        log_artifact(MODEL_CONFIG_PATH)

        mlflow.log_dict(
            {"confusion_matrix": metrics["confusion_matrix"]},
            "confusion_matrix.json"
        )


if __name__ == "__main__":
    main()






