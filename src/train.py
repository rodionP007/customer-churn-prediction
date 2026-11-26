import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from .config import (
    DATA_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    ID_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    MODEL_PARAMS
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


def build_pipeline() -> Pipeline:
    """Build the model training pipeline."""

    return Pipeline(
        steps=[
            (
                "cleaning",
                FunctionTransformer(prepare_features)
            ),
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "model",
                RandomForestClassifier(
                    **MODEL_PARAMS,
                    random_state=RANDOM_STATE
                )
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
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }

    return metrics

def save_model(pipeline: Pipeline, threshold: float, metrics: dict) -> None:
    """Save the trained model and its metadata."""

    model_bundle = {
        "pipeline": pipeline,
        "threshold": threshold,
        "metrics": metrics
    }

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model_bundle, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")

def main() -> None:
    """Run the full model training workflow."""

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = build_pipeline()

    threshold = select_threshold(
        pipeline,
        X_train,
        y_train
    )

    pipeline = train_model(pipeline,X_train,y_train)

    metrics = evaluate_model(
        pipeline,
        X_test,
        y_test,
        threshold
    )

    print(f"Best threshold: {threshold:.2f}")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    save_model(pipeline, threshold, metrics)


if __name__ == "__main__":
    main()






