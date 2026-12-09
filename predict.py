import sys
import pandas as pd

from src.predict import load_model, predict

from src.config import MODEL_PATH

def main() -> None:
    """Run batch prediction from a CSV file."""

    if len(sys.argv) != 2:
        print("Usage: python predict.py <input_csv>")
        sys.exit(1)

    input_path = sys.argv[1]

    df = pd.read_csv(input_path)

    customer_ids = df["customerID"] if "customerID" in df.columns else None

    X = df.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    )

    model_bundle = load_model(MODEL_PATH)

    predictions = predict(X, model_bundle)

    if customer_ids is not None:
        predictions.insert(0, "customerID", customer_ids)

    print(predictions.head())


if __name__ == "__main__":
    main()