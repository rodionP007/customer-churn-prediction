from prometheus_client import Counter, Histogram

PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Total number of customer predictions",
    ["prediction"]
)

INFERENCE_DURATION = Histogram(
    "churn_inference_duration_seconds",
    "Time spent on model inference"
)