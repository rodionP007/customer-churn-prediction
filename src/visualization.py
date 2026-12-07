import matplotlib.pyplot as plt

from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay
)


def plot_roc_curve(y_true, y_proba):

    fig, ax = plt.subplots(figsize=(8, 6))

    RocCurveDisplay.from_predictions(
        y_true,
        y_proba,
        ax=ax
    )

    ax.set_title("ROC Curve")

    fig.tight_layout()

    return fig


def plot_precision_recall_curve(y_true, y_proba):

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_predictions(
        y_true,
        y_proba,
        ax=ax
    )

    ax.set_title("Precision-Recall Curve")

    fig.tight_layout()

    return fig


def plot_confusion_matrix(y_true, y_pred):

    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Confusion Matrix")

    fig.tight_layout()

    return fig