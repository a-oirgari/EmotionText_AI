import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)

from src.config import EMOTIONS


def compute_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1_macro": f1}


def print_report(y_true, y_pred):
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=EMOTIONS,
            zero_division=0)
    )


def plot_confusion_matrix(y_true, y_pred, title="Matrice de confusion", save_path=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=EMOTIONS, cmap="Blues", ax=ax, xticks_rotation=45
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    plt.show()


def plot_history(history, title="Courbes d'apprentissage", save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(history.history[metric], label="train")
        ax.plot(history.history[f"val_{metric}"], label="validation")
        ax.set_title(f"{title} - {metric}")
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    plt.show()