# utils/metrics.py
"""
모델 평가 지표 계산 유틸리티.
"""

from typing import Optional
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def evaluate_model(
    model,
    data_loader,
    class_names: list[str],
    device: str = "cpu",
) -> dict:
    """
    모델을 평가하고 정확도, 분류 리포트, 혼동 행렬을 반환.

    Parameters
    ----------
    model : TransferLearningModel 또는 nn.Module
    data_loader : DataLoader
    class_names : list[str]
    device : str

    Returns
    -------
    dict : {accuracy, report, confusion_matrix, all_preds, all_labels}
    """
    device_ = torch.device(device)

    # TransferLearningModel 래퍼인 경우
    if hasattr(model, "model"):
        net = model.model
    else:
        net = model

    net.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device_)
            logits = net(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds)

    return {
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save_path: Optional[str | Path] = None,
    normalize: bool = False,
) -> plt.Figure:
    """혼동 행렬 시각화."""
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        fmt = "d"

    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names))))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")

    return fig


def compare_models(
    cnn_metrics: dict,
    proposed_metrics: dict,
) -> None:
    """두 모델의 주요 지표를 콘솔에 출력."""
    print("=" * 60)
    print(f"{'Model':<25} {'Accuracy':>10}")
    print("-" * 60)
    print(f"{'CNN (ResNet-50)':<25} {cnn_metrics['accuracy']:>10.4f}")
    print(f"{'Proposed (Transfer)':<25} {proposed_metrics['accuracy']:>10.4f}")
    improvement = (proposed_metrics["accuracy"] - cnn_metrics["accuracy"]) * 100
    print("-" * 60)
    print(f"정확도 향상: {improvement:+.2f}%")
    print("=" * 60)
