# utils/visualization.py
"""
논문 Fig.7, Fig.8 - CNN / 전이학습 모델 레이어 시각화
논문 Fig.9, Fig.10, Fig.11 - 정확도·훈련시간·손실값 비교 그래프
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  # 헤드리스 환경 대응
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision import transforms
from PIL import Image


# ── 레이어 활성화 시각화 (Fig. 7, 8) ─────────────────────────
class LayerVisualizer:
    """
    특정 레이어의 피처맵을 격자 형태로 시각화.
    논문의 'CNN 모델 레이어 시각화' 재현.

    Parameters
    ----------
    model : nn.Module
        시각화 대상 모델.
    target_layer : nn.Module
        피처맵을 추출할 레이어.
    device : str
        "cuda" 또는 "cpu".
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: str = "cpu",
    ):
        self.model = model
        self.device = torch.device(device)
        self._activation: Optional[torch.Tensor] = None

        # Forward hook 등록
        target_layer.register_forward_hook(self._hook)

    def _hook(self, module, input, output):
        self._activation = output.detach()

    def visualize(
        self,
        image_path: str | Path,
        max_channels: int = 64,
        save_path: str | Path | None = None,
        title: str = "Feature Map Visualization",
    ) -> plt.Figure:
        """
        이미지를 모델에 통과시켜 레이어 피처맵을 시각화.

        Parameters
        ----------
        image_path : 입력 이미지 경로.
        max_channels : 시각화할 최대 채널 수.
        save_path : 저장 경로 (None 이면 저장 안 함).
        """
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        img = Image.open(str(image_path)).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            self.model(tensor)

        act = self._activation[0].cpu().numpy()  # (C, H, W)
        n_ch = min(act.shape[0], max_channels)
        cols = 8
        rows = (n_ch + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
        axes = np.array(axes).flatten()

        for i in range(n_ch):
            axes[i].imshow(act[i], cmap="viridis")
            axes[i].axis("off")
        for i in range(n_ch, len(axes)):
            axes[i].axis("off")

        fig.suptitle(title, fontsize=14)
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(save_path), dpi=150, bbox_inches="tight")

        return fig


# ── 학습 곡선 (Fig. 11) ───────────────────────────────────────
def plot_training_curves(
    history: dict[str, list],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    훈련 / 검증 손실 및 정확도 곡선 (Fig. 11 재현).
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 손실 곡선
    ax1.plot(epochs, history["train_loss"], "b-o", label="Training Loss")
    ax1.plot(epochs, history["val_loss"],   "r-o", label="Validation Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 정확도 곡선
    ax2.plot(epochs, history["train_acc"], "b-o", label="Training Acc")
    ax2.plot(epochs, history["val_acc"],   "r-o", label="Validation Acc")
    ax2.set_title("Training and Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")

    return fig


# ── 정확도 비교 막대그래프 (Fig. 9) ───────────────────────────
def plot_accuracy_comparison(
    cnn_acc: float,
    proposed_acc: float,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """CNN vs 제안 모델 정확도 비교 막대그래프."""
    fig, ax = plt.subplots(figsize=(6, 5))

    models = ["CNN (ResNet-50)", "Proposed Model"]
    accs   = [cnn_acc, proposed_acc]
    colors = ["#5B9BD5", "#ED7D31"]

    bars = ax.bar(models, accs, color=colors, width=0.4, edgecolor="black")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{acc:.4f}", ha="center", va="bottom", fontsize=12)

    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Comparison")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


# ── 훈련 시간 비교 막대그래프 (Fig. 10) ───────────────────────
def plot_training_time_comparison(
    cnn_time: float,
    proposed_time: float,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """CNN vs 제안 모델 평균 훈련시간 비교."""
    fig, ax = plt.subplots(figsize=(6, 5))

    models = ["CNN (ResNet-50)", "Proposed Model"]
    times  = [cnn_time, proposed_time]
    colors = ["#5B9BD5", "#ED7D31"]

    bars = ax.bar(models, times, color=colors, width=0.4, edgecolor="black")
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{t:.1f}s", ha="center", va="bottom", fontsize=12)

    ax.set_ylabel("Average Training Time (s)")
    ax.set_title("Average Training Time Comparison")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


# ── 데이터 증강 예시 이미지 (Fig. 4) ──────────────────────────
def plot_augmentation_examples(
    original: np.ndarray,
    augmented_list: list[np.ndarray],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """원본 + 증강 이미지 격자 출력."""
    all_imgs = [original] + augmented_list
    n = len(all_imgs)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).flatten()

    titles = ["Original"] + [f"Aug {i}" for i in range(1, n)]
    for ax, img, title in zip(axes, all_imgs, titles):
        # BGR → RGB 변환
        ax.imshow(img[:, :, ::-1] if img.ndim == 3 else img, cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    plt.suptitle("Data Augmentation Examples", fontsize=13)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig
