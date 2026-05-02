# models/transfer_model.py
"""
논문 3.2절 - 전이학습 분류 모델 (Proposed Model)

사전 학습된 CNN(ResNet-50)의 가중치를 공유하고,
Fine-tuning 으로 새로운 카테고리에 맞게 미세 조정.

학습 단계
---------
Stage 1 (Feature Extraction) : 백본 동결 → 분류 헤드만 학습
Stage 2 (Fine-tuning)        : 백본 일부 언프리즈 → 전체 미세 조정
"""

import copy
import logging
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .cnn_model import CNNClassifier, build_cnn

logger = logging.getLogger(__name__)


class TransferLearningModel:
    """
    전이학습 이미지 분류 모델 (Wrapper).

    Parameters
    ----------
    num_classes : int
        분류 카테고리 수.
    device : str
        "cuda" 또는 "cpu".
    pretrained : bool
        ImageNet 사전학습 사용 여부.
    dropout_rate : float
        드롭아웃 비율.
    learning_rate : float
        초기 학습률.
    weight_decay : float
        L2 정규화 계수.
    """

    def __init__(
        self,
        num_classes: int,
        device: str = "cpu",
        pretrained: bool = True,
        dropout_rate: float = 0.5,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
    ):
        self.num_classes = num_classes
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.lr = learning_rate
        self.weight_decay = weight_decay

        # 모델 생성
        self.model: CNNClassifier = build_cnn(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=True,   # Stage 1: 백본 동결
            dropout_rate=dropout_rate,
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.history: dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "epoch_time": [],
        }

    # ── 내부 유틸 ──────────────────────────────────────────
    def _build_optimizer(self, lr: float) -> optim.Optimizer:
        return optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=self.weight_decay,
        )

    def _run_epoch(
        self,
        loader: DataLoader,
        optimizer: Optional[optim.Optimizer],
        training: bool,
    ) -> tuple[float, float]:
        """한 에폭 실행 후 (loss, accuracy) 반환."""
        self.model.train() if training else self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                if training and optimizer:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item() * images.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += images.size(0)

        return total_loss / total, correct / total

    # ── Stage 1: Feature Extraction ───────────────────────
    def train_stage1(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 5,
    ) -> None:
        """백본 동결 상태에서 분류 헤드만 학습."""
        logger.info("─── Stage 1: Feature Extraction (백본 동결) ───")
        optimizer = self._build_optimizer(self.lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self._run_epoch(train_loader, optimizer, training=True)
            va_loss, va_acc = self._run_epoch(val_loader, None, training=False)
            elapsed = time.time() - t0
            scheduler.step()

            self._log_epoch(epoch, num_epochs, tr_loss, tr_acc, va_loss, va_acc, elapsed)

    # ── Stage 2: Fine-tuning ───────────────────────────────
    def train_stage2(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 5,
        unfreeze_layers: int = 2,
        fine_tune_lr: float = 1e-5,
    ) -> None:
        """
        백본 일부 언프리즈 후 전체 미세 조정(Fine-tuning).

        Parameters
        ----------
        unfreeze_layers : int
            언프리즈할 ResNet 레이어 그룹 수 (마지막부터).
        fine_tune_lr : float
            Fine-tuning 학습률 (일반적으로 Stage 1 보다 작게).
        """
        logger.info("─── Stage 2: Fine-tuning (백본 %d 레이어 언프리즈) ───", unfreeze_layers)
        self.model.unfreeze_backbone(num_layers=unfreeze_layers)

        optimizer = self._build_optimizer(fine_tune_lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        best_val_acc = 0.0
        best_weights = None

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self._run_epoch(train_loader, optimizer, training=True)
            va_loss, va_acc = self._run_epoch(val_loader, None, training=False)
            elapsed = time.time() - t0
            scheduler.step()

            self._log_epoch(epoch, num_epochs, tr_loss, tr_acc, va_loss, va_acc, elapsed)

            # 최고 모델 보존
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_weights = copy.deepcopy(self.model.state_dict())

        if best_weights:
            self.model.load_state_dict(best_weights)
            logger.info("최고 검증 정확도 %.4f 모델 복원 완료", best_val_acc)

    # ── 통합 훈련 ──────────────────────────────────────────
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        stage1_epochs: int = 5,
        stage2_epochs: int = 5,
        unfreeze_layers: int = 2,
        fine_tune_lr: float = 1e-5,
    ) -> dict[str, list]:
        """
        Stage 1 → Stage 2 순서로 전체 훈련 수행.

        Returns
        -------
        dict : 학습 히스토리
        """
        logger.info(
            "훈련 시작 | 클래스 수: %d | 학습가능 파라미터: %s",
            self.num_classes,
            f"{self.model.count_trainable_params():,}",
        )
        self.train_stage1(train_loader, val_loader, stage1_epochs)
        self.train_stage2(train_loader, val_loader, stage2_epochs,
                          unfreeze_layers, fine_tune_lr)
        return self.history

    # ── 추론 ───────────────────────────────────────────────
    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        images : Tensor (B, C, H, W)

        Returns
        -------
        (predicted_classes, probabilities)
        """
        self.model.eval()
        images = images.to(self.device)
        probs = self.model.predict_proba(images)
        preds = probs.argmax(dim=1)
        return preds.cpu(), probs.cpu()

    # ── 모델 저장 / 불러오기 ──────────────────────────────
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "num_classes": self.num_classes,
            "history": self.history,
        }, str(path))
        logger.info("모델 저장: %s", path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(str(path), map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.history = ckpt.get("history", self.history)
        logger.info("모델 불러오기 완료: %s", path)

    # ── 로그 ───────────────────────────────────────────────
    def _log_epoch(
        self, epoch, total, tr_loss, tr_acc, va_loss, va_acc, elapsed
    ) -> None:
        self.history["train_loss"].append(tr_loss)
        self.history["val_loss"].append(va_loss)
        self.history["train_acc"].append(tr_acc)
        self.history["val_acc"].append(va_acc)
        self.history["epoch_time"].append(elapsed)

        logger.info(
            "Epoch [%d/%d]  "
            "Train Loss: %.4f  Acc: %.4f  |  "
            "Val Loss: %.4f  Acc: %.4f  |  "
            "Time: %.1fs",
            epoch, total, tr_loss, tr_acc, va_loss, va_acc, elapsed,
        )
