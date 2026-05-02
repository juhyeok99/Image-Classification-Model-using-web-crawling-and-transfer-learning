# models/cnn_model.py
"""
논문 3.2절 - 이미지 분류 모델 (CNN)
ResNet-50 을 전이학습의 기반(백본)으로 사용.
흑백 변환 없이 컬러 입력을 받도록 수정.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


class CNNClassifier(nn.Module):
    """
    ResNet-50 기반 이미지 분류 모델.

    구조
    ----
    ResNet-50 백본 (합성곱 + 맥스풀링 + 잔차 블록)
    → GlobalAveragePooling (Flatten)
    → Dropout
    → Dense (은닉층, ReLU)
    → Dense (출력층, Softmax)

    Parameters
    ----------
    num_classes : int
        분류할 카테고리 수.
    pretrained : bool
        ImageNet 사전학습 가중치 사용 여부.
    freeze_backbone : bool
        백본 레이어 동결 여부 (전이학습 시 True 권장).
    dropout_rate : float
        드롭아웃 비율.
    hidden_dim : int
        은닉층 뉴런 수.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.5,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ── 백본: ResNet-50 ─────────────────────────────────
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # FC 레이어 제거 → 특징 추출기로 사용
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        backbone_out_dim = 2048  # ResNet-50 출력 차원

        # ── 분류 헤드 ────────────────────────────────────────
        # Flatten → Dropout → Dense(ReLU) → Dense(Softmax)
        self.classifier = nn.Sequential(
            nn.Flatten(),                             # Flatten 층
            nn.Dropout(p=dropout_rate),
            nn.Linear(backbone_out_dim, hidden_dim),  # 은닉층
            nn.ReLU(inplace=True),                    # ReLU 활성화
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes),       # 출력층
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (B, 2048, 1, 1)
        logits = self.classifier(features)  # (B, num_classes)
        return logits                 # CrossEntropyLoss 에 logits 전달

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax 확률 반환."""
        return torch.softmax(self.forward(x), dim=1)

    # ── 백본 언프리즈 (Fine-tuning 단계) ──────────────────────
    def unfreeze_backbone(self, num_layers: int = 1) -> None:
        """
        백본의 마지막 num_layers 개 레이어 그룹을 언프리즈.
        Fine-tuning 단계에서 호출.
        """
        children = list(self.backbone.children())
        for child in children[-num_layers:]:
            for param in child.parameters():
                param.requires_grad = True

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_cnn(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.5,
) -> CNNClassifier:
    """CNNClassifier 생성 헬퍼."""
    model = CNNClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
    )
    return model
