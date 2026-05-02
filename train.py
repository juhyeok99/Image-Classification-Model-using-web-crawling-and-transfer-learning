#!/usr/bin/env python3
# train.py
"""
전체 훈련 파이프라인 실행 스크립트.

사용 예:
    python train.py --dataset_dir data/dataset \
                    --categories dog cat \
                    --stage1_epochs 5 \
                    --stage2_epochs 5 \
                    --batch_size 32 \
                    --save_dir saved_models
"""

import argparse
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

import config
from preprocessing.preprocessor import build_dataloaders
from models.transfer_model import TransferLearningModel
from models.cnn_model import build_cnn
from utils.visualization import (
    plot_training_curves,
    plot_accuracy_comparison,
    plot_training_time_comparison,
)
from utils.metrics import evaluate_model, compare_models, plot_confusion_matrix

# ── 로깅 설정 ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="웹 크롤링 + 전이학습 이미지 분류 모델 훈련"
    )
    parser.add_argument("--dataset_dir", type=str, default="data/dataset",
                        help="전처리 완료 데이터셋 루트 경로")
    parser.add_argument("--save_dir", type=str, default="saved_models",
                        help="모델 저장 경로")
    parser.add_argument("--result_dir", type=str, default="results",
                        help="그래프/리포트 저장 경로")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--stage1_epochs", type=int, default=5,
                        help="Stage 1 (Feature Extraction) 에폭 수")
    parser.add_argument("--stage2_epochs", type=int, default=5,
                        help="Stage 2 (Fine-tuning) 에폭 수")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--fine_tune_lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze_layers", type=int, default=2,
                        help="Fine-tuning 시 언프리즈할 레이어 그룹 수")
    parser.add_argument("--train_ratio", type=float, default=config.TRAIN_RATIO)
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_pretrained", action="store_true",
                        help="사전학습 가중치 미사용 (CNN 비교 실험용)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    logger.info("디바이스: %s", args.device)
    logger.info("데이터셋 경로: %s", args.dataset_dir)

    # ── DataLoader ─────────────────────────────────────────
    train_loader, val_loader, class_names = build_dataloaders(
        dataset_dir=args.dataset_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    num_classes = len(class_names)
    logger.info("클래스: %s (%d개)", class_names, num_classes)
    logger.info(
        "훈련 샘플: %d  /  검증 샘플: %d",
        len(train_loader.dataset),
        len(val_loader.dataset),
    )

    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(args.save_dir)

    # ════════════════════════════════════════════════════════
    #  비교 실험 1: CNN (전이학습 미적용, 사전학습 가중치만)
    # ════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 55)
    logger.info("비교 모델: CNN (ResNet-50, fine-tuning 없음)")
    logger.info("=" * 55)

    cnn_model = TransferLearningModel(
        num_classes=num_classes,
        device=args.device,
        pretrained=True,
        dropout_rate=config.DROPOUT_RATE,
        learning_rate=args.lr,
    )

    t0 = time.time()
    cnn_model.train_stage1(train_loader, val_loader, num_epochs=args.stage1_epochs)
    cnn_train_time = (time.time() - t0) / args.stage1_epochs
    logger.info("CNN 평균 에폭 시간: %.1fs", cnn_train_time)

    cnn_metrics = evaluate_model(
        cnn_model, val_loader, class_names, device=args.device
    )
    cnn_model.save(save_dir / "cnn_model.pth")

    # ════════════════════════════════════════════════════════
    #  비교 실험 2: 제안 모델 (Stage1 + Fine-tuning Stage2)
    # ════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 55)
    logger.info("제안 모델: Transfer Learning + Fine-tuning")
    logger.info("=" * 55)

    proposed_model = TransferLearningModel(
        num_classes=num_classes,
        device=args.device,
        pretrained=True,
        dropout_rate=config.DROPOUT_RATE,
        learning_rate=args.lr,
    )

    t0 = time.time()
    history = proposed_model.fit(
        train_loader, val_loader,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        unfreeze_layers=args.unfreeze_layers,
        fine_tune_lr=args.fine_tune_lr,
    )
    proposed_train_time = (time.time() - t0) / (args.stage1_epochs + args.stage2_epochs)
    logger.info("제안 모델 평균 에폭 시간: %.1fs", proposed_train_time)

    proposed_metrics = evaluate_model(
        proposed_model, val_loader, class_names, device=args.device
    )
    proposed_model.save(save_dir / "proposed_model.pth")

    # ── 비교 출력 ──────────────────────────────────────────
    compare_models(cnn_metrics, proposed_metrics)
    print("\n[제안 모델 분류 리포트]")
    print(proposed_metrics["report"])

    # ── 그래프 저장 ────────────────────────────────────────
    plot_accuracy_comparison(
        cnn_metrics["accuracy"],
        proposed_metrics["accuracy"],
        save_path=result_dir / "accuracy_comparison.png",
    )
    plot_training_time_comparison(
        cnn_train_time,
        proposed_train_time,
        save_path=result_dir / "training_time_comparison.png",
    )
    plot_training_curves(
        history,
        save_path=result_dir / "training_curves.png",
    )
    plot_confusion_matrix(
        proposed_metrics["confusion_matrix"],
        class_names,
        save_path=result_dir / "confusion_matrix.png",
    )

    logger.info("모든 결과가 '%s' 에 저장되었습니다.", result_dir)


if __name__ == "__main__":
    main()
