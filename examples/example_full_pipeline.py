#!/usr/bin/env python3
# examples/example_full_pipeline.py
"""
논문 전체 파이프라인 체험 예제 (크롤링 없이 합성 데이터로 실행)

실행 방법:
    cd image-classification-webcrawling
    python examples/example_full_pipeline.py

단계:
    1. 합성 데이터셋 생성 (실제 사용 시 크롤러로 대체)
    2. 전처리 파이프라인 실행 (증강 + 리사이징 + 품질평가)
    3. CNN 기준 모델 훈련
    4. 제안 모델 (전이학습) 훈련
    5. 결과 비교 그래프 저장
"""

import sys
import logging
import shutil
from pathlib import Path

import numpy as np
import cv2

# 프로젝트 루트를 sys.path 에 추가
sys.path.insert(0, str(Path(__file__).parents[1]))

from preprocessing.preprocessor import (
    DataAugmentor, ImageResizer, QualityEvaluator,
    build_dataloaders,
)
from models.transfer_model import TransferLearningModel
from utils.visualization import (
    plot_training_curves,
    plot_accuracy_comparison,
    plot_training_time_comparison,
    plot_augmentation_examples,
)
from utils.metrics import evaluate_model, compare_models, plot_confusion_matrix

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── 경로 ──────────────────────────────────────────────────────
ROOT      = Path(__file__).parents[1]
RAW_DIR   = ROOT / "data" / "raw_example"
PROC_DIR  = ROOT / "data" / "proc_example"
RESULT_DIR = ROOT / "results" / "example"
MODEL_DIR = ROOT / "saved_models"

# ── 예제 설정 ─────────────────────────────────────────────────
CATEGORIES   = ["dog", "cat", "bird"]
IMAGES_PER_CAT = 30   # 합성 이미지 수 (실제 사용 시 300+ 권장)
IMAGE_SIZE   = (224, 224)
BATCH_SIZE   = 8
STAGE1_EPOCHS = 2
STAGE2_EPOCHS = 2


# ════════════════════════════════════════════════════════════
#  Step 0. 합성 데이터 생성 (크롤러 대체용)
# ════════════════════════════════════════════════════════════
def create_synthetic_dataset() -> None:
    """카테고리별 랜덤 컬러 이미지를 합성 데이터로 생성."""
    logger.info("합성 데이터셋 생성 중...")
    rng = np.random.default_rng(42)

    # 카테고리별 대표 색상 (BGR)
    color_map = {
        "dog":  (rng.integers(100, 200), rng.integers(50, 120),  rng.integers(20, 80)),
        "cat":  (rng.integers(20, 80),   rng.integers(100, 200), rng.integers(50, 120)),
        "bird": (rng.integers(50, 120),  rng.integers(20, 80),   rng.integers(100, 200)),
    }

    for cat in CATEGORIES:
        cat_dir = RAW_DIR / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        base_color = np.array(color_map[cat], dtype=np.uint8)

        for i in range(IMAGES_PER_CAT):
            # 기본 색상에 노이즈 추가
            noise = rng.integers(-30, 30, (128, 128, 3), dtype=np.int16)
            img = np.clip(
                base_color.reshape(1, 1, 3).astype(np.int16) + noise, 0, 255
            ).astype(np.uint8)
            # 간단한 패턴 (원) 추가
            cx, cy = rng.integers(30, 98, 2)
            cv2.circle(img, (int(cx), int(cy)), rng.integers(10, 25),
                       (255, 255, 255), -1)
            cv2.imwrite(str(cat_dir / f"{cat}_{i:04d}.jpg"), img)

    logger.info("합성 데이터 생성 완료: %s", RAW_DIR)


# ════════════════════════════════════════════════════════════
#  Step 1. 전처리
# ════════════════════════════════════════════════════════════
def run_preprocessing() -> None:
    logger.info("\n──── Step 1: 전처리 ────")

    augmentor  = DataAugmentor(angles=[-10, 10])
    resizer    = ImageResizer(target_size=IMAGE_SIZE)
    evaluator  = QualityEvaluator(threshold=0.5)  # 합성 데이터용 낮은 임계값

    for cat in CATEGORIES:
        raw_cat_dir  = RAW_DIR / cat
        aug_tmp_dir  = PROC_DIR / "_tmp" / cat
        res_tmp_dir  = PROC_DIR / "_tmp_res" / cat
        final_dir    = PROC_DIR / "dataset" / cat

        # (a) 증강
        n = augmentor.augment_directory(raw_cat_dir, aug_tmp_dir)
        logger.info("[%s] 증강: %d 장", cat, n)

        # (b) 리사이징
        resizer.resize_directory(aug_tmp_dir, res_tmp_dir)

        # (c) 품질 평가
        result = evaluator.filter_directory(res_tmp_dir, final_dir)
        logger.info("[%s] 품질 평가: 통과 %d / 제거 %d",
                    cat, result["accepted"], result["rejected"])

    # 임시 폴더 삭제
    shutil.rmtree(PROC_DIR / "_tmp", ignore_errors=True)
    shutil.rmtree(PROC_DIR / "_tmp_res", ignore_errors=True)

    # 증강 예시 저장
    sample_img_path = RAW_DIR / CATEGORIES[0] / f"{CATEGORIES[0]}_0000.jpg"
    if sample_img_path.exists():
        sample = cv2.imread(str(sample_img_path))
        aug_list = DataAugmentor([-15, 15]).augment(sample)[1:]
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        plot_augmentation_examples(
            sample, aug_list,
            save_path=RESULT_DIR / "augmentation_example.png",
        )
        logger.info("증강 예시 저장: %s", RESULT_DIR / "augmentation_example.png")


# ════════════════════════════════════════════════════════════
#  Step 2. 데이터로더
# ════════════════════════════════════════════════════════════
def build_loaders():
    return build_dataloaders(
        dataset_dir=PROC_DIR / "dataset",
        batch_size=BATCH_SIZE,
        train_ratio=0.7,
        num_workers=0,   # 예제에서는 단일 프로세스
        seed=42,
    )


# ════════════════════════════════════════════════════════════
#  Step 3-4. 모델 훈련 및 비교
# ════════════════════════════════════════════════════════════
def train_and_compare(
    train_loader, val_loader, class_names: list[str]
) -> None:
    import time
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("디바이스: %s", device)

    num_classes = len(class_names)

    # ── CNN 기준 모델 ──────────────────────────────────────
    logger.info("\n──── Step 3: CNN 기준 모델 ────")
    # pretrained=True 로 설정 시 pytorch.org 에서 가중치를 다운로드합니다.
    # 인터넷이 제한된 환경에서는 pretrained=False 로 실행하세요.
    USE_PRETRAINED = False  # 환경에 맞게 True / False 변경
    cnn_model = TransferLearningModel(
        num_classes=num_classes, device=device,
        pretrained=USE_PRETRAINED, learning_rate=1e-4,
    )
    t0 = time.time()
    cnn_model.train_stage1(train_loader, val_loader, num_epochs=STAGE1_EPOCHS)
    cnn_avg_time = (time.time() - t0) / STAGE1_EPOCHS

    cnn_metrics = evaluate_model(cnn_model, val_loader, class_names, device=device)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cnn_model.save(MODEL_DIR / "example_cnn.pth")

    # ── 제안 모델 (전이학습) ────────────────────────────────
    logger.info("\n──── Step 4: 제안 모델 (전이학습 + Fine-tuning) ────")
    proposed_model = TransferLearningModel(
        num_classes=num_classes, device=device,
        pretrained=USE_PRETRAINED, learning_rate=1e-4,
    )
    t0 = time.time()
    history = proposed_model.fit(
        train_loader, val_loader,
        stage1_epochs=STAGE1_EPOCHS,
        stage2_epochs=STAGE2_EPOCHS,
        unfreeze_layers=1,
        fine_tune_lr=1e-5,
    )
    proposed_avg_time = (time.time() - t0) / (STAGE1_EPOCHS + STAGE2_EPOCHS)

    proposed_metrics = evaluate_model(proposed_model, val_loader, class_names, device=device)
    proposed_model.save(MODEL_DIR / "example_proposed.pth")

    # ── 결과 출력 ─────────────────────────────────────────
    compare_models(cnn_metrics, proposed_metrics)

    # ── 그래프 저장 ───────────────────────────────────────
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    plot_accuracy_comparison(
        cnn_metrics["accuracy"], proposed_metrics["accuracy"],
        save_path=RESULT_DIR / "accuracy_comparison.png",
    )
    plot_training_time_comparison(
        cnn_avg_time, proposed_avg_time,
        save_path=RESULT_DIR / "training_time_comparison.png",
    )
    plot_training_curves(history, save_path=RESULT_DIR / "training_curves.png")
    plot_confusion_matrix(
        proposed_metrics["confusion_matrix"],
        class_names,
        save_path=RESULT_DIR / "confusion_matrix.png",
        normalize=True,
    )

    logger.info("\n결과 그래프 저장 완료: %s", RESULT_DIR)
    logger.info("모델 저장 완료: %s", MODEL_DIR)


# ════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════
def main() -> None:
    logger.info("=" * 60)
    logger.info(" 웹 크롤링 + 전이학습 이미지 분류 - 전체 파이프라인 예제")
    logger.info("=" * 60)

    # 기존 실험 데이터 초기화
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    shutil.rmtree(PROC_DIR, ignore_errors=True)

    # Step 0: 합성 데이터 생성
    create_synthetic_dataset()

    # Step 1: 전처리
    run_preprocessing()

    # Step 2: 데이터로더
    train_loader, val_loader, class_names = build_loaders()
    logger.info(
        "훈련: %d샘플 / 검증: %d샘플 / 클래스: %s",
        len(train_loader.dataset),
        len(val_loader.dataset),
        class_names,
    )

    # Step 3-4: 훈련 및 비교
    train_and_compare(train_loader, val_loader, class_names)

    logger.info("\n모든 파이프라인 완료!")


if __name__ == "__main__":
    main()
