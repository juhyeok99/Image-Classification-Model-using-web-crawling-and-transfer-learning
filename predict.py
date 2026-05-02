#!/usr/bin/env python3
# predict.py
"""
저장된 모델로 단일 이미지 또는 폴더 전체를 추론하는 스크립트.

사용 예:
    # 단일 이미지
    python predict.py --model saved_models/proposed_model.pth \
                      --input test_images/dog.jpg \
                      --classes dog cat bird

    # 폴더 전체
    python predict.py --model saved_models/proposed_model.pth \
                      --input test_images/ \
                      --classes dog cat bird \
                      --output results/predictions.csv
"""

import argparse
import csv
import logging
from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image

from models.transfer_model import TransferLearningModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(model_path: str, class_names: list[str], device: str) -> TransferLearningModel:
    model = TransferLearningModel(
        num_classes=len(class_names),
        device=device,
    )
    model.load(model_path)
    return model


def preprocess_image(image_path: str | Path) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    img = Image.open(str(image_path)).convert("RGB")
    return transform(img).unsqueeze(0)  # (1, 3, 224, 224)


def predict_image(
    model: TransferLearningModel,
    image_path: str | Path,
    class_names: list[str],
) -> dict:
    tensor = preprocess_image(image_path)
    preds, probs = model.predict(tensor)
    pred_idx = preds[0].item()
    confidence = probs[0][pred_idx].item()

    return {
        "file": Path(image_path).name,
        "predicted_class": class_names[pred_idx],
        "confidence": round(confidence, 4),
        "probabilities": {
            cls: round(probs[0][i].item(), 4)
            for i, cls in enumerate(class_names)
        },
    }


def collect_images(input_path: str | Path) -> list[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p] if p.suffix.lower() in VALID_EXTS else []
    return [f for f in p.rglob("*") if f.suffix.lower() in VALID_EXTS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="이미지 분류 추론")
    parser.add_argument("--model", required=True, help="학습된 모델 .pth 경로")
    parser.add_argument("--input", required=True, help="이미지 파일 또는 폴더 경로")
    parser.add_argument("--classes", nargs="+", required=True,
                        help="카테고리 이름 목록 (훈련 시 순서 그대로)")
    parser.add_argument("--output", type=str, default=None,
                        help="결과 저장 CSV 경로 (생략 시 콘솔 출력)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = load_model(args.model, args.classes, args.device)
    images = collect_images(args.input)

    if not images:
        logger.error("처리할 이미지를 찾지 못했습니다: %s", args.input)
        return

    results = []
    for img_path in images:
        result = predict_image(model, img_path, args.classes)
        results.append(result)
        logger.info(
            "%s → %s (%.2f%%)",
            result["file"],
            result["predicted_class"],
            result["confidence"] * 100,
        )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["file", "predicted_class", "confidence"]
            )
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "file": r["file"],
                    "predicted_class": r["predicted_class"],
                    "confidence": r["confidence"],
                })
        logger.info("결과 저장 완료: %s", out_path)


if __name__ == "__main__":
    main()
