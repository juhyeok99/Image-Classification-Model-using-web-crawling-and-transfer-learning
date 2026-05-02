#!/usr/bin/env python3
# examples/example_preprocessing.py
"""
전처리 파이프라인 단독 실행 예제.

실행:
    python examples/example_preprocessing.py \
        --raw_dir data/raw \
        --output_dir data/processed \
        --image_size 224 224 \
        --quality_threshold 0.7
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from preprocessing.preprocessor import PreprocessingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def parse_args():
    parser = argparse.ArgumentParser(description="전처리 파이프라인")
    parser.add_argument("--raw_dir",    type=str, default="data/raw")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--image_size", type=int, nargs=2, default=[224, 224],
                        help="목표 이미지 크기 (W H)")
    parser.add_argument("--quality_threshold", type=float, default=0.7,
                        help="SSIM 품질 임계값")
    parser.add_argument("--augment_angles", type=float, nargs="*",
                        default=[-15, -10, -5, 5, 10, 15],
                        help="데이터 증강 회전 각도 목록")
    return parser.parse_args()


def main():
    args = parse_args()

    pipeline = PreprocessingPipeline(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        image_size=tuple(args.image_size),
        augment_angles=args.augment_angles,
        quality_threshold=args.quality_threshold,
    )

    print(f"전처리 시작: {args.raw_dir} → {args.output_dir}")
    summary = pipeline.run()

    print("\n=== 전처리 결과 ===")
    for cat, info in summary.items():
        print(f"  [{cat}] 증강: {info['augmented']}장  "
              f"| 통과: {info['accepted']}장  "
              f"| 제거: {info['rejected']}장")
    print(f"\n완료 데이터셋: {args.output_dir}/dataset/")


if __name__ == "__main__":
    main()
