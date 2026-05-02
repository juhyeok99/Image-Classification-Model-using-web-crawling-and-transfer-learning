#!/usr/bin/env python3
# examples/example_crawl.py
"""
웹 크롤러 단독 실행 예제.

사용 전 준비사항:
    pip install selenium
    ChromeDriver 설치 (Chrome 버전 일치)
    https://chromedriver.chromium.org/downloads

실행:
    python examples/example_crawl.py --categories dog cat bird --max_images 100
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from crawler.web_crawler import GoogleImageCrawler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Google 이미지 크롤러")
    parser.add_argument(
        "--categories", nargs="+", default=["dog", "cat"],
        help="수집할 카테고리(키워드) 목록",
    )
    parser.add_argument(
        "--max_images", type=int, default=100,
        help="카테고리당 최대 수집 이미지 수",
    )
    parser.add_argument(
        "--save_dir", type=str, default="data/raw",
        help="이미지 저장 루트 디렉터리",
    )
    parser.add_argument(
        "--chromedriver", type=str, default=None,
        help="ChromeDriver 실행 파일 경로 (PATH 에 있으면 생략 가능)",
    )
    parser.add_argument(
        "--no_headless", action="store_true",
        help="브라우저 창 표시 (디버깅 용)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    crawler = GoogleImageCrawler(
        save_dir=args.save_dir,
        max_images=args.max_images,
        scroll_pause=2.0,
        scroll_times=8,
        headless=not args.no_headless,
        chromedriver_path=args.chromedriver,
    )

    print(f"크롤링 시작: {args.categories}")
    results = crawler.crawl(args.categories)

    print("\n=== 크롤링 결과 ===")
    for cat, count in results.items():
        print(f"  {cat}: {count}장 저장")
    print(f"\n저장 경로: {args.save_dir}")


if __name__ == "__main__":
    main()
