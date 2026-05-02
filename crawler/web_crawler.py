# crawler/web_crawler.py
"""
논문 3.1절 - Web Crawler
Selenium + ChromeDriver 를 이용해 Google 이미지 검색에서
키워드(카테고리)에 해당하는 이미지를 자동 수집합니다.
"""

import os
import time
import base64
import urllib.request
import urllib.error
import logging
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    WebDriverException,
    NoSuchElementException,
    TimeoutException,
)

logger = logging.getLogger(__name__)


class GoogleImageCrawler:
    """
    Google 이미지 검색을 통해 키워드별 이미지를 수집하는 크롤러.

    Parameters
    ----------
    save_dir : str
        수집한 이미지를 저장할 루트 디렉터리.
    max_images : int
        카테고리당 최대 수집 이미지 수.
    scroll_pause : float
        스크롤 후 대기 시간(초).
    scroll_times : int
        페이지 스크롤 횟수 (많을수록 더 많은 이미지 노출).
    headless : bool
        True 이면 브라우저 창 없이 실행.
    chromedriver_path : str | None
        ChromeDriver 실행 파일 경로. None 이면 PATH 에서 자동 탐색.
    """

    GOOGLE_IMAGE_URL = (
        "https://www.google.com/search?tbm=isch&q={query}"
    )

    def __init__(
        self,
        save_dir: str = "data",
        max_images: int = 300,
        scroll_pause: float = 2.0,
        scroll_times: int = 10,
        headless: bool = True,
        chromedriver_path: str | None = None,
    ):
        self.save_dir = Path(save_dir)
        self.max_images = max_images
        self.scroll_pause = scroll_pause
        self.scroll_times = scroll_times
        self.headless = headless
        self.chromedriver_path = chromedriver_path

    # ── 드라이버 초기화 ──────────────────────────────────────
    def _build_driver(self) -> webdriver.Chrome:
        options = Options()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1920,1080")
        options.add_argument(
            "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )

        if self.chromedriver_path:
            service = Service(self.chromedriver_path)
            driver = webdriver.Chrome(service=service, options=options)
        else:
            driver = webdriver.Chrome(options=options)

        return driver

    # ── 스크롤 ───────────────────────────────────────────────
    def _scroll_page(self, driver: webdriver.Chrome) -> None:
        for i in range(self.scroll_times):
            driver.execute_script(
                "window.scrollTo(0, document.body.scrollHeight);"
            )
            time.sleep(self.scroll_pause)

            # "결과 더보기" 버튼이 있으면 클릭
            try:
                btn = driver.find_element(By.CSS_SELECTOR, ".mye4qd")
                btn.click()
                time.sleep(self.scroll_pause)
            except NoSuchElementException:
                pass

            logger.debug("스크롤 %d/%d 완료", i + 1, self.scroll_times)

    # ── 이미지 URL 수집 ──────────────────────────────────────
    def _collect_urls(self, driver: webdriver.Chrome) -> list[str]:
        thumbnails = driver.find_elements(By.CSS_SELECTOR, "img.Q4LuWd")
        logger.info("썸네일 %d 개 발견", len(thumbnails))

        urls: list[str] = []
        for thumb in thumbnails:
            if len(urls) >= self.max_images:
                break
            try:
                thumb.click()
                time.sleep(0.5)
                # 원본 이미지 패널
                actual = WebDriverWait(driver, 5).until(
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, "img.n3VNCb, img.iPVvYb")
                    )
                )
                src = actual.get_attribute("src")
                if src and src.startswith("http"):
                    urls.append(src)
            except (TimeoutException, WebDriverException):
                continue

        return urls

    # ── 이미지 저장 ──────────────────────────────────────────
    @staticmethod
    def _download_image(url: str, save_path: Path) -> bool:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            save_path.write_bytes(data)
            return True
        except Exception as exc:
            logger.warning("다운로드 실패 %s : %s", url, exc)
            return False

    # ── 퍼블릭 메서드 ────────────────────────────────────────
    def crawl(self, categories: list[str]) -> dict[str, int]:
        """
        여러 카테고리를 순서대로 크롤링하고 저장한 이미지 수를 반환.

        Parameters
        ----------
        categories : list[str]
            크롤링할 카테고리(키워드) 목록.

        Returns
        -------
        dict[str, int]
            {카테고리: 저장된 이미지 수}
        """
        results: dict[str, int] = {}
        driver = self._build_driver()

        try:
            for category in categories:
                count = self._crawl_category(driver, category)
                results[category] = count
                logger.info("[%s] 저장 완료: %d 장", category, count)
        finally:
            driver.quit()

        return results

    def _crawl_category(self, driver: webdriver.Chrome, category: str) -> int:
        category_dir = self.save_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        url = self.GOOGLE_IMAGE_URL.format(
            query=urllib.parse.quote(category)
        )
        driver.get(url)
        time.sleep(2)

        self._scroll_page(driver)
        urls = self._collect_urls(driver)

        saved = 0
        for idx, img_url in enumerate(urls):
            save_path = category_dir / f"{category}_{idx:04d}.jpg"
            if self._download_image(img_url, save_path):
                saved += 1

        return saved


# ── urllib.parse 임포트 누락 보완 ─────────────────────────────
import urllib.parse  # noqa: E402 (파일 상단 이동 권장)
