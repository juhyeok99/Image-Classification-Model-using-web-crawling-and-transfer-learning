# preprocessing/preprocessor.py
"""
논문 3.1절 - 전처리 모델 (Data Pre-processing)

단계
----
(a) Data Augmentation  : 이미지 회전으로 데이터 증강
(b) Image Resizing     : 바이큐빅(확대) / 영역(축소) 보간법으로 크기 통일
(c) Quality Evaluation : SSIM 기반 품질 평가 후 저품질 이미지 제거
"""

import os
import logging
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
#  (a) Data Augmentation
# ════════════════════════════════════════════════════════════════
class DataAugmentor:
    """
    이미지를 회전시켜 데이터 증강.
    (논문: 확대/축소는 (b) 리사이징 단계와 중복되므로 제외)

    Parameters
    ----------
    angles : list[float]
        회전 각도 목록. 예) [-15, -10, -5, 5, 10, 15]
    """

    def __init__(self, angles: list[float] | None = None):
        self.angles = angles or [-15, -10, -5, 5, 10, 15]

    def augment(self, image: np.ndarray) -> list[np.ndarray]:
        """원본 이미지 + 회전 이미지 리스트를 반환."""
        h, w = image.shape[:2]
        cx, cy = w // 2, h // 2
        augmented = [image]

        for angle in self.angles:
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            rotated = cv2.warpAffine(image, M, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT)
            augmented.append(rotated)

        return augmented

    def augment_directory(
        self,
        src_dir: str | Path,
        dst_dir: str | Path,
    ) -> int:
        """
        src_dir 의 모든 이미지에 증강을 적용해 dst_dir 에 저장.

        Returns
        -------
        int : 저장된 총 이미지 수
        """
        src_dir = Path(src_dir)
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        saved = 0
        for img_path in src_dir.glob("*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            for idx, aug_img in enumerate(self.augment(img)):
                save_path = dst_dir / f"{img_path.stem}_aug{idx}{img_path.suffix}"
                cv2.imwrite(str(save_path), aug_img)
                saved += 1

        logger.info("증강 완료: %d 장 저장 → %s", saved, dst_dir)
        return saved


# ════════════════════════════════════════════════════════════════
#  (b) Image Resizing & Interpolation
# ════════════════════════════════════════════════════════════════
class ImageResizer:
    """
    논문: 바이큐빅 보간법(확대) / 영역 보간법(축소) 적용.

    Parameters
    ----------
    target_size : tuple[int, int]
        (width, height) 목표 크기.
    """

    def __init__(self, target_size: tuple[int, int] = (224, 224)):
        self.target_size = target_size  # (W, H)

    def resize(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        tw, th = self.target_size

        if w < tw or h < th:
            # 확대: 바이큐빅 보간법
            interpolation = cv2.INTER_CUBIC
        else:
            # 축소: 영역 보간법
            interpolation = cv2.INTER_AREA

        resized = cv2.resize(image, self.target_size, interpolation=interpolation)
        return resized

    def resize_directory(
        self,
        src_dir: str | Path,
        dst_dir: str | Path,
    ) -> int:
        src_dir = Path(src_dir)
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        saved = 0
        for img_path in src_dir.glob("*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            resized = self.resize(img)
            cv2.imwrite(str(dst_dir / img_path.name), resized)
            saved += 1

        logger.info("리사이징 완료: %d 장 저장 → %s", saved, dst_dir)
        return saved


# ════════════════════════════════════════════════════════════════
#  (c) Quality Evaluation (SSIM 기반)
# ════════════════════════════════════════════════════════════════
class QualityEvaluator:
    """
    논문: 보간 전후 SSIM 비교로 원본 특징 보존 여부 평가.
    임계값 미달 이미지는 제거.

    Parameters
    ----------
    threshold : float
        SSIM 임계값 (0 ~ 1). 이 값 미만이면 저품질로 판단.
    target_size : tuple[int, int]
        비교용 리사이징 크기 (W, H).
    """

    def __init__(
        self,
        threshold: float = 0.7,
        target_size: tuple[int, int] = (224, 224),
    ):
        self.threshold = threshold
        self.resizer = ImageResizer(target_size)

    def evaluate(self, image: np.ndarray) -> tuple[float, bool]:
        """
        원본 → 리사이징 → 원본 크기 복원 후 SSIM 계산.

        Returns
        -------
        (ssim_score, is_acceptable)
        """
        h, w = image.shape[:2]
        resized = self.resizer.resize(image)
        restored = cv2.resize(resized, (w, h), interpolation=cv2.INTER_CUBIC)

        # SSIM 은 그레이스케일로 계산
        gray_orig = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_rest = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)

        score = ssim(gray_orig, gray_rest, data_range=gray_orig.max() - gray_orig.min())
        return float(score), score >= self.threshold

    def filter_directory(
        self,
        src_dir: str | Path,
        dst_dir: str | Path,
    ) -> dict[str, int]:
        """
        src_dir 이미지를 품질 평가 후 통과한 이미지만 dst_dir 에 복사.

        Returns
        -------
        dict : {"accepted": n, "rejected": m}
        """
        src_dir = Path(src_dir)
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        accepted = rejected = 0
        for img_path in src_dir.glob("*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                rejected += 1
                continue
            score, ok = self.evaluate(img)
            if ok:
                shutil.copy(str(img_path), str(dst_dir / img_path.name))
                accepted += 1
            else:
                logger.debug("품질 미달 제거 (SSIM=%.3f): %s", score, img_path.name)
                rejected += 1

        logger.info(
            "품질 평가 완료: 통과 %d / 제거 %d", accepted, rejected
        )
        return {"accepted": accepted, "rejected": rejected}


# ════════════════════════════════════════════════════════════════
#  통합 파이프라인
# ════════════════════════════════════════════════════════════════
class PreprocessingPipeline:
    """
    (a) Augmentation → (b) Resizing → (c) Quality Evaluation
    세 단계를 하나의 파이프라인으로 묶음.

    Parameters
    ----------
    raw_dir : str | Path
        웹 크롤러가 저장한 원본 이미지 루트 (하위에 카테고리 폴더).
    output_dir : str | Path
        전처리 완료 데이터셋 저장 루트.
    image_size : tuple[int, int]
        목표 이미지 크기 (W, H).
    augment_angles : list[float] | None
        회전 각도 목록.
    quality_threshold : float
        SSIM 품질 임계값.
    """

    def __init__(
        self,
        raw_dir: str | Path,
        output_dir: str | Path,
        image_size: tuple[int, int] = (224, 224),
        augment_angles: list[float] | None = None,
        quality_threshold: float = 0.7,
    ):
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)

        self.augmentor = DataAugmentor(angles=augment_angles)
        self.resizer = ImageResizer(target_size=image_size)
        self.evaluator = QualityEvaluator(
            threshold=quality_threshold, target_size=image_size
        )

    def run(self) -> dict[str, dict]:
        """
        raw_dir 내 모든 카테고리 폴더에 파이프라인 실행.

        Returns
        -------
        dict : {카테고리: {"augmented": n, "accepted": m, "rejected": k}}
        """
        summary: dict[str, dict] = {}

        for cat_dir in self.raw_dir.iterdir():
            if not cat_dir.is_dir():
                continue
            category = cat_dir.name
            logger.info("=== 카테고리 처리 시작: %s ===", category)

            # 임시 디렉터리
            aug_tmp = self.output_dir / "_tmp_aug" / category
            res_tmp = self.output_dir / "_tmp_res" / category

            # (a) 증강
            n_aug = self.augmentor.augment_directory(cat_dir, aug_tmp)

            # (b) 리사이징
            self.resizer.resize_directory(aug_tmp, res_tmp)

            # (c) 품질 평가
            final_dir = self.output_dir / "dataset" / category
            result = self.evaluator.filter_directory(res_tmp, final_dir)

            summary[category] = {"augmented": n_aug, **result}

        # 임시 디렉터리 삭제
        shutil.rmtree(self.output_dir / "_tmp_aug", ignore_errors=True)
        shutil.rmtree(self.output_dir / "_tmp_res", ignore_errors=True)

        return summary


# ════════════════════════════════════════════════════════════════
#  PyTorch Dataset
# ════════════════════════════════════════════════════════════════
class ImageDataset(Dataset):
    """
    전처리 완료 이미지 폴더를 PyTorch Dataset 으로 래핑.

    Parameters
    ----------
    root_dir : str | Path
        카테고리별 서브 폴더를 포함한 루트 경로.
    transform : transforms.Compose | None
        PyTorch 변환 파이프라인.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(
        self,
        root_dir: str | Path,
        transform: Optional[transforms.Compose] = None,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform or self._default_transform()
        self.classes, self.class_to_idx = self._find_classes()
        self.samples = self._make_dataset()

    @staticmethod
    def _default_transform() -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _find_classes(self) -> tuple[list[str], dict[str, int]]:
        classes = sorted(
            d.name for d in self.root_dir.iterdir() if d.is_dir()
        )
        class_to_idx = {c: i for i, c in enumerate(classes)}
        return classes, class_to_idx

    def _make_dataset(self) -> list[tuple[Path, int]]:
        samples = []
        for cls in self.classes:
            cls_dir = self.root_dir / cls
            for img_path in cls_dir.glob("*"):
                if img_path.suffix.lower() in self.EXTENSIONS:
                    samples.append((img_path, self.class_to_idx[cls]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(str(img_path)).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_dataloaders(
    dataset_dir: str | Path,
    batch_size: int = 32,
    train_ratio: float = 0.7,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """
    데이터셋 디렉터리를 읽어 훈련 / 검증 DataLoader 를 반환.

    Returns
    -------
    (train_loader, val_loader, class_names)
    """
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    full_dataset = ImageDataset(dataset_dir, transform=train_tf)
    n_train = int(len(full_dataset) * train_ratio)
    n_val = len(full_dataset) - n_train

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        full_dataset, [n_train, n_val], generator=generator
    )

    # 검증 세트는 증강 없는 transform 적용
    val_set.dataset.transform = val_tf

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, full_dataset.classes
