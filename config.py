# config.py
# 프로젝트 전체 설정값 모음

import os

# ── 경로 ──────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "saved_models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

for d in [DATA_DIR, MODEL_DIR, RESULT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── 크롤러 ────────────────────────────────────────────────
CRAWL_MAX_IMAGES  = 300        # 카테고리당 최대 수집 이미지 수
CRAWL_SCROLL_PAUSE = 2.0       # 페이지 스크롤 대기 시간(초)
CRAWL_SCROLL_TIMES = 10        # 스크롤 횟수

# ── 전처리 ────────────────────────────────────────────────
IMAGE_SIZE    = (224, 224)     # 모델 입력 크기 (H, W)
AUGMENT_ANGLE = 15             # 회전 최대 각도(±도)
QUALITY_THRESHOLD = 0.7        # SSIM 품질 임계값 (이하면 제거)

# ── 학습 ──────────────────────────────────────────────────
BATCH_SIZE    = 32
NUM_EPOCHS    = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4
TRAIN_RATIO   = 0.7            # 훈련 : 검증 = 7 : 3
NUM_WORKERS   = 4
DROPOUT_RATE  = 0.5

# ── 모델 ──────────────────────────────────────────────────
PRETRAINED    = True           # ImageNet 사전학습 가중치 사용 여부
FREEZE_LAYERS = True           # 전이학습 시 하위층 동결 여부

# ── 기타 ──────────────────────────────────────────────────
RANDOM_SEED   = 42
DEVICE        = "cuda"         # "cuda" or "cpu"  (자동 폴백 처리는 train.py에서)
