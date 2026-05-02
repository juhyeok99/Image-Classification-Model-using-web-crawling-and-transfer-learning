# 웹 크롤링과 전이학습을 활용한 이미지 분류 모델

> **논문**: 이주혁, 김미희, "웹 크롤링과 전이학습을 활용한 이미지 분류 모델,"  
> *j.inst.Korean.electr.electron.eng.* Vol.26, No.4, pp.639~646, December 2022  
> DOI: [10.7471/ikeee.2022.26.4.639](https://doi.org/10.7471/ikeee.2022.26.4.639)

---

## 개요

딥러닝 이미지 분류를 위한 대용량 데이터셋 구축 문제를 **웹 크롤링**으로 해결하고,  
**전이학습(ResNet-50)** 으로 적은 훈련 시간과 높은 정확도를 달성하는 경량화 모델 구현입니다.

### 주요 특징

| 논문 구성 | 구현 내용 |
|-----------|-----------|
| 웹 크롤러 | Selenium + ChromeDriver로 Google 이미지 자동 수집 |
| 데이터 증강 | 회전(±15°) 기반 Data Augmentation |
| 이미지 리사이징 | 바이큐빅(확대) / 영역(축소) 보간법 |
| 품질 평가 | SSIM 기반 저품질 이미지 자동 제거 |
| 기반 모델 | ResNet-50 (합성곱 + MaxPooling + Flatten + ReLU) |
| 전이학습 | Stage 1(헤드 학습) → Stage 2(Fine-tuning) |
| 과적합 방지 | Dropout |

---

## 폴더 구조

```
image-classification-webcrawling/
├── config.py                    # 전체 하이퍼파라미터 설정
├── train.py                     # 훈련 메인 스크립트
├── predict.py                   # 추론 스크립트
├── requirements.txt
├── crawler/
│   └── web_crawler.py           # Google 이미지 크롤러
├── preprocessing/
│   └── preprocessor.py          # 증강 / 리사이징 / 품질평가 / DataLoader
├── models/
│   ├── cnn_model.py             # ResNet-50 기반 CNN 분류 모델
│   └── transfer_model.py        # 전이학습 래퍼 (Stage1 + Fine-tuning)
├── utils/
│   ├── visualization.py         # 레이어 시각화, 학습 곡선 그래프
│   └── metrics.py               # 정확도, 혼동 행렬, 모델 비교
├── examples/
│   ├── example_full_pipeline.py # 전체 파이프라인 체험 (합성 데이터)
│   ├── example_crawl.py         # 크롤러 단독 실행
│   └── example_preprocessing.py # 전처리 단독 실행
└── data/
    ├── raw/                     # 크롤러 저장 원본 이미지
    └── processed/               # 전처리 완료 데이터셋
```

---

## 설치

```bash
# 1. 저장소 클론
git clone https://github.com/<your-username>/image-classification-webcrawling.git
cd image-classification-webcrawling

# 2. 가상환경 생성 (권장)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. 패키지 설치
pip install -r requirements.txt

# 4. ChromeDriver 설치 (크롤러 사용 시)
#    Chrome 버전 확인 후 동일 버전 설치:
#    https://chromedriver.chromium.org/downloads
```

---

## 빠른 시작

### 1. 전체 파이프라인 예제 실행 (크롤링 없이 합성 데이터로 테스트)

```bash
python examples/example_full_pipeline.py
```

실행 결과:
- `results/example/` 에 정확도 비교 / 훈련 곡선 / 혼동 행렬 그래프 저장
- `saved_models/` 에 CNN 및 제안 모델 `.pth` 저장

---

### 2. 실제 데이터 수집 (크롤러)

```bash
python examples/example_crawl.py \
    --categories dog cat bird \
    --max_images 300 \
    --save_dir data/raw
```

---

### 3. 전처리

```bash
python examples/example_preprocessing.py \
    --raw_dir data/raw \
    --output_dir data/processed \
    --quality_threshold 0.7
```

---

### 4. 모델 훈련

```bash
python train.py \
    --dataset_dir data/processed/dataset \
    --stage1_epochs 5 \
    --stage2_epochs 5 \
    --batch_size 32 \
    --save_dir saved_models
```

---

### 5. 추론

```bash
# 단일 이미지
python predict.py \
    --model saved_models/proposed_model.pth \
    --input test_images/sample.jpg \
    --classes dog cat bird

# 폴더 전체 → CSV 저장
python predict.py \
    --model saved_models/proposed_model.pth \
    --input test_images/ \
    --classes dog cat bird \
    --output results/predictions.csv
```

---

## 실험 결과 (논문 재현)

| 모델 | 정확도 | 평균 훈련 시간/에폭 |
|------|--------|-------------------|
| CNN (ResNet-50) | 0.95 | ~95s |
| **제안 모델 (전이학습)** | **0.97** | **~43s** |

> 전이학습 적용 시 정확도 +2%, 훈련 시간 약 55% 단축

---

## 모델 아키텍처

```
입력 이미지 (224×224×3)
      ↓
ResNet-50 백본 (합성곱 + 잔차 블록 + MaxPooling)
      ↓ [Stage 1에서 동결, Stage 2에서 일부 언프리즈]
GlobalAveragePooling (Flatten)
      ↓
Dropout(0.5)
      ↓
Dense(512, ReLU)
      ↓
Dropout(0.5)
      ↓
Dense(num_classes, Softmax)
      ↓
분류 결과
```

---

## 전이학습 학습 전략

| 단계 | 백본 | 헤드 | 학습률 | 목적 |
|------|------|------|--------|------|
| Stage 1 | 동결 | 학습 | 1e-4 | 분류 헤드 초기화 |
| Stage 2 | 일부 언프리즈 | 학습 | 1e-5 | Fine-tuning |

---

## 라이선스

This project is licensed under the MIT License.

---

## 인용

```bibtex
@article{lee2022image,
  title   = {웹 크롤링과 전이학습을 활용한 이미지 분류 모델},
  author  = {이주혁 and 김미희},
  journal = {j.inst.Korean.electr.electron.eng.},
  volume  = {26},
  number  = {4},
  pages   = {639--646},
  year    = {2022},
  doi     = {10.7471/ikeee.2022.26.4.639}
}
```
