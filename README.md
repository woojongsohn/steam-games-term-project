# Steam Games Term Project

## 프로젝트 개요

본 프로젝트는 Steam 게임 데이터셋을 사용하여 게임의 흥행 및 사용자 반응과 관련된 지표를 분석하는 데이터과학 텀프로젝트이다.

프로젝트는 다음 흐름으로 구성된다.

1. EDA
2. 전처리
3. 분류 모델링
4. 회귀 모델링
5. 결과 평가 및 해석

## 디렉토리 구조

```text
Games_Final/
├── data/
│   ├── raw/                 # 원본 games.csv 위치
│   └── processed/           # 전처리 완료 데이터
├── docs/                    # EDA 및 전처리 문서
├── outputs/
│   ├── classification/      # 분류 모델 결과
│   ├── preprocessing/       # 전처리 진단 JSON
│   └── regression/          # 회귀 모델 결과 및 해석
├── reports/                 # 보고서/학습경험 정리 문서
├── src/
│   ├── preprocessing/       # 전처리 코드
│   └── models/              # 모델 학습 및 평가 코드
├── requirements.txt
└── README.md
```

## 원본 데이터

원본 데이터 파일은 GitHub 용량 제한 때문에 포함하지 않는다.

Kaggle Steam Games Dataset에서 `games.csv`를 내려받은 뒤 아래 위치에 저장해야 한다.

```text
data/raw/games.csv
```

사용 데이터셋:

- https://www.kaggle.com/datasets/fronkongames/steam-games-dataset

## 실행 순서

아래 명령은 프로젝트 루트인 `Games_Final` 디렉토리에서 실행한다.

### 1. 전처리

```bash
python src/preprocessing/preprocess_classification.py
python src/preprocessing/preprocess_regression_positive_review_ratio.py
python src/preprocessing/preprocess_regression_peak_ccu.py
```

전처리 결과는 `data/processed/`와 `outputs/preprocessing/`에 저장된다.

### 2. 모델 학습 및 평가

```bash
python src/models/classification.py
python src/models/compare_positive_review_ratio_regression_models.py
python src/models/compare_peak_ccu_regression_models.py
```

모델 결과는 `outputs/classification/`과 `outputs/regression/`에 저장된다.

## 주요 산출물

### 전처리 데이터

- `data/processed/games_classification.csv`
- `data/processed/positive_review_ratio_regression_dataset.csv`
- `data/processed/peak_ccu_regression_dataset.csv`

### 분류 결과

- `outputs/classification/classification_model_results.csv`
- `outputs/classification/feature_importance.png`
- `outputs/classification/top5_performance.png`

분류 코드 실행 시 `outputs/classification/best_classification_model.pkl`이 생성될 수 있으나, 파일 크기가 커서 GitHub 업로드 대상에서는 제외하였다.

### 회귀 결과

- `outputs/regression/README.md`
- `outputs/regression/positive_review_ratio/positive_review_ratio_regression_model_metrics.csv`
- `outputs/regression/positive_review_ratio/actual_vs_predicted_positive_ratio_models.png`
- `outputs/regression/peak_ccu/peak_ccu_regression_model_metrics.csv`
- `outputs/regression/peak_ccu/actual_vs_predicted_peak_ccu_models.png`

## 최종 실행 결과 요약

### 분류

분류 target은 `Estimated owners >= 50,000` 여부를 기준으로 생성한 `success_binary`이다.

최종 실행 결과, 가장 높은 F1-score를 보인 조합은 `Random Forest (none)`이었다.

```text
Accuracy = 0.8738
F1-score = 0.7855
Success class precision = 0.7704
Success class recall = 0.8012
```

### 회귀

회귀는 두 가지 target을 비교하였다.

- `positive_review_ratio`
- `log1p(Peak CCU)`

두 target 모두 Linear Regression, Decision Tree Regression, Random Forest Regression을 비교하였다.

```text
positive_review_ratio 최고 성능:
Random Forest Regression, R² = 0.187

Peak CCU 최고 성능:
Random Forest Regression, R² = 0.334
```

회귀 결과에 대한 자세한 해석은 `outputs/regression/README.md`에 정리하였다.
