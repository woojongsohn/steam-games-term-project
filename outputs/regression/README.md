# 회귀 분석 결과 정리

## 1. 분석 목적

본 회귀 분석의 목적은 Steam 게임의 기본 메타데이터를 사용하여 게임 성과와 관련된 연속형 target을 예측하는 것이다.

기존 계획에서는 `positive_review_ratio`를 회귀 target으로 사용하기로 하였으나, 기본 메타데이터만으로 유저 만족도 성격의 지표를 충분히 설명할 수 있는지 확인하기 위해 모델 성능을 점검하였다. 추가로 게임의 흥행성 및 실제 이용 규모와 더 직접적으로 연결되는 `Peak CCU`를 회귀 target으로 설정하여 비교 실험을 수행하였다.

비교한 회귀 target은 다음 두 가지이다.

- `positive_review_ratio`
- `peak_ccu_log = log1p(Peak CCU)`

각 target에 대해 다음 세 가지 회귀 모델을 적용하였다.

- Linear Regression
- Decision Tree Regression
- Random Forest Regression

## 2. 사용 Feature

두 회귀 실험 모두 게임의 기본 메타데이터를 중심으로 feature를 구성하였다.

- `price_log`
- `supported_language_count`
- `windows`
- `mac`
- `linux`
- `dlc_count_log`
- `release_year`
- 상위 15개 장르 multi-hot encoding

`Positive`, `Negative`, `Recommendations`, `Estimated owners` 등 리뷰 결과나 흥행 결과에 직접적으로 가까운 변수는 feature에서 제외하였다. 이는 target leakage를 줄이고, 게임의 기본 메타데이터만으로 target을 어느 정도 설명할 수 있는지 확인하기 위한 선택이다.

## 3. 평가지표

회귀 모델의 성능 평가는 `MAE`, `RMSE`, `R²`를 기준으로 수행하였다.

```text
MAE
= 실제값과 예측값 차이의 절댓값 평균
= 평균적으로 예측값이 실제값과 얼마나 차이 나는지를 나타냄
= 낮을수록 좋음
```

```text
RMSE
= 오차 제곱 평균의 제곱근
= 큰 오차에 더 민감하게 반응함
= 낮을수록 좋음
```

```text
R²
= 모델이 target 값의 변동을 얼마나 설명하는지 나타냄
= 1에 가까울수록 설명력이 높음
= 0에 가까울수록 feature들이 target의 차이를 잘 설명하지 못함
```

두 회귀 target은 단위가 다르기 때문에 `MAE`와 `RMSE`를 서로 직접 비교하기는 어렵다.

- `positive_review_ratio`: 0~1 사이의 비율
- `peak_ccu_log`: `log1p(Peak CCU)`로 변환한 로그값

따라서 두 target의 전체적인 설명력 비교는 주로 `R²`를 기준으로 수행하였다.

## 4. positive_review_ratio 회귀

### Target 정의

```text
positive_review_ratio = Positive / (Positive + Negative)
```

`positive_review_ratio`는 전체 리뷰 중 긍정 리뷰가 차지하는 비율이다. 값은 0에서 1 사이이며, 1에 가까울수록 긍정 리뷰 비율이 높다는 의미이다.

### 전처리 기준

리뷰 수가 너무 적은 게임은 긍정 리뷰 비율이 0 또는 1로 극단적으로 나타날 수 있다. 예를 들어 리뷰가 1개뿐인 게임은 긍정 리뷰가 1개이면 `positive_review_ratio = 1.0`이 된다.

이러한 불안정성을 줄이기 위해 `total_reviews >= 20`인 게임만 사용하였다.

### 모델별 결과

```text
Linear Regression          MAE = 0.124   RMSE = 0.158   R² = 0.116
Decision Tree Regression   MAE = 0.122   RMSE = 0.156   R² = 0.132
Random Forest Regression   MAE = 0.118   RMSE = 0.151   R² = 0.187
```

### 결과 해석

`positive_review_ratio`는 0~1 사이의 비율이므로, `MAE = 0.118`은 예측한 긍정 리뷰 비율이 실제 긍정 리뷰 비율과 평균적으로 약 `0.118`, 즉 약 `11.8%p` 차이 난다는 의미이다.

세 모델 중 Random Forest Regression이 가장 낮은 MAE와 RMSE, 가장 높은 R²를 보였다. 그러나 가장 좋은 모델의 R²도 `0.187`로 나타나, 사용한 feature들이 긍정 리뷰 비율의 변동을 약 `18.7%` 정도만 설명하는 것으로 확인되었다.

이는 가격, 장르, 지원 언어 수, 플랫폼 지원 여부, DLC 수, 출시연도와 같은 기본 메타데이터만으로는 유저 만족도 성격의 긍정 리뷰 비율을 충분히 설명하기 어렵다는 것을 의미한다.

## 5. Peak CCU 회귀

### Target 정의

```text
peak_ccu_log = log1p(Peak CCU)
```

`Peak CCU`는 게임의 최대 동시 접속자 수를 의미한다. 원본 값은 일부 게임에서 매우 크게 나타나는 오른쪽으로 치우친 분포를 가지므로, 회귀 target으로는 `log1p(Peak CCU)`를 사용하였다.

### 전처리 기준

원본 데이터에서 `Peak CCU = 0`인 게임이 많기 때문에, 실제 동시접속 기록이 있는 `Peak CCU > 0` 게임만 사용하였다.

이는 모델이 대부분의 0 값을 맞히는 문제로 흐르는 것을 줄이고, 동시접속 기록이 있는 게임들 사이에서 이용 규모 차이를 예측하기 위한 전처리이다.

Feature 구성은 `positive_review_ratio` 회귀와 거의 동일하게 유지하였다. 다만 필터링된 데이터셋이 다르기 때문에 상위 15개 장르 feature 중 일부는 달라질 수 있다.

### 모델별 결과

```text
Linear Regression          MAE = 1.128   RMSE = 1.518   R² = 0.254
Decision Tree Regression   MAE = 1.097   RMSE = 1.500   R² = 0.272
Random Forest Regression   MAE = 1.053   RMSE = 1.434   R² = 0.334
```

### 결과 해석

Peak CCU 회귀에서 MAE와 RMSE는 원래 동시접속자 수 단위가 아니라 `log1p(Peak CCU)` 기준의 오차이다. 따라서 이 값을 positive_review_ratio 회귀의 MAE, RMSE와 직접 비교할 수는 없다.

세 모델 중 Random Forest Regression이 가장 낮은 MAE와 RMSE, 가장 높은 R²를 보였다. Random Forest Regression의 R²는 `0.334`로, 사용한 feature들이 `log1p(Peak CCU)` 변동의 약 `33.4%`를 설명하는 것으로 나타났다.

이는 같은 기본 메타데이터 feature를 사용했을 때, `Peak CCU`가 `positive_review_ratio`보다 더 잘 설명되는 target임을 의미한다. `Peak CCU`는 최대 동시 접속자 수로, 게임의 흥행성 또는 실제 이용 규모와 직접적으로 관련된 지표이다.

또한 Random Forest Regression이 Linear Regression보다 더 높은 성능을 보인 것은 target과 feature 사이의 관계가 단순한 선형 관계만으로 설명되기 어렵고, 장르, 가격, 언어 수, DLC 수 등이 함께 작용하는 비선형적 패턴이 일부 존재할 가능성을 시사한다.

다만 Peak CCU 회귀 역시 한계가 있다. 원본 데이터에서 Peak CCU가 0인 게임이 많고, 동시접속 기록이 있는 게임들 사이에서도 대부분은 작은 값을 가지며 일부 게임만 매우 큰 값을 가진다. 이러한 불균형 분포 때문에 대형 흥행 게임의 동시접속자 수는 과소 예측될 가능성이 있다.

## 6. 종합 비교

두 target의 최고 성능 모델은 모두 Random Forest Regression이었다.

```text
positive_review_ratio 최고 성능:
Random Forest Regression, R² = 0.187

Peak CCU 최고 성능:
Random Forest Regression, R² = 0.334
```

`positive_review_ratio`는 기존 계획과 일치하고 유저 만족도를 나타내는 의미 있는 지표이지만, 기본 메타데이터만으로 설명하기에는 한계가 있었다. 반면 `Peak CCU`는 게임의 최대 동시 접속자 수로, 게임의 흥행성 및 이용 규모를 설명하는 데 더 적합한 지표로 볼 수 있다.

따라서 회귀 분석의 메인 target으로는 `Peak CCU`를 사용하는 것이 성능과 해석 가능성 측면에서 더 적절하다. `positive_review_ratio` 회귀는 기존 계획에 따른 비교 실험으로 제시할 수 있다.

## 7. 회귀 파트 요구사항 충족 여부

프로젝트 요구사항 중 회귀 파트와 직접적으로 관련된 항목을 기준으로 충족 여부를 정리하였다.

### Data scaling

Linear Regression 학습 시 `StandardScaler`를 사용하였다.

`StandardScaler`는 train 데이터에만 `fit`하고, test 데이터에는 `transform`만 적용하였다. 이는 test 데이터 정보가 학습 과정에 미리 들어가는 data leakage를 방지하기 위한 방식이다.

Decision Tree Regression과 Random Forest Regression은 split 기준을 사용하는 tree 기반 모델이므로 별도의 scaling 없이 학습하였다.

### Encoding

범주형 feature를 모델에 사용할 수 있도록 encoding을 적용하였다.

- `Windows`, `Mac`, `Linux`의 True/False 값을 1/0으로 변환
- `Genres` 컬럼에 대해 상위 15개 장르 multi-hot encoding 적용

### Regression algorithm

프로젝트 요구사항의 regression 또는 clustering 중, 본 파트에서는 regression을 수행하였다.

사용한 회귀 모델은 다음과 같다.

- Linear Regression
- Decision Tree Regression
- Random Forest Regression

### 수업 범위 모델 사용

사용한 모델은 기말 범위 강의자료와 연결된다.

- Linear Regression: 회귀 기본 모델
- Decision Tree Regression: Decision Tree는 연속형 target에 대해서도 회귀에 사용할 수 있음
- Random Forest Regression: 기말 범위 Ensemble Learning 자료에서 `RandomForestRegressor` 예제가 제시됨

따라서 회귀 파트에서 사용한 learning model은 수업 범위에서 벗어나지 않는 것으로 판단된다.

### Source code 및 outputs

회귀 파트 산출물에는 다음 항목을 포함하였다.

- 전처리 코드
- 회귀 모델 비교 코드
- 모델별 성능 CSV
- 실제값-예측값 비교 그래프
- 회귀 결과 해석 README

## 8. 관련 파일

전처리 및 모델 실행 코드는 `src/` 아래에 저장하였다.

```text
src/preprocessing/preprocess_regression_positive_review_ratio.py
src/preprocessing/preprocess_regression_peak_ccu.py
src/models/compare_positive_review_ratio_regression_models.py
src/models/compare_peak_ccu_regression_models.py
```

회귀 모델 실행 결과는 `outputs/regression/` 아래에 target별로 저장하였다.

`outputs/regression/positive_review_ratio/`

- `positive_review_ratio_regression_model_metrics.csv`: 모델별 성능 요약
- `positive_review_ratio_regression_model_predictions.csv`: 모델별 예측 결과
- `actual_vs_predicted_positive_ratio_models.png`: 실제값-예측값 비교 그래프

`outputs/regression/peak_ccu/`

- `peak_ccu_regression_model_metrics.csv`: 모델별 성능 요약
- `peak_ccu_regression_model_predictions.csv`: 모델별 예측 결과
- `actual_vs_predicted_peak_ccu_models.png`: 실제값-예측값 비교 그래프
