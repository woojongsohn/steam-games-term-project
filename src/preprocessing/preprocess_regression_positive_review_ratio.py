"""Build the regression dataset for positive review ratio prediction.

계획서와 EDA에서 정한 회귀 방향에 맞춰 모델 학습용 데이터를 생성한다.

- target: Positive / (Positive + Negative)
- rows: 리뷰 비율이 안정적으로 계산될 수 있도록 일정 리뷰 수 이상인 게임만 사용
- features: 가격, 장르, 지원 언어 수, 플랫폼 지원 여부, DLC 수, 출시 연도
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "games.csv"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "positive_review_ratio_regression_dataset.csv"
)
DIAGNOSTIC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "preprocessing"
    / "positive_review_ratio_regression_diagnostics.json"
)

MIN_TOTAL_REVIEWS = 20
TOP_GENRE_COUNT = 15


def load_games(path: Path = RAW_PATH) -> pd.DataFrame:
    """원본 Steam CSV 파일을 읽는다.

    engine, quotechar, escapechar 옵션은 긴 텍스트 컬럼 때문에 발생할 수 있는
    CSV 파싱 문제를 줄이기 위해 명시했다.
    """
    return pd.read_csv(
        path,
        engine="python",
        quotechar='"',
        escapechar="\\",
        on_bad_lines="skip",
    )


def parse_list_count(value: object) -> int:
    """문자열로 저장된 언어 리스트에서 지원 언어 개수를 계산한다.

    예: "['English', 'Korean']" -> 2
    빈 리스트나 결측값은 지원 언어 수 0으로 처리한다.
    literal_eval이 실패하는 예외적인 문자열은 쉼표 기준으로 나눠 개수를 센다.
    """
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text or text == "[]":
        return 0
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return len([part for part in text.split(",") if part.strip()])
    if isinstance(parsed, list):
        return len(parsed)
    return 0


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """회귀 target과 기본 수치/범주 feature를 생성한다."""
    df = df.copy()

    # 회귀 target 생성
    # positive_review_ratio는 전체 리뷰 중 긍정 리뷰가 차지하는 비율이다.
    # 값은 0~1 범위이며, 1에 가까울수록 사용자 반응이 긍정적이라는 의미이다.
    df["total_reviews"] = df["Positive"] + df["Negative"]
    df["positive_review_ratio"] = np.where(
        df["total_reviews"] > 0,
        df["Positive"] / df["total_reviews"],
        np.nan,
    )

    # Price와 DLC count는 값의 분포가 오른쪽으로 크게 치우쳐 있으므로 log1p 변환을 적용한다.
    # log1p(x)는 log(1 + x)이므로 x=0인 무료 게임이나 DLC가 없는 게임도 안전하게 처리된다.
    df["price_log"] = np.log1p(pd.to_numeric(df["Price"], errors="coerce").fillna(0))
    df["dlc_count_log"] = np.log1p(
        pd.to_numeric(df["DLC count"], errors="coerce").fillna(0)
    )

    # Supported languages는 리스트 형태의 문자열이므로, 모델에 넣기 위해 언어 개수로 변환한다.
    df["supported_language_count"] = df["Supported languages"].apply(parse_list_count)

    # 플랫폼 지원 여부는 True/False 값을 1/0 숫자형 변수로 바꿔 모델이 사용할 수 있게 한다.
    for column in ["Windows", "Mac", "Linux"]:
        df[column.lower()] = (
            df[column].astype(str).str.lower().isin(["true", "1"]).astype(int)
        )

    # 출시일 문자열에서 연도만 추출한다.
    # 연도 정보는 시대별 게임 시장 변화나 리뷰 경향 차이를 반영할 수 있는 metadata feature이다.
    df["release_year"] = pd.to_datetime(df["Release date"], errors="coerce").dt.year
    return df


def add_genre_features(
    df: pd.DataFrame, top_genre_count: int = TOP_GENRE_COUNT
) -> tuple[pd.DataFrame, list[str]]:
    """상위 장르를 multi-hot encoding한다.

    Genres 컬럼은 "Action,Indie,Casual"처럼 한 게임에 여러 장르가 쉼표로
    들어갈 수 있다. 따라서 하나의 장르만 선택하는 label encoding보다,
    각 장르 포함 여부를 1/0으로 표시하는 multi-hot encoding이 적합하다.

    너무 희소한 장르까지 모두 만들면 feature 수가 불필요하게 늘어나므로
    출현 빈도가 높은 상위 장르만 사용한다.
    """
    genre_series = df["Genres"].dropna().str.split(",").explode().str.strip()
    genre_series = genre_series[genre_series != ""]
    top_genres = genre_series.value_counts().head(top_genre_count).index.tolist()

    df = df.copy()
    for genre in top_genres:
        safe_name = (
            genre.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
            .replace("&", "and")
        )
        column = f"genre_{safe_name}"
        df[column] = (
            df["Genres"]
            .fillna("")
            .str.split(",")
            .apply(lambda values: int(genre in [value.strip() for value in values]))
        )

    genre_columns = [
        f"genre_{genre.lower().replace(' ', '_').replace('-', '_').replace('/', '_').replace('&', 'and')}"
        for genre in top_genres
    ]
    return df, genre_columns


def build_regression_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    df = add_base_features(raw_df)

    # 리뷰 수가 너무 적은 게임은 positive_review_ratio가 0 또는 1로 극단적으로 튈 수 있다.
    # 예를 들어 리뷰가 1개뿐인 게임은 Positive=1이면 ratio=1.0이 된다.
    # EDA에서 정리한 기준에 맞춰 total_reviews >= 20인 게임만 회귀 학습에 사용한다.
    df = df.loc[df["total_reviews"] >= MIN_TOTAL_REVIEWS].copy()
    df, genre_columns = add_genre_features(df)

    # 회귀 feature 구성
    # Positive와 Negative는 target 계산에 직접 쓰였으므로 feature에서 제외한다.
    # Recommendations와 Score rank도 리뷰/평가 결과와 직접 연결되어 target leakage 가능성이 있어 제외했다.
    # Estimated owners는 분류 파트의 흥행 지표이므로 회귀 만족도 예측에서는 제외했다.
    feature_columns = [
        "price_log",
        "supported_language_count",
        "windows",
        "mac",
        "linux",
        "dlc_count_log",
        "release_year",
        *genre_columns,
    ]
    target_column = "positive_review_ratio"

    model_df = df[feature_columns + [target_column]].copy()
    before_dropna = len(model_df)

    # release_year 등 일부 feature 생성 과정에서 결측이 생길 수 있으므로 최종 학습 데이터에서 제거한다.
    model_df = model_df.dropna(subset=feature_columns + [target_column])

    # 모델링/보고서 작성 시 전처리 결과를 확인할 수 있도록 요약 정보를 함께 저장한다.
    diagnostics = {
        "raw_rows": int(len(raw_df)),
        "rows_with_total_reviews_ge_20": int(
            (raw_df["Positive"] + raw_df["Negative"] >= MIN_TOTAL_REVIEWS).sum()
        ),
        "rows_after_feature_dropna": int(len(model_df)),
        "dropped_after_feature_dropna": int(before_dropna - len(model_df)),
        "target": target_column,
        "min_total_reviews": MIN_TOTAL_REVIEWS,
        "feature_columns": feature_columns,
        "top_genres": [column.replace("genre_", "") for column in genre_columns],
        "target_summary": model_df[target_column].describe().to_dict(),
    }

    return model_df, diagnostics


def main() -> None:
    """전처리 실행 진입점.

    실행 결과:
    - data/processed/positive_review_ratio_regression_dataset.csv
    - outputs/preprocessing/positive_review_ratio_regression_diagnostics.json
    """
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DIAGNOSTIC_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_games()
    model_df, diagnostics = build_regression_dataset(raw_df)
    model_df.to_csv(OUTPUT_PATH, index=False)
    DIAGNOSTIC_PATH.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved regression dataset: {OUTPUT_PATH}")
    print(f"Shape: {model_df.shape}")
    print(f"Saved diagnostics: {DIAGNOSTIC_PATH}")
    print(f"Target: {diagnostics['target']}")
    print(
        f"Rows with total reviews >= {MIN_TOTAL_REVIEWS}: {diagnostics['rows_with_total_reviews_ge_20']}"
    )


if __name__ == "__main__":
    main()
