"""Build a regression dataset for Peak CCU prediction.

이 파일은 positive_review_ratio 회귀 전처리와 별도로,
Peak CCU를 회귀 target으로 사용하는 비교 실험용 데이터를 생성한다.

- target: log1p(Peak CCU)
- rows: Peak CCU가 0보다 큰 게임만 사용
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
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "peak_ccu_regression_dataset.csv"
DIAGNOSTIC_PATH = (
    PROJECT_ROOT / "outputs" / "preprocessing" / "peak_ccu_regression_diagnostics.json"
)

TOP_GENRE_COUNT = 15


def load_games(path: Path = RAW_PATH) -> pd.DataFrame:
    """원본 Steam CSV 파일을 읽는다."""
    return pd.read_csv(
        path,
        engine="python",
        quotechar='"',
        escapechar="\\",
        on_bad_lines="skip",
    )


def parse_list_count(value: object) -> int:
    """문자열로 저장된 언어 리스트에서 지원 언어 개수를 계산한다."""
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
    """Peak CCU 회귀 target과 기본 feature를 생성한다."""
    df = df.copy()

    # Peak CCU는 최대 동시 접속자 수를 의미한다.
    # 분포가 매우 치우쳐 있으므로 log1p 변환을 적용해 큰 값의 영향을 완화한다.
    df["peak_ccu"] = pd.to_numeric(df["Peak CCU"], errors="coerce")
    df["peak_ccu_log"] = np.log1p(df["peak_ccu"])

    df["price_log"] = np.log1p(pd.to_numeric(df["Price"], errors="coerce").fillna(0))
    df["dlc_count_log"] = np.log1p(
        pd.to_numeric(df["DLC count"], errors="coerce").fillna(0)
    )
    df["supported_language_count"] = df["Supported languages"].apply(parse_list_count)

    for column in ["Windows", "Mac", "Linux"]:
        df[column.lower()] = (
            df[column].astype(str).str.lower().isin(["true", "1"]).astype(int)
        )

    df["release_year"] = pd.to_datetime(df["Release date"], errors="coerce").dt.year
    return df


def add_genre_features(
    df: pd.DataFrame, top_genre_count: int = TOP_GENRE_COUNT
) -> tuple[pd.DataFrame, list[str]]:
    """상위 장르를 multi-hot encoding한다."""
    genre_series = df["Genres"].dropna().str.split(",").explode().str.strip()
    genre_series = genre_series[genre_series != ""]
    top_genres = genre_series.value_counts().head(top_genre_count).index.tolist()

    df = df.copy()
    genre_columns = []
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
        genre_columns.append(column)

    return df, genre_columns


def build_regression_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    df = add_base_features(raw_df)

    # Peak CCU가 0인 게임이 대부분이므로, 실제 동시접속 기록이 있는 게임만 사용한다.
    # 이렇게 해야 회귀 모델이 "대부분 0"을 맞히는 문제로 흐르는 것을 줄일 수 있다.
    df = df.loc[df["peak_ccu"] > 0].copy()
    df, genre_columns = add_genre_features(df)

    # Positive, Negative, Recommendations, Estimated owners는 출시 이후 성과 지표에 가깝다.
    # Peak CCU 예측에서는 기본 게임 metadata 중심으로 보기 위해 feature에서 제외한다.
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
    target_column = "peak_ccu_log"

    model_df = df[feature_columns + [target_column]].copy()
    before_dropna = len(model_df)
    model_df = model_df.dropna(subset=feature_columns + [target_column])

    diagnostics = {
        "raw_rows": int(len(raw_df)),
        "rows_with_peak_ccu_gt_0": int((raw_df["Peak CCU"] > 0).sum()),
        "rows_after_feature_dropna": int(len(model_df)),
        "dropped_after_feature_dropna": int(before_dropna - len(model_df)),
        "target": target_column,
        "feature_columns": feature_columns,
        "top_genres": [column.replace("genre_", "") for column in genre_columns],
        "target_summary": model_df[target_column].describe().to_dict(),
    }

    return model_df, diagnostics


def main() -> None:
    """전처리 실행 진입점."""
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
    print(f"Rows with Peak CCU > 0: {diagnostics['rows_with_peak_ccu_gt_0']}")


if __name__ == "__main__":
    main()
