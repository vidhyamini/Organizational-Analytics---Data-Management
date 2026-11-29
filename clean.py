"""data_cleaning.py

使用 pandas 的 data cleaning 常用函式。
前 5 個函式對應需求，後面是額外建議的函式。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd





# ---------------------------------------------------------------------------
# 需求 2：drop 掉涵蓋特定值的 row
# ---------------------------------------------------------------------------
def drop_rows_with_values(
    df: pd.DataFrame,
    rules: dict[str, Iterable],
) -> pd.DataFrame:
    """
    Drop rows containing specified values in corresponding columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    rules : dict
        Dictionary mapping column names to values to remove.
    """
    mask = pd.Series(False, index=df.index)

    for col, values in rules.items():
        mask |= df[col].isin(values)

    return df.loc[~mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 需求 3：日期轉成 dataframe
# ---------------------------------------------------------------------------
def dates_to_dataframe(
    dates: Iterable,
    column: str = "date",
    fmt: str | None = None,
) -> pd.DataFrame:
    """把一串日期（list、Series 等）轉成只有一欄 datetime 的 DataFrame。

    fmt 可指定來源格式，例如 "%Y-%m-%d"；None 時由 pandas 自動判斷。
    無法解析的值會變成 NaT。
    """
    series = pd.to_datetime(pd.Series(list(dates)), format=fmt, errors="coerce")
    return series.to_frame(name=column)


# ---------------------------------------------------------------------------
# 需求 4：日期轉成 月 / 日 / 年
# ---------------------------------------------------------------------------
def format_date_mdy(
    df: pd.DataFrame,
    column: str,
    new_column: str | None = None,
    sep: str = "/",
) -> pd.DataFrame:
    """把日期欄位轉成「月 / 日 / 年」格式的字串，例如 03/15/2024。

    new_column 為 None 時，直接覆蓋原欄位。
    """
    out = df.copy()
    target = new_column or column
    dt = pd.to_datetime(out[column], errors="coerce")
    out[target] = dt.dt.strftime(f"%m{sep}%d{sep}%Y")
    return out


# ---------------------------------------------------------------------------
# 需求 5：指定欄位有 NA 就 drop 掉
# ---------------------------------------------------------------------------
def drop_na_in_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    how: str = "any",
) -> pd.DataFrame:
    """指定欄位若有 NA，就 drop 掉該 row。

    how="any"：指定欄位中任一個是 NA 就 drop。
    how="all"：指定欄位全部都是 NA 才 drop。
    """
    return df.dropna(subset=list(columns), how=how).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 額外建議
# ---------------------------------------------------------------------------
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """產生缺失值報告：每欄的缺失數量與比例，由高到低排序。"""
    report = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_ratio": df.isna().mean().round(4),
        }
    )
    return report.sort_values("missing_ratio", ascending=False)


def replace_placeholders_with_na(
    df: pd.DataFrame,
    placeholders: Iterable = ("", " ", "NA", "N/A", "null", "NULL", "-", "?"),
) -> pd.DataFrame:
    """把代表缺失的字串（空字串、"N/A"、"-" 等）統一換成真正的 NaN。"""
    return df.replace(list(placeholders), np.nan)



def fill_na_with_value(
    df: pd.DataFrame,
    strategy: str = "median",
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """用指定策略補 NA。

    strategy 可為 "mean"、"median"、"mode"、"ffill"、"bfill"。
    columns 為 None 時，處理所有欄位。
    """
    out = df.copy()
    cols = list(columns) if columns is not None else out.columns.tolist()

    for col in cols:
        if strategy == "mean":
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].fillna(out[col].mean())

        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].fillna(out[col].median())

        elif strategy == "mode":
            mode = out[col].mode(dropna=True)
            if not mode.empty:
                out[col] = out[col].fillna(mode.iloc[0])

        elif strategy == "ffill":
            out[col] = out[col].ffill()

        elif strategy == "bfill":
            out[col] = out[col].bfill()

        else:
            raise ValueError(f"不支援的 strategy：{strategy}")

    return out



def drop_high_missing_columns(
    df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """drop 掉缺失比例超過 threshold 的欄位。"""
    keep = df.columns[df.isna().mean() <= threshold]
    return df[keep].copy()


def drop_duplicate_rows(
    df: pd.DataFrame,
    subset: Sequence[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """drop 重複的 row。subset 為 None 時，比對所有欄位。"""
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def strip_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """去掉所有字串欄位前後的空白。"""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].str.strip()
    return out


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """欄位名稱統一成小寫、底線分隔（snake_case）。"""
    out = df.copy()
    out.columns = (
        out.columns.str.strip()
        .str.lower()
        .str.replace(r"[^0-9a-zA-Z]+", "_", regex=True)
        .str.strip("_")
    )
    return out


def convert_dtypes(
    df: pd.DataFrame,
    dtype_map: dict[str, str],
) -> pd.DataFrame:
    """依照 dtype_map 轉換欄位型態，例如 {"age": "int64", "price": "float64"}。"""
    out = df.copy()
    for col, dtype in dtype_map.items():
        if dtype.startswith("datetime"):
            out[col] = pd.to_datetime(out[col], errors="coerce")

        elif dtype in ("int64", "float64", "int32", "float32"):
            out[col] = pd.to_numeric(
                out[col], errors="coerce"
            ).astype(dtype)

        elif dtype in ("str", "string"):
            out[col] = out[col].astype("string")
    return out


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: Sequence[str],
    factor: float = 1.5,
) -> pd.DataFrame:
    """用 IQR 法 drop 掉指定數值欄位中的離群值。"""
    mask = pd.Series(True, index=df.index)
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        mask &= df[col].between(lower, upper) | df[col].isna()
    return df.loc[mask].reset_index(drop=True)


def extract_date_parts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """從日期欄位拆出 year、month、day、weekday 四個新欄位。"""
    out = df.copy()
    dt = pd.to_datetime(out[column], errors="coerce")
    out[f"{column}_year"] = dt.dt.year
    out[f"{column}_month"] = dt.dt.month
    out[f"{column}_day"] = dt.dt.day
    out[f"{column}_weekday"] = dt.dt.weekday
    return out


def clean_pipeline(df: pd.DataFrame, *steps) -> pd.DataFrame:
    """依序套用多個清理步驟。

    每個 step 是一個 callable，接收 DataFrame 並回傳 DataFrame，例如：
        clean_pipeline(df, strip_whitespace, standardize_column_names)
    """
    for step in steps:
        df = step(df)
    return df