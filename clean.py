"""data_cleaning.py

Common pandas data cleaning functions.
The first functions cover the requirements; the rest are extra suggested helpers.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Requirement 2: drop rows that contain specific values
# ---------------------------------------------------------------------------
def drop_rows_with_values(
    df: pd.DataFrame,
    rules: dict[str, Iterable],
) -> pd.DataFrame:
    """Drop rows containing specified values in corresponding columns.

    rules maps column names to the values to remove, e.g. {"status": ["test", "void"]}.
    """
    mask = pd.Series(False, index=df.index)
    for col, values in rules.items():
        mask |= df[col].isin(values)
    return df.loc[~mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Requirement 3: convert dates to a DataFrame
# ---------------------------------------------------------------------------
def dates_to_dataframe(
    dates: Iterable,
    column: str = "date",
    fmt: str | None = None,
) -> pd.DataFrame:
    """Convert a sequence of dates (list, Series, etc.) into a one-column datetime DataFrame.

    fmt sets the source format, e.g. "%Y-%m-%d"; if None, pandas infers it.
    Values that cannot be parsed become NaT.
    """
    series = pd.to_datetime(pd.Series(list(dates)), format=fmt, errors="coerce")
    return series.to_frame(name=column)


# ---------------------------------------------------------------------------
# Requirement 4: format dates as month / day / year
# ---------------------------------------------------------------------------
def format_date_mdy(
    df: pd.DataFrame,
    column: str,
    new_column: str | None = None,
    sep: str = "/",
) -> pd.DataFrame:
    """Format a date column as a month/day/year string, e.g. 03/15/2024.

    If new_column is None, the original column is overwritten.
    """
    out = df.copy()
    target = new_column or column
    dt = pd.to_datetime(out[column], errors="coerce")
    out[target] = dt.dt.strftime(f"%m{sep}%d{sep}%Y")
    return out


# ---------------------------------------------------------------------------
# Requirement 5: drop rows with NA in specified columns
# ---------------------------------------------------------------------------
def drop_na_in_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    how: str = "any",
) -> pd.DataFrame:
    """Drop rows that have NA in the specified columns.

    how="any": drop if any of the columns is NA.
    how="all": drop only if all of the columns are NA.
    """
    return df.dropna(subset=list(columns), how=how).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Extra suggested helpers
# ---------------------------------------------------------------------------
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value report: count and ratio per column, sorted high to low."""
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
    """Replace strings that mean "missing" (empty, "N/A", "-", etc.) with real NaN."""
    return df.replace(list(placeholders), np.nan)


def fill_na_with_value(
    df: pd.DataFrame,
    strategy: str = "median",
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fill NA using a strategy: "mean", "median", "mode", "ffill" or "bfill".

    If columns is None, all columns are processed.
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
            raise ValueError(f"Unsupported strategy: {strategy}")

    return out


def drop_high_missing_columns(
    df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Drop columns whose missing ratio is above threshold."""
    keep = df.columns[df.isna().mean() <= threshold]
    return df[keep].copy()


def drop_duplicate_rows(
    df: pd.DataFrame,
    subset: Sequence[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """Drop duplicate rows. If subset is None, all columns are compared."""
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def strip_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string columns."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].str.strip()
    return out


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Make column names lowercase snake_case."""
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
    """Convert column types per dtype_map, e.g. {"age": "int64", "price": "float64"}."""
    out = df.copy()
    for col, dtype in dtype_map.items():
        if dtype.startswith("datetime"):
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif dtype in ("int64", "float64", "int32", "float32"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(dtype)
        elif dtype in ("str", "string"):
            out[col] = out[col].astype("string")
    return out


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: Sequence[str],
    factor: float = 1.5,
) -> pd.DataFrame:
    """Drop outliers in the given numeric columns using the IQR rule."""
    mask = pd.Series(True, index=df.index)
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        mask &= df[col].between(lower, upper) | df[col].isna()
    return df.loc[mask].reset_index(drop=True)


def extract_date_parts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Add year, month, day and weekday columns from a date column."""
    out = df.copy()
    dt = pd.to_datetime(out[column], errors="coerce")
    out[f"{column}_year"] = dt.dt.year
    out[f"{column}_month"] = dt.dt.month
    out[f"{column}_day"] = dt.dt.day
    out[f"{column}_weekday"] = dt.dt.weekday
    return out


def clean_pipeline(df: pd.DataFrame, *steps) -> pd.DataFrame:
    """Apply cleaning steps in order. Each step takes and returns a DataFrame, e.g.
    clean_pipeline(df, strip_whitespace, standardize_column_names)
    """
    for step in steps:
        df = step(df)
    return df