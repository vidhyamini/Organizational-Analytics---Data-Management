"""regression_tools.py

Thin wrappers around statsmodels OLS.

- run_ols: specify y, x columns, and which columns to dummy-code, then run the
  regression. The dataframe you pass in is never modified.
- compare_models: put several fitted models side by side in one table.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd
import statsmodels.api as sm
from statsmodels.iolib.summary2 import summary_col


def run_ols(
    df: pd.DataFrame,
    y: str,
    x_cols: Sequence[str],
    dummy_cols: Sequence[str] | None = None,
    drop_first: bool = True,
    add_const: bool = True,
    cov_type: str | None = None,
    print_summary: bool = True,
):
    """Run an OLS regression and return the statsmodels results object.

    Parameters
    ----------
    df : A cleaned dataframe (it is only copied inside the function, never modified).
    y : Column name of the dependent variable.
    x_cols : All independent variables (including those to be dummy-coded).
    dummy_cols : Columns within x_cols to convert into dummy variables.
    drop_first : Drop the first category of each dummy column as the reference
        group (avoids perfect collinearity).
    add_const : Whether to add an intercept.
    cov_type : Standard error type, e.g. "HC3" for robust errors. If None,
        statsmodels' default "nonrobust" is used.
    print_summary : Whether to print model.summary().

    This function does no cleaning: if any used column contains NA, it raises
    a ValueError.
    """
    x_cols = list(x_cols)
    dummy_cols = list(dummy_cols or [])

    # Check that all columns exist
    missing = [c for c in [y, *x_cols] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in df: {missing}")

    # dummy_cols must be a subset of x_cols
    not_in_x = [c for c in dummy_cols if c not in x_cols]
    if not_in_x:
        raise ValueError(f"dummy_cols must be included in x_cols; not found: {not_in_x}")

    # Copy only the needed columns so the original df is untouched
    data = df[[y, *x_cols]].copy()

    # No cleaning here, but fail loudly on NA instead of letting statsmodels
    # silently produce NaN results
    if data.isna().any().any():
        na_cols = data.columns[data.isna().any()].tolist()
        raise ValueError(f"These columns contain NA, please clean them first: {na_cols}")

    if dummy_cols:
        data = pd.get_dummies(
            data, columns=dummy_cols, drop_first=drop_first, dtype=int
        )

    y_series = data[y]
    X = data.drop(columns=[y])

    # Convert bool columns to int
    bool_cols = X.select_dtypes(include="bool").columns
    X = X.astype({c: int for c in bool_cols})

    # Make sure no categorical column was left un-encoded
    non_numeric = X.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise TypeError(
            f"These columns are not numeric; add them to dummy_cols or convert them first: {non_numeric}"
        )
    if not pd.api.types.is_numeric_dtype(y_series):
        raise TypeError(f"Dependent variable {y} is not numeric")

    if add_const:
        X = sm.add_constant(X)

    model = sm.OLS(y_series, X).fit(cov_type=cov_type or "nonrobust")

    if print_summary:
        print(model.summary())

    return model



def compare_models(
    models: Mapping[str, object],
    stars: bool = True,
    float_format: str = "%.3f",
):
    """Put several fitted models side by side in a styled table."""

    results = summary_col(
        list(models.values()),
        model_names=list(models.keys()),
        stars=stars,
        float_format=float_format,
        info_dict={"N": lambda res: f"{int(res.nobs)}"},
    )

    # Convert summary table to DataFrame
    df_table = results.tables[0]

    # Apply styling
    styled = df_table.style.set_table_styles([
        {
            "selector": "table",
            "props": [
                ("border-collapse", "collapse"),
                ("background-color", "white"),
                ("font-family", "Arial"),
                ("font-size", "13px"),
            ],
        },
        {
            "selector": "th",
            "props": [
                ("background-color", "#E8EDF3"),
                ("color", "#333333"),
                ("font-weight", "bold"),
                ("border", "1px solid #D0D7DE"),
                ("padding", "8px"),
                ("text-align", "center"),
            ],
        },
        {
            "selector": "td",
            "props": [
                ("border", "1px solid #E0E0E0"),
                ("padding", "7px 12px"),
            ],
        },
        {
            "selector": "tr:nth-child(even)",
            "props": [
                ("background-color", "#F5F7FA"),
            ],
        },
    ])

    return styled
