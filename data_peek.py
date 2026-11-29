"""
data_peek.py
============
Reusable routine for loading a CSV file and checking it for problems.

Usage (in a Jupyter notebook)::

    from data_peek import run_eda

    raw, raw_encoded = run_eda("data/GermanCreditESMT.csv", target="credit_risk")

Each step can also be called on its own, e.g. ``missing_report(raw)``.

Required packages::

    pip install pandas matplotlib seaborn
"""



from __future__ import annotations



import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


import numpy as np
import warnings

sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------
def _in_ipython() -> bool:
    """True when running inside Jupyter / IPython."""
    try:
        from IPython import get_ipython

        return get_ipython() is not None
    except ImportError:
        return False


def _md(text: str) -> None:
    """Show a line of Markdown (falls back to print outside Jupyter)."""
    if _in_ipython():
        from IPython.display import Markdown, display

        display(Markdown(text))
    else:
        print(text)


def _section(title: str) -> None:
    _md(f"## {title}")


def _show(obj: pd.DataFrame, title: str | None = None) -> None:
    """Show a DataFrame as a regular pandas table, with all columns visible."""
    if title:
        _md(f"**{title}**")

    with pd.option_context(
        "display.max_columns", None,
        "display.max_rows", None,
        "display.float_format", "{:,.2f}".format,
    ):
        if _in_ipython():
            from IPython.display import display

            display(obj)
        else:
            print(obj.to_string())


def get_feature_lists(
    df: pd.DataFrame,
    target: str | None = None,
) -> tuple[list[str], list[str]]:
    """Return (numerical_columns, categorical_columns); the target is excluded."""
    numerical = df.select_dtypes(include="number").columns.tolist()
    categorical = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    if target is not None:
        numerical = [c for c in numerical if c != target]
        categorical = [c for c in categorical if c != target]
    return numerical, categorical


# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
def load_data(path: str | Path, **read_kwargs) -> pd.DataFrame:
    """Read a CSV file and print basic information. Extra kwargs go to pd.read_csv."""
    path = Path(path)

    extension = path.suffix.lower()

    if extension == ".csv":
        df = pd.read_csv(path, **read_kwargs)

    elif extension in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(path, **read_kwargs)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            "Use CSV, XLSX, XLS, or XLSM."
        )

    memory_mb = df.memory_usage(deep=True).sum() / 1024**2
    _section("Data loaded")
    _md(
        f"- **File:** `{path}`\n"
        f"- **Rows:** {df.shape[0]:,}\n"
        f"- **Columns:** {df.shape[1]:,}\n"
        f"- **Memory:** {memory_mb:,.2f} MB"
    )
    return df


# ----------------------------------------------------------------------
# 2. Overview: first rows, column info
# ----------------------------------------------------------------------
def overview(df: pd.DataFrame, n_head: int = 5, transpose_head: bool = False) -> None:
    """
    Show the first rows and per-column info (dtype, non-null, unique).

    Set ``transpose_head=True`` to show columns as rows, which is easier to read
    when the data has many columns.
    """
    _section("Overview")

    head = df.head(n_head)
    if transpose_head:
        head = head.T
        head.columns = [f"row {i}" for i in head.columns]
        head.index.name = "column"
    _show(head, title=f"First {n_head} rows")

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")
    print(f"Total cells: {df.size:,}")

    info = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non-null": df.notna().sum(),
            "unique": df.nunique(),
        }
    )
    info.index.name = "column"
    _show(info, title="Column info")


# ----------------------------------------------------------------------
# 3. Missing values
# ----------------------------------------------------------------------
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    _section("Missing values")

    report = pd.DataFrame(
        {
            "missing": df.isna().sum(),
            "missing_pct": df.isna().mean() * 100,
        }
    )
    report = report[report["missing"] > 0].sort_values("missing", ascending=False)
    report.index.name = "column"

    if report.empty:
        _md("OK: no missing values.")
    else:
        _show(report, title="Columns with missing values")
        _md(f"WARNING: {len(report)} column(s) have missing values.")
    return report


# ----------------------------------------------------------------------
# Extra: Detect hidden missing values
# ----------------------------------------------------------------------
def check_hidden_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect missing values stored as text.

    Examples: "NA", "null", "?", "", "   "

    Does not modify the original DataFrame.
    """

    _section("Hidden Missing Value Checks")

    missing_tokens = {
        "na", "n/a", "nan", "null",
        "none", "-", "?", ""
    }

    results = []

    # Check all text columns
    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        # Normalize text temporarily
        normalized = df[col].map(
            lambda x: x.strip().lower()
            if isinstance(x, str) else x
        )

        # Identify hidden missing values
        mask = normalized.map(
            lambda x: isinstance(x, str)
            and x in missing_tokens
        )

        count = int(mask.sum())

        if count > 0:
            results.append({
                "column": col,
                "hidden_missing_count": count,
                "hidden_missing_pct": round(
                    count / len(df) * 100, 2
                ),
                "examples": (
                    df.loc[mask, col]
                    .astype(str)
                    .unique()
                    .tolist()[:5]
                )
            })

    report = pd.DataFrame(
        results,
        columns=[
            "column",
            "hidden_missing_count",
            "hidden_missing_pct",
            "examples"
        ]
    )

    if report.empty:
        _md("OK: No hidden missing values detected.")
    else:
        _show(report, title="Hidden missing values")
        _md(
            "WARNING: These values are stored as text "
            "and may not be recognized as missing."
        )

    return report



# ----------------------------------------------------------------------
# Extra: Check categorical consistency
# ----------------------------------------------------------------------
def check_category_consistency(df: pd.DataFrame) -> dict:
    """
    Detect categorical values that differ only in
    capitalization or surrounding whitespace.

    Does not modify the original DataFrame.
    """

    _section("Categorical Consistency Checks")

    issues = {}

    categorical_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in categorical_cols:

        # Get non-missing string values
        original = df[col].dropna()

        original = original[
            original.map(lambda x: isinstance(x, str))
        ]

        if original.empty:
            continue

        # Normalize temporarily for comparison
        normalized = original.map(
            lambda x: x.strip().casefold()
        )

        mapping = pd.DataFrame({
            "original": original,
            "normalized": normalized
        }).drop_duplicates()

        # Group different original values
        grouped = mapping.groupby("normalized")[
            "original"
        ].agg(list)

        inconsistent = grouped[
            grouped.map(len) > 1
        ]

        if not inconsistent.empty:

            issues[col] = inconsistent

            print(f"\nPotential inconsistencies in: {col}")

            for value, variants in inconsistent.items():
                print(f"  {value}: {variants}")

    if not issues:
        _md("OK: No categorical inconsistencies detected.")

    return issues


# ----------------------------------------------------------------------
# Extra: Detect mixed data types
# ----------------------------------------------------------------------
def check_mixed_datatypes(
    df: pd.DataFrame,
    numeric_threshold: float = 0.7
) -> pd.DataFrame:
    """
    Detect:
    1. Columns containing mixed Python data types.
    2. Text columns containing mostly numeric values.

    Does not modify the original DataFrame.
    """

    _section("Mixed Data Type Checks")

    issues = []

    for col in df.columns:

        series = df[col].dropna()

        if series.empty:
            continue

        # Check actual Python types
        types_found = series.map(
            lambda x: type(x).__name__
        ).unique().tolist()

        mixed_types = len(types_found) > 1

        numeric_ratio = None
        invalid_examples = []

        # Only inspect text/object columns
        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):

            # Attempt numerical conversion
            converted = pd.to_numeric(
                series,
                errors="coerce"
            )

            numeric_ratio = converted.notna().mean()

            invalid_examples = (
                series[converted.isna()]
                .astype(str)
                .unique()
                .tolist()[:5]
            )

        # Detect mostly numeric columns containing invalid text
        suspicious_numeric = (
            numeric_ratio is not None
            and numeric_threshold <= numeric_ratio < 1
        )

        if mixed_types or suspicious_numeric:

            issues.append({
                "column": col,
                "pandas_dtype": str(df[col].dtype),
                "python_types": types_found,
                "numeric_ratio": (
                    round(numeric_ratio, 2)
                    if numeric_ratio is not None
                    else None
                ),
                "invalid_examples": invalid_examples
            })

    report = pd.DataFrame(
        issues,
        columns=[
            "column",
            "pandas_dtype",
            "python_types",
            "numeric_ratio",
            "invalid_examples"
        ]
    )

    if report.empty:
        _md("OK: No suspicious mixed data types detected.")
    else:
        _show(report, title="Potential mixed data type issues")

    return report

# ----------------------------------------------------------------------
# 4. Numerical features: describe + histogram + boxplot
# ----------------------------------------------------------------------
def numeric_summary(df: pd.DataFrame, target: str | None = None) -> pd.DataFrame | None:
    _section("Numerical features")

    numerical, _ = get_feature_lists(df, target)
    if not numerical:
        _md("No numerical columns.")
        return None

    summary = df[numerical].describe().T
    summary["count"] = summary["count"].astype(int)
    summary["skew"] = df[numerical].skew()
    summary.index.name = "column"
    _show(summary, title="describe() + skew")
    return summary


def _plot_grid(n_plots: int, n_cols: int, cell_size: tuple[float, float]):
    n_rows = math.ceil(n_plots / n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(cell_size[0] * n_cols, cell_size[1] * n_rows),
    )
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    return fig, axes


def plot_histograms(
    df: pd.DataFrame,
    target: str | None = None,
    n_cols: int = 3,
    bins: int = 30,
) -> None:
    numerical, _ = get_feature_lists(df, target)
    if not numerical:
        return

    fig, axes = _plot_grid(len(numerical), n_cols, (5, 3.5))
    for ax, col in zip(axes, numerical):
        ax.hist(df[col].dropna(), bins=bins, edgecolor="black", color="lightgray")
        ax.set_title(col, fontsize=12, fontweight="bold")
        ax.set_ylabel("Count")
    for ax in axes[len(numerical):]:
        ax.set_visible(False)

    fig.suptitle("Histograms of numerical features", fontsize=15, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.show()


def plot_boxplots(
    df: pd.DataFrame,
    target: str | None = None,
    n_cols: int = 3,
) -> None:
    numerical, _ = get_feature_lists(df, target)
    if not numerical:
        return

    fig, axes = _plot_grid(len(numerical), n_cols, (5, 3.5))
    for ax, col in zip(axes, numerical):
        sns.boxplot(x=df[col], ax=ax, color="lightgray", fliersize=3)
        ax.set_title(col, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
    for ax in axes[len(numerical):]:
        ax.set_visible(False)

    fig.suptitle("Boxplots of numerical features", fontsize=15, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# 5. Categorical features: describe + countplot
# ----------------------------------------------------------------------
def categorical_summary(df: pd.DataFrame, target: str | None = None) -> pd.DataFrame | None:
    _section("Categorical features")

    _, categorical = get_feature_lists(df, target)
    if not categorical:
        _md("No categorical columns.")
        return None

    summary = df[categorical].describe().T
    summary.index.name = "column"
    _show(summary, title="describe()")
    return summary


def plot_countplots(
    df: pd.DataFrame,
    target: str | None = None,
    n_cols: int = 2,
    top_n: int = 10,
) -> None:
    """One countplot per categorical column; colored by target when one is given."""
    _, categorical = get_feature_lists(df, target)
    if not categorical:
        return

    palette = None
    if target is not None:
        n_classes = df[target].nunique()
        palette = sns.light_palette("dimgray", n_colors=n_classes + 1)[1:]

    fig, axes = _plot_grid(len(categorical), n_cols, (8, 4.5))
    for ax, col in zip(axes, categorical):
        order = df[col].value_counts().head(top_n).index
        sns.countplot(
            data=df,
            y=col,
            hue=target,
            order=order,
            palette=palette,
            ax=ax,
        )
        ax.set_title(f"Distribution of {col}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Count")
        ax.set_ylabel("")
        if target is not None:
            ax.legend(title=target)
    for ax in axes[len(categorical):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# 6. Target variable: class balance
# ----------------------------------------------------------------------
def class_balance(
    df: pd.DataFrame,
    target: str,
    imbalance_threshold: float = 0.2,
    plot: bool = True,
) -> pd.DataFrame:
    """
    Check the class proportions of the target variable.

    ``imbalance_threshold`` is an adjustable parameter: when the smallest class
    share is below it, a warning is shown.
    """
    _section(f"Class balance: {target}")

    counts = df[target].value_counts(dropna=False)
    result = pd.DataFrame({"count": counts.astype(int), "pct": counts / counts.sum() * 100})
    result.index.name = "class"
    _show(result)

    minority_share = counts.min() / counts.sum()
    ratio = counts.max() / counts.min()
    _md(f"Majority : minority = **{ratio:,.2f} : 1**")

    if minority_share < imbalance_threshold:
        _md(
            f"WARNING: the smallest class is {minority_share:.1%} of the data, "
            f"below the {imbalance_threshold:.0%} threshold. Possible class imbalance."
        )
    else:
        _md(
            f"OK: the smallest class is {minority_share:.1%} of the data, "
            f"not below the {imbalance_threshold:.0%} threshold."
        )

    if plot:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.barplot(
            x=counts.index.astype(str),
            y=counts.values,
            color="lightgray",
            edgecolor="black",
            ax=ax,
        )
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")
        ax.set_title(f"Class distribution: {target}", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        plt.tight_layout()
        plt.show()
    return result


# ----------------------------------------------------------------------
# 7. Other common problems: duplicates, constant columns, high cardinality
# ----------------------------------------------------------------------
DEFAULT_NA_TOKENS = ( "n/a", "na", "nan", "null", "none", "-", "?")


def _normalize_missing(df: pd.DataFrame, na_tokens=DEFAULT_NA_TOKENS) -> pd.DataFrame:
    tokens = {t.lower() for t in na_tokens}
    out = df.copy()
    for c in out.select_dtypes(include=["object", "string"]).columns:
        s = out[c]
        mask = s.notna() & s.astype(str).str.strip().str.lower().isin(tokens)
        out[c] = s.mask(mask)
    return out


def quality_checks(
    df: pd.DataFrame,
    target: str | None = None,
    high_card_threshold: int = 50,
    na_warn_threshold: float = 5.0,
    na_tokens=DEFAULT_NA_TOKENS,
    max_preview_rows: int = 5,
    max_na_rows: int = 10,
    id_column: str | None = None, #  if the unique identifier column is known, we can check for duplicates based on that column only. Ex: if employee_id = 101 appeares 2 times with different values, this will bot be triggered with current code. 
) -> None:
    _section("Quality checks")

    n_dup = int(df.duplicated().sum())

    # NEW: Check duplicate IDs
    if id_column is not None:
        if id_column not in df.columns:
            raise ValueError(f"ID column '{id_column}' not found.")

        id_mask = (
            df[id_column].notna()
            & df[id_column].duplicated(keep=False)
        )

        duplicate_id_rows = df.loc[id_mask]
        n_duplicate_ids = duplicate_id_rows[id_column].nunique()

        print(f"\nDuplicate IDs in '{id_column}': {n_duplicate_ids}")
        print(f"Rows affected: {len(duplicate_id_rows)}")

        if not duplicate_id_rows.empty:
            _show(
                duplicate_id_rows.head(10),
                title="Duplicate ID records"
            )


    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    _, categorical = get_feature_lists(df, target)
    high_card = [c for c in categorical if df[c].nunique() > high_card_threshold]

    # NA detection, split into two kinds:
    # - native_na: real missing values (NaN / None / NaT)
    # - text_na: text tokens (e.g. "N/A", "null", "?") that become missing
    #   after normalization
    df_na = _normalize_missing(df, na_tokens)
    native_na_mask = df.isna()
    text_na_mask = df_na.isna() & df.notna()

    na_summary = pd.DataFrame(
        {
            "native_na": native_na_mask.sum(),
            "text_na": text_na_mask.sum(),
        }
    )
    na_summary["total_na"] = na_summary["native_na"] + na_summary["text_na"]
    na_summary["na_pct"] = (na_summary["total_na"] / len(df) * 100).round(2)
    na_summary["dtype"] = df.dtypes.astype(str)
    na_summary = na_summary[na_summary["total_na"] > 0].sort_values(
        "total_na", ascending=False
    )

    na_desc = ", ".join(f"{c} ({p}%)" for c, p in na_summary["na_pct"].items())
    na_status = (
        "OK"
        if na_summary.empty
        else "WARNING" if (na_summary["na_pct"] > na_warn_threshold).any() else "INFO"
    )

    checks = pd.DataFrame(
        [
            ("Duplicate rows", f"{n_dup:,}", "OK" if n_dup == 0 else "WARNING"),
            (
                "Constant columns (only 1 distinct value)",
                ", ".join(constant_cols) if constant_cols else "none",
                "OK" if not constant_cols else "WARNING",
            ),
            (
                f"High-cardinality categorical columns (> {high_card_threshold} values)",
                ", ".join(high_card) if high_card else "none",
                "OK" if not high_card else "WARNING",
            ),
            (
                f"Columns containing NA (WARNING if > {na_warn_threshold}%)",
                na_desc if na_desc else "none",
                na_status,
            ),
        ],
        columns=["check", "result", "status"],
    )
    _show(checks.set_index("check"))

    # Detail: duplicated rows (each distinct duplicated row with its count)
    if n_dup > 0:
        print(f"\nDuplicated rows preview (top {max_preview_rows} by count):")
        dup_preview = (
            df[df.duplicated(keep=False)]
            .value_counts(dropna=False)
            .head(max_preview_rows)
            .rename("count")
            .reset_index()
        )
        _show(dup_preview)



    # Detail: rows containing NA (native or text), with a flag for text N/A
    any_na_mask = native_na_mask | text_na_mask
    na_row_mask = any_na_mask.any(axis=1)
    n_na_rows = int(na_row_mask.sum())
    if n_na_rows > 0:
        print(
            f"\nRows containing NA ({n_na_rows:,} rows, "
            f"showing first {min(max_na_rows, n_na_rows)}):"
        )
        na_rows = df[na_row_mask].head(max_na_rows).copy()
        na_rows.insert(0, "has_text_na", text_na_mask.loc[na_rows.index].any(axis=1))
        _show(na_rows)


# ----------------------------------------------------------------------
# Run everything
# ----------------------------------------------------------------------
def run_eda(
    data: str | Path | pd.DataFrame,
    target: str | None = None,
    imbalance_threshold: float = 0.2,
    encode: bool = True,
    id_column: str | None = None,  # NEW
    **read_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Run all checks in order.

    ``data`` can be a file path or a DataFrame that is already loaded.
    When a DataFrame is passed, ``read_csv_kwargs`` is ignored.

    Returns ``(raw, raw_encoded)``; ``raw_encoded`` is None when ``encode=False``.
    """
    if isinstance(data, pd.DataFrame):
        raw = data.copy()
    else:
        raw = load_data(data, **read_kwargs)

    overview(raw)
    missing_report(raw)

    # NEW: Check hidden missing values
    check_hidden_missing(raw)

    # NEW: Detect inconsistent category labels
    check_category_consistency(raw)

    # NEW: Detect mixed data types
    check_mixed_datatypes(raw)

    quality_checks(raw, target, id_column=id_column)

    numeric_summary(raw, target)
    plot_histograms(raw, target)
    plot_boxplots(raw, target)

    categorical_summary(raw, target)
    plot_countplots(raw, target)

    if target is not None:
        class_balance(raw, target, imbalance_threshold)

    raw_encoded = None
    if encode:
        _, categorical = get_feature_lists(raw, target)
        raw_encoded = pd.get_dummies(raw, columns=categorical, drop_first=True, dtype=int)

    return raw, raw_encoded


# ----------------------------------------------------------------------
# Correlation heatmap
# ----------------------------------------------------------------------
def plot_corr_heatmap(
    df,
    columns=None,
    method="pearson",
    title="Correlation Matrix",
    annot=True,
    fmt=".2f",
    triangle=True,
    figsize=None,
    save_path=None,
):
    """Plot a correlation heatmap, optionally for selected columns only.

    Parameters
    ----------
    df : pd.DataFrame
        The raw data (note: pass the DataFrame, not a correlation matrix).
    columns : list of str or None
        Columns to include. If None, all numeric columns are used.
    method : str
        Correlation method: "pearson", "spearman" or "kendall".
    title : str
        Plot title.
    annot : bool
        Whether to show the value in each cell.
    fmt : str
        Number format for the cell values.
    triangle : bool
        If True, show only the lower triangle.
    figsize : tuple or None
        Figure size. If None, it is set from the number of columns.
    save_path : str or None
        If given, the figure is saved to this path.
    """
    if columns is None:
        data = df.select_dtypes(include=["number"])
    else:
        if isinstance(columns, str):
            columns = [columns]

        # Keep only columns that exist and are numeric; skip the rest with a
        # warning instead of stopping
        missing = [c for c in columns if c not in df.columns]
        non_numeric = [
            c for c in columns
            if c in df.columns and not np.issubdtype(df[c].dtype, np.number)
        ]
        if missing:
            warnings.warn(f"Columns not found, skipped: {missing}")
        if non_numeric:
            warnings.warn(f"Columns are not numeric, skipped: {non_numeric}")

        valid = [c for c in columns if c in df.columns and c not in non_numeric]
        data = df[valid]

    if data.shape[1] < 2:
        warnings.warn("Fewer than 2 numeric columns available; cannot compute correlation.")
        return None

    corr_matrix = data.corr(method=method)

    n = len(corr_matrix)
    if figsize is None:
        size = max(6, n * 0.7)
        figsize = (size + 1, size)

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1) if triangle else None

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=annot,
        fmt=fmt,
        annot_kws={"size": 8},
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    return corr_matrix