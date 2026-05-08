"""Schema extraction. Feeds the LLM exact column names + types + samples so it stops hallucinating."""
from __future__ import annotations

import re

import pandas as pd

_DATE_RE = re.compile(
    r"^\s*\d{2,4}[-/]\d{1,2}[-/]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$"
)


def extract_schema(df: pd.DataFrame, max_samples: int = 3) -> str:
    lines = [f"Table: df ({len(df)} rows, {len(df.columns)} columns)", "Columns:"]
    for col in df.columns:
        series = df[col].dropna()
        samples = series.head(max_samples).tolist()
        samples = [_truncate(repr(s)) for s in samples]
        dtype = _friendly_dtype(df[col])
        n_unique = df[col].nunique(dropna=True)
        lines.append(
            f'  - "{col}" ({dtype}, {n_unique} unique): e.g. {", ".join(samples) or "<all null>"}'
        )
    return "\n".join(lines)


def _friendly_dtype(series: pd.Series) -> str:
    dtype = str(series.dtype)
    if "int" in dtype:
        return "INTEGER"
    if "float" in dtype:
        return "DOUBLE"
    if "bool" in dtype:
        return "BOOLEAN"
    if "datetime" in dtype:
        return "TIMESTAMP"
    samples = series.dropna().head(5)
    if len(samples) and isinstance(samples.iloc[0], str):
        if all(isinstance(s, str) and _DATE_RE.match(s) for s in samples):
            return "VARCHAR (date-like)"
    return "VARCHAR"


def _truncate(s: str, n: int = 40) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


# ---------- user-facing overview ----------

_FRIENDLY_TYPE = {
    "INTEGER": "Number",
    "DOUBLE": "Number",
    "BOOLEAN": "Yes/No",
    "TIMESTAMP": "Date",
    "VARCHAR": "Text",
    "VARCHAR (date-like)": "Date (text)",
}


def build_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column summary aimed at humans, not the LLM."""
    rows = []
    n = len(df)
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        raw_dtype = _friendly_dtype(series)
        friendly = _FRIENDLY_TYPE.get(raw_dtype, raw_dtype)
        missing = int(series.isna().sum())
        missing_pct = round(missing / n * 100, 1) if n else 0.0
        n_unique = int(series.nunique(dropna=True))

        stats = _column_stats(series, raw_dtype, non_null)
        sample = ", ".join(_truncate(str(v), 20) for v in non_null.head(3).tolist()) or "—"

        rows.append({
            "Column": col,
            "Type": friendly,
            "Unique": n_unique,
            "Missing": f"{missing} ({missing_pct}%)" if missing else "—",
            "Range / Top values": stats,
            "Sample": sample,
        })
    return pd.DataFrame(rows)


def dataset_metrics(df: pd.DataFrame) -> dict:
    """High-level numbers shown above the column table."""
    n_rows, n_cols = df.shape
    n_dates = sum(1 for c in df.columns if "date" in _friendly_dtype(df[c]).lower())
    n_numeric = df.select_dtypes("number").shape[1]
    n_text = sum(1 for c in df.columns if _friendly_dtype(df[c]).startswith("VARCHAR"))
    mem_kb = df.memory_usage(deep=True).sum() / 1024
    mem_str = f"{mem_kb:.0f} KB" if mem_kb < 1024 else f"{mem_kb/1024:.1f} MB"

    date_range = _global_date_range(df)
    return {
        "Rows": f"{n_rows:,}",
        "Columns": str(n_cols),
        "Numeric": str(n_numeric),
        "Text": str(n_text),
        "Date cols": str(n_dates),
        "Memory": mem_str,
        "Date range": date_range or "—",
    }


def _column_stats(series: pd.Series, raw_dtype: str, non_null: pd.Series) -> str:
    if non_null.empty:
        return "—"
    if raw_dtype in ("INTEGER", "DOUBLE"):
        try:
            mn, mx, mean = non_null.min(), non_null.max(), non_null.mean()
            return f"min {_fmt_num(mn)} · max {_fmt_num(mx)} · avg {_fmt_num(mean)}"
        except Exception:
            return "—"
    if raw_dtype == "BOOLEAN":
        true_n = int((non_null == True).sum())  # noqa: E712
        pct = round(true_n / len(non_null) * 100, 1) if len(non_null) else 0
        return f"True: {true_n} ({pct}%)"
    if raw_dtype == "TIMESTAMP":
        return f"{non_null.min()} → {non_null.max()}"
    if raw_dtype == "VARCHAR (date-like)":
        return f"{non_null.min()} → {non_null.max()}"
    # categorical text → top values
    counts = non_null.value_counts().head(3)
    return ", ".join(f"{_truncate(str(k), 16)} ({v})" for k, v in counts.items())


def _fmt_num(x) -> str:
    try:
        f = float(x)
    except Exception:
        return str(x)
    if f.is_integer() and abs(f) < 1e9:
        return f"{int(f):,}"
    if abs(f) >= 1000:
        return f"{f:,.2f}"
    return f"{f:.2f}"


def _global_date_range(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        dt = _friendly_dtype(df[col])
        if dt in ("TIMESTAMP", "VARCHAR (date-like)"):
            non_null = df[col].dropna()
            if not non_null.empty:
                return f"{non_null.min()} → {non_null.max()}"
    return None
