"""Chart selection. 8 chart types + keyword hint parser + shape-based auto-pick."""
from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Anthropic-inspired palette
ANTHROPIC_COLORS = ["#CC785C", "#D97757", "#3D2E26", "#8B6F47", "#A6906F", "#6B4226", "#E89A7E", "#C8B88A"]
PLOT_BG = "#F5F2EA"
PAPER_BG = "#F0EEE6"
FONT_COLOR = "#2B1A0F"

CHART_TYPES = [
    "auto",
    "bar",
    "line",
    "pie",
    "donut",
    "scatter",
    "area",
    "histogram",
    "box",
    "heatmap",
    "cohort",
]

# Keyword → chart type. Matched against the user question (case-insensitive).
_HINTS = [
    (r"\b(cohort( analysis)?|retention( curve)?|repeat (purchase|customer))\b", "cohort"),
    (r"\bdonut|doughnut\b", "donut"),
    (r"\bpie( chart)?\b", "pie"),
    (r"\b(line chart|line graph|trend|over time|time series|timeline)\b", "line"),
    (r"\b(area chart|stacked area|filled line)\b", "area"),
    (r"\b(bar chart|bar graph|column chart)\b", "bar"),
    (r"\b(scatter( ?plot)?|correlation|relationship between)\b", "scatter"),
    (r"\b(histogram|distribution of|frequency of)\b", "histogram"),
    (r"\b(box ?plot|whisker|quartile)\b", "box"),
    (r"\b(heat ?map|matrix)\b", "heatmap"),
]


def parse_chart_hint(question: str) -> str | None:
    if not question:
        return None
    q = question.lower()
    for pat, t in _HINTS:
        if re.search(pat, q):
            return t
    return None


def pick_chart(df: pd.DataFrame, question: str = "", chart_type: str = "auto") -> go.Figure:
    if df.empty:
        return _empty_fig("No data returned.")

    if chart_type == "auto":
        hint = parse_chart_hint(question)
        if hint:
            try:
                fig = _render(df, hint)
                return _style(fig, question)
            except Exception:
                pass
        return _style(_auto_pick(df), question)

    try:
        fig = _render(df, chart_type)
    except Exception as e:
        fig = _empty_fig(f"Cannot render {chart_type}: {e}. Result shape may not fit.")
    return _style(fig, question)


# ---------- shape-based auto-pick ----------

def _auto_pick(df: pd.DataFrame) -> go.Figure:
    cols = df.columns.tolist()
    numeric_cols = df.select_dtypes("number").columns.tolist()
    n_numeric = len(numeric_cols)
    n_rows = len(df)
    has_date = _has_date_column(df)

    if _looks_like_cohort(cols):
        try:
            return _cohort(df)
        except Exception:
            pass

    if n_rows == 1 and n_numeric >= 1:
        return _single_value(df, numeric_cols[0])
    if has_date and n_numeric >= 1:
        return _line(df)
    if n_numeric == 1 and n_rows <= 8 and len(cols) == 2:
        return _donut(df)
    if n_numeric == 1 and n_rows <= 30:
        return _bar(df)
    if n_numeric >= 2 and n_rows > 20:
        return _scatter(df)
    return _bar(df)


def _looks_like_cohort(cols: list[str]) -> bool:
    lower = [c.lower() for c in cols]
    has_cohort = any("cohort" in c or "first_month" in c or "signup_month" in c for c in lower)
    has_period = any("months_since" in c or "month_n" in c or "period" in c or "month_offset" in c for c in lower)
    return has_cohort and has_period and len(cols) >= 3


# ---------- per-type renderers ----------

def _render(df: pd.DataFrame, chart_type: str) -> go.Figure:
    fn = {
        "bar": _bar,
        "line": _line,
        "pie": _pie,
        "donut": _donut,
        "scatter": _scatter,
        "area": _area,
        "histogram": _histogram,
        "box": _box,
        "heatmap": _heatmap,
        "cohort": _cohort,
    }.get(chart_type)
    if fn is None:
        return _bar(df)
    return fn(df)


def _bar(df: pd.DataFrame) -> go.Figure:
    x_col, y_col = _xy(df)
    return px.bar(df, x=x_col, y=y_col)


def _line(df: pd.DataFrame) -> go.Figure:
    if _has_date_column(df):
        date_col = _first_date_column(df)
        numeric = df.select_dtypes("number").columns.tolist()
        y = numeric[0] if numeric else df.columns[-1]
        return px.line(df.sort_values(date_col), x=date_col, y=y, markers=True)
    x_col, y_col = _xy(df)
    return px.line(df, x=x_col, y=y_col, markers=True)


def _pie(df: pd.DataFrame) -> go.Figure:
    label_col, value_col = _label_value(df)
    return px.pie(df, names=label_col, values=value_col)


def _donut(df: pd.DataFrame) -> go.Figure:
    label_col, value_col = _label_value(df)
    return px.pie(df, names=label_col, values=value_col, hole=0.45)


def _scatter(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes("number").columns.tolist()
    if len(numeric) < 2:
        raise ValueError("Need 2 numeric columns for scatter")
    color = None
    cat_cols = [c for c in df.columns if c not in numeric]
    if cat_cols and df[cat_cols[0]].nunique() <= 10:
        color = cat_cols[0]
    return px.scatter(df, x=numeric[0], y=numeric[1], color=color)


def _area(df: pd.DataFrame) -> go.Figure:
    if _has_date_column(df):
        date_col = _first_date_column(df)
        numeric = df.select_dtypes("number").columns.tolist()
        y = numeric[0] if numeric else df.columns[-1]
        return px.area(df.sort_values(date_col), x=date_col, y=y)
    x_col, y_col = _xy(df)
    return px.area(df, x=x_col, y=y_col)


def _histogram(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes("number").columns.tolist()
    if not numeric:
        raise ValueError("Need a numeric column for histogram")
    return px.histogram(df, x=numeric[0], nbins=30)


def _box(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes("number").columns.tolist()
    if not numeric:
        raise ValueError("Need a numeric column for box plot")
    cat_cols = [c for c in df.columns if c not in numeric]
    if cat_cols and df[cat_cols[0]].nunique() <= 20:
        return px.box(df, x=cat_cols[0], y=numeric[0])
    return px.box(df, y=numeric[0])


def _cohort(df: pd.DataFrame) -> go.Figure:
    """Cohort heatmap. Expects cohort row, period col, metric value.
    Auto-detects columns by name patterns; falls back to first 3 columns.
    """
    cols = df.columns.tolist()
    cohort_col = _find_col(cols, ["cohort_month", "cohort", "first_month", "signup_month"])
    period_col = _find_col(cols, ["months_since", "month_n", "period", "month_offset", "weeks_since"])
    numeric = df.select_dtypes("number").columns.tolist()
    metric_col = next((c for c in numeric if c not in (cohort_col, period_col)), None)

    if not (cohort_col and period_col and metric_col):
        if len(cols) >= 3:
            cohort_col, period_col, metric_col = cols[0], cols[1], cols[2]
        else:
            raise ValueError("Cohort chart needs 3 columns: cohort, period, metric")

    pivot = df.pivot_table(
        index=cohort_col, columns=period_col, values=metric_col, aggfunc="sum"
    ).sort_index()

    # Cohort triangle: render % of cohort size if metric looks like a count, else raw.
    is_count = "count" in metric_col.lower() or "active" in metric_col.lower() or "users" in metric_col.lower() or "customers" in metric_col.lower()
    if is_count and 0 in pivot.columns:
        pivot_pct = pivot.div(pivot[0], axis=0) * 100
        z = pivot_pct.values
        text = [[f"{v:.0f}%" if not pd.isna(v) else "" for v in row] for row in z]
        title_metric = f"{metric_col} (% of cohort)"
    else:
        z = pivot.values
        text = [[f"{v:.0f}" if not pd.isna(v) else "" for v in row] for row in z]
        title_metric = metric_col

    fig = go.Figure(go.Heatmap(
        z=z,
        x=[str(c) for c in pivot.columns],
        y=[str(i) for i in pivot.index],
        text=text,
        texttemplate="%{text}",
        colorscale=[
            [0.0, "#FAF7EE"],
            [0.25, "#E8C8B0"],
            [0.5, "#D9986F"],
            [0.75, "#CC785C"],
            [1.0, "#6B4226"],
        ],
        hovertemplate="cohort %{y}<br>period %{x}<br>" + title_metric + ": %{z}<extra></extra>",
        showscale=True,
    ))
    fig.update_layout(
        xaxis_title=str(period_col),
        yaxis_title=str(cohort_col),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _find_col(cols: list[str], candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    for cand in candidates:
        for lc, original in lower.items():
            if cand in lc:
                return original
    return None


def _heatmap(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes("number")
    cat_cols = [c for c in df.columns if c not in numeric.columns]
    # Pivot if 2 categorical + 1 numeric
    if len(cat_cols) >= 2 and numeric.shape[1] >= 1:
        pivot = df.pivot_table(
            index=cat_cols[0], columns=cat_cols[1], values=numeric.columns[0], aggfunc="mean"
        )
        return px.imshow(pivot, aspect="auto", color_continuous_scale="Oranges", text_auto=".2f")
    # Else correlation matrix of numeric columns
    if numeric.shape[1] >= 2:
        return px.imshow(
            numeric.corr(), aspect="auto", color_continuous_scale="Oranges", text_auto=".2f"
        )
    raise ValueError("Need 2 categorical + 1 numeric, or 2+ numeric columns")


# ---------- helpers ----------

def _xy(df: pd.DataFrame) -> tuple[str, str]:
    numeric = df.select_dtypes("number").columns.tolist()
    cols = df.columns.tolist()
    if numeric and len(cols) >= 2:
        cat = [c for c in cols if c not in numeric]
        x = cat[0] if cat else cols[0]
        y = numeric[0]
        return x, y
    return cols[0], cols[1] if len(cols) > 1 else cols[0]


def _label_value(df: pd.DataFrame) -> tuple[str, str]:
    numeric = df.select_dtypes("number").columns.tolist()
    cols = df.columns.tolist()
    cat = [c for c in cols if c not in numeric]
    if numeric and cat:
        return cat[0], numeric[0]
    if len(cols) >= 2:
        return cols[0], cols[1]
    return cols[0], cols[0]


def _has_date_column(df: pd.DataFrame) -> bool:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return True
        name = col.lower()
        if any(tok in name for tok in ("date", "time", "month", "year", "day")):
            return True
    return False


def _first_date_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        name = col.lower()
        if any(tok in name for tok in ("date", "time", "month", "year", "day")):
            return col
    return df.columns[0]


def _single_value(df: pd.DataFrame, col: str) -> go.Figure:
    val = df[col].iloc[0]
    return go.Figure(go.Indicator(mode="number", value=float(val), title={"text": col}))


def _empty_fig(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=16, color=FONT_COLOR))
    return _style(fig, "")


def _style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title or None,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
        font=dict(family="Source Serif Pro, Georgia, serif", color=FONT_COLOR, size=14),
        title_font=dict(family="Source Serif Pro, Georgia, serif", size=18, color=FONT_COLOR),
        colorway=ANTHROPIC_COLORS,
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor="#E5E0D2", linecolor="#3D2E26"),
        yaxis=dict(gridcolor="#E5E0D2", linecolor="#3D2E26"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig
