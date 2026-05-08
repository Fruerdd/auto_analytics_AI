"""Auto Analytics AI — text-to-SQL analytics over CSVs.

Streamlit entrypoint. Anthropic-style UI. Free LLM via Groq.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import (
    LLMClient,
    QueryExecutor,
    build_overview,
    dataset_metrics,
    extract_schema,
    pick_chart,
)
from agent.charter import CHART_TYPES

load_dotenv()

ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT / "data" / "sample_ecommerce.csv"
HISTORY_TURNS = 3

SAMPLE_QUESTIONS = [
    "Which product category has the highest return rate?",
    "Show monthly revenue trend over the year",
    "Average delivery delay by region",
    "Top 10 products by total revenue",
    "Distribution of customer ratings excluding returned orders",
    "Monthly cohort retention analysis",
    "Pie chart of revenue share by category",
]


# ---------- page setup ----------

st.set_page_config(
    page_title="Auto Analytics AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    css = (ROOT / "styles" / "anthropic.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


_inject_css()


# ---------- session state ----------

def _init_state() -> None:
    st.session_state.setdefault("df", None)
    st.session_state.setdefault("df_name", None)
    st.session_state.setdefault("history", [])  # list of dicts: question, sql, df, explanation, anomaly
    st.session_state.setdefault("api_key", os.environ.get("GROQ_API_KEY", ""))


_init_state()


# ---------- sidebar ----------

with st.sidebar:
    st.markdown("### ◈ Auto Analytics AI")
    st.markdown(
        "<span class='tagline'>Ask your data anything.</span>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Data")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    use_sample = st.button(
        "Try with sample dataset" if not SAMPLE_CSV.exists() else "Use sample dataset",
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("#### Model")
    api_key_input = st.text_input(
        "Groq API key",
        value=st.session_state["api_key"],
        type="password",
        help="Free key at https://console.groq.com/keys",
        placeholder="gsk_...",
    )
    st.session_state["api_key"] = api_key_input

    model_name = st.selectbox(
        "Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "qwen/qwen3-32b",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("#### Session")
    if st.button("Reset chat", use_container_width=True):
        st.session_state["history"] = []
        st.rerun()


# ---------- load data ----------

def _load_csv(file_or_path) -> pd.DataFrame:
    df = pd.read_csv(file_or_path)
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().head(20)
            if len(sample) and all(_looks_date(s) for s in sample):
                try:
                    df[col] = pd.to_datetime(df[col], errors="ignore")
                except Exception:
                    pass
    return df


def _looks_date(s) -> bool:
    if not isinstance(s, str):
        return False
    return len(s) >= 8 and any(sep in s for sep in ("-", "/")) and any(c.isdigit() for c in s)


if uploaded is not None:
    st.session_state["df"] = _load_csv(uploaded)
    st.session_state["df_name"] = uploaded.name
    st.session_state["history"] = []

if use_sample and SAMPLE_CSV.exists():
    st.session_state["df"] = _load_csv(SAMPLE_CSV)
    st.session_state["df_name"] = "sample_ecommerce.csv"
    st.session_state["history"] = []
elif use_sample and not SAMPLE_CSV.exists():
    st.warning("Sample dataset not generated. Run: `python data/generate_sample.py`")


# ---------- header ----------

st.markdown("# Auto Analytics AI")
st.markdown(
    "<p class='tagline'>Upload a CSV. Ask in plain English. Get SQL + charts + insights.</p>",
    unsafe_allow_html=True,
)


# ---------- main ----------

df = st.session_state["df"]

if df is None:
    st.info("Upload a CSV in the sidebar — or click *Use sample dataset* — to get started.")
    st.markdown("**Try questions like:**")
    pills = " ".join(f"<span class='sample-q'>{q}</span>" for q in SAMPLE_QUESTIONS)
    st.markdown(pills, unsafe_allow_html=True)
    st.stop()


# Dataset preview
st.markdown(f"### {st.session_state['df_name']}")

metrics = dataset_metrics(df)
metric_cols = st.columns(len(metrics))
for (label, value), col in zip(metrics.items(), metric_cols):
    col.metric(label, value)

with st.expander("Column overview", expanded=False):
    st.markdown("**Per-column summary** — type, uniques, missing values, ranges, samples.")
    st.dataframe(build_overview(df), use_container_width=True, hide_index=True)
    st.markdown("**First 10 rows**")
    st.dataframe(df.head(10), use_container_width=True)


def _format_history(turns: list[dict]) -> str:
    if not turns:
        return "(none)"
    lines = []
    for t in turns:
        lines.append(f"Q: {t['question']}")
        lines.append(f"SQL: {t['sql']}")
    return "\n".join(lines)


# History rendering
def _render_turn(idx: int, turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn.get("explanation"):
            st.markdown(f"**{turn['explanation']}**")

        df_result = turn.get("df_result")
        if df_result is not None and not df_result.empty:
            current_type = turn.get("chart_type", "auto")
            chosen = st.selectbox(
                "Chart type",
                options=CHART_TYPES,
                index=CHART_TYPES.index(current_type) if current_type in CHART_TYPES else 0,
                key=f"chart_type_{idx}",
                help="'auto' picks based on the question + result shape. Override here to force a specific chart.",
            )
            if chosen != current_type:
                turn["chart_type"] = chosen

            fig = pick_chart(df_result, turn["question"], chart_type=chosen)
            st.plotly_chart(fig, use_container_width=True, key=f"chart_{idx}")

            with st.expander("Result table"):
                st.dataframe(df_result, use_container_width=True)

        with st.expander("SQL"):
            st.code(turn["sql"], language="sql")
        if turn.get("anomaly") and turn["anomaly"].lower() != "no anomalies detected.":
            st.warning(f"**Notable:** {turn['anomaly']}")
        if turn.get("retries"):
            with st.expander(f"Self-healing ({len(turn['retries'])} retry)"):
                for i, (sql, err) in enumerate(turn["retries"], 1):
                    st.markdown(f"**Attempt {i} failed:** `{err}`")
                    st.code(sql, language="sql")


for idx, turn in enumerate(st.session_state["history"]):
    _render_turn(idx, turn)


# Chat input
prompt = st.chat_input("Ask a question about your data…")

if prompt:
    if not st.session_state["api_key"]:
        st.error("Add your Groq API key in the sidebar to ask questions.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            llm = LLMClient(api_key=st.session_state["api_key"], model=model_name)
        except Exception as e:
            st.error(str(e))
            st.stop()

        schema = extract_schema(df)
        history_str = _format_history(st.session_state["history"][-HISTORY_TURNS:])

        with st.spinner("Generating SQL…"):
            sql = llm.generate_sql(schema=schema, question=prompt, history=history_str)

        executor = QueryExecutor(df)
        try:
            with st.spinner("Running query…"):
                result = executor.run_with_retries(
                    sql, lambda s, e: llm.fix_sql(schema, s, e), max_retries=2
                )
        except Exception as e:
            st.error(f"Query failed after retries: {e}")
            st.code(sql, language="sql")
            st.stop()
        finally:
            executor.close()

        with st.spinner("Analysing result…"):
            explanation = llm.explain_sql(result.sql)
            preview = result.df.head(20).to_csv(index=False)
            anomaly = llm.find_anomalies(prompt, preview)

    st.session_state["history"].append({
        "question": prompt,
        "sql": result.sql,
        "df_result": result.df,
        "explanation": explanation,
        "anomaly": anomaly,
        "retries": result.attempts,
        "chart_type": "auto",
    })
    st.rerun()
