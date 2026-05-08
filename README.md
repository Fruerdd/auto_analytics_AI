# Auto Analytics AI

> Upload a CSV. Ask in plain English. Get SQL + interactive charts + insights.

A text-to-SQL analytics agent that turns any CSV into a conversational data exploration session. No database setup, no chart-type picking, no API costs — runs on **free open models** via the Groq API.

![tagline](https://img.shields.io/badge/stack-Streamlit_·_DuckDB_·_Plotly_·_Llama_3.3-CC785C)
![license](https://img.shields.io/badge/license-MIT-3D2E26)

---

## What it does

1. **Upload any CSV** — schema is inferred and fed to the LLM as exact column names + types + samples.
2. **Ask a question** in plain English ("which product category has the highest return rate?").
3. The LLM generates a **DuckDB SQL** query against your file.
4. Query runs in-memory; if it fails, a **self-healing retry loop** sends the error back to the LLM for correction.
5. The result is auto-rendered as a **Plotly chart** picked from the result shape (line / bar / pie / scatter / KPI).
6. A second LLM call gives a **plain-English explanation** of the query.
7. A third pass flags **anomalies** worth investigating.
8. **Multi-turn chat** keeps prior queries in context — ask follow-ups like "now filter that to Q4."

## Why this is different

Most "text-to-SQL" demos use OpenAI + SQLite + a pre-loaded schema. This project:

- Works on **arbitrary user-uploaded CSVs** (not a fixed schema).
- Runs on **free open models** (Llama 3.3 70B via Groq) — anyone can clone it and demo without paying.
- **Self-heals** failed SQL via an LLM-driven retry loop.
- **Picks charts automatically** from result shape — no UI for chart-type selection.
- **Custom Anthropic-inspired UI** — clay/cream palette, serif headings, designed to look like a polished product, not a Jupyter dashboard.

## Architecture

```
┌────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────┐
│  Streamlit │ ──▶ │ schema.py    │ ──▶ │  Groq LLM   │ ──▶ │  DuckDB  │
│  (CSV +    │     │ (inferred    │     │  (SQL gen,  │     │ (in-mem  │
│   chat)    │     │  schema)     │     │   self-fix) │     │  query)  │
└────────────┘     └──────────────┘     └─────────────┘     └──────────┘
        ▲                                                           │
        │                                                           ▼
        │                ┌──────────────┐                   ┌──────────────┐
        └─────────────── │  Plotly      │ ◀─────────────────│  charter.py  │
                         │  (auto-pick) │                   │  (shape →    │
                         └──────────────┘                   │   chart)     │
                                                            └──────────────┘
```

## Quickstart

```bash
git clone https://github.com/<you>/auto_analytics_AI.git
cd auto_analytics_AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate the sample dataset
python data/generate_sample.py

# Get a free Groq key: https://console.groq.com/keys
cp .env.example .env  # then paste your key

streamlit run app.py
```

The app opens at `http://localhost:8501`. Click **Use sample dataset** in the sidebar and try one of the seeded questions.

## Sample questions (work on the bundled dataset)

- *Which product category has the highest return rate?*
- *Show monthly revenue trend over the year.*
- *Average delivery delay by region — sorted by slowest.*
- *Top 10 products by total revenue.*
- *Distribution of customer ratings, excluding returned orders.*
- *Are there days where revenue spiked unusually high?*

## Project layout

```
auto_analytics_AI/
├── app.py                    # Streamlit entrypoint + Anthropic-style CSS injection
├── agent/
│   ├── schema.py             # CSV → typed schema string for the LLM
│   ├── llm.py                # Groq client (SQL gen / fix / explain / anomaly)
│   ├── executor.py           # DuckDB runner with self-healing retry loop
│   └── charter.py            # Result shape → Plotly chart selector
├── prompts/
│   ├── sql_gen.txt           # System prompt — the product
│   ├── sql_fix.txt           # Retry prompt with error context
│   ├── explain.txt           # Plain-English query summary
│   └── anomaly.txt           # Outlier flagger
├── styles/
│   └── anthropic.css         # Clay/cream palette, serif headings
├── data/
│   ├── generate_sample.py    # Synthetic e-commerce dataset generator
│   └── sample_ecommerce.csv  # 800-row demo CSV (generated)
├── requirements.txt
├── .env.example
└── README.md
```

## Configuration

| Env var          | Default                         | Notes                                            |
| ---------------- | ------------------------------- | ------------------------------------------------ |
| `GROQ_API_KEY`   | —                               | Required. Free at console.groq.com/keys.         |
| `GROQ_MODEL`     | `llama-3.3-70b-versatile`       | Any Groq-hosted model; switchable in the sidebar.|

The `LLMClient` is provider-agnostic — swap to Ollama / HuggingFace by replacing the `_chat` method.

## Roadmap

- [ ] Multi-CSV uploads with auto-detected join keys
- [ ] Dashboard mode — pin queries as cards
- [ ] Export pinned dashboard as a static HTML report
- [ ] Local Ollama backend toggle
- [ ] Fine-tuned small SQL model option (defog/sqlcoder) for offline use

## License

MIT
