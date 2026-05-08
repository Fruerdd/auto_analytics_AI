"""Groq-backed LLM client. Free tier hosts Llama 3.3 70B — no Anthropic dependency."""
from __future__ import annotations

import os
from pathlib import Path

from groq import Groq

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "Missing GROQ_API_KEY. Get a free key at https://console.groq.com/keys"
            )
        self._client = Groq(api_key=key)
        self.model = model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL)

    def _chat(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_sql(self, schema: str, question: str, history: str = "") -> str:
        prompt = _load_prompt("sql_gen").format(
            schema=schema, question=question, history=history or "(none)"
        )
        return _strip_sql(self._chat(prompt, max_tokens=512))

    def fix_sql(self, schema: str, sql: str, error: str) -> str:
        prompt = _load_prompt("sql_fix").format(schema=schema, sql=sql, error=error)
        return _strip_sql(self._chat(prompt, max_tokens=512))

    def explain_sql(self, sql: str) -> str:
        prompt = _load_prompt("explain").format(sql=sql)
        return self._chat(prompt, max_tokens=200, temperature=0.2)

    def find_anomalies(self, question: str, result_preview: str) -> str:
        prompt = _load_prompt("anomaly").format(question=question, result=result_preview)
        return self._chat(prompt, max_tokens=200, temperature=0.2)


def _strip_sql(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    for prefix in ("sql\n", "SQL:\n", "sql:\n"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].lstrip()
    return text.rstrip(";").strip()
