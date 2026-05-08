"""DuckDB executor with self-healing retry loop."""
from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd


@dataclass
class QueryResult:
    sql: str
    df: pd.DataFrame
    attempts: list[tuple[str, str]] = field(default_factory=list)  # (sql, error) pairs


class QueryExecutor:
    def __init__(self, df: pd.DataFrame):
        self.con = duckdb.connect(":memory:")
        self.con.register("df", df)

    def run(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).fetchdf()

    def run_with_retries(
        self, sql: str, fix_fn, max_retries: int = 2
    ) -> QueryResult:
        """Run SQL; on error, call fix_fn(sql, error) and retry."""
        attempts: list[tuple[str, str]] = []
        current = sql
        for _ in range(max_retries + 1):
            try:
                df = self.run(current)
                return QueryResult(sql=current, df=df, attempts=attempts)
            except Exception as e:
                err = str(e)
                attempts.append((current, err))
                current = fix_fn(current, err)
        # Final attempt — let it raise
        df = self.run(current)
        return QueryResult(sql=current, df=df, attempts=attempts)

    def close(self) -> None:
        self.con.close()
