"""Run the SQL analysis of the trace with DuckDB and write sql/report.md.

    uv run python sql/run.py                 # needs the raw trace, a few seconds

sql/views.sql builds a `jobs` table from the raw CSV files; every file in sql/queries/ is one
question about it. DuckDB reads the CSV files directly: no database server, nothing to load.
The same queries run on any SQL warehouse with small changes (QUALIFY, FILTER and quantile_cont
are also in Snowflake, BigQuery or Postgres under these or similar names).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
SAMPLE_EVERY = 200          # query 07 computes the point-in-time feature for every 200th job


def connect(data_dir: str | Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute((HERE / "views.sql").read_text().replace("{data_dir}", str(data_dir)))
    return con


def query(con: duckdb.DuckDBPyConnection, name: str, sample_every: int = SAMPLE_EVERY):
    """Result of sql/queries/<name>.sql as a pandas DataFrame."""
    return con.execute((HERE / "queries" / f"{name}.sql").read_text().replace("{sample_every}", str(sample_every))).df()


def run_all(con: duckdb.DuckDBPyConnection, sample_every: int = SAMPLE_EVERY) -> dict:
    results = {}
    for path in sorted((HERE / "queries").glob("*.sql")):
        results[path.stem] = query(con, path.stem, sample_every)
        if path.stem == "07_point_in_time_feature":
            con.register("point_in_time", results[path.stem])      # query 08 reads it
    return results


def cell(value) -> str:
    import pandas as pd

    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, float):
        return f"{int(value):,}" if value == int(value) and abs(value) >= 1000 else f"{round(value, 3):g}"
    if hasattr(value, "item"):
        return cell(value.item())
    return f"{value:,}" if isinstance(value, int) else str(value)


def to_markdown(results: dict) -> str:
    lines = ["# SQL analysis of the trace", "",
             "Written by `sql/run.py` (DuckDB over the raw CSV files). Each section is one file in `sql/queries/`.", ""]
    for name, frame in results.items():
        text = (HERE / "queries" / f"{name}.sql").read_text()
        question = " ".join(line[3:] for line in text.splitlines() if line.startswith("-- "))
        shown = frame.head(8) if name == "07_point_in_time_feature" else frame
        lines += [f"## {name}", "", question, ""]
        lines += ["| " + " | ".join(shown.columns) + " |", "|" + "---|" * len(shown.columns)]
        for row in shown.itertuples(index=False):
            lines.append("| " + " | ".join(cell(v) for v in row) + " |")
        if len(shown) < len(frame):
            lines += ["", f"(first {len(shown)} of {len(frame):,} rows)"]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(HERE.parent / "data" / "raw"))
    parser.add_argument("--output", default=str(HERE / "report.md"))
    args = parser.parse_args()
    text = to_markdown(run_all(connect(args.data_dir)))
    Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
