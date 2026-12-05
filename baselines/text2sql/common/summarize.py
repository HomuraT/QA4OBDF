from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def collect_summaries(output_dirs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for output_dir in output_dirs:
        summary_path = output_dir / "summary.json"
        if not summary_path.exists():
            continue
        row = json.loads(summary_path.read_text(encoding="utf-8"))
        row["output_dir"] = str(output_dir)
        rows.append(row)
    rows.sort(key=lambda row: str(row.get("method") or row.get("prompt_name") or ""))
    return rows


def format_markdown(rows: list[dict[str, Any]]) -> str:
    headers = [
        "method",
        "prompt_name",
        "completed",
        "ok",
        "errors",
        "execution_match",
        "execution_match_rate",
        "execution_errors",
        "total_tokens",
        "average_latency_seconds",
        "output_dir",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize text2sql baseline outputs.")
    parser.add_argument("output_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = format_markdown(collect_summaries(args.output_dirs))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
