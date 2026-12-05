from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from baselines.text2sql.common.extraction import extract_sql, strip_qwen_thinking

ModelCall = Callable[..., Any]
SqlExecutor = Callable[[str], dict[str, Any]]

PUBLIC_SOURCE = "ysymyth/ReAct"
SQL_START_PATTERN = re.compile(
    r"^\s*(?:with|select|insert|update|delete)\b",
    flags=re.IGNORECASE,
)


def _as_dict(model_result: Any) -> dict[str, Any]:
    if hasattr(model_result, "as_dict"):
        return model_result.as_dict()
    return model_result


def _merge_usage(results: list[dict[str, Any]]) -> dict[str, int]:
    merged = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for result in results:
        usage = result.get("usage") or {}
        for key in merged:
            value = usage.get(key, 0)
            if isinstance(value, int | float):
                merged[key] += int(value)
    return merged


def _merge_latency(results: list[dict[str, Any]]) -> float | None:
    total = 0.0
    seen = False
    for result in results:
        latency = result.get("latency_seconds")
        if isinstance(latency, int | float):
            total += float(latency)
            seen = True
    return round(total, 4) if seen else None


def _parse_react_step(text: str, step: int) -> tuple[str, str, str] | None:
    clean = strip_qwen_thinking(text).strip()
    thought_prefix = re.compile(rf"^Thought\s*{step}\s*:\s*", flags=re.IGNORECASE)
    clean = thought_prefix.sub("", clean, count=1).strip()
    action_match = re.search(
        rf"\n?\s*Action\s*{step}\s*:\s*(execute_sql|Finish)\s*\[(.*?)\]",
        clean,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not action_match:
        action_match = re.search(
            r"\n?\s*Action\s*N\s*:\s*Finish\s*\[(.*?)\]",
            clean,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not action_match:
            return None
        thought = clean[: action_match.start()].strip()
        return thought, "finish", action_match.group(1).strip()
    thought = clean[: action_match.start()].strip()
    action_name = action_match.group(1).lower()
    action_input = action_match.group(2).strip()
    return thought, action_name, action_input


def _extract_query_sql(text: str) -> str:
    sql = extract_sql(text)
    return sql if SQL_START_PATTERN.match(sql) else ""


def _compact_observation(observation: dict[str, Any], *, max_rows: int = 3) -> dict[str, Any]:
    compact = {
        "status": observation.get("status"),
        "row_count": observation.get("row_count", 0),
        "sample_rows": observation.get("sample_rows") or [],
        "error": observation.get("error"),
        "result_truncated": observation.get("result_truncated", False),
    }
    rows = compact["sample_rows"]
    if isinstance(rows, list):
        compact["sample_rows"] = rows[:max_rows]
    else:
        compact["sample_rows"] = []
    return compact


def _render_observation(observation: dict[str, Any]) -> str:
    return json.dumps(_compact_observation(observation), ensure_ascii=False, sort_keys=True)


def format_react_text2sql_prompt(*, schema_sql: str, question: str) -> str:
    return (
        "You are a text-to-SQL ReAct agent. Use Thought, Action, and Observation steps.\n"
        "Available action: execute_sql[SQL query]. Finish with Action N: Finish[final SQL].\n"
        "The Finish bracket must contain an executable SQL query, not the query result value.\n"
        "Do not use any gold answer or gold SQL. Do not explain after finishing.\n\n"
        "Database schema:\n"
        f"{schema_sql.strip()}\n\n"
        f"Question: {question.strip()}\n"
        "Thought 1:"
    )


def run_react_sql_tool(
    *,
    schema_sql: str,
    question: str,
    call_model: ModelCall,
    execute_sql: SqlExecutor,
    max_steps: int = 8,
) -> dict[str, Any]:
    base_prompt = format_react_text2sql_prompt(schema_sql=schema_sql, question=question)
    transcript = base_prompt
    model_results: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    final_sql = ""
    raw_output = ""

    for step in range(1, max_steps + 1):
        stop = [f"\nObservation {step}:"]
        model_result = _as_dict(call_model(transcript, stop=stop))
        model_results.append(model_result)
        raw_output = model_result.get("content", "")
        parsed_step = _parse_react_step(raw_output, step)
        if parsed_step is None:
            final_sql = _extract_query_sql(raw_output)
            break

        thought, action_name, action_input = parsed_step
        if action_name == "finish":
            final_sql = _extract_query_sql(action_input)
            break

        candidate_sql = _extract_query_sql(action_input)
        if not candidate_sql:
            final_sql = _extract_query_sql(raw_output)
            break

        observation = execute_sql(candidate_sql)
        compact_observation = _compact_observation(observation)
        tool_calls.append(
            {
                "tool": "execute_sql",
                "sql": candidate_sql,
                "observation": compact_observation,
            }
        )
        transcript = (
            transcript.rstrip()
            + f" {thought}\n"
            + f"Action {step}: execute_sql[{action_input}]\n"
            + f"Observation {step}: {_render_observation(observation)}\n\n"
            + f"Thought {step + 1}:"
        )

    return {
        "raw_output": raw_output,
        "pred_sql": final_sql,
        "tool_calls": tool_calls,
        "usage": _merge_usage(model_results),
        "latency_seconds": _merge_latency(model_results),
        "retrieval": {
            "method": "react_original_public_adapter",
            "public_source": PUBLIC_SOURCE,
            "max_steps": max_steps,
        },
        "retrieved_examples": [],
        "retrieved_schema_chunks": [],
    }
