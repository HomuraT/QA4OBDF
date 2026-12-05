from __future__ import annotations

import re


def strip_qwen_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"<think>", text, flags=re.IGNORECASE):
        return ""
    return text.strip()


def extract_sql(text: str) -> str:
    clean = strip_qwen_thinking(text)
    if not clean:
        return ""
    final_sql = re.search(r"Final\s+SQL\s*:\s*(.*)", clean, flags=re.DOTALL | re.IGNORECASE)
    if final_sql:
        final_sql_text = final_sql.group(1).strip()
        fenced_final_sql = re.search(
            r"```(?:sql)?\s*(.*?)```",
            final_sql_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fenced_final_sql:
            return fenced_final_sql.group(1).strip()
        return final_sql_text.strip("`").strip()
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return clean.strip().strip("`")


def normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()
