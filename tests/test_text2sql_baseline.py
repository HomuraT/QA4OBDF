import json
import time
from pathlib import Path

import httpx

from baselines.common.io import append_jsonl, load_completed_ids
from baselines.common.execution import evaluate_query_execution, summarize_query_result
from baselines.common.model_client import OpenAIEmbeddingModelClient
from baselines.common.model_client import OpenAIChatModelClient
from baselines.common.run import RunStats
from baselines.common.sparql_tool import evaluate_sparql_execution
from baselines.text2sql.dail_sql.vkg_adapter import (
    format_dail_sql_prompt,
    load_allowed_example_pool,
    post_process_dail_sql_output,
    select_dail_sql_examples,
)
from baselines.text2sql.react_original.vkg_adapter import format_react_text2sql_prompt, run_react_sql_tool
from baselines.text2sql.schema_only_cot.adapter import format_schema_only_cot_prompt
from baselines.text2sql.schema_only.adapter import format_schema_only_prompt
from baselines.text2sql.common.sql_tool import (
    execute_sql_tool,
    evaluate_sql_execution,
    limit_sql_for_evaluation,
    summarize_sql_result,
)
from baselines.text2sql.common.summarize import collect_summaries, format_markdown
from baselines.text2sql.common.extraction import extract_sql, normalize_sql
from baselines.text2sql.runner import load_database_index, load_samples, run_text2sql_baseline
from scripts.text2sql.build_external_example_pool import filter_candidates
from src.config.api_and_models import get_api_configuration


def _fake_chat_response(
    *,
    content: str,
    usage: dict | None = None,
    model: str = "Qwen/Qwen3-8B",
    finish_reason: str | None = "stop",
    response_id: str = "chatcmpl-test",
) -> dict:
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 123,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "refusal": None,
                    "annotations": None,
                    "audio": None,
                    "function_call": None,
                    "tool_calls": None,
                },
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": usage or {},
        "system_fingerprint": None,
        "service_tier": None,
    }


def _fake_model_result(
    *,
    prompt: str,
    content: str,
    usage: dict | None = None,
    stop: list[str] | None = None,
    latency_seconds: float = 0.1,
    finish_reason: str | None = "stop",
    max_tokens: int = 12000,
) -> dict:
    request_body = {
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if stop is not None:
        request_body["stop"] = stop
    return {
        "content": content,
        "usage": usage or {},
        "latency_seconds": latency_seconds,
        "http_status": 200,
        "request_body": request_body,
        "response": _fake_chat_response(
            content=content,
            usage=usage,
            finish_reason=finish_reason,
        ),
        "finish_reason": finish_reason,
    }


def test_schema_only_adapter_formats_original_no_explanation_prompt():
    prompt = format_schema_only_prompt(
        schema_sql="CREATE TABLE book(book_id BIGINT, num_pages BIGINT);",
        question="How many books have more than 500 pages?",
    )

    assert "/no_think" not in prompt
    assert "Return only one SQL query, no explanation." in prompt
    assert "CREATE TABLE book" in prompt
    assert "How many books have more than 500 pages?" in prompt
    assert prompt.rstrip().endswith("SQL:")


def test_schema_only_cot_adapter_formats_separate_cot_prompt():
    prompt = format_schema_only_cot_prompt(
        schema_sql='CREATE TABLE "library"."book"(book_id BIGINT, num_pages BIGINT);',
        question="How many books have more than 500 pages?",
    )

    assert "/no_think" not in prompt
    assert "Think through the schema and question before writing the SQL." in prompt
    assert 'Use fully qualified table names when the schema shows them, for example "schema"."table".' in prompt
    assert "End your response with Final SQL:" in prompt
    assert "Return only one SQL query, no explanation." not in prompt
    assert 'CREATE TABLE "library"."book"' in prompt
    assert "How many books have more than 500 pages?" in prompt
    assert prompt.rstrip().endswith("Let's think step by step.")


def test_extract_sql_prefers_final_sql_after_reasoning():
    raw = (
        "One possible draft is:\n"
        "```sql\n"
        "SELECT * FROM book;\n"
        "```\n"
        "We need count rows in the book table.\n"
        "Final SQL:\n"
        "SELECT COUNT(*) FROM book;"
    )

    assert extract_sql(raw) == "SELECT COUNT(*) FROM book;"


def test_extract_sql_removes_qwen_thinking_and_fences():
    raw = "<think>reasoning</think>\n```sql\nSELECT COUNT(*) FROM book;\n```"

    assert extract_sql(raw) == "SELECT COUNT(*) FROM book;"


def test_extract_sql_handles_unclosed_thinking_prefix():
    raw = "<think>\nreasoning that was truncated"

    assert extract_sql(raw) == ""


def test_normalize_sql_ignores_case_whitespace_and_trailing_semicolon():
    assert normalize_sql(" SELECT  COUNT(*)  FROM book; ") == "select count(*) from book"


def test_load_database_index_keys_by_dataset_and_vkg_id(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    index = load_database_index(databases_path, dataset_ready_root=input_root)

    assert index[("bird", "bird_books")]["schema_sql"] == "CREATE TABLE book(id INTEGER);"


def test_load_samples_applies_limit(tmp_path: Path):
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "one",
                        "dataset": "bird",
                        "vkg_id": "bird_books",
                        "question": "q1",
                        "sql": "s1",
                    }
                ),
                json.dumps(
                    {
                        "id": "two",
                        "dataset": "bird",
                        "vkg_id": "bird_books",
                        "question": "q2",
                        "sql": "s2",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    assert [sample["id"] for sample in load_samples(samples_path, limit=1)] == ["one"]


def test_common_io_tracks_completed_ids_and_appends_jsonl(tmp_path: Path):
    predictions_path = tmp_path / "predictions.jsonl"

    append_jsonl(predictions_path, {"id": "done", "status": "ok"})
    append_jsonl(predictions_path, {"id": "failed", "status": "error"})
    append_jsonl(predictions_path, {"id": "pending", "status": "running"})

    assert load_completed_ids(predictions_path) == {"done", "failed"}
    assert len(predictions_path.read_text(encoding="utf-8").splitlines()) == 3


def test_collect_summaries_orders_baselines_by_method(tmp_path: Path):
    first = tmp_path / "schema"
    second = tmp_path / "dail"
    first.mkdir()
    second.mkdir()
    (first / "summary.json").write_text(
        json.dumps(
            {
                "method": "schema_only",
                "prompt_name": "schema_only_zero_shot",
                "execution_match_rate": 0.1,
            }
        ),
        encoding="utf-8",
    )
    (second / "summary.json").write_text(
        json.dumps({"method": "dail_sql", "prompt_name": "dail_sql", "execution_match_rate": 0.7}),
        encoding="utf-8",
    )

    rows = collect_summaries([first, second])

    assert [row["method"] for row in rows] == ["dail_sql", "schema_only"]


def test_format_markdown_reports_execution_metrics_without_string_match_metrics():
    text = format_markdown(
        [
            {
                "method": "schema_only",
                "prompt_name": "schema_only_zero_shot",
                "completed": 2,
                "ok": 2,
                "errors": 0,
                "execution_match": 1,
                "execution_match_rate": 0.5,
                "execution_errors": 0,
                "total_tokens": 10,
                "average_latency_seconds": 0.1,
                "output_dir": "outputs/run",
            }
        ]
    )

    header = text.splitlines()[0]
    assert "method" in header
    assert "execution_match_rate" in header
    assert "execution_errors" in header
    assert "exact_match" not in header
    assert "exact_match_rate" not in header


def test_dail_sql_adapter_formats_public_sql_prompt_without_synthetic_examples():
    prompt = format_dail_sql_prompt(
        schema_sql="CREATE TABLE book(id INTEGER, title TEXT);",
        question="List all books.",
        examples=[
            {
                "question": "Count all publishers.",
                "sql": "SELECT COUNT(*) FROM publisher",
            }
        ],
    )

    assert "/no_think" not in prompt
    assert "Adapted from DAIL-SQL" in prompt
    assert "/* Given the following database schema: */" in prompt
    assert "CREATE TABLE book" in prompt
    assert "/* Some SQL examples are provided based on similar problems: */" in prompt
    assert "/* Answer the following: Count all publishers. */" in prompt
    assert "SELECT COUNT(*) FROM publisher" in prompt
    assert prompt.rstrip().endswith("SELECT")
    assert "table_name" not in prompt


def test_react_adapter_formats_prompt_and_allows_thinking():
    prompt = format_react_text2sql_prompt(
        schema_sql="CREATE TABLE book(id INTEGER, title TEXT);",
        question="List all books.",
    )

    assert "/no_think" not in prompt
    assert "Use Thought, Action, and Observation steps." in prompt
    assert "CREATE TABLE book" in prompt
    assert "Question: List all books." in prompt
    assert prompt.rstrip().endswith("Thought 1:")


def test_dail_sql_post_process_restores_select_prefix_like_public_runner():
    assert post_process_dail_sql_output("COUNT(*) FROM book") == "SELECT COUNT(*) FROM book"
    assert post_process_dail_sql_output("SELECT id FROM book") == "SELECT id FROM book"


def test_dail_sql_example_pool_requires_external_allowed_examples(tmp_path: Path):
    pool_path = tmp_path / "examples.jsonl"
    pool_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "external-1",
                        "question": "Count publishers.",
                        "sql": "SELECT COUNT(*) FROM publisher",
                        "source": "manual-curated",
                    }
                ),
                json.dumps(
                    {
                        "id": "leaky",
                        "question": "Count books.",
                        "sql": "SELECT COUNT(*) FROM book",
                        "source": "evaluation",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    examples = load_allowed_example_pool(pool_path)

    assert len(examples) == 1
    assert examples[0]["id"] == "external-1"
    assert examples[0]["source"] == "manual-curated"


def test_external_example_pool_filter_rejects_schema_signature_overlap():
    candidates = [
        {
            "id": "same-schema",
            "question": "Count external rows.",
            "sql": "SELECT COUNT(*) FROM external_table",
            "db_id": "different_name",
            "schema_signature": "same-duckdb-schema",
        },
        {
            "id": "clean",
            "question": "List clean rows.",
            "sql": "SELECT name FROM clean_table",
            "db_id": "clean_db",
            "schema_signature": "clean-schema",
        },
    ]
    blocklist = {
        "db_ids": set(),
        "vkg_ids": set(),
        "questions": set(),
        "sql": set(),
        "schema_signatures": {"same-duckdb-schema"},
    }

    filtered, rejects = filter_candidates(candidates, blocklist)

    assert [row["id"] for row in filtered] == ["clean"]
    assert rejects["eval_database_schema_overlap"] == 1


def test_dail_sql_selection_uses_question_similarity_and_query_skeleton_when_available():
    examples = [
        {
            "id": "a",
            "question": "List every book title.",
            "sql": "SELECT title FROM book",
            "predicted_sql": "SELECT title FROM book",
        },
        {
            "id": "b",
            "question": "How many books are there?",
            "sql": "SELECT COUNT(*) FROM book",
            "predicted_sql": "SELECT COUNT(*) FROM book",
        },
        {
            "id": "c",
            "question": "Show publisher names.",
            "sql": "SELECT publisher_name FROM publisher",
            "predicted_sql": "SELECT name FROM publisher",
        },
    ]

    selected = select_dail_sql_examples(
        examples,
        question="Count all books.",
        predicted_sql="SELECT COUNT(*) FROM book",
        num_examples=2,
    )

    assert [example["id"] for example in selected] == ["b", "a"]


def test_dail_sql_selection_can_use_remote_embedding_similarity():
    examples = [
        {
            "id": "a",
            "question": "List every book title.",
            "sql": "SELECT title FROM book",
        },
        {
            "id": "b",
            "question": "How many books are there?",
            "sql": "SELECT COUNT(*) FROM book",
        },
    ]

    def fake_embed(texts: list[str]) -> list[list[float]]:
        mapping = {
            "Count all books.": [1.0, 0.0],
            "List every book title.": [0.0, 1.0],
            "How many books are there?": [0.9, 0.1],
        }
        return [mapping[text] for text in texts]

    selected = select_dail_sql_examples(
        examples,
        question="Count all books.",
        num_examples=1,
        embed_texts=fake_embed,
    )

    assert [example["id"] for example in selected] == ["b"]


def test_dail_sql_selection_reuses_precomputed_example_embeddings():
    examples = [
        {
            "id": "a",
            "question": "List every book title.",
            "sql": "SELECT title FROM book",
        },
        {
            "id": "b",
            "question": "How many books are there?",
            "sql": "SELECT COUNT(*) FROM book",
        },
    ]
    example_embeddings = [[0.0, 1.0], [0.9, 0.1]]

    def embed_query(texts: list[str]) -> list[list[float]]:
        assert texts in [["Count all books."], ["List all books."]]
        return [[1.0, 0.0]]

    first = select_dail_sql_examples(
        examples,
        question="Count all books.",
        num_examples=1,
        embed_texts=embed_query,
        example_embeddings=example_embeddings,
    )
    second = select_dail_sql_examples(
        examples,
        question="List all books.",
        num_examples=1,
        embed_texts=embed_query,
        example_embeddings=example_embeddings,
    )

    assert [example["id"] for example in first] == ["b"]
    assert [example["id"] for example in second] == ["b"]


def test_dail_sql_runner_uses_public_prompt_and_allowed_examples(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "toy" / "toy_db" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text(
        "\n\n".join(
            [
                "CREATE TABLE book(book_id INTEGER, title TEXT);",
                "CREATE TABLE author(author_id INTEGER, name TEXT);",
            ]
        ),
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "toy",
                    "vkg_id": "toy_db",
                    "db_id": "toy",
                    "schema_sql_path": "toy/toy_db/schema/schema.sql",
                    "root_path": "toy/toy_db",
                    "duckdb_path": "",
                }
            ]
        ),
        encoding="utf-8",
    )
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "sample-1",
                        "dataset": "toy",
                        "vkg_id": "toy_db",
                        "db_id": "toy",
                        "question": "List books.",
                        "sql": "SELECT 1",
                    }
                ),
                json.dumps(
                    {
                        "id": "sample-2",
                        "dataset": "toy",
                        "vkg_id": "toy_db",
                        "db_id": "toy",
                        "question": "Count authors.",
                        "sql": "SELECT COUNT(*) FROM author",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    example_pool_path = tmp_path / "dail_examples.jsonl"
    example_pool_path.write_text(
        json.dumps(
            {
                "id": "manual-1",
                "question": "Count all publishers.",
                "sql": "SELECT COUNT(*) FROM publisher",
                "source": "manual-curated",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def fake_call_model(prompt: str) -> dict:
        assert "Adapted from DAIL-SQL" in prompt
        assert "/* Given the following database schema: */" in prompt
        assert prompt.count("CREATE TABLE ") == 2
        assert "Count all publishers." in prompt
        assert "sample-2" not in prompt
        assert "Count authors." not in prompt
        assert "table_name" not in prompt
        return _fake_model_result(
            prompt=prompt,
            content="SELECT 1",
            usage={"total_tokens": 1},
            latency_seconds=0.01,
            finish_reason=None,
        )

    summary = run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=1,
        call_model=fake_call_model,
        method="dail_sql",
        num_examples=1,
        example_pool_path=example_pool_path,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"value": "1"}]),
    )

    row = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    assert row["method"] == "dail_sql"
    assert row["prompt_name"] == "dail_sql"
    assert row["retrieved_schema_chunks"] == []
    assert [example["id"] for example in row["retrieved_examples"]] == ["manual-1"]
    assert summary["method"] == "dail_sql"


def test_summarize_sql_result_limits_rows_and_records_errors():
    ok = summarize_sql_result(
        status="ok",
        rows=[{"id": "1", "name": "A"}, {"id": "2", "name": "B"}, {"id": "3", "name": "C"}],
        max_rows=2,
    )
    error = summarize_sql_result(status="error", error="syntax error")

    assert ok["status"] == "ok"
    assert ok["row_count"] == 3
    assert ok["sample_rows"] == [{"id": "1", "name": "A"}, {"id": "2", "name": "B"}]
    assert ok["error"] is None
    assert ok["rows"] == [
        {"id": "1", "name": "A"},
        {"id": "2", "name": "B"},
        {"id": "3", "name": "C"},
    ]
    assert error["status"] == "error"
    assert error["row_count"] == 0
    assert error["sample_rows"] == []
    assert error["error"] == "syntax error"


def test_common_execution_evaluation_normalizes_sql_and_sparql_result_sets():
    def fake_execute(query: str) -> dict:
        if "gold" in query:
            return summarize_query_result(
                status="ok",
                rows=[{"date_value": "2024-01-01", "score": "1.0000"}],
            )
        return summarize_query_result(
            status="ok",
            rows=[{"different_name": "1", "other_date": "2024-01-01 00:00:00"}],
        )

    result = evaluate_query_execution(
        gold_query="SELECT gold",
        pred_query="SELECT pred",
        execute_query=fake_execute,
        query_label="SPARQL",
    )

    assert result["execution_match"] is True
    assert result["execution_error"] is None
    assert result["gold_execution"]["row_count"] == 1
    assert result["pred_execution"]["row_count"] == 1
    assert "rows" not in result["gold_execution"]
    assert "rows" not in result["pred_execution"]


def test_evaluate_sparql_execution_uses_execution_result_comparator():
    def fake_execute(query: str) -> dict:
        if "bad" in query:
            return summarize_query_result(status="error", error="SPARQL syntax error")
        if "gold" in query:
            return summarize_query_result(status="ok", rows=[{"n": "2.0000"}])
        return summarize_query_result(status="ok", rows=[{"count": "2"}])

    match = evaluate_sparql_execution(
        gold_sparql="SELECT gold WHERE {}",
        pred_sparql="SELECT pred WHERE {}",
        execute_sparql=fake_execute,
    )
    error = evaluate_sparql_execution(
        gold_sparql="SELECT gold WHERE {}",
        pred_sparql="bad sparql",
        execute_sparql=fake_execute,
    )

    assert match["execution_match"] is True
    assert match["execution_error"] is None
    assert error["execution_match"] is False
    assert "SPARQL syntax error" in error["execution_error"]


def test_limit_sql_for_evaluation_wraps_query_with_limit():
    assert (
        limit_sql_for_evaluation("SELECT id FROM book;", limit=11)
        == "SELECT * FROM (SELECT id FROM book) AS __baseline_eval_query LIMIT 11"
    )


def test_execute_sql_tool_reads_worker_result_before_join_timeout(monkeypatch, tmp_path: Path):
    class FakeProcess:
        def __init__(self, *, target, kwargs):
            self._target = target
            self._kwargs = kwargs
            self.terminated = False

        def start(self):
            self._target(**self._kwargs)

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return True

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.terminated = True

    def fake_worker(output_queue, **_kwargs):
        output_queue.put(
            {
                "status": "ok",
                "rows": [{"id": str(index)} for index in range(20)],
            }
        )

    monkeypatch.setattr("baselines.text2sql.common.sql_tool.mp.Process", FakeProcess)
    monkeypatch.setattr("baselines.text2sql.common.sql_tool._run_limited_sql_worker", fake_worker)

    dataset_ready_root = tmp_path / "ready"
    vkg_root = dataset_ready_root / "bird" / "bird_menu"
    vkg_root.mkdir(parents=True)
    (vkg_root / "vkg.properties").write_text("jdbc.url = jdbc:duckdb:data/test.duckdb\n", encoding="utf-8")

    result = execute_sql_tool(
        "SELECT id FROM t",
        db_meta={"root_path": "bird/bird_menu"},
        dataset_ready_root=dataset_ready_root,
        max_rows=100,
        timeout_seconds=0.01,
    )

    assert result["status"] == "ok"
    assert result["row_count"] == 20
    assert result["sample_rows"][:2] == [{"id": "0"}, {"id": "1"}]


def test_evaluate_sql_execution_compares_normalized_result_sets():
    def fake_execute(sql: str) -> dict:
        if "bad" in sql:
            return summarize_sql_result(status="error", error="syntax error")
        if "gold" in sql:
            return summarize_sql_result(
                status="ok",
                rows=[{"date_value": "2024-01-01", "score": "1.0000"}],
            )
        return summarize_sql_result(
            status="ok",
            rows=[{"different_name": "1", "other_date": "2024-01-01 00:00:00"}],
        )

    match = evaluate_sql_execution(
        gold_sql="SELECT gold",
        pred_sql="SELECT pred",
        execute_sql=fake_execute,
    )
    error = evaluate_sql_execution(
        gold_sql="SELECT gold",
        pred_sql="bad sql",
        execute_sql=fake_execute,
    )

    assert match["execution_match"] is True
    assert match["execution_error"] is None
    assert match["gold_execution"]["row_count"] == 1
    assert match["pred_execution"]["row_count"] == 1
    assert error["execution_match"] is False
    assert error["pred_execution"]["status"] == "error"
    assert "syntax error" in error["execution_error"]


def test_evaluate_sql_execution_labels_table_diff_as_gold_and_pred():
    def fake_execute(sql: str) -> dict:
        if "gold" in sql:
            return summarize_sql_result(status="ok", rows=[{"n": "1"}])
        return summarize_sql_result(status="ok", rows=[{"n": "2"}])

    result = evaluate_sql_execution(
        gold_sql="SELECT gold",
        pred_sql="SELECT pred",
        execute_sql=fake_execute,
    )

    assert result["execution_match"] is False
    assert result["execution_diff"]["gold_only_sample"] == [{"n": "1"}]
    assert result["execution_diff"]["pred_only_sample"] == [{"n": "2"}]
    assert "left_only_sample" not in result["execution_diff"]
    assert "right_only_sample" not in result["execution_diff"]


def test_evaluate_sql_execution_marks_large_result_sets_as_error():
    def fake_execute(sql: str) -> dict:
        return summarize_sql_result(
            status="ok",
            rows=[{"id": str(index)} for index in range(3)],
            result_truncated=True,
        )

    result = evaluate_sql_execution(
        gold_sql="SELECT * FROM gold",
        pred_sql="SELECT * FROM pred",
        execute_sql=fake_execute,
        max_compare_rows=2,
    )

    assert result["execution_match"] is False
    assert "result set too large to compare" in result["execution_error"]


def test_run_react_sql_tool_follows_classic_react_loop_until_finish():
    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return {
                "content": "I should inspect the count.\nAction 1: execute_sql[SELECT COUNT(*) FROM book;]",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "latency_seconds": 0.1,
                "finish_reason": "stop",
            }
        return {
            "content": "The query is enough.\nAction 2: Finish[SELECT COUNT(*) FROM book;]",
            "usage": {"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27},
            "latency_seconds": 0.2,
        }

    def fake_execute(sql: str) -> dict:
        assert sql == "SELECT COUNT(*) FROM book;"
        return {
            "status": "ok",
            "row_count": 1,
            "sample_rows": [{"count_star()": "42"}],
            "error": None,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="How many books are there?",
        call_model=fake_call,
        execute_sql=fake_execute,
    )

    assert len(calls) == 2
    assert [call["stop"] for call in calls] == [["\nObservation 1:"], ["\nObservation 2:"]]
    assert calls[0]["prompt"].rstrip().endswith("Thought 1:")
    assert "Thought 1: I should inspect the count." in calls[1]["prompt"]
    assert "Thought 1: Thought 1:" not in calls[1]["prompt"]
    assert "Action 1: execute_sql[SELECT COUNT(*) FROM book;]" in calls[1]["prompt"]
    assert "Observation 1:" in calls[1]["prompt"]
    assert result["pred_sql"] == "SELECT COUNT(*) FROM book;"
    assert result["raw_output"].startswith("The query is enough.")
    assert result["tool_calls"] == [
        {
            "tool": "execute_sql",
            "sql": "SELECT COUNT(*) FROM book;",
            "observation": {
                "status": "ok",
                "row_count": 1,
                "sample_rows": [{"count_star()": "42"}],
                "error": None,
                "result_truncated": False,
            },
        }
    ]
    assert result["usage"] == {
        "prompt_tokens": 30,
        "completion_tokens": 12,
        "total_tokens": 42,
    }
    assert result["latency_seconds"] == 0.3


def test_run_react_sql_tool_accepts_action_n_finish():
    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return {
                "content": "run it.\nAction 1: execute_sql[SELECT 1;]",
                "usage": {},
                "latency_seconds": 0.1,
            }
        return {
            "content": "done.\nAction N: Finish[SELECT 1;]",
            "usage": {},
            "latency_seconds": 0.1,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="Return one.",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[{"value": "1"}]),
    )

    assert result["pred_sql"] == "SELECT 1;"


def test_run_react_sql_tool_rejects_scalar_finish_answer_as_sql():
    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        if prompt.rstrip().endswith("Thought 1:"):
            return {
                "content": "run it.\nAction 1: execute_sql[SELECT COUNT(*) FROM book;]",
                "usage": {},
                "latency_seconds": 0.1,
            }
        return {
            "content": "done.\nAction N: Finish[42]",
            "usage": {},
            "latency_seconds": 0.1,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="How many books are there?",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[{"count_star()": "42"}]),
    )

    assert result["pred_sql"] == ""


def test_run_react_sql_tool_does_not_emit_duplicate_interaction_trace():
    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        if "Observation 1:" not in prompt:
            return _fake_model_result(
                prompt=prompt,
                stop=stop,
                content="inspect it.\nAction 1: execute_sql[SELECT COUNT(*) FROM book;]",
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )
        return _fake_model_result(
            prompt=prompt,
            stop=stop,
            content="finish with SQL.\nAction N: Finish[SELECT COUNT(*) FROM book;]",
            usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        )

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="How many books are there?",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[{"count_star()": "42"}]),
    )

    assert "interaction_trace" not in result
    assert result["pred_sql"] == "SELECT COUNT(*) FROM book;"
    assert result["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }


def test_run_text2sql_baseline_records_react_model_calls_as_auditable_interactions(tmp_path: Path):
    samples_path = tmp_path / "samples.jsonl"
    databases_path = tmp_path / "databases.json"
    output_dir = tmp_path / "out"
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path.write_text(
        json.dumps(
            {
                "id": "target",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books?",
                "sql": "SELECT COUNT(*) FROM book;",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                    "duckdb_path": "bird/bird_books/data/bird_books.duckdb",
                }
            ]
        ),
        encoding="utf-8",
    )

    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return _fake_model_result(
                prompt=prompt,
                stop=stop,
                content="inspect it.\nAction 1: execute_sql[SELECT COUNT(*) FROM book;]",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                latency_seconds=0.1,
            )
        return _fake_model_result(
            prompt=prompt,
            stop=stop,
            content="finish with SQL.\nAction N: Finish[SELECT COUNT(*) FROM book;]",
            usage={"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27},
            latency_seconds=0.2,
        )

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=output_dir,
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        method="react_original",
        resume=False,
        overwrite=False,
        call_model=fake_call,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count_star()": "1"}]),
    )

    prediction = json.loads((output_dir / "predictions.jsonl").read_text(encoding="utf-8"))
    detail = json.loads((output_dir / "sample_details.jsonl").read_text(encoding="utf-8"))

    assert not (output_dir / "model_calls.jsonl").exists()
    assert prediction["id"] == "target"
    assert prediction["pred_sql"] == "SELECT COUNT(*) FROM book;"
    assert prediction["raw_output"] == "finish with SQL.\nAction N: Finish[SELECT COUNT(*) FROM book;]"
    assert prediction["model_call_count"] == 2
    assert prediction["usage"] == {
        "prompt_tokens": 30,
        "completion_tokens": 12,
        "total_tokens": 42,
    }
    assert "model_calls" not in prediction
    assert "interaction_trace" not in prediction
    assert "tool_calls" not in prediction

    assert detail["id"] == "target"
    assert detail["model_calls"][0]["call_index"] == 1
    assert detail["model_calls"][0]["request"]["body"]["messages"] == [
        {"role": "user", "content": calls[0]["prompt"]}
    ]
    assert detail["model_calls"][0]["request"]["body"]["stop"] == ["\nObservation 1:"]
    assert detail["model_calls"][0]["response"]["choices"][0]["message"]["content"].startswith(
        "inspect it."
    )
    assert detail["model_calls"][0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert detail["model_calls"][0]["latency_seconds"] == 0.1
    assert detail["model_calls"][0]["http_status"] == 200
    assert detail["model_calls"][0]["finish_reason"] == "stop"
    assert detail["model_calls"][1]["request"]["body"]["messages"] == [
        {"role": "user", "content": calls[1]["prompt"]}
    ]
    assert detail["model_calls"][1]["request"]["body"]["stop"] == ["\nObservation 2:"]
    assert "Observation 1:" in detail["model_calls"][1]["request"]["body"]["messages"][0]["content"]
    assert detail["model_calls"][1]["response"]["usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 7,
        "total_tokens": 27,
    }
    assert all("base_url" not in call for call in detail["model_calls"])
    assert "tool_calls" not in detail
    assert "interaction_trace" not in detail


def test_run_text2sql_baseline_records_openai_sdk_request_and_response_without_connection_fields(
    tmp_path: Path,
):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "sample",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "schema_sql": "CREATE TABLE book(id INTEGER);",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/v1/chat/completions"
        content = payload["messages"][0]["content"]
        assert "Return only one SQL query, no explanation." in content
        assert content.rstrip().endswith("SQL:")
        return httpx.Response(
            200,
            headers={"x-request-id": "req_hidden"},
            json=_fake_chat_response(
                response_id="chatcmpl-real-shape",
                content="SELECT COUNT(*) FROM book;",
                usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
            ),
        )

    client = OpenAIChatModelClient("local_qwen_3_8b", transport=httpx.MockTransport(handler))

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        method="schema_only",
        resume=False,
        overwrite=False,
        call_model=client.complete,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count": "1"}]),
    )

    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    call = detail["model_calls"][0]

    assert call["request"]["body"]["model"] == "Qwen/Qwen3-8B"
    assert call["request"]["body"]["temperature"] == 0
    assert call["response"]["id"] == "chatcmpl-real-shape"
    assert call["response"]["choices"][0]["message"]["content"] == "SELECT COUNT(*) FROM book;"
    assert call["response"]["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 3,
        "total_tokens": 14,
        "completion_tokens_details": None,
        "prompt_tokens_details": None,
    }
    assert call["usage"]["total_tokens"] == 14
    assert "base_url" not in call
    assert "api_key" not in json.dumps(call)
    assert "req_hidden" not in json.dumps(call)


def test_run_text2sql_baseline_records_full_request_body_when_model_call_errors(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "target",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books?",
                "sql": "SELECT COUNT(*) FROM book;",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                    "duckdb_path": "bird/bird_books/data/bird_books.duckdb",
                }
            ]
        ),
        encoding="utf-8",
    )

    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return _fake_model_result(
                prompt=prompt,
                stop=stop,
                content="inspect it.\nAction 1: execute_sql[SELECT COUNT(*) FROM book;]",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )
        error = RuntimeError("upstream 400")
        error.request_body = {
            "model": "Qwen/Qwen3-32B",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 12000,
            "stop": stop,
        }
        error.http_status = 400
        raise error

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_32b",
        dataset_ready_root=input_root,
        limit=None,
        method="react_original",
        resume=False,
        overwrite=False,
        call_model=fake_call,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count_star()": "1"}]),
    )

    prediction = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    error_call = detail["model_calls"][-1]

    assert prediction["status"] == "error"
    assert prediction["model_call_count"] == 2
    assert prediction["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert prediction["latency_seconds"] == 0.1
    assert detail["usage"] == prediction["usage"]
    assert summary["total_tokens"] == 15
    assert error_call["status"] == "error"
    assert error_call["http_status"] == 400
    assert error_call["request"]["body"]["model"] == "Qwen/Qwen3-32B"
    assert error_call["request"]["body"]["temperature"] == 0
    assert error_call["request"]["body"]["max_tokens"] == 12000
    assert error_call["request"]["body"]["stop"] == ["\nObservation 2:"]
    assert error_call["request"]["body"]["messages"] == [{"role": "user", "content": calls[1]["prompt"]}]
    assert "base_url" not in error_call
    assert "api_key" not in json.dumps(error_call)


def test_run_react_sql_tool_extracts_sql_from_wrong_step_finish_label():
    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        return {
            "content": "done.\nAction 1: Finish[SELECT COUNT(*) FROM book;]",
            "usage": {},
            "latency_seconds": 0.1,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="How many books are there?",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[]),
    )

    assert result["pred_sql"] == "SELECT COUNT(*) FROM book;"


def test_run_react_sql_tool_allows_finish_after_fourth_tool_call():
    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        step = len(calls)
        if step <= 4:
            return {
                "content": f"Need step {step}.\nAction {step}: execute_sql[SELECT {step};]",
                "usage": {"prompt_tokens": step, "completion_tokens": 1, "total_tokens": step + 1},
                "latency_seconds": 0.1,
            }
        return {
            "content": "Done.\nAction 5: Finish[SELECT 4;]",
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            "latency_seconds": 0.1,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="Return four.",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[{"value": sql}]),
    )

    assert len(calls) == 5
    assert calls[-1]["stop"] == ["\nObservation 5:"]
    assert result["pred_sql"] == "SELECT 4;"
    assert [tool_call["sql"] for tool_call in result["tool_calls"]] == [
        "SELECT 1;",
        "SELECT 2;",
        "SELECT 3;",
        "SELECT 4;",
    ]


def test_run_react_sql_tool_normalizes_model_repeated_current_thought_label():
    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return {
                "content": "Thought 1: run it.\nAction 1: execute_sql[SELECT 1;]",
                "usage": {},
                "latency_seconds": 0.1,
            }
        assert "Thought 1: run it." in prompt
        assert "Thought 1: Thought 1:" not in prompt
        return {
            "content": "Thought 2: done.\nAction N: Finish[SELECT 1;]",
            "usage": {},
            "latency_seconds": 0.1,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="Return one.",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[{"value": "1"}]),
    )

    assert [call["stop"] for call in calls] == [["\nObservation 1:"], ["\nObservation 2:"]]
    assert result["pred_sql"] == "SELECT 1;"


def test_run_react_sql_tool_ignores_model_fabricated_observation_after_execute_action():
    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return {
                "content": (
                    "run it.\n"
                    "Action 1: execute_sql[SELECT bad;]\n"
                    "Observation 1: 999\n"
                    "Action N: Finish[SELECT bad;]"
                ),
                "usage": {},
                "latency_seconds": 0.1,
            }
        assert "Observation 1:" in prompt
        assert "999" not in prompt
        assert "Action N: Finish[SELECT bad;]" not in prompt
        return {
            "content": "use the real tool result.\nAction N: Finish[SELECT good;]",
            "usage": {},
            "latency_seconds": 0.1,
        }

    result = run_react_sql_tool(
        schema_sql="CREATE TABLE book(id INTEGER);",
        question="Return good.",
        call_model=fake_call,
        execute_sql=lambda sql: summarize_sql_result(status="ok", rows=[{"value": "1"}]),
    )

    assert len(calls) == 2
    assert [call["stop"] for call in calls] == [["\nObservation 1:"], ["\nObservation 2:"]]
    assert result["pred_sql"] == "SELECT good;"


def test_model_client_records_content_usage_latency_and_model_metadata():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "Qwen/Qwen3-8B"
        # No default max_tokens: omitting it lets the server use all remaining context.
        assert "max_tokens" not in payload
        assert payload["messages"][0]["content"] == "SQL:"
        assert payload["stop"] == ["\nObservation 1:"]
        return httpx.Response(
            200,
            headers={"x-request-id": "req_not_logged"},
            json=_fake_chat_response(
                content="SELECT 1;",
                usage={
                    "prompt_tokens": 11,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                },
            ),
        )

    transport = httpx.MockTransport(handler)
    client = OpenAIChatModelClient("local_qwen_3_8b", transport=transport)

    result = client.complete("SQL:", stop=["\nObservation 1:"])

    assert result.content == "SELECT 1;"
    assert result.model_config == "local_qwen_3_8b"
    assert result.model == "Qwen/Qwen3-8B"
    assert result.base_url == get_api_configuration("local_qwen_3_8b")["base_url"]
    assert result.http_status == 200
    assert result.finish_reason == "stop"
    assert result.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 3,
        "total_tokens": 14,
        "completion_tokens_details": None,
        "prompt_tokens_details": None,
    }
    assert result.request_body["stop"] == ["\nObservation 1:"]
    assert result.request_body["messages"] == [{"role": "user", "content": "SQL:"}]
    assert result.response["choices"][0]["message"]["content"] == "SELECT 1;"
    dumped = result.as_dict()
    assert "base_url" not in dumped
    assert "api_key" not in json.dumps(dumped)
    assert "req_not_logged" not in json.dumps(dumped)
    assert result.latency_seconds >= 0


def test_model_client_allows_max_tokens_override():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "Qwen/Qwen3-8B"
        assert payload["max_tokens"] == 4096
        assert payload["temperature"] == 0
        return httpx.Response(
            200,
            json=_fake_chat_response(content="SELECT 1;"),
        )

    client = OpenAIChatModelClient(
        "local_qwen_3_8b",
        transport=httpx.MockTransport(handler),
        max_tokens=4096,
    )

    result = client.complete("SQL:")

    assert result.request_body["max_tokens"] == 4096


def test_embedding_model_client_posts_to_openai_compatible_embeddings_endpoint():
    expected_auth = "Bearer " + get_api_configuration("local_qwen_3_embedding_8b")["api_key"]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == expected_auth
        assert payload == {
            "model": "Qwen/Qwen3-Embedding-8B",
            "input": ["Count all books.", "List all authors."],
        }
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 8, "total_tokens": 8},
            },
        )

    transport = httpx.MockTransport(handler)
    client = OpenAIEmbeddingModelClient("local_qwen_3_embedding_8b", transport=transport)

    result = client.embed(["Count all books.", "List all authors."])

    assert result.embeddings == [[1.0, 0.0], [0.0, 1.0]]
    assert result.model_config == "local_qwen_3_embedding_8b"
    assert result.model == "Qwen/Qwen3-Embedding-8B"
    assert result.base_url == get_api_configuration("local_qwen_3_embedding_8b")["base_url"]
    assert result.usage == {"prompt_tokens": 8, "total_tokens": 8}
    assert result.latency_seconds >= 0


def test_run_stats_aggregates_resume_tokens_latency_and_execution_metrics_only():
    stats = RunStats(total=3, skipped_existing=1)
    stats.record(
        {
            "status": "ok",
            "execution_match": True,
            "table_similarity_score": 1.0,
            "pred_sql": "SELECT 1",
            "latency_seconds": 0.5,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
            },
        }
    )
    stats.record(
        {
            "status": "error",
            "execution_match": False,
            "execution_error": "syntax error",
            "table_similarity_score": 0.5,
            "pred_sql": "",
            "latency_seconds": None,
            "usage": {},
        }
    )

    summary = stats.to_summary(
        task="text2sql",
        model_config="local_qwen_3_8b",
        model="Qwen/Qwen3-8B",
        input_path="samples.jsonl",
        started_at_utc="2026-06-01T00:00:00+00:00",
        finished_at_utc="2026-06-01T00:00:02+00:00",
    )

    assert summary["total"] == 3
    assert summary["completed"] == 2
    assert summary["processed_this_run"] == 2
    assert summary["skipped_existing"] == 1
    assert summary["ok"] == 1
    assert summary["errors"] == 1
    assert summary["empty_predictions"] == 1
    assert "exact_match" not in summary
    assert "exact_match_rate" not in summary
    assert summary["execution_match"] == 1
    assert summary["execution_match_rate"] == 0.5
    assert summary["execution_errors"] == 1
    assert summary["average_table_similarity_score"] == 0.75
    assert summary["prompt_tokens"] == 10
    assert summary["completion_tokens"] == 4
    assert summary["total_tokens"] == 14
    assert summary["average_latency_seconds"] == 0.5


def test_run_text2sql_baseline_writes_predictions_and_summary(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "bird_train_books_0",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"

    def fake_call(prompt: str) -> dict:
        assert "CREATE TABLE book" in prompt
        return _fake_model_result(
            prompt=prompt,
            content="<think></think>\nSELECT COUNT(*) FROM book;",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            latency_seconds=0.1,
        )

    def fake_execute(sql: str, db_meta: dict) -> dict:
        return summarize_sql_result(status="ok", rows=[{"count": "1"}])

    summary = run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=output_dir,
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        overwrite=False,
        execute_sql=fake_execute,
    )

    predictions = [
        json.loads(line)
        for line in (output_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    written_summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    details = [
        json.loads(line)
        for line in (output_dir / "sample_details.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert summary == written_summary
    assert predictions[0]["pred_sql"] == "SELECT COUNT(*) FROM book;"
    assert predictions[0]["raw_output"] == "<think></think>\nSELECT COUNT(*) FROM book;"
    assert predictions[0]["model_call_count"] == 1
    assert "exact_match" not in predictions[0]
    assert "normalized_gold_sql" not in predictions[0]
    assert "normalized_pred_sql" not in predictions[0]
    assert "gold_sql" not in predictions[0]
    assert "model_calls" not in predictions[0]
    assert "interaction_trace" not in predictions[0]
    assert "tool_calls" not in predictions[0]
    assert predictions[0]["execution_match"] is True
    assert predictions[0]["table_similarity_score"] == 1.0
    assert predictions[0]["gold_execution"]["row_count"] == 1
    assert predictions[0]["pred_execution"]["row_count"] == 1
    assert summary["total"] == 1
    assert summary["completed"] == 1
    assert summary["processed_this_run"] == 1
    assert summary["skipped_existing"] == 0
    assert summary["ok"] == 1
    assert "exact_match" not in summary
    assert "exact_match_rate" not in summary
    assert summary["execution_match"] == 1
    assert summary["execution_match_rate"] == 1.0
    assert summary["execution_errors"] == 0
    assert summary["average_table_similarity_score"] == 1.0
    assert summary["prompt_tokens"] == 10
    assert summary["completion_tokens"] == 5
    assert len(details) == 1
    model_calls = details[0]["model_calls"]
    assert len(model_calls) == 1
    assert model_calls[0]["request"]["body"]["messages"] == [
        {
            "role": "user",
            "content": (
                "You are a text-to-SQL system. Return only one SQL query, no explanation.\n\n"
                "Database schema:\n"
                "CREATE TABLE book(id INTEGER);\n\n"
                "Question: How many books are there?\n"
                "SQL:"
            ),
        }
    ]
    assert model_calls[0]["response"]["choices"][0]["message"]["content"] == (
        "<think></think>\nSELECT COUNT(*) FROM book;"
    )
    assert model_calls[0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert not (output_dir / "model_calls.jsonl").exists()
    assert summary["total_tokens"] == 15
    assert (output_dir / "run_config.json").exists()
    assert (output_dir / "run.log").exists()


def test_run_text2sql_baseline_records_max_tokens_override_in_current_output_format(
    tmp_path: Path,
):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "bird_train_books_0",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_call(prompt: str) -> dict:
        return _fake_model_result(
            prompt=prompt,
            content="SELECT COUNT(*) FROM book;",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            max_tokens=4096,
        )

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_32b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        overwrite=False,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count": "1"}]),
        max_tokens=4096,
    )

    prediction = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))

    assert prediction["model_call_count"] == 1
    assert "model_calls" not in prediction
    assert "prompt" not in prediction
    assert not (tmp_path / "out" / "model_calls.jsonl").exists()
    assert detail["model_calls"][0]["request"]["body"]["max_tokens"] == 4096
    assert run_config["max_tokens"] == 4096
    assert summary["max_tokens"] == 4096


def test_run_text2sql_baseline_converts_total_token_budget_to_per_request_max_tokens(
    tmp_path: Path,
):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "bird_train_books_0",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    seen_max_tokens: list[int | None] = []

    def fake_call(prompt: str, *, max_tokens: int | None = None) -> dict:
        seen_max_tokens.append(max_tokens)
        return _fake_model_result(
            prompt=prompt,
            content="SELECT COUNT(*) FROM book;",
            usage={"prompt_tokens": 37, "completion_tokens": 5, "total_tokens": 42},
            max_tokens=max_tokens or 12000,
        )

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_32b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        overwrite=False,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count": "1"}]),
        max_tokens=80,
        max_total_tokens=100,
        prompt_token_estimator=lambda prompt: 37,
    )

    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))

    assert seen_max_tokens == [63]
    assert detail["model_calls"][0]["request"]["body"]["max_tokens"] == 63
    assert run_config["max_tokens"] == 80
    assert run_config["max_total_tokens"] == 100
    assert summary["max_total_tokens"] == 100


def test_run_text2sql_baseline_records_total_budget_for_simple_injected_call_model(
    tmp_path: Path,
):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "bird_train_books_0",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_call(prompt: str) -> dict:
        return {
            "content": "SELECT COUNT(*) FROM book;",
            "usage": {"prompt_tokens": 37, "completion_tokens": 5, "total_tokens": 42},
            "latency_seconds": 0.1,
        }

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_32b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        overwrite=False,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count": "1"}]),
        max_total_tokens=100,
        prompt_token_estimator=lambda prompt: 37,
    )

    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))

    assert detail["model_calls"][0]["request"]["body"]["max_tokens"] == 63


def test_run_text2sql_baseline_runs_schema_only_cot_as_separate_method(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "bird_train_books_0",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_call(prompt: str) -> dict:
        assert "Think through the schema and question before writing the SQL." in prompt
        assert "Final SQL:" in prompt
        assert "Return only one SQL query, no explanation." not in prompt
        return _fake_model_result(
            prompt=prompt,
            content="Reasoning about the table.\nFinal SQL:\nSELECT COUNT(*) FROM book;",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only_cot",
        resume=False,
        overwrite=False,
        execute_sql=lambda sql, meta: summarize_sql_result(status="ok", rows=[{"count": "1"}]),
    )

    prediction = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))

    assert prediction["method"] == "schema_only_cot"
    assert prediction["prompt_name"] == "schema_only_cot"
    assert prediction["pred_sql"] == "SELECT COUNT(*) FROM book;"
    assert run_config["method"] == "schema_only_cot"
    assert run_config["prompt_name"] == "schema_only_cot"
    assert summary["method"] == "schema_only_cot"
    assert summary["prompt_name"] == "schema_only_cot"
    assert "Final SQL:" in detail["model_calls"][0]["request"]["body"]["messages"][0]["content"]


def test_run_text2sql_baseline_caches_sql_execution_per_database_and_sql(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"sample_{index}",
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "question": "How many books are there?",
                    "sql": "SELECT COUNT(*) FROM book",
                }
            )
            for index in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )
    calls: list[tuple[str, str]] = []

    def fake_call(prompt: str) -> dict:
        return {
            "content": "SELECT COUNT(*) FROM book;",
            "usage": {},
            "latency_seconds": 0.1,
        }

    def fake_execute(sql: str, db_meta: dict) -> dict:
        calls.append((db_meta["vkg_id"], sql))
        return summarize_sql_result(status="ok", rows=[{"count": "1"}])

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        overwrite=False,
        execute_sql=fake_execute,
    )

    assert calls == [("bird_books", "SELECT COUNT(*) FROM book")]


def test_run_text2sql_baseline_caches_duplicate_sql_under_concurrency(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"sample_{index}",
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "question": "How many books are there?",
                    "sql": "SELECT COUNT(*) FROM book",
                }
            )
            for index in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_call(prompt: str) -> dict:
        return {"content": "SELECT COUNT(*) FROM book;", "usage": {}, "latency_seconds": 0.1}

    def fake_execute(sql: str, db_meta: dict) -> dict:
        time.sleep(0.02)
        calls.append(sql)
        return summarize_sql_result(status="ok", rows=[{"count": "1"}])

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        overwrite=False,
        execute_sql=fake_execute,
        concurrency=4,
    )

    assert calls == ["SELECT COUNT(*) FROM book"]


def test_run_text2sql_baseline_supports_concurrent_sample_processing(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"sample-{index}",
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "question": f"Question {index}?",
                    "sql": f"SELECT {index}",
                }
            )
            for index in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_call(prompt: str) -> dict:
        time.sleep(0.05)
        return {
            "content": "SELECT 1;",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "latency_seconds": 0.05,
        }

    def fake_execute(sql: str, db_meta: dict) -> dict:
        return summarize_sql_result(status="ok", rows=[{"value": "1"}])

    started = time.monotonic()
    summary = run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=False,
        concurrency=2,
        execute_sql=fake_execute,
    )
    elapsed = time.monotonic() - started

    predictions = [
        json.loads(line)
        for line in (tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    run_config = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))

    assert elapsed < 0.18
    assert summary["completed"] == 4
    assert len(predictions) == 4
    assert {row["id"] for row in predictions} == {f"sample-{index}" for index in range(4)}
    assert run_config["concurrency"] == 2


def test_run_text2sql_baseline_resumes_existing_predictions(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "existing",
                        "dataset": "bird",
                        "vkg_id": "bird_books",
                        "db_id": "books",
                        "question": "Existing?",
                        "sql": "SELECT 1",
                    }
                ),
                json.dumps(
                    {
                        "id": "missing",
                        "dataset": "bird",
                        "vkg_id": "bird_books",
                        "db_id": "books",
                        "question": "Missing?",
                        "sql": "SELECT 2",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                }
            ]
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    append_jsonl(
        output_dir / "predictions.jsonl",
        {
            "id": "existing",
            "model": "Qwen/Qwen3-8B",
            "status": "ok",
            "exact_match": True,
            "execution_match": True,
            "execution_error": None,
            "pred_sql": "SELECT 1",
            "latency_seconds": 0.1,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    calls = []

    def fake_call(prompt: str) -> dict:
        calls.append(prompt)
        return {
            "content": "SELECT 2;",
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            "latency_seconds": 0.2,
        }

    def fake_execute(sql: str, db_meta: dict) -> dict:
        return summarize_sql_result(status="ok", rows=[{"value": sql.rsplit(" ", 1)[-1].rstrip(";")}])

    summary = run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=output_dir,
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="schema_only",
        resume=True,
        overwrite=False,
        execute_sql=fake_execute,
    )

    predictions = [
        json.loads(line)
        for line in (output_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    run_config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))

    assert len(calls) == 1
    assert [row["id"] for row in predictions] == ["existing", "missing"]
    assert predictions[-1]["model"] == "Qwen/Qwen3-8B"
    assert predictions[-1]["prompt_name"] == "schema_only_zero_shot"
    assert summary["total"] == 2
    assert summary["completed"] == 2
    assert summary["processed_this_run"] == 1
    assert summary["skipped_existing"] == 1
    assert summary["ok"] == 2
    assert summary["execution_match"] == 2
    assert summary["execution_match_rate"] == 1.0
    assert summary["execution_errors"] == 0
    assert summary["prompt_tokens"] == 13
    assert summary["completion_tokens"] == 7
    assert summary["total_tokens"] == 20
    assert run_config["resume"] is True
    assert run_config["prompt_name"] == "schema_only_zero_shot"


def test_run_text2sql_baseline_runs_dail_sql_method(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text(
        "\n\n".join(
            [
                "CREATE TABLE book(book_id INTEGER, title VARCHAR, num_pages INTEGER);",
                "CREATE TABLE publisher(publisher_id INTEGER, publisher_name VARCHAR);",
            ]
        ),
        encoding="utf-8",
    )

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "target",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    example_pool_path = tmp_path / "dail_examples.jsonl"
    example_pool_path.write_text(
        json.dumps(
            {
                "id": "manual-count",
                "question": "How many publishers are there?",
                "sql": "SELECT COUNT(*) FROM publisher",
                "source": "manual-curated",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                    "duckdb_path": "bird/bird_books/data/bird_books.duckdb",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_call(prompt: str) -> dict:
        assert "Adapted from DAIL-SQL" in prompt
        assert "CREATE TABLE book" in prompt
        assert "How many publishers are there?" in prompt
        assert "table_name" not in prompt
        return {"content": "SELECT COUNT(*) FROM book;", "usage": {}, "latency_seconds": 0.1}

    def fake_execute(sql: str, db_meta: dict) -> dict:
        return summarize_sql_result(status="ok", rows=[{"count": "1"}])

    summary = run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=1,
        call_model=fake_call,
        method="dail_sql",
        num_examples=1,
        example_pool_path=example_pool_path,
        resume=False,
        overwrite=False,
        execute_sql=fake_execute,
    )
    prediction = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))

    assert summary["completed"] == 1
    assert summary["execution_match"] == 1
    assert prediction["method"] == "dail_sql"
    assert prediction["prompt_name"] == "dail_sql"
    assert prediction["retrieved_schema_chunks"] == []
    assert prediction["retrieved_examples"][0]["id"] == "manual-count"


def test_run_text2sql_baseline_runs_react_original_method(tmp_path: Path):
    input_root = tmp_path / "datasets" / "vkg_dataset_ready"
    schema_path = input_root / "bird" / "bird_books" / "schema" / "schema.sql"
    schema_path.parent.mkdir(parents=True)
    schema_path.write_text("CREATE TABLE book(id INTEGER);", encoding="utf-8")
    duckdb_path = input_root / "bird" / "bird_books" / "data" / "bird_books.duckdb"
    duckdb_path.parent.mkdir(parents=True)
    duckdb_path.write_text("placeholder", encoding="utf-8")

    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "id": "target",
                "dataset": "bird",
                "vkg_id": "bird_books",
                "db_id": "books",
                "question": "How many books are there?",
                "sql": "SELECT COUNT(*) FROM book",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    databases_path = tmp_path / "databases.json"
    databases_path.write_text(
        json.dumps(
            [
                {
                    "dataset": "bird",
                    "vkg_id": "bird_books",
                    "db_id": "books",
                    "schema_sql_path": "bird/bird_books/schema/schema.sql",
                    "duckdb_path": "bird/bird_books/data/bird_books.duckdb",
                }
            ]
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_call(prompt: str, *, stop: list[str] | None = None) -> dict:
        calls.append({"prompt": prompt, "stop": stop})
        if len(calls) == 1:
            return _fake_model_result(
                prompt=prompt,
                stop=stop,
                content="Thought 1: Need a count.\nAction 1: execute_sql[SELECT COUNT(*) FROM book;]",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                latency_seconds=0.1,
            )
        return _fake_model_result(
            prompt=prompt,
            stop=stop,
            content="Thought 2: Done.\nAction 2: Finish[SELECT COUNT(*) FROM book;]",
            usage={"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27},
            latency_seconds=0.1,
        )

    def fake_execute(sql: str, db_meta: dict) -> dict:
        assert db_meta["duckdb_path"].endswith("bird_books.duckdb")
        return {"status": "ok", "row_count": 1, "sample_rows": [{"c": "42"}], "error": None}

    run_text2sql_baseline(
        input_path=samples_path,
        databases_path=databases_path,
        output_dir=tmp_path / "out",
        model_config="local_qwen_3_8b",
        dataset_ready_root=input_root,
        limit=None,
        call_model=fake_call,
        method="react_original",
        execute_sql=fake_execute,
        resume=False,
        overwrite=False,
    )
    prediction = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    detail = json.loads((tmp_path / "out" / "sample_details.jsonl").read_text(encoding="utf-8"))
    model_calls = detail["model_calls"]

    assert len(calls) == 2
    assert [call["stop"] for call in calls] == [["\nObservation 1:"], ["\nObservation 2:"]]
    assert [call["call_index"] for call in model_calls] == [1, 2]
    assert model_calls[0]["id"] == "target"
    assert model_calls[0]["request"]["body"]["messages"][0]["content"] == calls[0]["prompt"]
    assert model_calls[1]["request"]["body"]["messages"][0]["content"] == calls[1]["prompt"]
    assert model_calls[0]["request"]["body"]["stop"] == ["\nObservation 1:"]
    assert model_calls[1]["request"]["body"]["stop"] == ["\nObservation 2:"]
    assert model_calls[0]["response"]["choices"][0]["message"]["content"].startswith("Thought 1:")
    assert model_calls[1]["response"]["choices"][0]["message"]["content"].startswith("Thought 2:")
    assert [call["finish_reason"] for call in model_calls] == ["stop", "stop"]
    assert "model_calls" not in prediction
    assert prediction["usage"] == {
        "prompt_tokens": 30,
        "completion_tokens": 12,
        "total_tokens": 42,
    }
    assert prediction["method"] == "react_original"
    assert prediction["prompt_name"] == "react_original"
    assert prediction["pred_sql"] == "SELECT COUNT(*) FROM book;"
    assert prediction["execution_match"] is True
    assert "tool_calls" not in prediction
    assert not (tmp_path / "out" / "model_calls.jsonl").exists()
