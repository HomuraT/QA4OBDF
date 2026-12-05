from src.evaluation.result_comparator import (
    compare_results_with_diff,
    evaluate_result_tables,
    label_table_diff,
)


def test_evaluate_result_tables_compares_query_result_tables_semantically():
    result = evaluate_result_tables(
        [{"date_value": "2024-01-01", "score": "1.0000"}],
        [{"different_name": "1", "other_date": "2024-01-01 00:00:00"}],
    )

    assert result == {
        "match": True,
        "error": None,
        "table_similarity_score": 1.0,
        "left_shape": {"row_count": 1, "columns": ["date_value", "score"]},
        "right_shape": {"row_count": 1, "columns": ["different_name", "other_date"]},
        "diff": {},
    }


def test_evaluate_result_tables_exact_match_ignores_column_names():
    result = evaluate_result_tables(
        [{"x": "1", "y": "2024-01-01"}],
        [{"anything": "2024-01-01 00:00:00", "other": "1.0000"}],
    )

    assert result["match"] is True
    assert result["table_similarity_score"] == 1.0


def test_evaluate_result_tables_returns_generic_mismatch_diff():
    result = evaluate_result_tables(
        [{"n": "1"}],
        [{"n": "2"}],
    )

    assert result["match"] is False
    assert result["error"] is None
    assert result["diff"]["left_row_count"] == 1
    assert result["diff"]["right_row_count"] == 1
    assert result["diff"]["left_only_sample"] == [{"n": "1"}]
    assert result["diff"]["right_only_sample"] == [{"n": "2"}]
    assert result["table_similarity_score"] == 0.0


def test_evaluate_result_tables_scores_extra_column_with_one_to_one_alignment():
    result = evaluate_result_tables(
        [
            {"gold_id": "1", "gold_name": "alice"},
            {"gold_id": "2", "gold_name": "bob"},
        ],
        [
            {"pred_id": "1", "pred_name": "alice", "extra": "x"},
            {"pred_id": "2", "pred_name": "bob", "extra": "y"},
        ],
    )

    assert result["match"] is False
    assert result["table_similarity_score"] == 0.6667


def test_evaluate_result_tables_distinguishes_real_empty_column_from_padding():
    result = evaluate_result_tables(
        [
            {"left_empty": "", "left_value": "1"},
            {"left_empty": "", "left_value": "2"},
        ],
        [
            {"right_empty": "", "right_value": "1"},
            {"right_empty": "", "right_value": "2"},
        ],
    )

    assert result["match"] is True
    assert result["table_similarity_score"] == 1.0


def test_evaluate_result_tables_does_not_reuse_one_pred_column_for_multiple_gold_columns():
    result = evaluate_result_tables(
        [
            {"left_a": "same", "left_b": "same"},
            {"left_a": "same", "left_b": "same"},
        ],
        [
            {"right_a": "same", "right_b": "different"},
            {"right_a": "same", "right_b": "different"},
        ],
    )

    assert result["match"] is False
    assert result["table_similarity_score"] == 0.5


def test_evaluate_result_tables_scores_wide_tables_without_exponential_matching():
    left = {
        f"left_{index}": str(index)
        for index in range(20)
    }
    right = {
        f"right_{index}": str(19 - index)
        for index in range(20)
    }

    result = evaluate_result_tables([left], [right])

    assert result["match"] is True
    assert result["table_similarity_score"] == 1.0


def test_label_table_diff_maps_generic_diff_to_task_specific_labels():
    result = evaluate_result_tables(
        [{"n": "1"}],
        [{"n": "2"}],
    )

    diff = label_table_diff(result["diff"], left_label="sql", right_label="sparql")

    assert diff["sql_row_count"] == 1
    assert diff["sparql_row_count"] == 1
    assert diff["sql_only_sample"] == [{"n": "1"}]
    assert diff["sparql_only_sample"] == [{"n": "2"}]


def test_compare_results_with_diff_preserves_sql_sparql_labels():
    match, diff = compare_results_with_diff(
        [{"n": "1"}],
        [{"n": "2"}],
    )

    assert match is False
    assert diff["sql_only_sample"] == [{"n": "1"}]
    assert diff["sparql_only_sample"] == [{"n": "2"}]
    assert "left_only_sample" not in diff
    assert "right_only_sample" not in diff


def test_evaluate_result_tables_marks_large_tables_as_error():
    result = evaluate_result_tables(
        [{"n": "1"}, {"n": "2"}],
        [{"n": "1"}],
        max_compare_rows=1,
    )

    assert result["match"] is False
    assert "result set too large to compare" in result["error"]
    assert result["diff"] == {}
    assert result["table_similarity_score"] is None


def test_evaluate_result_tables_can_disable_compare_row_limit():
    result = evaluate_result_tables(
        [{"n": "1"}, {"n": "2"}],
        [{"n": "2"}, {"n": "1"}],
        max_compare_rows=None,
    )

    assert result["match"] is True
    assert result["error"] is None


def test_evaluate_result_tables_can_ignore_normalized_duplicate_rows():
    left_rows = [
        {
            "color_name": "black",
            "invoices": "5",
            "invoice_lines": "6",
            "line_amount": "385.7",
            "specialty_products": "1",
        },
        {
            "color_name": "red",
            "invoices": "2",
            "invoice_lines": "2",
            "line_amount": "157.78",
            "specialty_products": "2",
        },
    ]
    right_rows = [
        {
            "colorName": "black",
            "invoices": "5",
            "invoiceLines": "6",
            "lineAmount": "385.70000000000005",
            "specialtyProducts": "1",
        },
        {
            "colorName": "black",
            "invoices": "5",
            "invoiceLines": "6",
            "lineAmount": "385.69999999999993",
            "specialtyProducts": "1",
        },
        {
            "colorName": "red",
            "invoices": "2",
            "invoiceLines": "2",
            "lineAmount": "157.78",
            "specialtyProducts": "2",
        },
    ]

    bag_result = evaluate_result_tables(left_rows, right_rows)
    set_result = evaluate_result_tables(left_rows, right_rows, deduplicate_normalized_rows=True)

    assert bag_result["match"] is False
    assert set_result["match"] is True
    assert set_result["table_similarity_score"] == 1.0
    assert set_result["diff"] == {}
