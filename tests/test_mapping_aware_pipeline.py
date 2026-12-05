from baselines.text2sparql.mapping_aware.pipeline import (
    run_sample_arms,
    aggregate_metrics,
    FUSION_DATASETS,
)


def test_run_sample_arms_builds_one_record_per_arm():
    sample = {"id": "s1", "dataset": "bird", "vkg_id": "v", "question": "q?",
              "sparql": "SELECT ?x WHERE { ?x a :City }"}
    contexts = {"M0": "CTX0", "M3": "CTX3"}

    def caller(prompt):
        return {"content": "<SPARQL>\nSELECT ?x WHERE { ?x a :City }\n</SPARQL>",
                "finish_reason": "stop"}

    from baselines.common.execution import summarize_query_result

    def execute_query(sparql):
        return summarize_query_result(status="ok", rows=[{"x": "1"}])

    records = run_sample_arms(
        sample, contexts=contexts, caller=caller, execute_query=execute_query,
        mapping_count=7,
    )
    assert {r["arm"] for r in records} == {"M0", "M3"}
    for r in records:
        assert r["id"] == "s1"
        assert r["pred_sparql"].startswith("SELECT")
        assert r["execution_match"] is True
        assert r["pred_execution_nonempty"] is True
        assert r["mapping_count"] == 7
        assert r["finish_reason"] == "stop"
        assert r["truncated"] is False
        assert r["empty_output"] is False
        # analysis logging: self-contained input + runner-side timing + call count
        assert r["input_prompt"] and sample["question"] in r["input_prompt"]
        assert isinstance(r["latency_seconds"], float) and r["latency_seconds"] >= 0
        assert r["model_call_count"] == 1


def test_run_sample_arms_flags_truncated_empty_output():
    sample = {"id": "s2", "dataset": "bird", "vkg_id": "v", "question": "q?", "sparql": "SELECT ?x {}"}

    def caller(prompt):  # model spent the whole budget thinking -> empty content, length finish
        return {"content": "", "finish_reason": "length"}

    def execute_query(sparql):
        from baselines.common.execution import summarize_query_result
        return summarize_query_result(status="ok", rows=[])

    (r,) = run_sample_arms(
        sample, contexts={"M3": "CTX"}, caller=caller, execute_query=execute_query, mapping_count=7,
    )
    assert r["truncated"] is True
    assert r["empty_output"] is True
    assert r["pred_sparql"] == ""


def test_aggregate_metrics_splits_fusion_vs_non_fusion():
    records = [
        {"arm": "M0", "dataset": "bird", "execution_match": True, "mapping_count": 4,
         "pred_execution_nonempty": True, "status": "ok"},
        {"arm": "M0", "dataset": "federated_duckdb", "execution_match": False,
         "mapping_count": 50, "pred_execution_nonempty": False, "status": "ok"},
    ]
    metrics = aggregate_metrics(records)
    assert "federated_duckdb" in FUSION_DATASETS
    m0 = metrics["M0"]
    assert m0["overall"]["n"] == 2
    assert m0["overall"]["execution_match"] == 0.5
    assert m0["non_fusion"]["execution_match"] == 1.0
    assert m0["fusion"]["execution_match"] == 0.0
