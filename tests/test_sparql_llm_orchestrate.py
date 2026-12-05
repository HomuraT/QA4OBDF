import json
from pathlib import Path

from baselines.common.io import read_jsonl
from baselines.text2sparql.sparql_llm_orchestrate import run_sparql_llm_orchestration


def _write_samples(path: Path) -> None:
    samples = [
        {
            "id": "s1",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "How many bikes?",
            "sql": "SELECT ...",
            "sparql": "SELECT (COUNT(?x) AS ?n) WHERE { ?x a <urn:Bike> }",
            "metadata": {},
        },
        {
            "id": "s2",
            "dataset": "archer",
            "vkg_id": "v1",
            "db_id": "v1",
            "question": "List stations.",
            "sql": "SELECT ...",
            "sparql": "SELECT ?s WHERE { ?s a <urn:Station> }",
            "metadata": {},
        },
    ]
    path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n",
        encoding="utf-8",
    )


# A minimal but real Turtle TBox so write_void_file (which parses turtle) succeeds.
_VKG_TTL = """@prefix : <http://example.org/archer/v1#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Bike a owl:Class .
:Station a owl:Class .
:atStation a owl:ObjectProperty ;
    rdfs:domain :Bike ;
    rdfs:range :Station .
"""


def _write_databases(path: Path, dataset_ready_root: Path) -> None:
    vkg_dir = dataset_ready_root / "archer" / "v1"
    vkg_dir.mkdir(parents=True, exist_ok=True)
    (vkg_dir / "vkg.ttl").write_text(_VKG_TTL, encoding="utf-8")
    databases = [
        {
            "dataset": "archer",
            "vkg_id": "v1",
            "root_path": "archer/v1",
            "ontology_path": "archer/v1/vkg.ttl",
        }
    ]
    path.write_text(json.dumps(databases, ensure_ascii=False), encoding="utf-8")


def _write_example_pool(path: Path) -> None:
    rows = [
        {
            "id": "ex1",
            "question": "How many items?",
            "sparql": "SELECT (COUNT(?x) AS ?n) WHERE { ?x a <urn:Item> }",
            "metadata": {},
        }
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


class _DummyEndpoint:
    def __init__(self, *args, **kwargs):
        port = kwargs.get("port", 0)
        self.port = port
        self.sparql_url = f"http://127.0.0.1:{port}/sparql"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _cmd_paths(cmd):
    """Extract --input (questions) and --output paths from the driver command."""
    input_path = output_path = None
    for i, token in enumerate(cmd):
        if token == "--input":
            input_path = Path(cmd[i + 1])
        if token == "--output":
            output_path = Path(cmd[i + 1])
    return input_path, output_path


class _FakePopen:
    """Minimal subprocess.Popen stand-in driven by a per-poll line emitter."""

    def __init__(self, cmd, output_path, emit, exit_after, returncode=0):
        self._output_path = output_path
        self._emit = emit
        self._exit_after = exit_after
        self._returncode = returncode
        self._polls = 0
        self.returncode = None
        # Emit whatever should be present at launch (poll_count=0).
        self._append(emit(0))

    def _append(self, rows):
        if not rows:
            return
        # The real driver opens --output in append mode; mirror that here.
        with self._output_path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()

    def poll(self):
        self._polls += 1
        self._append(self._emit(self._polls))
        if self._polls >= self._exit_after:
            self.returncode = self._returncode
            return self._returncode
        return None

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def _make_fake_subprocess_popen(pred_sparql: str):
    """Popen factory that writes ALL predictions before the first poll, exits at once.

    Mirrors the sparql_llm_run_batch output row shape: {id, pred_sparql, raw_output, error}.
    """

    captured = {}

    def factory(cmd, **kwargs):
        input_path, output_path = _cmd_paths(cmd)
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        captured["cwd"] = kwargs.get("cwd")
        captured["input_rows"] = read_jsonl(input_path)
        question_rows = captured["input_rows"]
        all_rows = [
            {"id": row["id"], "pred_sparql": pred_sparql, "raw_output": "trace", "error": None}
            for row in question_rows
        ]

        def emit(poll_count):
            return all_rows if poll_count == 0 else []

        return _FakePopen(cmd, output_path, emit, exit_after=1)

    factory.captured = captured
    return factory


def _fake_evaluate(*, gold_sparql, pred_sparql, execute_sparql, max_compare_rows=1000):
    return {
        "execution_match": bool(pred_sparql),
        "execution_error": None,
        "table_similarity_score": 1.0 if pred_sparql else 0.0,
        "gold_execution": {},
        "pred_execution": {},
        "execution_diff": {},
    }


# Offline stand-in for src.config.api_and_models resolution so tests never read
# the real (gitignored) config or hit the network. Mirrors the two model-configs
# we run: 8B on the `local` gateway, 32B on its own gateway api_name.
_FAKE_MODEL_CONFIGS = {
    "local_qwen_3_8b": {"model": "Qwen/Qwen3-8B", "api_name": "local"},
    "local_qwen_3_32b": {"model": "Qwen/Qwen3-32B", "api_name": "local_qwen_3_32b_api"},
}


def _fake_config_resolver(model_config):
    return dict(_FAKE_MODEL_CONFIGS[model_config])


def _run(tmp_path: Path, **overrides):
    samples_path = tmp_path / "samples.jsonl"
    databases_path = tmp_path / "databases.json"
    dataset_ready_root = tmp_path / "ready"
    example_pool_path = tmp_path / "examples.jsonl"
    output_dir = tmp_path / "out"
    _write_samples(samples_path)
    _write_databases(databases_path, dataset_ready_root)
    _write_example_pool(example_pool_path)

    kwargs = dict(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=dataset_ready_root,
        output_dir=output_dir,
        venv_python=Path("/fake/python"),
        example_pool_path=example_pool_path,
        limit=None,
        resume=False,
        endpoint_factory=lambda **kw: _DummyEndpoint(**kw),
        port_factory=lambda worker_index: 19999,
        subprocess_popen=_make_fake_subprocess_popen("SELECT ?x WHERE { ?x a <urn:Bike> }"),
        poll_interval_s=0.01,
        evaluate_fn=_fake_evaluate,
        api_key_reader=lambda api_name="local": "SECRET",
        api_base_reader=lambda api_name="local": "http://fake-gateway/v1",
        config_resolver=_fake_config_resolver,
    )
    kwargs.update(overrides)
    summary = run_sparql_llm_orchestration(**kwargs)
    return summary, output_dir


def test_orchestration_writes_records_and_summary(tmp_path):
    summary, output_dir = _run(tmp_path)

    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert len(predictions) == 2
    ids = {p["id"] for p in predictions}
    assert ids == {"s1", "s2"}
    for rec in predictions:
        for field in [
            "id",
            "dataset",
            "vkg_id",
            "db_id",
            "question",
            "gold_sparql",
            "pred_sparql",
            "raw_output",
            "method",
            "model",
            "model_config",
            "status",
            "error",
            "usage",
            "latency_seconds",
            "execution_match",
        ]:
            assert field in rec, f"missing field {field}"
        assert rec["method"] == "sparql_llm"
        assert rec["model"] == "Qwen/Qwen3-8B"
        assert rec["execution_match"] is True
        assert rec["status"] == "ok"
        assert rec["pred_sparql"]

    summary_data = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["total"] == 2
    assert summary_data["execution_match"] == 2
    assert summary["execution_match"] == 2
    assert summary_data["method"] == "sparql_llm"

    assert (output_dir / "run_config.json").exists()


def test_default_model_config_labels_8b(tmp_path):
    """No --model-config => 8B on the local gateway, records labeled accordingly."""
    summary, output_dir = _run(tmp_path)
    preds = read_jsonl(output_dir / "predictions.jsonl")
    assert preds
    for rec in preds:
        assert rec["model_config"] == "local_qwen_3_8b"
        assert rec["model"] == "Qwen/Qwen3-8B"
    assert summary["model_config"] == "local_qwen_3_8b"
    assert summary["model"] == "Qwen/Qwen3-8B"
    run_config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["model_config"] == "local_qwen_3_8b"
    assert run_config["model"] == "Qwen/Qwen3-8B"


def test_model_config_32b_labels_records(tmp_path):
    """--model-config local_qwen_3_32b => records carry the 32B model + label."""
    summary, output_dir = _run(tmp_path, model_config="local_qwen_3_32b")
    preds = read_jsonl(output_dir / "predictions.jsonl")
    assert preds
    for rec in preds:
        assert rec["model_config"] == "local_qwen_3_32b"
        assert rec["model"] == "Qwen/Qwen3-32B"
    assert summary["model_config"] == "local_qwen_3_32b"
    assert summary["model"] == "Qwen/Qwen3-32B"
    run_config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["model_config"] == "local_qwen_3_32b"
    assert run_config["model"] == "Qwen/Qwen3-32B"


def test_explicit_model_overrides_config(tmp_path):
    """An explicit model wins over the config's served model; label stays the key."""
    summary, output_dir = _run(
        tmp_path, model_config="local_qwen_3_32b", model="Qwen/Custom-Model"
    )
    preds = read_jsonl(output_dir / "predictions.jsonl")
    assert preds
    for rec in preds:
        assert rec["model"] == "Qwen/Custom-Model"
        assert rec["model_config"] == "local_qwen_3_32b"


def test_each_group_writes_void_and_examples(tmp_path):
    summary, output_dir = _run(tmp_path)

    gen_dir = output_dir / "sparql_llm_run_batch" / "archer_v1"
    void_path = gen_dir / "void.ttl"
    examples_path = gen_dir / "examples.ttl"
    assert void_path.exists(), "per-group void.ttl was not written"
    assert examples_path.exists(), "per-group examples.ttl was not written"
    # void.ttl should carry the class-level VoID partition from the TBox.
    assert "void" in void_path.read_text(encoding="utf-8").lower()
    # examples.ttl should carry at least the one allowed example.
    assert "SPARQLExecutable" in examples_path.read_text(encoding="utf-8")


def test_questions_rows_carry_endpoint_and_files(tmp_path):
    fake_popen = _make_fake_subprocess_popen("SELECT ?x WHERE { ?x a <urn:Bike> }")
    summary, output_dir = _run(tmp_path, subprocess_popen=fake_popen)

    rows = fake_popen.captured["input_rows"]
    assert rows, "no questions handed to the driver"
    for row in rows:
        assert row["endpoint_url"] == "http://127.0.0.1:19999/sparql"
        assert row["void_file"].endswith("void.ttl")
        assert row["examples_file"].endswith("examples.ttl")
        assert "question" in row
        assert "id" in row
    # The driver command targets the run_batch module and the local gateway base.
    cmd = fake_popen.captured["cmd"]
    assert "baselines.text2sparql.sparql_llm_run_batch" in cmd
    assert "--api-base" in cmd
    assert fake_popen.captured["cwd"] is not None


def test_failed_prediction_scored_as_non_match(tmp_path):
    """A driver row with a non-null error / empty pred is still scored (non-match)."""

    def failing_popen(cmd, **kwargs):
        input_path, output_path = _cmd_paths(cmd)
        rows = read_jsonl(input_path)
        out_rows = [
            {"id": rows[0]["id"], "pred_sparql": "", "raw_output": "", "error": "LLM boom"},
            {"id": rows[1]["id"], "pred_sparql": "SELECT ?x WHERE { ?x a <urn:Bike> }",
             "raw_output": "trace", "error": None},
        ]

        def emit(poll_count):
            return out_rows if poll_count == 0 else []

        return _FakePopen(cmd, output_path, emit, exit_after=1)

    summary, output_dir = _run(tmp_path, subprocess_popen=failing_popen)
    preds = {p["id"]: p for p in read_jsonl(output_dir / "predictions.jsonl")}
    assert preds["s1"]["status"] == "error"
    assert preds["s1"]["error"] == "LLM boom"
    assert preds["s1"]["execution_match"] is False
    assert preds["s2"]["status"] == "ok"
    assert preds["s2"]["execution_match"] is True
    # Both ids accounted for (the failed one still produced a record).
    assert summary["total"] == 2


def test_resume_skips_completed(tmp_path):
    _run(tmp_path)
    summary, output_dir = _run(tmp_path, resume=True)
    predictions = read_jsonl(output_dir / "predictions.jsonl")
    assert len([p for p in predictions]) == 2  # no duplicates
    assert summary["skipped_existing"] == 2
    assert summary["processed_this_run"] == 0


def test_api_key_not_in_records(tmp_path):
    summary, output_dir = _run(tmp_path)
    text = (output_dir / "predictions.jsonl").read_text(encoding="utf-8")
    text += (output_dir / "summary.json").read_text(encoding="utf-8")
    text += (output_dir / "run_config.json").read_text(encoding="utf-8")
    assert "SECRET" not in text


def test_interrupted_run_then_resume_retries_placeholder(tmp_path):
    """A subprocess that dies after K of N predictions still persists K real
    records and a resumable placeholder for the rest; a later --resume retries
    the placeholder with no double-writes."""

    samples_path = tmp_path / "samples.jsonl"
    databases_path = tmp_path / "databases.json"
    dataset_ready_root = tmp_path / "ready"
    example_pool_path = tmp_path / "examples.jsonl"
    output_dir = tmp_path / "out"
    _write_samples(samples_path)  # s1, s2
    _write_databases(databases_path, dataset_ready_root)
    _write_example_pool(example_pool_path)

    pred = "SELECT ?x WHERE { ?x a <urn:Bike> }"

    def dying_popen(cmd, **kwargs):
        # Emit ONLY the first question, then exit — worker died after K=1 of N=2.
        input_path, output_path = _cmd_paths(cmd)
        rows = read_jsonl(input_path)
        first = [
            {"id": rows[0]["id"], "pred_sparql": pred, "raw_output": "trace", "error": None}
        ]

        def emit(poll_count):
            return first if poll_count == 0 else []

        return _FakePopen(cmd, output_path, emit, exit_after=1, returncode=1)

    common = dict(
        input_path=samples_path,
        databases_path=databases_path,
        dataset_ready_root=dataset_ready_root,
        output_dir=output_dir,
        venv_python=Path("/fake/python"),
        example_pool_path=example_pool_path,
        limit=None,
        endpoint_factory=lambda **kw: _DummyEndpoint(**kw),
        port_factory=lambda worker_index: 19999,
        poll_interval_s=0.01,
        evaluate_fn=_fake_evaluate,
        api_key_reader=lambda api_name="local": "SECRET",
        api_base_reader=lambda api_name="local": "http://fake-gateway/v1",
        config_resolver=_fake_config_resolver,
    )

    # First (interrupted) run: only s1 produced; s2 becomes a resumable placeholder.
    run_sparql_llm_orchestration(resume=False, subprocess_popen=dying_popen, **common)
    preds1 = {p["id"]: p for p in read_jsonl(output_dir / "predictions.jsonl")}
    assert set(preds1) == {"s1", "s2"}
    assert preds1["s1"]["status"] == "ok"
    assert preds1["s1"]["pred_sparql"] == pred
    assert preds1["s2"]["status"] == "error"
    assert preds1["s2"]["resumable"] is True

    # Resume: s1 (ok) skipped; s2 retried and now gets a real prediction.
    full_popen = _make_fake_subprocess_popen(pred)
    summary2 = run_sparql_llm_orchestration(resume=True, subprocess_popen=full_popen, **common)

    preds2 = read_jsonl(output_dir / "predictions.jsonl")
    by_id2 = {}
    for p in preds2:
        by_id2.setdefault(p["id"], []).append(p)
    # s2 was retried and now resolves ok (last record wins).
    assert by_id2["s2"][-1]["status"] == "ok"
    assert by_id2["s2"][-1]["pred_sparql"] == pred
    assert by_id2["s1"][-1]["status"] == "ok"
    # Deduped summary counts one per id.
    assert summary2["total"] == 2
