"""Headless SPARQL-LLM batch driver (runs in the isolated sparql-llm venv).

Reads a questions JSONL (one VKG group, each row: id, question, endpoint_url,
void_file, examples_file). For each question: assemble context -> single chat
completion -> deterministic VoID validation (re-prompt up to 3x) -> emit predicted
SPARQL.

Two deliberate deviations from sib-swiss/sparql-llm's defaults, tuned for VKGQA's
small OBDA schemas (median 15 classes / VKG, max 50):

  1. FULL-SCHEMA grounding: every class ShEx shape is injected into the prompt, not
     a top-K retrieved subset. Upstream retrieves top-K shapes because it targets
     huge KGs (1000s of classes) that cannot fit in context; our VKG schemas fit
     trivially, and top-K silently drops the bridge classes needed for multi-hop
     joins (e.g. MenuItem/MenuPage between Dish and Menu) -> the model invents edges.
     Few-shot EXAMPLES are still retrieved top-K (the pool can be large).

  2. Embedding model = Qwen3-Embedding-8B via the OpenAI-compatible gateway (the
     project-standard retrieval embedder, same one DFSL uses), replacing fastembed
     bge-small. This also removes the fastembed/portalocker model-load lock race,
     so VKG groups can run concurrently again.

Still mirrors upstream for everything that matters to the method: SYSTEM_PROMPT,
the VoID ShEx loaders, and validate_sparql_in_msg re-prompting.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

# The sparql_llm package eagerly builds a *file-based* QdrantClient(path=settings.vectordb_url,
# default "data/vectordb") AND a fastembed model at IMPORT time (config.py module level). This
# driver uses NEITHER (retrieval here goes through the gateway embedder + numpy). Redirect the
# package's on-disk vectordb to a unique throwaway dir BEFORE importing it, so concurrent
# run_batch processes never collide on one storage folder ("Storage folder ... already accessed
# by another instance of Qdrant client") and we don't litter the repo root with data/vectordb.
os.environ.setdefault("VECTORDB_URL", tempfile.mkdtemp(prefix="sparqlllm_vdb_"))
# The package ALSO writes data/endpoints_metadata.json (relative to cwd) at import time
# (utils.py EndpointsMetadataManager). That path is not configurable, so ensure the dir
# exists or the import dies with FileNotFoundError. Self-heal it (cwd == repo root here).
os.makedirs("data", exist_ok=True)

import numpy as np  # noqa: E402
from openai import OpenAI  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from sparql_llm import SparqlExamplesLoader, SparqlVoidShapesLoader, validate_sparql_in_msg  # noqa: E402
from sparql_llm.utils import get_schema_for_endpoint
from sparql_llm.validate_sparql import extract_sparql_queries

from baselines.text2sparql.sparql_llm_output_norm import ensure_sparql_fence

# Project-standard retrieval embedder served by the local gateway (replaces fastembed
# bge-small). Overridable via --embed-model.
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
TOP_K = 3  # top-K few-shot EXAMPLES; class shapes are injected IN FULL (no retrieval).
MAX_TRY = 3
# Per-request LLM timeout (seconds). Without it, a saturated OpenAI-compatible gateway can
# make llm.invoke() block indefinitely (observed: a 32B request hung 2h+ under contention).
LLM_REQUEST_TIMEOUT_S = 300
EMBED_REQUEST_TIMEOUT_S = 120
EXAMPLE_DOC_TYPE = "SPARQL endpoints query examples"

SYSTEM_PROMPT = """You are an assistant that helps users to write SPARQL queries.
Always put the final SPARQL query inside ONE markdown code block fenced with ```sparql and a closing ```. The very first line inside that code block must be a comment of this exact form (the `#+ endpoint:` prefix is mandatory and is what triggers query validation): `#+ endpoint: <ENDPOINT_URL>`. Output exactly one such code block.
Use the queries examples and classes shapes provided in the prompt to derive your answer, don't try to create a query from nothing and do not provide a generic query.
Try to always answer with one query.
Here is a list of documents (reference questions and query answers, classes schema) relevant to the user question that will help you answer the user question accurately:
{relevant_docs}
"""


def _format_doc(doc) -> str:
    """Format a question/answer document to be provided as context to the model.

    Mirrors tutorial/graph.py::_format_doc: pick the codeblock language from the
    doc_type ("query" -> sparql examples, "schema" -> shex shapes).
    """
    dt = doc.metadata.get("doc_type", "")
    lang = "sparql" if "query" in dt else "shex" if "schema" in dt else ""
    return (
        f"<document>\n{doc.page_content} ({doc.metadata.get('endpoint_url', '')}):\n\n"
        f"```{lang}\n{doc.metadata.get('answer', '')}\n```\n</document>"
    )


def _embed(client: OpenAI, model: str, texts: list[str]) -> np.ndarray:
    """Embed texts via the OpenAI-compatible gateway -> L2-normalized matrix (n, d)."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    resp = client.embeddings.create(model=model, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def build_context(endpoint_url: str, void_file: str, examples_file: str):
    """Load few-shot example docs + ALL class ShEx shapes for one VKG group."""
    example_docs = SparqlExamplesLoader(endpoint_url, examples_file=examples_file).load()
    shape_docs = SparqlVoidShapesLoader(
        endpoint_url, void_file=void_file, examples_file=examples_file
    ).load()
    return example_docs, shape_docs


def _select_examples(example_docs, ex_vecs: np.ndarray, qv, k: int):
    """Top-k example docs by cosine similarity; all of them when pool <= k or unranked."""
    if not example_docs:
        return []
    if qv is None or ex_vecs.shape[0] != len(example_docs) or len(example_docs) <= k:
        return example_docs[:k] if qv is None else example_docs
    sims = ex_vecs @ qv
    idx = np.argsort(-sims)[:k]
    return [example_docs[int(i)] for i in idx]


def assemble_docs(examples, shape_docs) -> str:
    """Build the relevant_docs block: top-K examples + the FULL set of class shapes."""
    blocks = "\n".join(_format_doc(d) for d in list(examples) + list(shape_docs))
    return f"<documents>\n{blocks}\n</documents>"


def generate(llm, endpoint_url, void_dict, prefixes_map, question: str, relevant_docs: str):
    """Single chat completion with deterministic VoID re-prompt (up to MAX_TRY).

    Keeps the most recent non-empty extracted query so a later truncated/empty attempt
    never wipes a good earlier one.
    """
    messages = [
        ("system", SYSTEM_PROMPT.format(relevant_docs=relevant_docs)),
        ("human", f"{question}\n(Use endpoint: {endpoint_url})"),
    ]
    raw = ""
    pred = ""
    for _ in range(MAX_TRY):
        resp = llm.invoke(messages)
        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
        norm = ensure_sparql_fence(raw)
        candidate = next((q["query"] for q in extract_sparql_queries(norm) if q.get("query")), "")
        if candidate:
            pred = candidate
        outs = validate_sparql_in_msg(norm, prefixes_map, {endpoint_url: void_dict})
        errors = [e for o in outs for e in (o.get("errors") or [])]
        if not errors:
            break
        recall = "Fix the SPARQL query so it is fully valid.\n### Errors:\n- " + "\n- ".join(errors)
        messages += [("ai", raw), ("human", recall)]
    return pred, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)      # e.g. Qwen/Qwen3.5-9B
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-key-env", default="LOCAL_LLM_API_KEY")
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    if not rows:
        return
    key = os.environ.get(args.api_key_env, "EMPTY")
    emb_client = OpenAI(base_url=args.api_base, api_key=key, timeout=EMBED_REQUEST_TIMEOUT_S)
    # Opt-in no-thinking via env (default unchanged). For Qwen3.5/3.6 thinking-on makes
    # each SPARQL gen run ~the full request timeout (~266s/item); disabling thinking is
    # ~10-50x faster. See memory local-qwen-gateway-thinking-and-tools.
    llm_extra_body = (
        {"chat_template_kwargs": {"enable_thinking": False}}
        if os.environ.get("SPARQL_LLM_NO_THINKING")
        else None
    )
    llm = ChatOpenAI(
        model=args.model, base_url=args.api_base,
        api_key=key, temperature=0,
        # Bound the request so a saturated gateway raises instead of hanging forever;
        # per-row isolation then records the error and moves on (no infinite stall).
        timeout=LLM_REQUEST_TIMEOUT_S, max_retries=2,
        extra_body=llm_extra_body,
    )

    # All rows in one invocation share the same VKG group (same endpoint/void/examples).
    g0 = rows[0]
    void_dict = get_schema_for_endpoint(g0["endpoint_url"], g0["void_file"])
    example_docs, shape_docs = build_context(
        g0["endpoint_url"], g0["void_file"], g0["examples_file"]
    )

    # Embed the few-shot example pool + all questions up front. Best-effort: on any
    # embedding failure, fall back to injecting the first TOP_K examples unranked so
    # the group still produces output (the FULL schema, the dominant signal, is
    # injected regardless of embedding).
    ex_vecs = np.zeros((0, 1), dtype=np.float32)
    q_vecs = None
    if example_docs and len(example_docs) > TOP_K:
        try:
            ex_vecs = _embed(emb_client, args.embed_model, [d.page_content for d in example_docs])
            q_vecs = _embed(emb_client, args.embed_model, [r["question"] for r in rows])
        except Exception:
            ex_vecs = np.zeros((0, 1), dtype=np.float32)
            q_vecs = None

    out = Path(args.output)
    with out.open("a") as f:
        for i, r in enumerate(rows):
            rec = {"id": r.get("id"), "pred_sparql": "", "raw_output": "", "error": None}
            try:
                qv = q_vecs[i] if q_vecs is not None else None
                examples = _select_examples(example_docs, ex_vecs, qv, TOP_K)
                docs = assemble_docs(examples, shape_docs)
                pred, raw = generate(llm, r["endpoint_url"], void_dict, {}, r["question"], docs)
                rec["pred_sparql"], rec["raw_output"] = pred, raw
            except Exception as exc:  # isolate per-row failures so the rest of the group survives
                rec["error"] = f"{type(exc).__name__}: {exc}"
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
