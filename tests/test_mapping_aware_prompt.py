from baselines.text2sparql.dfsl_adapter import OPEN_TAG, CLOSE_TAG, extract_sparql
from baselines.text2sparql.mapping_aware.prompt import build_prompt


def test_prompt_is_zero_shot_and_tag_extractable():
    prompt = build_prompt(question="How many cities?", context_block="CTX-BLOCK")
    assert "CTX-BLOCK" in prompt
    assert "How many cities?" in prompt
    assert prompt.rstrip().endswith(OPEN_TAG)
    assert "Question:" not in prompt
    raw = f"{OPEN_TAG}\nSELECT (COUNT(?c) AS ?n) WHERE {{ ?c a :City }}\n{CLOSE_TAG}"
    assert "SELECT" in extract_sparql(raw)
