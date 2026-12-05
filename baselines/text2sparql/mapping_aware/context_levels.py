from __future__ import annotations

from baselines.text2sparql.mapping_aware.mapping_parse import MappingModel, TripleMap
from baselines.text2sparql.mapping_aware.mapping_render import render_triple_map

ARMS = ("M0", "M1", "M2", "M3", "M4", "B", "M3B")

# 友好名 -> 内部码;两种写法都接受,新跑用友好名(会成为产物/指标标签)
ARM_ALIASES = {
    "ontology": "M0", "typed": "M1", "iri": "M2",
    "mapping": "M3", "mapping_all": "M4", "mapping_rag": "B", "mapping_rag_plus": "M3B",
}
VALID_ARMS = set(ARMS) | set(ARM_ALIASES)


def canonical_arm(arm: str) -> str:
    return ARM_ALIASES.get(arm, arm)


_HAS_L1 = {"M1", "M2", "M3", "M4", "B", "M3B"}
_HAS_L2 = {"M2", "M3", "M4", "B", "M3B"}


def _l1_data_backed(model: MappingModel) -> str:
    classes = ", ".join(model.mapped_classes) or "(none)"
    props = "\n".join(f"  {pred} ({dt})" for pred, dt in model.mapped_data_props) or "  (none)"
    objs = ", ".join(model.mapped_object_props) or "(none)"
    return (
        "## Data-backed terms (populated by VKG mappings)\n"
        "Only these classes/properties return data; others are ontology-only.\n"
        f"Classes: {classes}\n"
        "Datatype properties:\n"
        f"{props}\n"
        f"Object properties: {objs}"
    )


def _l2_iri_templates(model: MappingModel) -> str:
    lines = ["## Entity IRI templates (how entities are identified)"]
    template_classes: dict[str, list[str]] = {}
    for tm in model.triple_maps:
        if tm.classes:
            classes = template_classes.setdefault(tm.subject_template, [])
            for c in tm.classes:
                if c not in classes:
                    classes.append(c)
    for tmpl, classes in template_classes.items():
        lines.append(f"  {', '.join(classes)}: {tmpl}")
    for tm in model.triple_maps:
        for pred, obj in tm.object_props:
            lines.append(f"  link {pred}: {tm.subject_template} -> {obj}")
    return "\n".join(lines)


def _assertions_block(
    triple_maps: list[TripleMap], *, default_ns: str, max_chars: int
) -> tuple[str, int]:
    header = "## Mapping assertions (relational source -> RDF; match these value formats)"
    body, used, dropped = [], len(header), 0
    for tm in triple_maps:
        rendered = render_triple_map(tm, default_ns=default_ns)
        if body and used + len(rendered) + 2 > max_chars:
            dropped += 1
            continue
        body.append(rendered)
        used += len(rendered) + 2
    return header + "\n" + "\n\n".join(body), dropped


def build_context(
    *,
    arm: str,
    schema_text: str,
    mapping_model: MappingModel,
    representative: list[TripleMap],
    retrieved: list[TripleMap] | None = None,
    max_assertion_chars: int = 6000,
) -> tuple[str, dict]:
    code = canonical_arm(arm)
    if code not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    blocks = [schema_text]
    stats: dict = {"arm": arm}
    if code in _HAS_L1:
        blocks.append(_l1_data_backed(mapping_model))
    if code in _HAS_L2:
        blocks.append(_l2_iri_templates(mapping_model))

    assertions: list[TripleMap] = []
    if code in ("M3", "M3B"):
        assertions = list(representative)
    elif code == "M4":
        assertions = list(mapping_model.triple_maps)
    if code in ("B", "M3B") and retrieved:
        for tm in retrieved:
            if tm not in assertions:
                assertions.append(tm)

    if assertions:
        block, dropped = _assertions_block(
            assertions, default_ns=mapping_model.default_ns, max_chars=max_assertion_chars
        )
        blocks.append(block)
        stats["assertions_included"] = len(assertions) - dropped
        stats["assertions_dropped"] = dropped

    return "\n\n".join(blocks), stats
