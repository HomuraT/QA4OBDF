from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_BLOCK_RE = re.compile(
    r"mappingId\s+(?P<id>\S+)\s+"
    r"target\s+(?P<target>.*?)\s+"
    r"source\s+(?P<source>.*?)"
    r"(?=\s*mappingId\s|\s*\]\]|\s*$)",
    re.DOTALL,
)
_VALUE_PROC_RE = re.compile(
    r"\b(CASE|REGEXP_REPLACE|CONCAT|LOWER|UPPER|TRIM|CAST|REPLACE|SUBSTR|COALESCE)\b"
    r"|FROM\s*\(\s*SELECT",
    re.IGNORECASE,
)
_DATATYPE_RE = re.compile(r"\^\^(?:xsd:)?(\w+)")


@dataclass(frozen=True)
class TripleMap:
    mapping_id: str
    subject_template: str
    classes: tuple[str, ...]
    data_props: tuple[tuple[str, str, str], ...]   # (pred_local, column, datatype_local)
    object_props: tuple[tuple[str, str], ...]      # (pred_local, object_template)
    source_sql: str
    raw_target: str
    has_value_processing: bool


@dataclass(frozen=True)
class MappingModel:
    default_ns: str
    triple_maps: tuple[TripleMap, ...]

    @property
    def mapped_classes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for tm in self.triple_maps:
            for c in tm.classes:
                if c not in seen:
                    seen.append(c)
        return tuple(seen)

    @property
    def mapped_data_props(self) -> tuple[tuple[str, str], ...]:
        seen: dict[str, str] = {}
        for tm in self.triple_maps:
            for pred, _col, dt in tm.data_props:
                seen.setdefault(pred, dt)
        return tuple(sorted(seen.items()))

    @property
    def mapped_object_props(self) -> tuple[str, ...]:
        seen: list[str] = []
        for tm in self.triple_maps:
            for pred, _obj in tm.object_props:
                if pred not in seen:
                    seen.append(pred)
        return tuple(seen)


def _local_name(token: str) -> str:
    """`<http://...#cityId>` -> `cityId`; `rdfs:label` -> `rdfs:label`."""
    t = token.strip()
    if t.startswith("<") and t.endswith(">"):
        inner = t[1:-1]
        if "#" in inner:
            return inner.rsplit("#", 1)[1]
        return inner.rstrip("/").rsplit("/", 1)[-1]
    return t  # already a prefixed name like rdfs:label


def _split_top_level(po: str) -> list[str]:
    """Split a predicate-object list on ';' that are NOT inside <...>."""
    parts, buf, depth = [], [], 0
    for ch in po:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        if ch == ";" and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _parse_target(
    target: str,
) -> tuple[str, tuple[str, ...], tuple[tuple[str, str, str], ...], tuple[tuple[str, str], ...]]:
    target = target.strip()
    m = re.match(r"\s*(<[^>]*>)\s*(.*)$", target, re.DOTALL)
    if not m:
        return target, (), (), ()
    subject, rest = m.group(1), m.group(2).strip()
    if rest.endswith("."):
        rest = rest[:-1].strip()
    classes: list[str] = []
    data_props: list[tuple[str, str, str]] = []
    object_props: list[tuple[str, str]] = []
    for chunk in _split_top_level(rest):
        pm = re.match(r"(<[^>]*>|\S+)\s+(.*)$", chunk, re.DOTALL)
        if not pm:
            continue
        pred_tok, obj = pm.group(1), pm.group(2).strip()
        if pred_tok in ("a", "rdf:type"):
            classes.extend(_local_name(t) for t in re.findall(r"<[^>]*>|\S+", obj))
            continue
        pred = _local_name(pred_tok)
        if obj.startswith("<"):
            object_props.append((pred, obj.split()[0]))
        else:
            cols = re.findall(r"\{([^}]*)\}", obj)
            if cols:
                dt_m = _DATATYPE_RE.search(obj)
                dt = dt_m.group(1) if dt_m else "string"
                for col in cols:
                    data_props.append((pred, col, dt))
    return subject, tuple(classes), tuple(data_props), tuple(object_props)


def _default_ns(triple_maps: list[TripleMap]) -> str:
    for tm in triple_maps:
        for tok in re.findall(r"<([^>]*#)[^>#]*>", tm.raw_target):
            return tok
    return ""


def parse_obda_text(text: str) -> MappingModel:
    start = text.find("[[")
    end = text.rfind("]]")
    body = text[start + 2 : end] if start != -1 and end != -1 else text
    triple_maps: list[TripleMap] = []
    for m in _BLOCK_RE.finditer(body):
        target = m.group("target").strip()
        source = m.group("source").strip()
        subject, classes, data_props, object_props = _parse_target(target)
        triple_maps.append(
            TripleMap(
                mapping_id=m.group("id").strip(),
                subject_template=subject,
                classes=classes,
                data_props=data_props,
                object_props=object_props,
                source_sql=source,
                raw_target=target,
                has_value_processing=bool(_VALUE_PROC_RE.search(source)),
            )
        )
    return MappingModel(default_ns=_default_ns(triple_maps), triple_maps=tuple(triple_maps))


def parse_obda(obda_path: Path) -> MappingModel:
    return parse_obda_text(Path(obda_path).read_text(encoding="utf-8"))
