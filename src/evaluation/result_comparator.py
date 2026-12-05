"""Result set comparator for SQL vs SPARQL output."""

from __future__ import annotations

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from datetime import datetime


_ABS_NUMERIC_TOLERANCE = Decimal("0.001")
_REL_NUMERIC_TOLERANCE = Decimal("1e-12")


def _normalize_datetime(v: str) -> str | None:
    """Try to parse v as a datetime and return a tz-naive string (seconds precision).

    Handles:
    - xsd:dateTime with timezone: '2017-10-09T18:15:00+08:00' → '2017-10-09 18:15:00'
    - MySQL DATETIME string:       '2017-10-09 18:15:00'       → '2017-10-09 18:15:00'

    Timezone info is stripped (not converted) because MySQL returns naive local-time
    strings and Ontop adds the local timezone offset — both represent the same wall-clock
    time, so comparing without timezone is correct.
    Returns None if v cannot be parsed as a datetime.
    """
    if v.upper().endswith("Z"):
        v = f"{v[:-1]}+0000"
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%d %H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(v, fmt)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    return None


def _normalize_value(v: str | object) -> str:
    """Normalise a single cell value for comparison.

    - Strip whitespace and lowercase
    - Normalise datetime strings to tz-naive UTC 'YYYY-MM-DD HH:MM:SS'
    - Normalise numbers via Decimal to avoid float precision issues:
      - Integers: '203.000' == '203'
      - Decimals: round to 4 places, strip trailing zeros:
        '399.6667' == '399.666666666666666666666666666667'
    - None / empty string stays as empty string
    """
    if v is None:
        return ""

    v = str(v).strip()

    dt_normalized = _normalize_datetime(v)
    if dt_normalized is not None:
        return dt_normalized.lower()

    v = v.lower()
    try:
        d = Decimal(v)
        scale = _numeric_scale(d)
        rounded = d.quantize(scale, rounding=ROUND_HALF_UP)
        if rounded == rounded.to_integral_value():
            return str(int(rounded))
        return str(rounded.normalize())
    except InvalidOperation:
        pass
    return v


def _parse_decimal(v: str | object) -> Decimal | None:
    if v is None:
        return None
    text = str(v).strip().lower()
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return value


def _numeric_tolerance(left: Decimal, right: Decimal) -> Decimal:
    max_abs = max(abs(left), abs(right))
    if max_abs >= Decimal("1000000"):
        return max(_ABS_NUMERIC_TOLERANCE, max_abs * _REL_NUMERIC_TOLERANCE)
    return Decimal("0.0001")


def _values_semantically_equal(left: str | object, right: str | object) -> bool:
    if _normalize_value(left) == _normalize_value(right):
        return True

    left_num = _parse_decimal(left)
    right_num = _parse_decimal(right)
    if left_num is not None and right_num is not None:
        return abs(left_num - right_num) <= _numeric_tolerance(left_num, right_num)

    return False


def _row_values(row: dict[str, str], columns: list[str] | None = None) -> list[str | object]:
    if columns is not None:
        return [row.get(c) for c in columns]
    return list(row.values())


def _value_multisets_semantically_equal(
    left_values: list[str | object],
    right_values: list[str | object],
) -> bool:
    if len(left_values) != len(right_values):
        return False

    candidates: list[list[int]] = []
    for left_value in left_values:
        value_candidates = [
            j for j, right_value in enumerate(right_values) if _values_semantically_equal(left_value, right_value)
        ]
        if not value_candidates:
            return False
        candidates.append(value_candidates)

    order = sorted(range(len(left_values)), key=lambda i: len(candidates[i]))
    right_matches: list[int | None] = [None] * len(right_values)

    def assign(left_index: int, seen: set[int]) -> bool:
        for right_index in candidates[left_index]:
            if right_index in seen:
                continue
            seen.add(right_index)
            matched_left = right_matches[right_index]
            if matched_left is None or assign(matched_left, seen):
                right_matches[right_index] = left_index
                return True
        return False

    return all(assign(left_index, set()) for left_index in order)


def _rows_semantically_equal(
    left: dict[str, str],
    right: dict[str, str],
    columns: list[str] | None = None,
) -> bool:
    return _value_multisets_semantically_equal(_row_values(left, columns), _row_values(right, columns))


def _unmatched_rows_semantically_match(
    sql_rows: list[dict[str, str]],
    sparql_rows: list[dict[str, str]],
    columns: list[str],
) -> bool:
    if len(sql_rows) != len(sparql_rows):
        return False

    candidates: list[list[int]] = []
    for sql_row in sql_rows:
        row_candidates = [
            j for j, sparql_row in enumerate(sparql_rows) if _rows_semantically_equal(sql_row, sparql_row, columns)
        ]
        if not row_candidates:
            return False
        candidates.append(row_candidates)

    order = sorted(range(len(sql_rows)), key=lambda i: len(candidates[i]))
    sparql_matches: list[int | None] = [None] * len(sparql_rows)

    def assign(sql_index: int, seen: set[int]) -> bool:
        for sparql_index in candidates[sql_index]:
            if sparql_index in seen:
                continue
            seen.add(sparql_index)
            matched_sql = sparql_matches[sparql_index]
            if matched_sql is None or assign(matched_sql, seen):
                sparql_matches[sparql_index] = sql_index
                return True
        return False

    return all(assign(sql_index, set()) for sql_index in order)


def _numeric_scale(d: Decimal) -> Decimal:
    """Return a comparison scale that tolerates cross-engine numeric tails."""
    abs_d = abs(d)
    if abs_d >= Decimal("1000000"):
        relative_scale = abs_d * _REL_NUMERIC_TOLERANCE
        scale = max(_ABS_NUMERIC_TOLERANCE, relative_scale)
        return Decimal(1).scaleb(scale.adjusted())
    return Decimal("0.0001")


def _row_to_key(row: dict[str, str], columns: list[str] | None = None) -> tuple[str, ...]:
    """Convert a row dict to a stable key.

    Column names are intentionally dropped so that column ordering / naming
    differences between SQL and SPARQL do not affect equality.

    Values are sorted to make the key order-insensitive within a row, while
    duplicates are preserved so ``{'a': '1', 'b': '1'}`` does not collapse to
    the same key as ``{'x': '1'}``.

    ``columns`` is the full list of expected columns (union of SQL + SPARQL columns).
    When provided, missing columns in ``row`` are treated as NULL/empty string, so
    that SPARQL OPTIONAL unbound variables (missing keys) compare equal to SQL NULLs
    (empty-string values).
    """
    if columns is not None:
        values = [_normalize_value(row.get(c)) for c in columns]
    else:
        values = [_normalize_value(v) for v in row.values()]
    return tuple(sorted(values))


def _get_unmatched_indices(
    rows: list[dict[str, str]],
    own_counter: Counter[tuple[str, ...]],
    other_counter: Counter[tuple[str, ...]],
    columns: list[str] | None = None,
) -> list[int]:
    """Return indices of rows in *rows* that have no matching row in *other_counter*.

    Uses a quota-based approach: each key can be matched at most
    ``min(own_count, other_count)`` times; additional occurrences are unmatched.
    """
    seen: Counter[tuple[str, ...]] = Counter()
    unmatched: list[int] = []
    for i, row in enumerate(rows):
        key = _row_to_key(row, columns)
        seen[key] += 1
        quota = min(own_counter[key], other_counter[key])
        if seen[key] > quota:
            unmatched.append(i)
    return unmatched


def _counter_to_diff_samples(
    rows: list[dict[str, str]],
    own_counter: Counter[tuple[str, ...]],
    other_counter: Counter[tuple[str, ...]],
    sample_limit: int,
    columns: list[str] | None = None,
) -> list[dict[str, str]]:
    """Return up to ``sample_limit`` rows that only appear in ``own_counter``."""
    remaining = own_counter.copy()
    remaining.subtract(other_counter)

    samples: list[dict[str, str]] = []
    for row in rows:
        key = _row_to_key(row, columns)
        if remaining.get(key, 0) > 0:
            samples.append(row)
            remaining[key] -= 1
            if len(samples) >= sample_limit:
                break
    return samples


def _table_shape(rows: list[dict[str, str]]) -> dict[str, object]:
    columns: set[str] = set()
    for row in rows:
        columns.update(row.keys())
    return {
        "row_count": len(rows),
        "columns": sorted(columns),
    }


def _table_columns(rows: list[dict[str, str]]) -> list[tuple[tuple[str, ...], bool]]:
    columns = _table_shape(rows)["columns"]
    assert isinstance(columns, list)
    return [
        (tuple(_normalize_value(row.get(column)) for row in rows), False)
        for column in columns
    ]


def _column_similarity(left_values: tuple[str, ...], right_values: tuple[str, ...]) -> float:
    if not left_values and not right_values:
        return 1.0
    denominator = max(len(left_values), len(right_values))
    if denominator == 0:
        return 0.0
    left_counter = Counter(left_values)
    right_counter = Counter(right_values)
    overlap = sum(min(count, right_counter[value]) for value, count in left_counter.items())
    return overlap / denominator


def _max_weight_column_matching_score(weights: list[list[float]]) -> float:
    size = len(weights)
    if size == 0:
        return 1.0

    max_weight = max(max(row) for row in weights)
    costs = [[max_weight - weight for weight in row] for row in weights]
    potentials_left = [0.0] * (size + 1)
    potentials_right = [0.0] * (size + 1)
    matched_left_for_right = [0] * (size + 1)
    path = [0] * (size + 1)

    for left_index in range(1, size + 1):
        matched_left_for_right[0] = left_index
        right_index = 0
        min_slack = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[right_index] = True
            current_left = matched_left_for_right[right_index]
            delta = float("inf")
            next_right = 0
            for candidate_right in range(1, size + 1):
                if used[candidate_right]:
                    continue
                current = (
                    costs[current_left - 1][candidate_right - 1]
                    - potentials_left[current_left]
                    - potentials_right[candidate_right]
                )
                if current < min_slack[candidate_right]:
                    min_slack[candidate_right] = current
                    path[candidate_right] = right_index
                if min_slack[candidate_right] < delta:
                    delta = min_slack[candidate_right]
                    next_right = candidate_right
            for candidate_right in range(0, size + 1):
                if used[candidate_right]:
                    potentials_left[matched_left_for_right[candidate_right]] += delta
                    potentials_right[candidate_right] -= delta
                else:
                    min_slack[candidate_right] -= delta
            right_index = next_right
            if matched_left_for_right[right_index] == 0:
                break
        while True:
            previous_right = path[right_index]
            matched_left_for_right[right_index] = matched_left_for_right[previous_right]
            right_index = previous_right
            if right_index == 0:
                break

    matched_weight = sum(
        weights[matched_left_for_right[right_index] - 1][right_index - 1]
        for right_index in range(1, size + 1)
    )
    return matched_weight / size


def _table_similarity_score(left_rows: list[dict[str, str]], right_rows: list[dict[str, str]]) -> float:
    left_columns = _table_columns(left_rows)
    right_columns = _table_columns(right_rows)
    size = max(len(left_columns), len(right_columns))
    if size == 0:
        return 1.0

    empty_left = (tuple("" for _ in left_rows), True)
    empty_right = (tuple("" for _ in right_rows), True)
    left_columns = left_columns + [empty_left] * (size - len(left_columns))
    right_columns = right_columns + [empty_right] * (size - len(right_columns))
    weights: list[list[float]] = []
    for left_values, left_is_padding in left_columns:
        row_weights: list[float] = []
        for right_values, right_is_padding in right_columns:
            if left_is_padding or right_is_padding:
                row_weights.append(0.0)
            else:
                row_weights.append(_column_similarity(left_values, right_values))
        weights.append(row_weights)
    return round(_max_weight_column_matching_score(weights), 4)


def _compare_table_rows_with_diff(
    left_rows: list[dict[str, str]],
    right_rows: list[dict[str, str]],
    sample_limit: int = 5,
    *,
    deduplicate_normalized_rows: bool = False,
) -> tuple[bool, dict]:
    """Compare two result tables and return generic mismatch diagnostics."""
    # Build a unified column list so that OPTIONAL-unbound SPARQL columns
    # (missing keys → {}) are treated as NULL, matching SQL NULL (empty string).
    all_keys: set[str] = set()
    for r in left_rows:
        all_keys.update(r.keys())
    for r in right_rows:
        all_keys.update(r.keys())
    columns = sorted(all_keys)

    left_keys = [_row_to_key(r, columns) for r in left_rows]
    right_keys = [_row_to_key(r, columns) for r in right_rows]
    if deduplicate_normalized_rows:
        left_counter = Counter(set(left_keys))
        right_counter = Counter(set(right_keys))
    else:
        left_counter = Counter(left_keys)
        right_counter = Counter(right_keys)
    match = left_counter == right_counter

    diff = {
        "left_row_count": len(left_rows),
        "right_row_count": len(right_rows),
        "left_only_sample": [],
        "right_only_sample": [],
    }

    if not match:
        diff["left_only_sample"] = _counter_to_diff_samples(
            left_rows,
            left_counter,
            right_counter,
            sample_limit,
            columns,
        )
        diff["right_only_sample"] = _counter_to_diff_samples(
            right_rows,
            right_counter,
            left_counter,
            sample_limit,
            columns,
        )
        diff["left_unmatched_indices"] = _get_unmatched_indices(left_rows, left_counter, right_counter, columns)
        diff["right_unmatched_indices"] = _get_unmatched_indices(right_rows, right_counter, left_counter, columns)
        left_unmatched_rows = [left_rows[i] for i in diff["left_unmatched_indices"]]
        right_unmatched_rows = [right_rows[i] for i in diff["right_unmatched_indices"]]
        match = _unmatched_rows_semantically_match(left_unmatched_rows, right_unmatched_rows, columns)
        if match:
            diff["left_only_sample"] = []
            diff["right_only_sample"] = []
            diff.pop("left_unmatched_indices", None)
            diff.pop("right_unmatched_indices", None)

    return match, diff


def evaluate_result_tables(
    left_rows: list[dict[str, str]],
    right_rows: list[dict[str, str]],
    *,
    max_compare_rows: int | None = 1000,
    sample_limit: int = 5,
    deduplicate_normalized_rows: bool = False,
) -> dict:
    """Evaluate whether two query-result tables are semantically equivalent.

    The result is task-neutral: callers decide whether the left/right tables are
    gold/predicted SQL, SQL/SPARQL, or any other pair of query outputs.
    """
    if max_compare_rows is not None and (
        len(left_rows) > max_compare_rows or len(right_rows) > max_compare_rows
    ):
        return {
            "match": False,
            "error": (
                "result set too large to compare: "
                f"left_rows={len(left_rows)} right_rows={len(right_rows)} "
                f"max_compare_rows={max_compare_rows}"
            ),
            "table_similarity_score": None,
            "left_shape": _table_shape(left_rows),
            "right_shape": _table_shape(right_rows),
            "diff": {},
        }

    match, diff = _compare_table_rows_with_diff(
        left_rows,
        right_rows,
        sample_limit=sample_limit,
        deduplicate_normalized_rows=deduplicate_normalized_rows,
    )
    return {
        "match": match,
        "error": None,
        "table_similarity_score": 1.0 if match else _table_similarity_score(left_rows, right_rows),
        "left_shape": _table_shape(left_rows),
        "right_shape": _table_shape(right_rows),
        "diff": diff if not match else {},
    }


def label_table_diff(diff: dict, *, left_label: str, right_label: str) -> dict:
    """Map task-neutral left/right diff keys to task-specific labels."""
    replacements = {
        "left": left_label,
        "right": right_label,
    }
    labeled: dict = {}
    for key, value in diff.items():
        labeled_key = key
        for generic, label in replacements.items():
            labeled_key = labeled_key.replace(generic, label)
        labeled[labeled_key] = value
    return labeled


def compare_results_with_diff(
    sql_rows: list[dict[str, str]],
    sparql_rows: list[dict[str, str]],
    sample_limit: int = 5,
) -> tuple[bool, dict]:
    """Compare two result sets and return SQL/SPARQL-labeled diagnostics."""
    match, diff = _compare_table_rows_with_diff(sql_rows, sparql_rows, sample_limit=sample_limit)
    return match, label_table_diff(diff, left_label="sql", right_label="sparql")


def compare_results(
    sql_rows: list[dict[str, str]],
    sparql_rows: list[dict[str, str]],
) -> bool:
    """Return True if the two result sets are semantically equivalent.

    Comparison is order-insensitive and column-name-insensitive.
    Row identity is determined by the multiset of normalised cell values.
    """
    match, _ = compare_results_with_diff(sql_rows, sparql_rows)
    return match
