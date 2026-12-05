"""SPARQL HTTP client for Ontop endpoint."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import Any, Iterator

import httpx
from loguru import logger

_CLIENT_IMPL = f"httpx(trust_env=False)::{__file__}"
_SPARQL_CONNECT_TIMEOUT_S = 5.0
_SPARQL_READ_TIMEOUT_S = 420.0
_SPARQL_WRITE_TIMEOUT_S = 20.0
_SPARQL_POOL_TIMEOUT_S = 20.0


@contextmanager
def create_sparql_client() -> Iterator[httpx.Client]:
    """Create a reusable SPARQL HTTP client for one endpoint lifecycle."""
    with httpx.Client(trust_env=False) as client:
        yield client


def _normalise_bindings(bindings: list[dict]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for binding in bindings:
        row: dict[str, str] = {}
        for key, value_obj in binding.items():
            if isinstance(value_obj, dict) and "value" in value_obj:
                row[key] = str(value_obj["value"])
            else:
                row[key] = str(value_obj) if value_obj is not None else ""
        rows.append(row)
    return rows


def run_sparql(
    endpoint_url: str,
    query: str,
    max_retries: int = 3,
    read_timeout_s: float | None = None,
    client: Any | None = None,
) -> list[dict[str, str]]:
    """Execute a SPARQL SELECT query and return results as a list of dicts.

    Values are all normalised to strings for comparison.

    支持自动重试，处理 Ontop 应用层初始化延迟。

    Args:
        endpoint_url: Ontop SPARQL endpoint 完整 URL（例：http://127.0.0.1:8088/sparql）
        query: SPARQL SELECT 查询字符串
        max_retries: 最大重试次数（默认 3 次，间隔 1s/2s/4s）
        read_timeout_s: 可选 HTTP read timeout；未提供时使用模块默认值。
        client: 可选复用的 httpx.Client；未提供时保持原来的单次 httpx.post 行为。

    Returns:
        查询结果，每行为 {变量名: 值} 字典

    Raises:
        Exception: HTTP / JSON / 网络异常
    """
    logger.debug(f"执行 SPARQL 查询到: {endpoint_url}")
    logger.debug(f"查询内容 (前 200 字): {query[:200]}")
    logger.debug(f"SPARQL 客户端实现: {_CLIENT_IMPL}")

    last_error: Exception | None = None

    # 重试循环：处理 Ontop 初始化延迟
    for attempt in range(max_retries):
        try:
            logger.info(
                f"[SPARQL] 尝试 #{attempt + 1}/{max_retries} 连接到 {endpoint_url} "
                f"(httpx trust_env=False)"
            )

            post = client.post if client is not None else httpx.post
            kwargs: dict[str, Any] = {
                "content": query.encode("utf-8"),
                "headers": {
                    "Content-Type": "application/sparql-query",
                    "Accept": "application/sparql-results+json",
                },
                # Some aggregate SPARQLs on dataset_ready are semantically correct but
                # need much longer DB execution time than the old flat 30s limit.
                "timeout": httpx.Timeout(
                    connect=_SPARQL_CONNECT_TIMEOUT_S,
                    read=read_timeout_s or _SPARQL_READ_TIMEOUT_S,
                    write=_SPARQL_WRITE_TIMEOUT_S,
                    pool=_SPARQL_POOL_TIMEOUT_S,
                ),
            }
            if client is None:
                kwargs["trust_env"] = False

            resp = post(
                endpoint_url,
                **kwargs,
            )

            if resp.status_code == 400:
                raise Exception(f"SPARQL 查询语法错误: {resp.text[:500]}")
            if resp.status_code >= 500:
                raise Exception(f"Ontop 服务器错误 (HTTP {resp.status_code}): {resp.text[:500]}")
            resp.raise_for_status()

            try:
                results = resp.json()
            except json.JSONDecodeError as e:
                raise Exception(f"Ontop 响应不是有效 JSON: {resp.text[:500]}") from e

            bindings = results.get("results", {}).get("bindings")
            if bindings is None:
                logger.warning("[SPARQL] 返回格式意外，没有 results/bindings")
                rows: list[dict[str, str]] = []
            else:
                logger.info(f"[SPARQL] 返回 {len(bindings)} 行数据")
                rows = _normalise_bindings(bindings)

            logger.info(f"SPARQL 查询成功，返回 {len(rows)} 行")
            return rows

        except httpx.ConnectError as e:
            last_error = e
            logger.warning(f"[SPARQL] 查询失败（第 {attempt + 1}/{max_retries} 次）: ConnectError: {e}")
            if attempt == max_retries - 1:
                logger.error(f"[SPARQL] 所有 {max_retries} 次重试都失败了")
                raise Exception(
                    f"无法连接 Ontop endpoint ({endpoint_url})。\n"
                    f"当前客户端已禁用环境代理（trust_env=False）。\n"
                    f"可能原因：\n"
                    f"  1. Ontop endpoint 未启动或地址错误\n"
                    f"  2. Ontop 端口刚监听但服务仍未完成初始化\n"
                    f"  3. 本机防火墙或网络隔离阻止回环访问\n"
                    f"原始错误: ConnectError: {e}"
                ) from e
        except httpx.TimeoutException as e:
            last_error = e
            logger.warning(f"[SPARQL] 查询失败（第 {attempt + 1}/{max_retries} 次）: TimeoutException: {e}")
            if attempt == max_retries - 1:
                logger.error(f"[SPARQL] 所有 {max_retries} 次重试都失败了")
                raise Exception(
                    f"SPARQL 查询超时 ({endpoint_url})。\n"
                    f"Ontop 可能仍在初始化，或底层数据库查询过慢。\n"
                    f"原始错误: TimeoutException: {e}"
                ) from e
        except Exception as e:
            last_error = e
            error_type = type(e).__name__
            logger.warning(f"[SPARQL] 查询失败（第 {attempt + 1}/{max_retries} 次）: {error_type}: {str(e)[:100]}")

            # 是否是最后一次失败
            if attempt == max_retries - 1:
                logger.error(f"[SPARQL] 所有 {max_retries} 次重试都失败了")
                raise Exception(
                    f"无法查询 Ontop endpoint ({endpoint_url})。\n"
                    f"可能原因：\n"
                    f"  1. Ontop endpoint 未就绪或返回错误\n"
                    f"  2. endpoint 地址错误\n"
                    f"  3. SPARQL 查询语法错误\n"
                    f"  4. Ontop/数据库执行失败\n"
                    f"原始错误: {error_type}: {e}"
                ) from e

        wait_time = 2 ** attempt  # 指数退避：1s, 2s, 4s
        logger.info(f"[SPARQL] 等待 {wait_time}s 后重试（第 {attempt + 2}/{max_retries} 次）...")
        time.sleep(wait_time)

    # 不应该到达这里
    raise Exception(f"SPARQL 查询失败，无法获得结果: {last_error}")
