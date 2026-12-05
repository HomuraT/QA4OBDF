"""Port allocation helpers for local Ontop SPARQL endpoints."""

from __future__ import annotations

import socket


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _find_free_port(start: int = 18100, end: int = 18200) -> int:
    """Return the first free localhost TCP port in [start, end)."""
    for port in range(start, end):
        if not _port_in_use(port):
            return port
    raise RuntimeError(f"无可用端口（{start}-{end - 1} 全部占用）")
