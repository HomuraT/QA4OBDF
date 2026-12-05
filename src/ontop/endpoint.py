"""Ontop SPARQL endpoint subprocess manager."""

from __future__ import annotations

import os
import re
import signal
import shutil
import socket
import subprocess
import time
from pathlib import Path
from types import TracebackType

import httpx
from loguru import logger

from configs.vkg_import import ONTOP_CLI as _DEFAULT_ONTOP_CLI
from src.ontop.runner import _resolve_ontop_cli


def _port_in_use(port: int) -> bool:
    """Return True if something is already listening on localhost:port (IPv4 or IPv6)."""
    for family, addr in [(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")]:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            if s.connect_ex((addr, port)) == 0:
                return True
    return False


def _read_properties(properties_path: Path) -> dict[str, str]:
    props: dict[str, str] = {}
    if not properties_path.exists():
        return props
    for line in properties_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        props[key.strip()] = value.strip()
    return props


def _write_properties_with_rewrites(properties_path: Path, rewrites: dict[str, str]) -> str:
    lines: list[str] = []
    for line in properties_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            lines.append(line)
            continue
        key, _, _value = line.partition("=")
        prop_key = key.strip()
        if prop_key in rewrites:
            lines.append(f"{prop_key} = {rewrites[prop_key]}")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def _existing_path_replacing_mount(path: Path) -> Path | None:
    return None


def _resolve_existing_path(raw_path: str, *, base_dir: Path, fallbacks: list[Path]) -> Path | None:
    path = Path(raw_path)
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(base_dir / path)
    if path.name:
        candidates.extend(candidate / path.name for candidate in fallbacks)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
        mounted = _existing_path_replacing_mount(candidate)
        if mounted is not None:
            return mounted
    return None


def _parse_duckdb_jdbc_url(raw_url: str) -> tuple[str, str] | None:
    prefix = "jdbc:duckdb:"
    if not raw_url.startswith(prefix):
        return None
    body = raw_url[len(prefix) :]
    path_part, separator, suffix = body.partition(";")
    return path_part, f"{separator}{suffix}" if separator else ""


def _resolve_duckdb_path(raw_url: str, *, vkg_dir: Path) -> Path | None:
    parsed = _parse_duckdb_jdbc_url(raw_url)
    if parsed is None:
        return None
    raw_path, _suffix = parsed
    fallback_dirs = [vkg_dir / "data", vkg_dir]
    resolved = _resolve_existing_path(raw_path, base_dir=vkg_dir, fallbacks=fallback_dirs)
    if resolved is not None:
        return resolved

    data_dir = vkg_dir / "data"
    if data_dir.exists():
        basename = Path(raw_path).name
        if basename:
            basename_match = data_dir / basename
            if basename_match.exists():
                return basename_match.resolve()
        duckdb_files = sorted(data_dir.glob("*.duckdb"))
        if len(duckdb_files) == 1:
            return duckdb_files[0].resolve()
    return None


def _rewrite_duckdb_jdbc_url(raw_url: str, *, vkg_dir: Path) -> str:
    parsed = _parse_duckdb_jdbc_url(raw_url)
    if parsed is None:
        return raw_url
    _raw_path, suffix = parsed
    duckdb_path = _resolve_duckdb_path(raw_url, vkg_dir=vkg_dir)
    if duckdb_path is None:
        return raw_url
    # Optionally cap DuckDB per-connection memory so a runaway agent-generated
    # query errors out (becomes execution_error) instead of OOM-killing the box.
    # Inert unless ONTOP_DUCKDB_MEMORY_LIMIT is set (e.g. "8GB").
    mem_limit = os.environ.get("ONTOP_DUCKDB_MEMORY_LIMIT", "").strip()
    if mem_limit and "memory_limit" not in suffix:
        suffix = f"{suffix};memory_limit={mem_limit}"
    threads = os.environ.get("ONTOP_DUCKDB_THREADS", "").strip()
    if threads and "threads" not in suffix:
        suffix = f"{suffix};threads={threads}"
    temp_dir = os.environ.get("ONTOP_DUCKDB_TEMP_DIR", "").strip()
    if temp_dir and "temp_directory" not in suffix:
        suffix = f"{suffix};temp_directory={temp_dir}"
    return f"jdbc:duckdb:{duckdb_path}{suffix}"


def _resolve_jdbc_jars(raw_jars: str, *, base_dir: Path) -> list[Path]:
    jars: list[Path] = []
    for item in raw_jars.split(","):
        item = item.strip()
        if not item:
            continue
        jar_path = Path(item)
        if not jar_path.is_absolute():
            jar_path = base_dir / jar_path
        jars.append(jar_path.resolve())
    return jars


def _resolve_jdbc_jar_paths(raw_jars: str, *, vkg_dir: Path, ontop_cli: str | Path | None = None) -> list[Path]:
    fallback_dirs = [
        vkg_dir.parent.parent / "jdbc",
        vkg_dir / "jdbc",
        vkg_dir,
    ]
    if ontop_cli is not None:
        fallback_dirs.insert(0, Path(ontop_cli).resolve().parent / "jdbc")

    paths: list[Path] = []
    for item in raw_jars.split(","):
        item = item.strip()
        if not item:
            continue
        resolved = _resolve_existing_path(item, base_dir=vkg_dir, fallbacks=fallback_dirs)
        paths.append(resolved if resolved is not None else Path(item))
    return paths


def _prepare_runtime_properties(
    vkg_dir: str | Path,
    *,
    runtime_dir: Path,
    ontop_cli: str | Path | None = None,
) -> Path:
    vkg_path = Path(vkg_dir)
    properties_path = vkg_path / "vkg.properties"
    props = _read_properties(properties_path)
    rewrites: dict[str, str] = {}
    if "jdbc.url" in props:
        rewritten_url = _rewrite_duckdb_jdbc_url(props["jdbc.url"], vkg_dir=vkg_path)
        if rewritten_url != props["jdbc.url"]:
            rewrites["jdbc.url"] = rewritten_url
    if "jdbc.jars" in props:
        jar_paths = _resolve_jdbc_jar_paths(props["jdbc.jars"], vkg_dir=vkg_path, ontop_cli=ontop_cli)
        rewritten_jars = ",".join(str(path.resolve()) if path.exists() else str(path) for path in jar_paths)
        if rewritten_jars != props["jdbc.jars"]:
            rewrites["jdbc.jars"] = rewritten_jars
    if not rewrites:
        return properties_path.resolve()

    runtime_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = runtime_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', vkg_path.name)}.vkg.properties"
    prepared_path.write_text(_write_properties_with_rewrites(properties_path, rewrites), encoding="utf-8")
    return prepared_path.resolve()


def _ensure_ontop_jdbc_jars(vkg_dir: str | Path, ontop_cli: str | Path) -> list[Path]:
    """Make JDBC jars declared by the VKG properties visible to Ontop's launcher.

    The Ontop shell script used by this project puts only ``$ONTOP_HOME/jdbc/*``
    on the Java classpath. Dataset-ready DuckDB VKGs declare their driver jar
    in ``vkg.properties`` relative to the VKG directory, so expose those jars in
    the launcher JDBC directory before starting the endpoint.
    """
    vkg_path = Path(vkg_dir)
    properties = _read_properties(vkg_path / "vkg.properties")
    jdbc_jars = _resolve_jdbc_jars(properties.get("jdbc.jars", ""), base_dir=vkg_path)
    if not jdbc_jars:
        return []

    ontop_jdbc_dir = Path(ontop_cli).resolve().parent / "jdbc"
    ontop_jdbc_dir.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    for source in jdbc_jars:
        if not source.exists():
            fallback_source = ontop_jdbc_dir / source.name
            if fallback_source.exists():
                source = fallback_source
            else:
                raise FileNotFoundError(f"JDBC jar declared in vkg.properties does not exist: {source}")
        target = ontop_jdbc_dir / source.name
        if target.exists():
            installed.append(target)
            continue
        try:
            target.symlink_to(source)
        except OSError:
            shutil.copy2(source, target)
        installed.append(target)
        logger.info("Installed Ontop JDBC jar: {} -> {}", target, source)
    return installed


class OntopEndpoint:
    """Context manager that starts and stops an Ontop SPARQL endpoint subprocess.

    If the target port is already in use when entering, the existing process is
    reused and will NOT be terminated on exit.
    """

    def __init__(
        self,
        vkg_dir: str | Path,
        port: int = 8088,
        ontop_cli: str | None = None,
        log_path: str | Path | None = None,
        force: bool = False,
        startup_timeout: int = 120,
    ) -> None:
        self.vkg_dir = Path(vkg_dir)
        self.port = port
        self._ontop_cli = _resolve_ontop_cli(ontop_cli or _DEFAULT_ONTOP_CLI)
        self._log_path: Path | None = Path(log_path) if log_path else None
        self._process: subprocess.Popen | None = None
        self._external = False  # True = we reused an existing endpoint
        self._force = force  # True = 不复用旧 endpoint，强制杀掉并启动新的
        self._startup_timeout = startup_timeout

    @property
    def sparql_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/sparql"

    @property
    def health_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/actuator/health"

    def __enter__(self) -> "OntopEndpoint":
        # 如果端口已被占用
        if _port_in_use(self.port):
            if self._force:
                # force 模式：杀掉旧进程，启动新 endpoint
                logger.info("端口 {} 已被占用，force 模式下强制清理", self.port)
                self._force_kill_port()
            else:
                # 默认：复用现有 endpoint
                logger.info(f"端口 {self.port} 已有进程监听，复用现有 Ontop endpoint: {self.sparql_url}")
                self._external = True
                return self

        ontology = (self.vkg_dir / "vkg.ttl").resolve()
        mapping = (self.vkg_dir / "vkg.obda").resolve()
        runtime_dir = (self._log_path.parent / "runtime_properties") if self._log_path else self.vkg_dir
        properties = _prepare_runtime_properties(
            self.vkg_dir,
            runtime_dir=runtime_dir,
            ontop_cli=self._ontop_cli,
        )

        for f in (ontology, mapping, properties):
            if not f.exists():
                raise FileNotFoundError(f"Ontop 所需文件不存在: {f}")
        _ensure_ontop_jdbc_jars(properties.parent if properties.parent == self.vkg_dir else self.vkg_dir, self._ontop_cli)

        log_path = self._log_path if self._log_path else self.vkg_dir / "ontop_endpoint.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self._ontop_cli, "endpoint",
            "--ontology", str(ontology),
            "--mapping", str(mapping),
            "--properties", str(properties),
            "--port", str(self.port),
            "--lazy",  # 懒加载模式，加快启动，将元数据提取推迟到第一个查询
            "--cors-allowed-origins=*",  # 允许跨域请求
        ]
        logger.info(f"启动 Ontop endpoint: {' '.join(cmd)}")
        logger.info(f"Ontop 日志输出到: {log_path}")
        self._actual_log_path = log_path
        log_file = log_path.open("w", encoding="utf-8")
        self._process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=self.vkg_dir,
            start_new_session=True,  # 创建新进程组，确保能整组杀死（含 Java 子进程）
        )
        try:
            self._wait_until_ready(timeout=self._startup_timeout)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _force_kill_port(self) -> None:
        """强制杀掉占用端口的所有进程，确保端口可用。"""
        max_attempts = 3
        for attempt in range(max_attempts):
            # fuser -k 是最可靠的方式
            result = subprocess.run(
                ["fuser", "-k", f"{self.port}/tcp"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                logger.info("fuser -k 已发送信号到端口 {} 的进程 (attempt {})", self.port, attempt + 1)

            # 等待端口释放
            for _ in range(20):  # 最多等 10s
                time.sleep(0.5)
                if not _port_in_use(self.port):
                    logger.info("端口 {} 已释放", self.port)
                    return

        raise RuntimeError(
            f"无法释放端口 {self.port}：经过 {max_attempts} 次尝试后仍被占用。"
            f"请手动检查并杀死占用该端口的进程。"
        )

    def _log_reports_ready(self) -> bool:
        log_path = getattr(self, "_actual_log_path", self.vkg_dir / "ontop_endpoint.log")
        if not log_path.exists():
            return False
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        return (
            "ready for query answering" in text.lower()
            or "virtual repository initialized successfully" in text.lower()
        )

    def _wait_until_ready(self, timeout: int = 120, interval: float = 2.0) -> None:
        """等待 Ontop endpoint 就绪。

        只有当真实 SPARQL HTTP 探针成功后才视为 ready。

        Args:
            timeout: 超时秒数，默认 60s
            interval: 探测间隔秒数，默认 3s

        Raises:
            RuntimeError: 进程意外退出
            TimeoutError: 超时未就绪
        """
        deadline = time.time() + timeout
        attempt = 0
        tcp_ready = False
        last_http_error: str | None = None

        while time.time() < deadline:
            attempt += 1
            rc = self._process.poll() if self._process else None
            if rc is not None:
                log_path = getattr(self, "_actual_log_path", self.vkg_dir / "ontop_endpoint.log")
                raise RuntimeError(
                    f"Ontop endpoint 进程意外退出，退出码: {rc}，日志: {log_path}"
                )

            # 第一步：TCP 连接检测
            if not tcp_ready:
                for family, addr in [(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")]:
                    with socket.socket(family, socket.SOCK_STREAM) as s:
                        s.settimeout(1.0)
                        if s.connect_ex((addr, self.port)) == 0:
                            tcp_ready = True
                            logger.info(f"TCP 端口 {self.port} 已开放（第 {attempt} 次探测）")
                            break
                if not tcp_ready:
                    logger.debug(f"TCP 连接失败，等待重试... ({attempt * interval:.0f}s / {timeout}s)")
                    time.sleep(interval)
                    continue

            try:
                health_resp = httpx.get(
                    self.health_url,
                    timeout=httpx.Timeout(connect=2.0, read=5.0, write=5.0, pool=5.0),
                    trust_env=False,
                )
                if health_resp.status_code == 200 and '"status":"UP"' in health_resp.text.replace(" ", ""):
                    logger.debug("Ontop health probe 已返回 UP: {}", self.health_url)
            except Exception:
                pass

            try:
                # Use a constant query for readiness. ASK { ?s ?p ?o } scans the
                # whole virtual graph and can trigger heavy mappings before any
                # real sample query is evaluated.
                ping_query = "SELECT (1 AS ?ready) WHERE { } LIMIT 1"
                resp = httpx.post(
                    self.sparql_url,
                    content=ping_query.encode(),
                    headers={
                        "Content-Type": "application/sparql-query",
                        "Accept": "application/sparql-results+json",
                    },
                    timeout=httpx.Timeout(connect=2.0, read=20.0, write=10.0, pool=10.0),
                    trust_env=False,
                )
                if resp.status_code == 200:
                    logger.info("Ontop endpoint 已就绪（HTTP SPARQL 探针成功）: {}", self.sparql_url)
                    return
                last_http_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                logger.debug(
                    "HTTP SPARQL 探针尚未成功（{}），继续等待... ({}s / {}s)",
                    last_http_error,
                    int(attempt * interval),
                    timeout,
                )
            except Exception as e:
                last_http_error = f"{type(e).__name__}: {e}"
                if self._log_reports_ready():
                    logger.debug(
                        "Ontop 日志已报告 query engine ready，但 HTTP SPARQL 探针仍未成功，继续等待: {}",
                        self.sparql_url,
                    )
                logger.debug(
                    "HTTP SPARQL 探针失败（{}），继续等待... ({}s / {}s)",
                    last_http_error,
                    int(attempt * interval),
                    timeout,
                )
            time.sleep(interval)

        log_path = getattr(self, "_actual_log_path", self.vkg_dir / "ontop_endpoint.log")
        readiness_hint = (
            "TCP 端口已开放，但 Ontop 尚未完成 SPARQL 初始化。"
            if tcp_ready
            else "TCP 端口始终未开放。"
        )
        detail = f"\n最近一次 HTTP 探针结果: {last_http_error}" if last_http_error else ""
        raise TimeoutError(
            f"Ontop endpoint 在 {timeout}s 内未就绪。\n"
            f"{readiness_hint}{detail}\n"
            f"请检查日志文件: {log_path}\n"
            f"常见原因：\n"
            f"  1. 数据库连接失败（检查 vkg.properties 中的 JDBC_URL）\n"
            f"  2. MySQL 服务未启动\n"
            f"  3. OBDA/OWL 文件格式错误\n"
            f"  4. 端口 {self.port} 被其他进程占用"
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._external:
            logger.info("复用的外部 Ontop endpoint，不关闭进程")
            return
        if self._process is not None:
            logger.info("关闭 Ontop endpoint 进程组（含 Java 子进程）")
            try:
                pgid = os.getpgid(self._process.pid)
                os.killpg(pgid, signal.SIGTERM)
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._process.wait()
            except ProcessLookupError:
                pass  # 进程已退出
            self._process = None
