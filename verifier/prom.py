"""Run PromQL against the sample data through real Prometheus servers.

One isolated Prometheus per schema:

    data/generated/<schema>.om  --promtool backfill-->  .prom-data/<schema>/  --> prometheus :port

TSDBs are rebuilt only when the source file's SHA256 changes. Servers bind to
127.0.0.1 on a free port and have no scrape targets, so the backfilled blocks
are the only data they serve.

    with PromPool() as pool:
        result = pool.query("checkout_api", "sum(rate(http_requests_total[5m]))", at=1767580000)
"""

from __future__ import annotations

import hashlib
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from verifier.datagen import OUT_DIR as GENERATED_DIR

ROOT = Path(__file__).resolve().parents[1]
PROM_DIR = ROOT / ".tools" / "prometheus"
TSDB_ROOT = ROOT / ".prom-data"

# The sample data is dated in the past; without a long retention Prometheus
# would delete it on startup.
RETENTION = "100y"
QUERY_TIMEOUT = "10s"
STARTUP_TIMEOUT = 30.0
HTTP_TIMEOUT = 15.0

CONFIG = """\
global:
  scrape_interval: 15s
scrape_configs: []
"""


class PromQLError(Exception):
    """Prometheus rejected a query. `kind` is 'parse' or 'exec'."""

    def __init__(self, kind: str, error_type: str, message: str):
        super().__init__(f"{kind} ({error_type}): {message}")
        self.kind = kind
        self.error_type = error_type
        self.message = message


@dataclass
class QueryResult:
    """Decoded `data` of a Prometheus query response."""

    result_type: str  # vector, matrix, scalar or string
    result: list | tuple  # list of series for vector/matrix, (ts, value) for scalar/string
    warnings: list[str]
    infos: list[str]  # Prometheus 3 annotations, e.g. "metric might not be a counter"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tsdb(schema: str, source_dir: Path = GENERATED_DIR, tsdb_root: Path = TSDB_ROOT) -> Path:
    """Backfill <schema>.om into a TSDB directory, reusing it if the source is unchanged."""
    source = source_dir / f"{schema}.om"
    if not source.exists():
        raise FileNotFoundError(f"{source} missing; run `make data` first")
    tsdb = tsdb_root / schema
    marker = tsdb / ".source-sha256"
    digest = _sha256(source)
    if marker.exists() and marker.read_text() == digest:
        return tsdb

    if tsdb.exists():
        shutil.rmtree(tsdb)
    tsdb.mkdir(parents=True)
    proc = subprocess.run(
        [str(PROM_DIR / "promtool"), "tsdb", "create-blocks-from", "openmetrics", str(source), str(tsdb)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"promtool backfill failed for {schema}:\n{proc.stderr[-2000:]}")
    marker.write_text(digest)
    return tsdb


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PromServer:
    """A Prometheus process serving one schema's TSDB."""

    def __init__(self, schema: str, tsdb: Path):
        self.schema = schema
        self.tsdb = tsdb
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.session = requests.Session()
        self._proc: subprocess.Popen | None = None
        self._log = None

    def start(self) -> "PromServer":
        config = self.tsdb / "prometheus.yml"
        config.write_text(CONFIG)
        self._log = (self.tsdb / "prometheus.log").open("w")
        self._proc = subprocess.Popen(
            [
                str(PROM_DIR / "prometheus"),
                f"--config.file={config}",
                f"--storage.tsdb.path={self.tsdb}",
                f"--storage.tsdb.retention.time={RETENTION}",
                f"--web.listen-address=127.0.0.1:{self.port}",
                f"--query.timeout={QUERY_TIMEOUT}",
                "--log.level=warn",
            ],
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"prometheus for {self.schema} exited; see {self.tsdb / 'prometheus.log'}")
            try:
                if self.session.get(f"{self.url}/-/ready", timeout=1).status_code == 200:
                    return self
            except requests.ConnectionError:
                pass
            time.sleep(0.1)
        self.stop()
        raise RuntimeError(f"prometheus for {self.schema} not ready after {STARTUP_TIMEOUT}s")

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._log:
            self._log.close()
        self._proc = None
        self.session.close()

    def _call(self, endpoint: str, params: dict) -> QueryResult:
        resp = self.session.post(f"{self.url}/api/v1/{endpoint}", data=params, timeout=HTTP_TIMEOUT)
        body = resp.json()
        if body.get("status") != "success":
            error_type = body.get("errorType", "unknown")
            kind = "parse" if error_type == "bad_data" else "exec"
            raise PromQLError(kind, error_type, body.get("error", ""))
        data = body["data"]
        return QueryResult(data["resultType"], data["result"], body.get("warnings", []), body.get("infos", []))

    def query(self, expr: str, at: float) -> QueryResult:
        """Instant query evaluated at Unix time `at`."""
        return self._call("query", {"query": expr, "time": at})

    def query_range(self, expr: str, start: float, end: float, step: float) -> QueryResult:
        return self._call("query_range", {"query": expr, "start": start, "end": end, "step": step})

    def __enter__(self) -> "PromServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


class PromPool:
    """Starts one server per schema on first use and stops them all on exit."""

    def __init__(self, source_dir: Path = GENERATED_DIR, tsdb_root: Path = TSDB_ROOT):
        self.source_dir = source_dir
        self.tsdb_root = tsdb_root
        self._servers: dict[str, PromServer] = {}

    def server(self, schema: str) -> PromServer:
        if schema not in self._servers:
            tsdb = build_tsdb(schema, self.source_dir, self.tsdb_root)
            self._servers[schema] = PromServer(schema, tsdb).start()
        return self._servers[schema]

    def query(self, schema: str, expr: str, at: float) -> QueryResult:
        return self.server(schema).query(expr, at)

    def query_range(self, schema: str, expr: str, start: float, end: float, step: float) -> QueryResult:
        return self.server(schema).query_range(expr, start, end, step)

    def close(self) -> None:
        for server in self._servers.values():
            server.stop()
        self._servers.clear()

    def __enter__(self) -> "PromPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
