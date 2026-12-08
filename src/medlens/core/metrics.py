"""Prometheus exposition for the API, on its own port (MEDLENS_OBSERVABILITY__API_METRICS_PORT).

The app port (8000), which the load balancer routes, serves no metrics: routing it publicly
exposes none. The metrics server listens on MEDLENS_OBSERVABILITY__METRICS_HOST: loopback by
default, 0.0.0.0 in the container images so the scraper reaches it on the container network.
Never route or publish that port publicly (scripts/check_exposure.py checks a deployment).
Workers serve theirs the same way (workers/metrics.py).

One Uvicorn process per container, so the default in-process registry is complete. Started with
``--workers 2``, the second process cannot bind the port and Uvicorn stops the server: several
processes never run with partial metrics.
"""

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from wsgiref.simple_server import WSGIServer

import structlog
from prometheus_client import start_http_server

log = structlog.stdlib.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class MetricsServer:
    server: WSGIServer
    thread: threading.Thread

    @property
    def port(self) -> int:
        return int(self.server.server_port)


async def start_metrics_server(port: int, host: str = "127.0.0.1") -> MetricsServer:
    """Serve the default registry on ``host``:``port`` (port 0: a free one) from a daemon
    thread. A port in use raises OSError, so a misconfigured API fails at startup instead of
    running unscraped."""
    server, thread = await asyncio.to_thread(start_http_server, port, host)
    return MetricsServer(server, thread)


async def stop_metrics_server(metrics: MetricsServer) -> None:
    def stop() -> None:
        metrics.server.shutdown()
        metrics.server.server_close()
        metrics.thread.join(timeout=5)

    await asyncio.to_thread(stop)


@asynccontextmanager
async def serve_metrics(port: int, host: str = "127.0.0.1") -> AsyncIterator[MetricsServer | None]:
    """The API lifespan's metrics server; ``port`` 0 serves none."""
    if not port:
        yield None
        return
    metrics = await start_metrics_server(port, host)
    log.info("api.metrics_serving", host=host, port=metrics.port)
    try:
        yield metrics
    finally:
        await stop_metrics_server(metrics)
