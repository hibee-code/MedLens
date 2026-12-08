"""Prometheus metrics for Celery workers.

Prefork children each count in their own memory, so in the worker image
PROMETHEUS_MULTIPROC_DIR points prometheus_client at a shared directory: children write their
samples there, and the main process serves the sum on
MEDLENS_OBSERVABILITY__WORKER_METRICS_PORT (0: off). Without the variable (development,
``--pool=solo``) the process's own registry is served. The directory must exist, empty, before
anything imports prometheus_client: the worker image's command recreates it.
"""

import os
from typing import Any

import structlog
from prometheus_client import REGISTRY, CollectorRegistry, multiprocess, start_http_server

from medlens.core.config import get_settings

log = structlog.stdlib.get_logger(__name__)
MULTIPROC_ENV = "PROMETHEUS_MULTIPROC_DIR"


def registry() -> CollectorRegistry:
    directory = os.environ.get(MULTIPROC_ENV)
    if not directory:
        return REGISTRY
    collected = CollectorRegistry()
    multiprocess.MultiProcessCollector(collected, path=directory)  # type: ignore[no-untyped-call]
    return collected


def start_metrics_server(**_: Any) -> None:
    """``worker_init`` (main process, before the pool forks)."""
    observability = get_settings().observability
    port = observability.worker_metrics_port
    if not port:
        return
    host = str(observability.metrics_host)
    start_http_server(port, host, registry=registry())
    log.info("worker.metrics_serving", host=host, port=port)


def mark_process_dead(**_: Any) -> None:
    """``worker_process_shutdown``: a dead child's live gauges stop counting."""
    if os.environ.get(MULTIPROC_ENV):
        multiprocess.mark_process_dead(os.getpid())  # type: ignore[no-untyped-call]
