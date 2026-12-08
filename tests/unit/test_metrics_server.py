"""The API's metrics are served on their own port, never on the app port the load balancer
routes (core/metrics.py)."""

import errno
import socket

import httpx
import pytest

from medlens.core.metrics import serve_metrics, start_metrics_server, stop_metrics_server
from medlens.main import create_app
from tests.conftest import SettingsFactory


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


async def scrape(port: int) -> httpx.Response:
    async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
        return await client.get(f"http://127.0.0.1:{port}/metrics")


async def test_the_app_port_serves_no_metrics(client: httpx.AsyncClient) -> None:
    response = await client.get("/metrics")

    assert response.status_code == 404
    assert "medlens_" not in response.text


async def test_metrics_are_served_on_their_own_port_while_the_api_runs(
    settings_factory: SettingsFactory,
) -> None:
    port = free_port()
    app = create_app(settings_factory(observability={"api_metrics_port": port}))

    async with app.router.lifespan_context(app):
        response = await scrape(port)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "medlens_auth_revocation_checks_skipped_total" in response.text
    assert "http_requests_total" in response.text
    with pytest.raises(httpx.ConnectError):  # stopped with the API
        await scrape(port)


async def test_metrics_listen_on_loopback_unless_configured(
    settings_factory: SettingsFactory,
) -> None:
    # Outside a container nothing else should reach the port; the images set 0.0.0.0.
    assert str(settings_factory().observability.metrics_host) == "127.0.0.1"
    metrics = await start_metrics_server(0)
    try:
        assert metrics.server.server_address[0] == "127.0.0.1"
    finally:
        await stop_metrics_server(metrics)


@pytest.mark.skipif(not ipv6_loopback(), reason="needs IPv6 loopback")
async def test_the_configured_interface_is_used(settings_factory: SettingsFactory) -> None:
    port = free_port()
    settings = settings_factory(observability={"api_metrics_port": port, "metrics_host": "::1"})
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
            response = await client.get(f"http://[::1]:{port}/metrics")
        with pytest.raises(httpx.ConnectError):  # not on IPv4 loopback
            await scrape(port)

    assert response.status_code == 200


async def test_port_zero_serves_no_metrics() -> None:
    async with serve_metrics(0) as metrics:
        assert metrics is None


async def test_a_metrics_port_in_use_stops_the_api_from_starting(
    settings_factory: SettingsFactory,
) -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))  # where the metrics server listens by default
        busy.listen()
        port = int(busy.getsockname()[1])
        app = create_app(settings_factory(observability={"api_metrics_port": port}))

        with pytest.raises(OSError, match="in use") as error:
            async with app.router.lifespan_context(app):
                pass

    assert error.value.errno == errno.EADDRINUSE
