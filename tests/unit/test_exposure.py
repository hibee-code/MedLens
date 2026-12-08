"""What the repository can check about exposure: compose publishes ports on loopback only, and
scripts/check_exposure.py (run from outside a deployment) tells open from closed. Firewalls,
security groups and Kubernetes Services live outside the repository: run the script against
each deployment."""

import importlib.util
import socket
from pathlib import Path
from types import ModuleType

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_exposure", ROOT / "scripts" / "check_exposure.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exposure = load_script()


def published_ports() -> list[tuple[str, str]]:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    return [
        (name, str(mapping))
        for name, service in compose["services"].items()
        for mapping in service.get("ports", [])
    ]


def test_compose_publishes_ports_on_loopback_only() -> None:
    ports = published_ports()

    assert ports  # the API at least
    for service, mapping in ports:
        assert mapping.startswith("127.0.0.1:"), f"{service} publishes {mapping} beyond loopback"


def test_compose_publishes_no_worker_metrics_port() -> None:
    assert not any(":9100" in mapping for _, mapping in published_ports())


def client(status: int, text: str) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, text=text)))


def test_metrics_route_passes_only_on_a_plain_404() -> None:
    url = "https://api.example.org"

    assert exposure.check_metrics_route(client(404, "not found"), url).outcome == "PASS"
    assert exposure.check_metrics_route(client(200, "# HELP x\n"), url).outcome == "FAIL"
    assert exposure.check_metrics_route(client(404, "# TYPE x counter"), url).outcome == "FAIL"


def test_public_readiness_is_a_warning() -> None:
    url = "https://api.example.org"

    report = '{"status": "ready", "checks": {}}'
    assert exposure.check_readiness_route(client(200, report), url).outcome == "WARN"
    assert exposure.check_readiness_route(client(404, "not found"), url).outcome == "PASS"


def test_an_open_port_fails_and_a_closed_one_passes() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        open_port = int(listener.getsockname()[1])
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            closed_port = int(probe.getsockname()[1])  # bound, never listening: refused

            opened = exposure.check_port("127.0.0.1", open_port, 1.0)
            closed = exposure.check_port("127.0.0.1", closed_port, 1.0)

    assert [check.outcome for check in opened] == ["FAIL"]
    assert [check.outcome for check in closed] == ["PASS"]


def test_exit_status_reflects_failures() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = int(listener.getsockname()[1])

        status = exposure.main(
            ["--public-url", "http://127.0.0.1:9", "--ports", str(port), "--timeout", "0.5"]
        )

    assert status == 1  # the open port (and the unanswered public URL) fail
