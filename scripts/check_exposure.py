"""Check a deployment from OUTSIDE its network: nothing internal is reachable from the internet.

    python scripts/check_exposure.py --public-url https://api.example.org
    python scripts/check_exposure.py --public-url https://api.example.org --host 203.0.113.7

Run it from a machine outside the deployment (a laptop on another network, a CI runner), never
from inside: inside the container network the metrics ports are meant to answer. Run it after
every change to firewalls, security groups, load balancers, Docker port mappings or Kubernetes
Services, and before approving a deployment.

Checks (decision log "API metrics on their own port; route authentication checked"):
  FAIL  GET <public-url>/metrics answers anything but 404, or answers Prometheus text.
  FAIL  a metrics port (--ports, default 9100 and 9101) accepts a TCP connection on any address
        --host resolves to (IPv4 and IPv6; default: the public URL's host). Refused, timed out
        and unreachable all pass.
  WARN  GET <public-url>/health/ready answers 200 or 503: the probe reports which dependency is
        down. Orchestrators reach it directly; the public route does not need it.

Exit status 0 when nothing failed (warnings allowed), 1 otherwise.
"""

import argparse
import socket
import sys
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

import httpx

Outcome = Literal["PASS", "FAIL", "WARN"]
METRICS_PORTS = (9100, 9101)


@dataclass(frozen=True)
class Check:
    outcome: Outcome
    name: str
    detail: str


def check_metrics_route(client: httpx.Client, public_url: str) -> Check:
    url = f"{public_url.rstrip('/')}/metrics"
    try:
        response = client.get(url)
    except httpx.HTTPError as exc:
        return Check("FAIL", url, f"no answer ({type(exc).__name__}); check the URL")
    prometheus = "# HELP" in response.text or "# TYPE" in response.text
    if response.status_code == 404 and not prometheus:
        return Check("PASS", url, "404")
    return Check("FAIL", url, f"{response.status_code}{', Prometheus text' if prometheus else ''}")


def check_readiness_route(client: httpx.Client, public_url: str) -> Check:
    url = f"{public_url.rstrip('/')}/health/ready"
    try:
        response = client.get(url)
    except httpx.HTTPError as exc:
        return Check("PASS", url, f"not reachable ({type(exc).__name__})")
    if response.status_code in (200, 503) and "checks" in response.text:
        return Check("WARN", url, f"{response.status_code}: dependency status is public")
    return Check("PASS", url, str(response.status_code))


def check_port(host: str, port: int, timeout: float) -> list[Check]:
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    except socket.gaierror as exc:
        return [Check("FAIL", f"{host}:{port}", f"cannot resolve the host ({exc})")]
    checks = []
    for address in sorted(addresses):
        target = f"[{address}]:{port}" if ":" in address else f"{address}:{port}"
        try:
            with socket.create_connection((address, port), timeout=timeout):
                checks.append(Check("FAIL", target, "open: the metrics port is reachable"))
        except OSError as exc:  # refused, timed out, unreachable
            checks.append(Check("PASS", target, f"closed ({type(exc).__name__})"))
    return checks


def run(public_url: str, host: str | None, ports: tuple[int, ...], timeout: float) -> list[Check]:
    host = host or urlsplit(public_url).hostname
    if not host:
        return [Check("FAIL", public_url, "no host in the URL")]
    with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False) as client:
        checks = [
            check_metrics_route(client, public_url),
            check_readiness_route(client, public_url),
        ]
    for port in ports:
        checks += check_port(host, port, timeout)
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--public-url", required=True, help="the API's public base URL")
    parser.add_argument("--host", help="host or address to probe (default: the URL's host)")
    parser.add_argument(
        "--ports",
        default=",".join(str(port) for port in METRICS_PORTS),
        help="comma-separated ports that must not be reachable",
    )
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args(argv)
    ports = tuple(int(port) for port in args.ports.split(",") if port.strip())
    checks = run(args.public_url, args.host, ports, args.timeout)
    for check in checks:
        sys.stdout.write(f"{check.outcome:4}  {check.name}  {check.detail}\n")
    failed = sum(check.outcome == "FAIL" for check in checks)
    sys.stdout.write(f"\n{'FAILED' if failed else 'OK'}: {failed} failed, {len(checks)} checked\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
