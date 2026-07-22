"""Request guard for the localhost-only web apps.

Binding to 127.0.0.1 keeps remote hosts out, but not the user's own browser:
any web page they visit may fire a cross-origin form POST at
http://127.0.0.1:8752 (form-encoded POSTs need no CORS preflight), and DNS
rebinding lets a hostile page read localhost responses through a domain that
resolves to 127.0.0.1. Two checks close both holes:

  * Every request must carry a Host header for an address we actually are.
    That defeats rebinding, whose whole trick is a foreign Host.
  * Mutating requests (POST and friends) must either carry no Origin/Referer
    (curl, the CLI) or carry one of our own. A browser always sends Origin on a
    cross-origin POST, so a drive-by "delete everything" form dies here.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

_MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _allowed_hosts(host: str, port: int) -> frozenset[str]:
    """The Host/Origin authority values we accept, e.g. {"127.0.0.1:8752", ...}.

    Only the host:port forms: per the same-origin policy, :80 and :8752 are
    DIFFERENT origins, so accepting a bare "127.0.0.1" (which a browser sends
    only when the origin's port is the http default 80) would let a page on
    loopback:80 pass the Origin check against a server on 8752. The bare host is
    admitted solely when we ourselves bind port 80, the one case a browser omits
    the port for a same-origin request.
    """
    names = {host, "127.0.0.1", "localhost", "[::1]"}
    variants = {f"{h}:{port}" for h in names}
    if port == 80:
        variants |= names
    return frozenset(variants)


def install_localhost_guard(app: FastAPI, host: str, port: int) -> None:
    allowed = _allowed_hosts(host, port)

    @app.middleware("http")
    async def localhost_guard(request: Request, call_next):
        req_host = request.headers.get("host", "")
        if req_host.lower() not in allowed:
            return PlainTextResponse(
                "unrecognised Host header", status_code=400
            )

        if request.method in _MUTATING:
            origin = request.headers.get("origin") or request.headers.get("referer")
            if origin:
                origin_host = urlsplit(origin).netloc.lower()
                if origin_host not in allowed:
                    return PlainTextResponse(
                        "cross-origin request refused", status_code=403
                    )

        return await call_next(request)
