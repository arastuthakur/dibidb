"""HTTP request limits and access checks for the DiBiDB server."""

from __future__ import annotations

from ipaddress import ip_address
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 8 * 1024 * 1024


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def is_local_request(request: Request) -> bool:
    if request.client is None or not is_loopback(request.client.host):
        return False
    host = request.headers.get("host", "")
    try:
        address = urlsplit(f"//{host}")
        if address.netloc != host or address.username is not None or not is_loopback(address.hostname or ""):
            return False
        origin = request.headers.get("origin")
        return origin is None or origin == f"{request.url.scheme}://{host}"
    except ValueError:
        return False


class BodyLimit:
    """Read the body up to the configured limit before dispatching the request."""

    def __init__(self, app: ASGIApp, maximum: int = MAX_BODY_BYTES):
        self.app = app
        self.maximum = maximum

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        length = Headers(scope=scope).get("content-length")
        if length is not None:
            if not length.isascii() or not length.isdecimal():
                await JSONResponse({"detail": "Invalid Content-Length"}, 400)(scope, receive, send)
                return
            if len(length) > 16 or int(length) > self.maximum:
                await self._reject(scope, receive, send)
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.maximum:
                await self._reject(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        delivered = False

        async def read_buffer() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, read_buffer, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        await JSONResponse({"detail": "Request body too large"}, 413)(scope, receive, send)
