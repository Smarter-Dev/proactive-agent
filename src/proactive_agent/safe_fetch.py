"""Fetching a URL somebody else chose.

Only http and https to public addresses, checked on the connection itself so
the address that was checked is the one connected to; redirects are followed
here, one hop at a time, so every hop is checked; and a body is read no
further than its cap, counted after decompression.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urljoin
from weakref import WeakKeyDictionary

import httpcore
import httpx

MAX_REDIRECTS = 5
# For one fetch with all its hops: a slow drip beats any per-read timeout.
FETCH_SECONDS = 60
_REDIRECTS = {301, 302, 303, 307, 308}
# IPv6 ranges that carry an IPv4 address a gateway would unwrap.
_NAT64 = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)
# Deprecated site-local addresses, which ipaddress still calls global.
_SITE_LOCAL = ipaddress.ip_network("fec0::/10")

# Sees each URL before it is requested; returns the one to request, or raises
# FetchRefused.
Gate = Callable[[str], Awaitable[str]]


class FetchRefused(Exception):
    """A fetch that must not happen, or must not go on."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Fetched:
    """``url`` is where the redirects ended."""

    url: str
    status: int
    content_type: str
    data: bytes


def is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour or ip.teredo or ip in _SITE_LOCAL:
            return False
        elif any(ip in net for net in _NAT64):
            return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def resolve(host: str, port: int) -> list[str]:
    found = await asyncio.get_running_loop().getaddrinfo(
        host, port, type=socket.SOCK_STREAM
    )
    return [info[4][0] for info in found]


class PublicOnlyBackend(httpcore.AsyncNetworkBackend):
    """Resolves and checks a host at connect time and connects to the checked
    address, so a second DNS answer is never consulted. TLS still verifies the
    host's name."""

    def __init__(self) -> None:
        self._inner = httpcore.AnyIOBackend()

    async def connect_tcp(
        self, host, port, timeout=None, local_address=None, socket_options=None
    ):
        try:
            addresses = await resolve(host, port)
        except OSError as error:
            raise httpcore.ConnectError("the host did not resolve") from error
        if not addresses or not all(map(is_public_address, addresses)):
            raise FetchRefused(
                "blocked_address",
                "That address is not a public one, so it can't be opened.",
            )
        failure: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as error:
                failure = error
        raise failure

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise FetchRefused("blocked_address", "That is not a public address.")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _PublicOnlyTransport(httpx.AsyncHTTPTransport):
    def __init__(self) -> None:
        super().__init__(trust_env=False)
        # httpx takes no network backend, so its pool is replaced.
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False),
            network_backend=PublicOnlyBackend(),
        )


def _checked_url(url: str) -> str:
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError) as error:
        raise FetchRefused("unsupported_url", "That is not a usable link.") from error
    if parsed.scheme not in ("http", "https") or not parsed.host or parsed.userinfo:
        raise FetchRefused(
            "unsupported_url",
            "Only http and https links without a login can be opened.",
        )
    return url


def _too_large(max_bytes: int) -> FetchRefused:
    return FetchRefused("too_large", f"It is over the {max_bytes:,} byte limit.")


async def read_body(response: httpx.Response, max_bytes: int) -> bytes:
    """The decompressed body, abandoned as soon as it passes ``max_bytes``.

    Decompressed here: httpx expands each network chunk without a bound, so a
    small compressed one could fill memory before any count.
    """
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("", "identity", "gzip", "x-gzip", "deflate"):
        raise FetchRefused("unreadable", "The server's compression is not supported.")
    inflater = None
    # 32 + MAX_WBITS takes a gzip or a zlib header.
    wbits = 32 + zlib.MAX_WBITS
    if encoding not in ("", "identity"):
        inflater = zlib.decompressobj(wbits)
    body = bytearray()
    received = 0
    async for chunk in response.aiter_raw():
        received += len(chunk)
        if received > max_bytes:
            raise _too_large(max_bytes)
        if inflater is None:
            body += chunk
            chunk = b""
        # A gzip body may be several members, one after another.
        while chunk and len(body) <= max_bytes:
            if inflater.eof:
                inflater = zlib.decompressobj(wbits)
            try:
                body += inflater.decompress(chunk, max_bytes + 1 - len(body))
            except zlib.error as error:
                raise FetchRefused(
                    "unreadable", "The compressed body is damaged."
                ) from error
            chunk = inflater.unused_data if inflater.eof else b""
        if len(body) > max_bytes:
            raise _too_large(max_bytes)
    if inflater is not None and not inflater.eof:
        raise FetchRefused("unreadable", "The compressed body is cut short.")
    return bytes(body)


async def fetch(
    url: str,
    *,
    max_bytes: int,
    headers: dict[str, str] | None = None,
    gate: Gate | None = None,
    body: bool = True,
) -> Fetched:
    """GET ``url``. ``body=False`` only finds where its redirects end.

    Raises FetchRefused, or httpx's (or a timeout) error when the fetch fails.
    """
    sent = {**(headers or {}), "Accept-Encoding": "gzip, deflate"}
    origin = None
    async with asyncio.timeout(FETCH_SECONDS):
        for _ in range(MAX_REDIRECTS + 1):
            url = _checked_url(url)
            if gate is not None:
                url = _checked_url(await gate(url))
            parsed = httpx.URL(url)
            here = (parsed.scheme, parsed.host, parsed.port)
            origin = origin or here
            if here != origin:
                # A key is for the service it was sent to, not wherever that
                # service redirects.
                sent = {k: v for k, v in sent.items() if k.lower() != "authorization"}
            # A client per hop: no cookie or connection carries over.
            async with httpx.AsyncClient(
                transport=_PublicOnlyTransport(), timeout=30.0
            ) as client:
                async with client.stream("GET", url, headers=sent) as response:
                    location = response.headers.get("location")
                    if response.status_code in _REDIRECTS and location:
                        url = urljoin(url, location)
                        continue
                    content_type = response.headers.get("content-type", "")
                    wanted = body and response.status_code == 200
                    return Fetched(
                        url=url,
                        status=response.status_code,
                        content_type=content_type.split(";")[0].strip(),
                        data=await read_body(response, max_bytes) if wanted else b"",
                    )
    raise FetchRefused("too_many_redirects", "The link redirects too many times.")


_SLOTS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    WeakKeyDictionary()
)


def heavy_slot() -> asyncio.Semaphore:
    """Held while a downloaded file is in hand: the pod has 1 GiB, so files
    are fetched and decoded one at a time."""
    return _SLOTS.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(1))
