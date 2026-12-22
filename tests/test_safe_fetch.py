"""``web_read``'s fetching, run through the real code (#603).

Only two things are stood in for: DNS, and the last step of the TCP connect,
which sends a made-up public address to a server on this machine.
"""

import asyncio
import gzip
import json
import logging
import time
import zlib

import httpcore
import pytest
from test_attachments import (
    ATTACHMENT,
    CHANNEL,
    KAI,
    UNSIGNED,
    Discord,
    Rules,
    Wake,
    cat,
    pdf,
    picture,
    record,
)

from proactive_agent import safe_fetch, web_fetch, web_read_sources
from proactive_agent.message_privacy import LedgeredText, MessageFacts
from proactive_agent.optout_gate import scrub_history
from proactive_agent.safe_fetch import FetchRefused
from proactive_agent.transcript import BLOCKED_LINE

PUBLIC = "93.184.216.34"
ATTACHMENT_PATH = f"/attachments/{CHANNEL}/{ATTACHMENT}/cat.png"
SIGNED = f"{UNSIGNED}?ex=ffffffff&is=1&hm=abc123"


class Web:
    """One local server that every public name resolves to."""

    def __init__(self):
        self.hosts: dict[str, list[str]] = {}
        # path -> (status, headers, body)
        self.paths: dict[str, tuple[int, dict, bytes]] = {}
        self.requests: list[tuple[str, str]] = []
        self.connected: list[str] = []
        self.heads: list[list[str]] = []
        self.sent = 0
        self.port = 0

    def serve(self, path, body=b"", status=200, content_type="text/plain", **headers):
        headers = {name.replace("_", "-"): value for name, value in headers.items()}
        headers["content-type"] = content_type
        self.paths[path] = (status, headers, body)

    def redirect(self, path, to):
        self.paths[path] = (302, {"location": to}, b"")

    def url(self, path, host="files.test"):
        return f"http://{host}{path}"

    async def handle(self, reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")
        path = head[0].split(" ")[1]
        host = next(line[6:] for line in head if line.lower().startswith("host: "))
        self.requests.append((host, path))
        self.heads.append(head)
        status, headers, body = self.paths.get(path.split("?")[0], (404, {}, b""))
        lines = [f"HTTP/1.1 {status} x", "connection: close"]
        lines += [f"{name}: {value}" for name, value in headers.items()]
        try:
            writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
            for start in range(0, len(body), 65536):
                writer.write(body[start : start + 65536])
                await writer.drain()
                self.sent += 65536
            writer.close()
        except ConnectionError:
            pass


@pytest.fixture
async def web(monkeypatch):
    site = Web()
    server = await asyncio.start_server(site.handle, "127.0.0.1", 0)
    site.port = server.sockets[0].getsockname()[1]

    async def resolve(host, _port):
        if host in site.hosts:
            return site.hosts[host]
        if host[0].isdigit() or ":" in host:
            return [host]
        return [PUBLIC]

    connect = httpcore.AnyIOBackend.connect_tcp

    async def connect_tcp(self, host, port, **kwargs):
        site.connected.append(host)
        assert host == PUBLIC, f"connected to {host}"
        return await connect(self, "127.0.0.1", site.port, **kwargs)

    monkeypatch.setattr(safe_fetch, "resolve", resolve)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect_tcp)
    yield site
    server.close()


# -- Addresses --------------------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.245.0.1",
        "172.16.3.4",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "::",
        "fe80::1%eth0",
        "fd00::1",
        "fec0::1",
        "::ffff:10.0.0.1",
        "::10.0.0.1",
        "64:ff9b::a00:1",
        "2002:a00:1::",
    ],
)
def test_addresses_that_are_not_public(address):
    assert not safe_fetch.is_public_address(address)


@pytest.mark.parametrize("address", [PUBLIC, "8.8.8.8", "2606:4700::1111"])
def test_addresses_that_are(address):
    assert safe_fetch.is_public_address(address)


async def test_the_checked_address_is_the_one_connected_to(web):
    web.serve("/a", b"hello")

    fetched = await web_fetch.fetch_bytes(web.url("/a"))

    assert fetched.data == b"hello"
    assert web.connected == [PUBLIC]
    assert web.requests == [("files.test", "/a")]


@pytest.mark.parametrize(
    "addresses", [["10.0.0.5"], [PUBLIC, "127.0.0.1"], ["fd00::2"]]
)
async def test_a_name_with_any_private_address_is_refused(web, addresses):
    web.hosts["inside.test"] = addresses

    for fetch in (web_fetch.fetch_bytes, web_fetch.fetch_pdf_text):
        with pytest.raises(FetchRefused) as refused:
            await fetch(web.url("/a.pdf", "inside.test"))
        assert refused.value.code == "blocked_address"
    assert web.connected == []


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/a",
        "http://[::1]/a",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
        "ftp://files.test/a",
        "http://user:pw@files.test/a",
    ],
)
async def test_links_that_are_never_opened(web, url):
    with pytest.raises(FetchRefused):
        await web_fetch.fetch_bytes(url)
    assert web.connected == []


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("path", ["/go", "/go.png", "/go.pdf"])
async def test_a_redirect_inward_is_refused(web, raw, path):
    web.hosts["website"] = ["10.245.3.9"]
    web.redirect(path, "http://website:8000/secret")
    web.serve("/secret", b"internal")

    wake = await Wake({"url": web.url(path), "raw": raw}).run()

    (answer,) = wake.returns()
    assert answer.content["error"] == "blocked_address"
    assert web.requests == [("files.test", path)]


async def test_redirects_are_followed_and_counted(web):
    web.redirect("/a", "/b")
    web.serve("/b", b"there")
    web.redirect("/loop", "/loop")

    fetched = await web_fetch.fetch_bytes(web.url("/a"))

    assert (fetched.url, fetched.data) == (web.url("/b"), b"there")
    with pytest.raises(FetchRefused) as refused:
        await web_fetch.fetch_bytes(web.url("/loop"))
    assert refused.value.code == "too_many_redirects"


async def test_a_key_is_not_resent_to_another_host(web):
    web.redirect("/a", "/b")
    web.redirect("/b", web.url("/c", host="elsewhere.test"))
    web.redirect("/c", web.url("/d"))
    web.serve("/d", b"there")

    await safe_fetch.fetch(
        web.url("/a"), max_bytes=100, headers={"Authorization": "Bearer k"}
    )

    keyed = [any("Bearer k" in line for line in head) for head in web.heads]
    # Once dropped it stays dropped, even back on the first host.
    assert keyed == [True, True, False, False]


# -- Attachments behind other links -----------------------------------------


@pytest.mark.parametrize(
    "spelled",
    [
        UNSIGNED,
        UNSIGNED.replace("/attachments", "//attachments"),
        UNSIGNED.replace("/attachments", "/x/../attachments"),
        UNSIGNED.replace("/attachments", "/%61ttachments"),
        UNSIGNED.replace("/attachments/", "/attachments%2F"),
        UNSIGNED.replace("cdn.discordapp.com", "CDN.discordapp.com.:443"),
    ],
)
def test_one_file_however_the_link_is_spelled(spelled):
    assert web_read_sources.discord_attachment(spelled) == (CHANNEL, ATTACHMENT)
    assert web_read_sources.canonical_attachment_url(spelled) == UNSIGNED


FILE = f"cdn.discordapp.com/attachments/{CHANNEL}/{ATTACHMENT}/cat.png"
WRAPPED = [
    f"https://images-ext-1.discordapp.net/external/AbC-_1/https/{FILE}",
    f"https://images-ext-2.discordapp.net/external/AbC/%3Fex%3Df%26hm%3Da/https/{FILE}",
    f"https://r.jina.ai/https://{FILE}?ex=ffffffff&hm=abc123",
    f"https://r.jina.ai/https:/{FILE}",
    f"https://r.jina.ai/{FILE}",
    "https://r.jina.ai/https%3A%2F%2F" + FILE.replace("/", "%2F"),
    f"https://r.jina.ai/https://images-ext-1.discordapp.net/external/a/https/{FILE}",
]


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("url", WRAPPED)
async def test_a_blocked_members_file_behind_a_proxy_link_is_not_fetched(web, url, raw):
    assert web_read_sources.discord_attachment(url) == (CHANNEL, ATTACHMENT)
    assert web_read_sources.canonical_attachment_url(url).split("?")[0] == (
        f"https://{FILE}"
    )

    wake = await Wake({"url": url, "raw": raw}, rules=Rules(KAI)).run()

    (answer,) = wake.returns()
    assert answer.content["error"] == "attachment_unavailable"
    assert web.requests == []


@pytest.mark.parametrize(
    "url",
    [
        "https://r.jina.ai/https://example.com/a.png",
        "https://images-ext-1.discordapp.net/external/AbC/https/example.com/a.png",
        "https://images-ext-1.discordapp.net/external/AbC",
    ],
)
def test_a_proxy_link_to_something_else_is_left_alone(url):
    assert web_read_sources.discord_attachment(url) is None


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("path", ["/short", "/short.png"])
async def test_a_redirect_to_a_blocked_members_file_is_not_downloaded(
    web, raw, path, caplog
):
    caplog.set_level(logging.INFO)
    web.redirect(
        path,
        f"http://cdn.discordapp.com//attachments/{CHANNEL}"
        f"/{ATTACHMENT}/cat.png?ex=ffffffff&hm=abc123",
    )
    web.serve(ATTACHMENT_PATH, picture(), content_type="image/png")

    wake = await Wake({"url": web.url(path), "raw": raw}, rules=Rules(KAI)).run()

    (answer,) = wake.returns()
    assert answer.content["error"] == "attachment_unavailable"
    assert web.requests == [("files.test", path)]
    refusals = [r.getMessage() for r in caplog.records if "refused an" in r.message]
    assert len(refusals) == 1
    assert "cat" not in refusals[0] and "http" not in refusals[0]


async def test_the_page_readers_own_redirect_is_checked(web, monkeypatch):
    web.serve("/page", b"<html>", content_type="text/html")

    async def reader(url):
        return {"title": "", "content": "their file", "url": UNSIGNED}

    monkeypatch.setattr(web_fetch, "fetch_via_jina", reader)

    for raw in (True, False):
        wake = await Wake({"url": web.url("/page"), "raw": raw}, rules=Rules(KAI)).run()
        (answer,) = wake.returns()
        assert answer.content["error"] == "attachment_unavailable"


async def test_a_redirect_to_a_visible_file_is_that_members_read(web):
    web.redirect("/short", SIGNED.replace("https", "http"))
    web.serve(ATTACHMENT_PATH, picture(), content_type="image/png")
    fresh = SIGNED.replace("https", "http")
    discord = Discord([record(cat(fresh))])

    wake = await Wake({"url": web.url("/short"), "raw": True}, discord=discord).run()

    (shown,) = wake.returns()
    assert shown.files
    assert BLOCKED_LINE not in json.dumps(scrub_history(wake.dumped(), Rules(NOBODY)))
    assert BLOCKED_LINE in json.dumps(scrub_history(wake.dumped(), Rules(KAI)))


NOBODY = "999999999999999999"


async def test_a_file_with_no_message_is_withheld_once_anyone_opts_out(web):
    web.redirect("/short", f"http://cdn.discordapp.com{ATTACHMENT_PATH}?hm=abc123")
    web.serve(ATTACHMENT_PATH, b"whose notes", content_type="text/plain")

    wake = await Wake(
        {"url": web.url("/short"), "raw": False}, discord=Discord([])
    ).run()

    (kept,) = wake.returns(wake.runner.history)
    assert kept.metadata["message_privacy"]["segments"][0]["unverified"] is True


# -- Saved history ------------------------------------------------------------


async def test_history_keeps_links_unsigned(web):
    web.serve("/p", f"see {SIGNED}) ok".encode(), content_type="text/html")
    discord = Discord([record(cat(SIGNED.replace("https", "http")))])
    web.serve(ATTACHMENT_PATH, picture(), content_type="image/png")

    wake = await Wake({"url": SIGNED.replace("https", "http")}, discord=discord).run()

    stored = json.dumps(wake.dumped())
    assert "hm=" not in stored
    assert ATTACHMENT_PATH in stored
    # Opening the bare link again signs it through the message.
    assert web_read_sources.discord_attachment(UNSIGNED) == (CHANNEL, ATTACHMENT)


async def test_an_unsigned_brief_keeps_its_ledger(web):
    brief = LedgeredText.from_parts(
        [
            (
                f"kai: [attachment: cat.png, url={SIGNED}]",
                (MessageFacts("1", KAI, False),),
            )
        ]
    )
    wake = Wake()

    await wake.runner.wake(brief, wake.deps)

    stored = wake.dumped()
    assert "hm=" not in json.dumps(stored)
    scrubbed = json.dumps(scrub_history(stored, Rules(KAI)))
    assert "cat.png" not in scrubbed
    assert BLOCKED_LINE in scrubbed


class MentionsOnly(Rules):
    """One member who shares only the messages addressed to the bot."""

    def __init__(self, user):
        super().__init__()
        self.has_restrictions = True
        self.restricted_user_ids = frozenset({user})
        self.user = user

    def hides_message(self, user_id, message_id, *, addressed):
        return str(user_id) == self.user and not addressed


@pytest.mark.parametrize(
    "rules", [MentionsOnly(KAI), Rules("999999999999999999")], ids=["own", "other"]
)
async def test_an_unsigned_brief_keeps_what_is_allowed(web, rules):
    header = "[#general] [12:00 UTC, {}] "
    mention = header.format("mention") + f"kai (username kai, id {KAI}): "
    summary = header.format("watcher") + "people are sharing cats"
    brief = LedgeredText.from_parts(
        [
            (
                f"{mention}[attachment: cat.png, url={SIGNED}]",
                (MessageFacts("1", KAI, True),),
            ),
            (summary, (MessageFacts("2", "888888888888888888", False),)),
        ]
    )
    wake = Wake()

    await wake.runner.wake(brief, wake.deps)

    scrubbed = json.dumps(scrub_history(wake.dumped(), rules))
    assert "cat.png" in scrubbed
    assert "people are sharing cats" in scrubbed


def test_signatures_are_stripped_from_transcript_lines():
    line = f"[attachment: a.png, url={SIGNED}] and {SIGNED}"

    assert web_fetch.strip_link_signatures(line) == (
        f"[attachment: a.png, url={UNSIGNED}] and {UNSIGNED}"
    )
    other = "https://example.com/a?hm=1"
    assert web_fetch.strip_link_signatures(other) == other


# -- Size -----------------------------------------------------------------------


async def test_a_body_is_read_no_further_than_the_cap(web):
    web.serve("/big", b"a" * 3_000_000)

    with pytest.raises(FetchRefused) as refused:
        await web_fetch.fetch_bytes(web.url("/big"), max_bytes=100_000)

    assert refused.value.code == "too_large"


@pytest.mark.parametrize(
    ("encoding", "packed"),
    [
        ("gzip", gzip.compress(b"\0" * 200_000_000, 9)),
        ("deflate", zlib.compress(b"\0" * 200_000_000, 9)),
    ],
    ids=["gzip", "deflate"],
)
async def test_a_small_compressed_body_cannot_expand_past_the_cap(
    web, encoding, packed, monkeypatch
):
    expanded: list[int] = []
    real = zlib.decompressobj

    class Counting:
        def __init__(self, *args):
            self.inner = real(*args)

        def decompress(self, chunk, limit=0):
            out = self.inner.decompress(chunk, limit)
            expanded.append(len(out))
            return out

        eof = property(lambda self: self.inner.eof)
        unused_data = property(lambda self: self.inner.unused_data)

    monkeypatch.setattr(safe_fetch.zlib, "decompressobj", Counting)
    web.serve("/bomb", packed, content_encoding=encoding)

    with pytest.raises(FetchRefused) as refused:
        await web_fetch.fetch_bytes(web.url("/bomb"), max_bytes=1_000_000)

    assert refused.value.code == "too_large"
    assert sum(expanded) == 1_000_001


async def test_ordinary_compression_still_reads(web):
    web.serve("/a", gzip.compress(b"hello"), content_encoding="gzip")

    assert (await web_fetch.fetch_bytes(web.url("/a"))).data == b"hello"


async def test_every_gzip_member_is_read(web):
    packed = gzip.compress(b"one ") + gzip.compress(b"two")
    web.serve("/a", packed, content_encoding="gzip")

    assert (await web_fetch.fetch_bytes(web.url("/a"))).data == b"one two"


@pytest.mark.parametrize("raw", [True, False])
async def test_an_unwalked_link_is_not_given_to_the_reader_under_rules(
    web, raw, monkeypatch
):
    asked = []

    async def reader(url):
        asked.append(url)

    monkeypatch.setattr(web_fetch, "fetch_via_jina", reader)
    web.paths["/dead"] = (302, {"location": "http://[broken"}, b"")

    wake = await Wake({"url": web.url("/dead"), "raw": raw}, rules=Rules(KAI)).run()

    (answer,) = wake.returns()
    assert answer.content["error"] == "fetch_failed"
    assert asked == []


async def test_an_image_with_too_many_pixels_is_not_decoded(web, monkeypatch):
    monkeypatch.setattr(web_read_sources, "RAW_IMAGE_PIXELS", 100)
    web.serve("/a.png", picture(20, 20), content_type="image/png")

    with pytest.raises(web_read_sources.RawReadError, match="limited to 100 pixels"):
        await web_read_sources.read_raw(web.url("/a.png"))


async def test_files_are_taken_in_one_at_a_time(web, monkeypatch):
    web.serve("/a.png", picture(), content_type="image/png")
    held, most = [], []
    real = web_fetch.fetch_bytes

    async def fetch_bytes(url, **kwargs):
        held.append(url)
        most.append(len(held))
        await asyncio.sleep(0.02)
        try:
            return await real(url, **kwargs)
        finally:
            held.pop()

    monkeypatch.setattr(web_fetch, "fetch_bytes", fetch_bytes)

    await asyncio.gather(
        *[web_read_sources.read_raw(web.url("/a.png")) for _ in range(4)]
    )

    assert max(most) == 1


async def test_the_image_allowance_is_checked_before_downloading(web):
    web.serve("/a.png", picture(), content_type="image/png")
    most = web_read_sources.RAW_IMAGES_PER_WAKE

    wake = await Wake(*[{"url": web.url("/a.png"), "raw": True}] * (most + 2)).run()

    assert wake.returns()[-1].content["error"] == "raw_limit"
    assert len(web.requests) == most


async def test_a_wake_starts_a_bounded_number_of_raw_downloads(web):
    most = web_read_sources.RAW_FETCHES_PER_WAKE
    web.serve("/z", b"PK\0\1", content_type="application/zip")

    wake = await Wake(*[{"url": web.url("/z"), "raw": True}] * (most + 1)).run()

    assert wake.returns()[-1].content["error"] == "raw_limit"
    assert len(web.requests) == most


# -- PDFs ---------------------------------------------------------------------


async def test_a_pdf_is_read_in_its_own_process(web):
    web.serve("/a.pdf", pdf("from the pdf"), content_type="application/pdf")

    assert await web_fetch.fetch_pdf_text(web.url("/a.pdf")) == "from the pdf"
    read = await web_read_sources.read_raw(web.url("/a.pdf"))
    assert read.text == "from the pdf"


@pytest.mark.parametrize("limit", ["MEMORY_BYTES", "CPU_SECONDS"])
async def test_a_pdf_past_its_limits_is_given_up(web, limit, tmp_path, monkeypatch):
    """The real worker with a tiny limit, so the parser cannot finish."""
    source = web_fetch._PDF_WORKER.read_text()
    tiny = {"MEMORY_BYTES": "20 * 1024 * 1024", "CPU_SECONDS": "0"}[limit]
    line = next(x for x in source.splitlines() if x.startswith(f"{limit} = "))
    worker = tmp_path / "worker.py"
    worker.write_text(source.replace(line, f"{limit} = {tiny}"))
    monkeypatch.setattr(web_fetch, "_PDF_WORKER", worker)

    assert await web_fetch.extract_pdf(pdf("x"), 100) is None


async def test_a_slow_pdf_is_killed(monkeypatch, tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text("import time; time.sleep(60)")
    monkeypatch.setattr(web_fetch, "_PDF_WORKER", worker)
    monkeypatch.setattr(web_fetch, "_PDF_SECONDS", 0.2)

    assert await web_fetch.extract_pdf(pdf("x"), 100) is None


async def test_the_pdf_worker_gets_none_of_the_environment(monkeypatch, tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json, os; print(json.dumps("
        "{'text': str(os.environ.get('SECRET_FOR_TEST')), 'complete': True}))"
    )
    monkeypatch.setattr(web_fetch, "_PDF_WORKER", worker)
    monkeypatch.setenv("SECRET_FOR_TEST", "s3cret")

    assert await web_fetch.extract_pdf(b"", 100) == ("None", True)


# -- Discord files never go to the page reader (#605) -----------------------

HTTP_FILES = f"http://cdn.discordapp.com/attachments/{CHANNEL}/{ATTACHMENT}"


async def read_attached(url, name):
    """``web_read`` of a link whose message lists it, over plain HTTP so the
    local server can answer; the tool's answer."""
    discord = Discord([record(cat(url, name))])
    wake = await Wake({"url": url}, discord=discord).run()
    (answer,) = wake.returns()
    content = answer.content
    return json.loads(content) if isinstance(content, str) else content


@pytest.mark.parametrize(
    "name,content_type,body,expected",
    [
        ("notes.txt", "text/plain", b"ship on friday", "ship on friday"),
        ("main.py", "application/octet-stream", b"print('hi')", "print('hi')"),
        ("page.html", "text/html", b"<p>hello</p>", "<p>hello</p>"),
        ("latin.txt", "text/plain", b"caf\xe9", "caf\ufffd"),
        ("doc.pdf", "application/pdf", pdf("quarterly numbers"), "quarterly numbers"),
        ("paper", "application/octet-stream", pdf("no extension"), "no extension"),
    ],
)
async def test_an_attached_file_is_summarised_from_its_own_download(
    web, name, content_type, body, expected
):
    path = f"/attachments/{CHANNEL}/{ATTACHMENT}/{name}"
    web.serve(path, body, content_type=content_type)
    url = f"{HTTP_FILES}/{name}?ex=ffffffff&is=1&hm=abc123"
    content = await read_attached(url, name)

    assert content["summary"].strip() == expected
    assert content["title"] == name
    assert "hm=" not in content["url"]
    # One connection: the file's host, never the page reader.
    assert web.requests == [("cdn.discordapp.com", url.split(".com", 1)[1])]
    assert len(web.connected) == 1


@pytest.mark.parametrize(
    "name,content_type,body,kind",
    [
        ("photo", "image/png", picture(), "image"),
        ("cat.png", "image/png", picture(), "image"),
    ],
)
async def test_an_attached_picture_is_described(web, name, content_type, body, kind):
    web.serve(
        f"/attachments/{CHANNEL}/{ATTACHMENT}/{name}", body, content_type=content_type
    )

    content = await read_attached(f"{HTTP_FILES}/{name}?hm=1", name)

    assert (content["kind"], content["summary"]) == (kind, "a red square")
    assert len(web.connected) == 1


@pytest.mark.parametrize(
    "name,content_type,body",
    [
        ("a.zip", "application/zip", b"PK\x03\x04\0\0"),
        ("a.mp4", "video/mp4", b"ftyp"),
    ],
)
async def test_an_attached_file_with_no_text_says_so(web, name, content_type, body):
    web.serve(
        f"/attachments/{CHANNEL}/{ATTACHMENT}/{name}", body, content_type=content_type
    )

    content = await read_attached(f"{HTTP_FILES}/{name}?hm=1", name)

    assert content["error"] == "unsupported"
    assert len(web.connected) == 1


@pytest.mark.parametrize("name", ["gone.txt", "gone.pdf", "gone"])
async def test_an_expired_attachment_is_reported_not_passed_on(web, name):
    content = await read_attached(f"{HTTP_FILES}/{name}?ex=1&is=1&hm=old", name)

    assert content["error"] == "link_expired"
    assert len(web.connected) == 1


async def test_a_redirect_to_a_text_attachment_is_read_directly(web):
    path = f"/attachments/{CHANNEL}/{ATTACHMENT}/notes.txt"
    web.redirect("/short", f"{HTTP_FILES}/notes.txt?hm=1")
    web.serve(path, b"ship on friday")
    discord = Discord([record(cat(f"{HTTP_FILES}/notes.txt?hm=1", "notes.txt"))])

    wake = await Wake({"url": web.url("/short")}, discord=discord).run()

    (answer,) = wake.returns()
    assert json.loads(answer.content)["summary"] == "ship on friday"
    assert {host for host, _ in web.requests} == {"files.test", "cdn.discordapp.com"}
    assert len(web.connected) == len(web.requests)


async def test_a_redirect_that_dies_at_an_attachment_is_not_given_to_the_reader(
    web, monkeypatch
):
    asked = []

    async def reader(url):
        asked.append(url)

    monkeypatch.setattr(web_fetch, "fetch_via_jina", reader)
    web.redirect("/short", f"{HTTP_FILES}/notes.txt?hm=1")
    web.paths[f"/attachments/{CHANNEL}/{ATTACHMENT}/notes.txt"] = (
        302,
        {"location": "http://[broken"},
        b"",
    )
    discord = Discord([record(cat(f"{HTTP_FILES}/notes.txt?hm=1", "notes.txt"))])

    wake = await Wake({"url": web.url("/short")}, discord=discord).run()

    (answer,) = wake.returns()
    assert json.loads(answer.content)["error"] == "fetch_failed"
    assert asked == []


@pytest.mark.parametrize("rules", [None, Rules(KAI)])
@pytest.mark.parametrize("status", [403, 500])
@pytest.mark.parametrize("raw", [True, False])
async def test_a_failed_download_behind_a_short_link_is_not_given_to_the_reader(
    web, monkeypatch, raw, status, rules
):
    asked = []

    async def reader(url):
        asked.append(url)

    monkeypatch.setattr(web_fetch, "fetch_via_jina", reader)
    web.redirect("/short", f"{HTTP_FILES}/notes.txt?hm=1")
    web.serve(f"/attachments/{CHANNEL}/{ATTACHMENT}/notes.txt", b"", status=status)
    discord = Discord([record(cat(f"{HTTP_FILES}/notes.txt", "notes.txt"))])

    await Wake(
        {"url": web.url("/short"), "raw": raw}, discord=discord, rules=rules
    ).run()

    assert asked == []


async def test_an_attachment_first_seen_by_the_redirect_walk_stops_the_reader(
    web, monkeypatch
):
    asked = []

    async def reader(url):
        asked.append(url)

    async def no_answer(url, **kwargs):
        return None

    monkeypatch.setattr(web_fetch, "fetch_via_jina", reader)
    monkeypatch.setattr(web_fetch, "fetch_bytes", no_answer)
    web.redirect("/short", f"{HTTP_FILES}/notes.txt?hm=1")
    web.serve(f"/attachments/{CHANNEL}/{ATTACHMENT}/notes.txt", b"hi")
    discord = Discord([record(cat(f"{HTTP_FILES}/notes.txt", "notes.txt"))])

    await Wake(
        {"url": web.url("/short"), "raw": True}, discord=discord, rules=Rules(999)
    ).run()

    assert any("attachments" in path for _, path in web.requests)
    assert asked == []


UNSEEN = ["\u200b", "\u00ad", "\u2060", "\ufeff", "%E2%80%8B", "%C2%AD", "\t", "\n"]


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("unseen", UNSEEN)
async def test_an_invisible_character_does_not_get_past_the_block(web, unseen, raw):
    url = f"https://r.jina.ai/https://cdn.discord{unseen}app.com/atta{unseen}chments/1"

    assert await web_fetch.fetch_via_jina(url) is None
    wake = await Wake({"url": url, "raw": raw}, rules=Rules(KAI)).run()

    (answer,) = wake.returns()
    # A link with a tab or newline doesn't parse, so it is refused as that.
    assert answer.content["error"] in ("attachment_unavailable", "unsupported_url")
    assert web.connected == []


@pytest.mark.parametrize("raw", [True, False])
async def test_an_over_long_link_is_refused(web, raw):
    url = web.url("/page?q=" + "%" + "25" * 32_000)

    assert web_fetch.mentions_attachment(url)
    assert await web_fetch.fetch_via_jina(url) is None
    wake = await Wake({"url": url, "raw": raw}).run()

    (answer,) = wake.returns()
    assert answer.content["error"] == "link_too_long"
    assert web.connected == []


ODD_PROXIES = [
    f"https://r.jina.ai/?url=https://{FILE}",
    f"https://r.jina.ai/?url=https%3A%2F%2F{FILE}",
    f"https://s.jina.ai/{FILE}",
    f"https://S.JINA.AI./?q=https://{FILE}",
    f"https://images-ext-1.discordapp.net/external/a/https//{FILE}",
    "https://images-ext-1.discordapp.net/external/a/https/" + FILE.replace("/", "%2F"),
    "https://r.jina.ai/" * 6 + f"https://{FILE}",
    "https://r.jina.ai/https://" + FILE.replace("/", "%252F").replace(".", "%252E"),
]


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("url", ODD_PROXIES)
async def test_an_oddly_wrapped_attachment_never_gets_past_the_block(web, url, raw):
    wake = await Wake({"url": url, "raw": raw}, rules=Rules(KAI)).run()

    (answer,) = wake.returns()
    assert answer.content["error"] == "attachment_unavailable"
    assert web.connected == []


@pytest.mark.parametrize(
    "url",
    ODD_PROXIES
    + [
        f"https://{FILE}?hm=1",
        f"https://media.discordapp.net./attachments/{CHANNEL}/1/a.txt",
        f"https://cdn.discordapp.com:443//x/..//ephemeral-attachments/{CHANNEL}/1/a",
        f"https://translate.test/?u=https%3A%2F%2F{FILE}",
        f"https://web.test/web/2026/https://{FILE}",
    ],
)
async def test_the_page_reader_is_never_sent_an_attachment_link(web, url):
    assert await web_fetch.fetch_via_jina(url) is None
    assert web.connected == []


@pytest.mark.parametrize(
    "written",
    [
        f"{HTTP_FILES}/my file.png?ex=f&is=1&hm=abc123",
        f"{HTTP_FILES}/kai's (final) <v2>.png?hm=abc123",
        f"{HTTP_FILES}/a b c.txt?ex=f&hm=abc123&",
        f'{HTTP_FILES}/the "final" one.png?ex=f&hm=abc123',
        f'{HTTP_FILES}/a"b.png?hm=abc123',
        f'{HTTP_FILES}/a\\"b.png?hm=abc123',
    ],
)
def test_a_signature_after_a_filename_with_spaces_is_stripped(written):
    assert (
        web_fetch.strip_link_signatures(f"see {written}\nand this")
        == f"see {written.split('?')[0]}\nand this"
    )


@pytest.mark.parametrize(
    "text",
    [
        f"{HTTP_FILES}/a.png is that it? hm=1 maybe",
        f"{HTTP_FILES}/a.png and https://example.com/?hm=1",
        f"{HTTP_FILES}/a.png\nwhy?hm=1",
    ],
)
def test_the_prose_after_a_link_is_left_alone(text):
    assert web_fetch.strip_link_signatures(text) == text


@pytest.mark.parametrize("name", ["a.png", "my file.png", 'the "final" one.png'])
def test_stripping_a_quoted_link_keeps_encoded_json_whole(name):
    link = f"{HTTP_FILES}/{name}"
    written = json.dumps({"text": f'see "{link}?ex=f&hm=abc123"'})

    for encoded in (written, written.replace("&", "\\u0026")):
        stripped = web_fetch.strip_link_signatures(encoded)

        assert json.loads(stripped) == {"text": f'see "{link}"'}


@pytest.mark.parametrize("name", ["a.png", "my file.png"])
@pytest.mark.parametrize("space", ["\n", "\t", "\r\n"])
def test_stripping_keeps_the_text_after_a_link_in_encoded_json(name, space):
    link = f"{HTTP_FILES}/{name}"
    written = json.dumps({"text": f"{link}?ex=f&hm=abc123{space}Next line"})

    stripped = web_fetch.strip_link_signatures(written)

    assert json.loads(stripped) == {"text": f"{link}{space}Next line"}


@pytest.mark.parametrize("query", ["", "hm=1", "a&hm="])
def test_a_long_run_of_backslashes_is_stripped_quickly(query):
    text = f"{HTTP_FILES}/a?{query}" + "\\" * 100_000

    started = time.perf_counter()
    web_fetch.strip_link_signatures(text)

    assert time.perf_counter() - started < 1
