"""HTTP reads for public archives: whole objects, byte ranges, and S3 listings, with retries.

Every archive this package reads is a public bucket or an open government service, so no credentials are involved.
"""

from __future__ import annotations

import os
import re
import threading
import time
import urllib.parse
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import urllib3

USER_AGENT = "weather-python/0.1"
#: Requests in flight at once from one process. S3 serves one connection at well under a container's bandwidth.
PARALLEL = 16


class NotFound(LookupError):
    """The archive answered, and it does not hold the object."""


@lru_cache(maxsize=1)
def _pool() -> urllib3.PoolManager:
    return urllib3.PoolManager(
        maxsize=PARALLEL * 2,
        headers={"User-Agent": USER_AGENT},
        timeout=urllib3.Timeout(connect=15, read=90),
        retries=urllib3.Retry(total=6, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)),
    )


def get(url: str, span: tuple[int, int | None] | None = None, headers: dict[str, str] | None = None) -> bytes:
    """One object, or its bytes from ``span[0]`` through ``span[1]`` inclusive (``None`` reads to the end)."""
    sent = {"User-Agent": USER_AGENT, **(headers or {})}
    if span is not None:
        sent["Range"] = f"bytes={span[0]}-{'' if span[1] is None else span[1]}"
    # A body cut short raises after the status line, where urllib3's own retries no longer apply.
    for attempt in range(4):
        try:
            reply = _pool().request("GET", url, headers=sent)
        except (urllib3.exceptions.ProtocolError, urllib3.exceptions.TimeoutError):
            if attempt == 3:
                raise
            continue
        if reply.status in (403, 404):
            raise NotFound(f"{url} answered {reply.status}")
        if reply.status not in (200, 206):
            raise OSError(f"{url} answered {reply.status}: {reply.data[:200]!r}")
        return reply.data
    raise OSError(f"{url} could not be read")


_LISTINGS = threading.Semaphore(4)


def ftp_names(host: str, folder: str) -> list[str]:
    """The names of the files in a folder of an anonymous FTP server, with none for a folder that is not there."""
    import ftplib

    for attempt in range(4):
        try:
            with _LISTINGS, ftplib.FTP(host, timeout=60) as line:
                line.login("anonymous", USER_AGENT)
                return [name.rsplit("/", 1)[-1] for name in line.nlst(folder)]
        except ftplib.error_perm:
            return []
        except (OSError, EOFError, ftplib.Error):
            if attempt == 3:
                raise
            time.sleep(2.0**attempt)
    raise OSError(f"ftp://{host}/{folder} could not be listed")


def ftp(host: str, paths: Iterable[str], parallel: int = 4) -> list[bytes]:
    """Whole files from an anonymous FTP server, in the order asked, over ``parallel`` connections at most."""
    import ftplib

    paths, held = list(paths), threading.local()

    def one(path: str) -> bytes:
        for attempt in range(4):
            try:
                if getattr(held, "line", None) is None:
                    held.line = ftplib.FTP(host, timeout=90)
                    held.line.login("anonymous", USER_AGENT)
                    open_lines.append(held.line)
                got: list[bytes] = []
                held.line.retrbinary(f"RETR {path}", got.append, blocksize=1 << 18)
                return b"".join(got)
            except ftplib.error_perm as wrong:
                if str(wrong).startswith("550"):
                    raise NotFound(f"ftp://{host}/{path} is not there") from None
                raise
            except (OSError, EOFError, ftplib.Error):
                held.line = None
                if attempt == 3:
                    raise
                time.sleep(2.0**attempt)
        raise OSError(f"ftp://{host}/{path} could not be read")

    open_lines: list = []
    try:
        with ThreadPoolExecutor(parallel) as pool:
            return list(pool.map(one, paths))
    finally:
        for line in open_lines:
            line.close()


def get_many(asks: Iterable[tuple[str, tuple[int, int | None] | None]], parallel: int = PARALLEL) -> list[bytes]:
    """``get`` for each ``(url, span)``, in the order asked."""
    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(lambda ask: get(*ask), asks))


def list_objects(bucket: str, prefix: str) -> dict[str, int]:
    """Every key under ``prefix`` in a public S3 bucket, with its size in bytes."""
    found: dict[str, int] = {}
    token = ""
    while True:
        query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        page = get(f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(query)}").decode()
        for key, size in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", page):
            found[key] = int(size)
        more = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", page)
        if more is None:
            return found
        token = more.group(1)


def cache_dir(*parts: str) -> Path:
    """A directory under ``$WEATHER_CACHE`` (default ``~/.cache/weather``), made if it is missing."""
    root = Path(os.environ.get("WEATHER_CACHE") or Path.home() / ".cache" / "weather")
    path = root.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def cached(url: str, *parts: str, span: tuple[int, int | None] | None = None) -> bytes:
    """``get``, kept on disk. Use it only for objects that never change once published."""
    path = cache_dir(*parts[:-1]) / parts[-1]
    if path.exists():
        return path.read_bytes()
    body = get(url, span)
    scratch = path.with_name(f"{path.name}.{os.getpid()}.part")
    scratch.write_bytes(body)
    scratch.replace(path)
    return body


def spans(index: str, wanted: Sequence[str]) -> list[tuple[int, int | None]]:
    """The byte range of the first message matching each regular expression in a GRIB ``.idx`` file.

    Raises ``NotFound`` when a pattern matches nothing, because a missing field must not become a wrong one.
    """
    lines = [line for line in index.splitlines() if line.strip()]
    starts = [int(line.split(":", 2)[1]) for line in lines]
    out = []
    for pattern in wanted:
        found = next((i for i, line in enumerate(lines) if re.search(pattern, line)), None)
        if found is None:
            raise NotFound(f"no message matches {pattern!r}")
        later = [s for s in starts[found + 1 :] if s > starts[found]]
        out.append((starts[found], later[0] - 1 if later else None))
    return out
