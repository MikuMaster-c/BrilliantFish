"""Fetch only fixed-size, pinned CC0 data samples. Never fall back to a full dump."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

SIZE = 2 * 1024**2
SOURCES = {
    "puzzles": (
        "https://database.lichess.org/lichess_db_puzzle.csv.zst",
        "26fac89ca7ba69ccabaa6371b5c0ffc728b7983678760be08613f168c1303de8",
    ),
    "standard": (
        "https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst",
        "93e12930ac3bda3666c1c4e614d30498b1b578849f00b6eb84fee863516cf234",
    ),
}
EXTENSION = {
    f"standard-{month}": (
        f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst",
        pin,
    )
    for month, pin in [
        ("2026-10", "d58c5b686f7cf0a495ffd9398bbaffd44ead8e9a39c6bafa93401d0ba20cdee6"),
        ("2026-08", "c7eec4bdb3690ce617b0e39d086cdd9ffdb7ec0e630f94cf3ec08c590cb8eda0"),
        ("2026-07", "05f090d1db000d9d339c427364e6592a2381ba2a7ac8e5e96ec66d06334fc285"),
        ("2026-09", "1ab89365391bdad0d71cc9f85ba5193470de61f956f7141962ac9d441a975098"),
    ]
}


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def protect_outputs(output: Path, *sources: Path) -> None:
    """Prevent replacement of an input, executable or companion manifest."""
    protected = {item.resolve() for item in sources}
    if {output.resolve(), output.with_suffix(".manifest.json").resolve()} & protected:
        raise ValueError("output or its manifest conflicts with an input")


def write_bytes(path: Path, data: bytes) -> None:
    """Replace only after a complete write. Keep temporary files beside the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    write_bytes(
        path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    )


def fetch_samples(directory: Path, *, extension: bool = False) -> dict:
    manifest = {}
    sources = EXTENSION if extension else SOURCES
    for name, (url, sha) in sources.items():
        target = directory / f"{name}.part.zst"
        if target.exists():
            if target.stat().st_size != SIZE or digest(target) != sha:
                raise ValueError(f"Unexpected local file, refusing to overwrite {target}.")
        else:
            req = Request(
                url,
                headers={
                    "Range": f"bytes=0-{SIZE - 1}",
                    "Accept-Encoding": "identity",
                    "User-Agent": "BrilliantFish/0.1 (+https://github.com/MikuMaster-c/BrilliantFish)",
                },
            )
            with urlopen(req, timeout=40) as res:
                if res.status != 206 or not res.headers.get("Content-Range", "").startswith(
                    f"bytes 0-{SIZE - 1}/"
                ):
                    raise ValueError(f"{name}: server did not return the exact requested range")
                data = res.read(SIZE + 1)
            if len(data) != SIZE or hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(
                    f"{name}: upstream changed, review new data before changing the pin"
                )
            write_bytes(target, data)
        manifest[name] = {
            "url": url,
            "file": target.name,
            "bytes": SIZE,
            "sha256": sha,
            "license": "CC0-1.0",
        }
    write_json(directory / ("extension.json" if extension else "manifest.json"), manifest)
    return manifest
