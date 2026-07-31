"""Extract one directory from a remote ZIP with HTTP range requests."""

from __future__ import annotations

import argparse
import binascii
from pathlib import Path, PurePosixPath
import struct
import urllib.request
import zlib


_EOCD_SIGNATURE = b"PK\x05\x06"
_CENTRAL_SIGNATURE = b"PK\x01\x02"
_LOCAL_SIGNATURE = b"PK\x03\x04"


def _request(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    method: str = "GET",
) -> bytes | tuple[bytes, object]:
    headers = {}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    request = urllib.request.Request(url, headers=headers, method=method)
    with urllib.request.urlopen(request) as response:
        payload = response.read()
        return payload, response.headers


def _archive_size(url: str) -> int:
    _, headers = _request(url, method="HEAD")
    length = headers.get("Content-Length")
    if length is None:
        raise RuntimeError("Remote ZIP response has no Content-Length")
    return int(length)


def _range(url: str, start: int, end: int) -> bytes:
    payload, headers = _request(url, byte_range=(start, end))
    if len(payload) != end - start + 1:
        raise RuntimeError(
            f"HTTP range returned {len(payload)} bytes, expected {end - start + 1}",
        )
    content_range = headers.get("Content-Range")
    if content_range is None:
        raise RuntimeError("Remote server ignored the HTTP Range header")
    return payload


def _parse_central(
    central: bytes,
    entry_count: int | None = None,
) -> list[tuple[str, int, int, int, int]]:
    entries: list[tuple[str, int, int, int, int]] = []
    cursor = 0
    while cursor < len(central) and (
        entry_count is None or len(entries) < entry_count
    ):
        if central[cursor:cursor + 4] != _CENTRAL_SIGNATURE:
            raise RuntimeError("Malformed ZIP central directory")
        header = struct.unpack_from("<4s6H3L5H2L", central, cursor)
        name_length = int(header[10])
        extra_length = int(header[11])
        comment_length = int(header[12])
        name = central[
            cursor + 46:cursor + 46 + name_length
        ].decode("utf-8")
        entries.append((
            name,
            int(header[4]),
            int(header[8]),
            int(header[7]),
            int(header[16]),
        ))
        cursor += 46 + name_length + extra_length + comment_length
    return entries


def _central_entries(
    url: str,
    archive_size: int,
) -> list[tuple[str, int, int, int, int]]:
    tail_size = min(archive_size, 1024 * 1024)
    tail = _range(url, archive_size - tail_size, archive_size - 1)
    eocd = tail.rfind(_EOCD_SIGNATURE)
    if eocd < 0:
        raise RuntimeError("ZIP end-of-central-directory record was not found")
    fields = struct.unpack_from("<4s4H2LH", tail, eocd)
    entry_count = int(fields[4])
    central_size = int(fields[5])
    central_offset = int(fields[6])
    central = _range(
        url,
        central_offset,
        central_offset + central_size - 1,
    )
    return _parse_central(central, entry_count)


def _extract_entry_from_span(
    span: bytes,
    span_offset: int,
    entry: tuple[str, int, int, int, int],
    output_root: Path,
) -> Path:
    name, method, compressed_size, expected_crc, local_offset = entry
    relative_offset = local_offset - span_offset
    fixed = span[relative_offset:relative_offset + 30]
    if fixed[:4] != _LOCAL_SIGNATURE:
        raise RuntimeError(f"Malformed local ZIP header for {name}")
    local = struct.unpack("<4s5H3L2H", fixed)
    name_length = int(local[9])
    extra_length = int(local[10])
    data_offset = relative_offset + 30 + name_length + extra_length
    compressed = span[data_offset:data_offset + compressed_size]
    if len(compressed) != compressed_size:
        raise RuntimeError(f"Remote span ended inside ZIP member {name}")
    if method == 0:
        payload = compressed
    elif method == 8:
        payload = zlib.decompress(compressed, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {method}: {name}")
    if binascii.crc32(payload) & 0xFFFFFFFF != expected_crc:
        raise RuntimeError(f"CRC mismatch while extracting {name}")

    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"Unsafe ZIP member path: {name}")
    destination = output_root.joinpath(*relative.parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("prefix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--central-file", type=Path)
    parser.add_argument("--span-file", type=Path)
    parser.add_argument("--span-offset", type=int)
    args = parser.parse_args()

    normalized_prefix = args.prefix.strip("/") + "/"
    if (args.central_file is None) != (args.span_file is None):
        raise ValueError("--central-file and --span-file must be supplied together")
    if args.span_file is not None and args.span_offset is None:
        raise ValueError("--span-offset is required with --span-file")
    all_entries = (
        _parse_central(args.central_file.read_bytes())
        if args.central_file is not None
        else _central_entries(args.url, _archive_size(args.url))
    )
    entries = [
        entry for entry in all_entries
        if entry[0].startswith(normalized_prefix)
        and not entry[0].endswith("/")
    ]
    if not entries:
        raise RuntimeError(f"No ZIP entries matched {normalized_prefix!r}")
    entries.sort(key=lambda entry: entry[4])
    if args.span_file is not None:
        span_start = int(args.span_offset)
        span = args.span_file.read_bytes()
    else:
        span_start = entries[0][4]
        last = entries[-1]
        # Local filename/extra fields are small.  The extra 64 KiB avoids one
        # connection per member while keeping a directory-sized range request.
        span_end = last[4] + last[2] + 65536
        span = _range(args.url, span_start, span_end)
    for index, entry in enumerate(entries, start=1):
        destination = _extract_entry_from_span(
            span,
            span_start,
            entry,
            args.output,
        )
        print(f"[{index}/{len(entries)}] {destination}")


if __name__ == "__main__":
    main()
