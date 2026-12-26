"""Verify a clean distribution using only the standard library."""
import argparse
import hashlib
from pathlib import Path
import re
import stat
import struct
import zlib


ROOT = Path(__file__).absolute().parents[1]
LOCAL = {"images", "annotations", "weights", "manifests"}
# Generic indicators only. Do not put private locations or account names in this file.
PATTERNS = {
    "absolute path": r"(?i)(?:\b[a-z]:[\\/]|/(?:home|users|mnt|srv|private|root|volumes|media)/)",
    "contact": r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
    "network address": r"(?i)\b(?:https?|ftp|ssh|s3)://|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    "location field": r"(?i)\b(?:gps(?:latitude|longitude)?|latitude|longitude|epsg|utm)\b",
    "source name": r"(?i)\b(?:IMG|DJI)_\d{3,}|\d{3,}\.(?:tiff?|jpe?g|png)\b",
    "credential": r"(?i)(?:gh[pousr]_|github_pat_|sk-|AKIA|hf_)[a-z0-9_]{12,}|"
                  r"-----BEGIN [\w ]*PRIVATE KEY-----|Bearer\s+[a-z0-9._-]{12,}",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def no_links(path):
    mode = path.lstat()
    require(not stat.S_ISLNK(mode.st_mode) and
            not (getattr(mode, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
            "Links and reparse points are outside the distribution")


def manifest(root):
    path = root / "SHA256SUMS"
    no_links(path)
    entries = {}
    for line in path.read_text(encoding="utf8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_./-]+)", line)
        require(match, "Malformed checksum entry")
        digest, name = match.groups()
        parts = name.split("/")
        require(all(p not in ("", ".", "..") for p in parts) and
                parts[0].lower() not in LOCAL | {".git", "logs", "sha256sums"},
                "Unsafe checksum path")
        require(name not in entries, "Duplicate checksum path")
        entries[name] = digest
    require(entries and len({n.casefold() for n in entries}) == len(entries),
            "Empty or ambiguous checksum list")
    return entries


def inspect_tree(root, expected):
    """Check the working tree only. Never read Git internals or private inputs."""
    def walk(folder):
        for item in folder.iterdir():
            no_links(item)
            name = item.relative_to(root).as_posix()
            if name == ".git":
                continue
            if name in LOCAL:
                require(item.is_dir() and not any(item.iterdir()), "Local input directory is not empty")
            elif item.is_dir():
                require(any(p.startswith(name + "/") for p in expected), "Unlisted directory")
                walk(item)
            else:
                require(item.is_file() and name in expected, "Unlisted file")

    walk(root)
    allowed = {line[2:] for line in (root / ".gitignore").read_text(encoding="utf8").splitlines()
               if line.startswith("!/") and not line.endswith("/")}
    require(allowed == expected, "Git allowlist and checksums differ")


SAMPLES = {f"samples/{role}/sample_{i:02}.png"
           for role in ("images", "masks") for i in range(1, 21)}


def check_sample(name, data):
    """Check the exact PNG layout used here, including unfiltered scanlines."""
    mask = name.startswith("samples/masks/")
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG signature in {name}")
    pos = 8
    for kind in (b"IHDR", b"IDAT", b"IEND"):
        require(pos + 12 <= len(data), f"Truncated PNG in {name}")
        size = int.from_bytes(data[pos:pos + 4], "big")
        end = pos + 8 + size
        require(end + 4 <= len(data) and data[pos + 4:pos + 8] == kind,
                f"Unexpected PNG chunk or metadata in {name}")
        payload = data[pos + 8:end]
        require(zlib.crc32(data[pos + 4:end]) == int.from_bytes(data[end:end + 4], "big"),
                f"Invalid PNG checksum in {name}")
        if kind == b"IHDR":
            require(payload == struct.pack(">IIBBBBB", 1024, 1024, 8, 0 if mask else 2, 0, 0, 0),
                    f"Unexpected dimensions or encoding in {name}")
        elif kind == b"IDAT":
            stride = 1 + 1024 * (1 if mask else 3)
            decoder = zlib.decompressobj()
            raw = decoder.decompress(payload, stride * 1024 + 1)
            require(decoder.eof and not decoder.unused_data and len(raw) == stride * 1024
                    and not any(raw[::stride]), f"Unexpected PNG scanlines in {name}")
            if mask:
                require(max(raw) <= 4, f"Unexpected mask class in {name}")
        else:
            require(size == 0, f"Nonempty PNG end chunk in {name}")
        pos = end + 4
    require(pos == len(data), f"Trailing data in {name}")


def verify(root, release=False):
    no_links(root)
    entries = manifest(root)
    require({k for k in entries if k.startswith("samples/")} == SAMPLES | {"samples/README.md"},
            "Expected the sample guide and 20 named image-mask pairs")
    if release:
        inspect_tree(root, set(entries) | {"SHA256SUMS"})
    for name, digest in entries.items():
        path = root
        for component in name.split("/"):
            path = path / component
            no_links(path)
        require(path.is_file(), "Expected a regular file")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f"Checksum mismatch for {name}")
        if release:
            if name in SAMPLES:
                check_sample(name, data)
                continue
            content = data.decode("utf8")
            require("\x00" not in content, f"Binary content in {name}")
            if name == "analysis/check_files.py":
                # Exclude the literal search vocabulary in this script.
                content = content.split("PATTERNS = {", 1)[0] + content.split("\n}", 1)[1]
            # A pinned four-part wheel version is not a network address.
            if name == "requirements-training.txt":
                content = re.sub(r"(?m)^opencv-python-headless==\d+(?:\.\d+){3}$", "", content)
            # Permit only the institutional contact and official data licence links.
            if name == "DATA_ACCESS.md":
                address = "hyyjs_guet" + "@126.com"
                content = content.replace(f"[{address}](mailto:{address})", "")
            if name == "DATA_TERMS.md":
                base = "https" + "://creativecommons.org/licenses/by/4.0/"
                for url in (base, base + "legalcode"):
                    content = content.replace(f"]({url})", "]")
            for reason, pattern in PATTERNS.items():
                require(not re.search(pattern, content), f"Review {reason} in {name}")
    return len(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true",
                        help="Also inspect unlisted files, local inputs and disclosure indicators")
    args = parser.parse_args()
    try:
        count = verify(ROOT, args.release)
    except (ValueError, OSError, zlib.error) as exc:
        raise SystemExit(f"Check failed: {exc}") from exc
    print(f"Checked {count} distributed files.")
    if args.release:
        print("Working tree checks passed. Git history and disclosure approval require separate review.")
