"""Download permissive open-source SVG icon & illustration packs for Phase 2 v2 training.

Includes 8 lightweight, verified GitHub SVG packs:
  - twemoji:     Twitter flat vector emojis (~4,000 SVGs)
  - openmoji:    Outlined cartoon/sticker emojis (~9,100 SVGs, color + black separated cleanly)
  - noto:        Google Noto Color Emoji SVGs via svgmoji (~3,600 SVGs)
  - blob:        Google Blobmoji cel-shaded cartoon characters via svgmoji (~2,500 SVGs)
  - lucide:      Crisp geometric thin-stroke icons (~2,100 SVGs)
  - iconpark:    ByteDance multi-tone/filled/outlined icons (~2,600 SVGs)
  - simpleicons: Real brand logos with razor-sharp 90° corners & typography (~3,300 SVGs)
  - phosphor:    Duotone & filled geometric vector icons (~3,000 SVGs)
"""

from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile


SOURCES: dict[str, str] = {
    "twemoji": "https://github.com/jdecked/twemoji/archive/refs/heads/main.zip",
    "openmoji": "https://github.com/hfg-gmuend/openmoji/archive/refs/heads/master.zip",
    "noto": "https://github.com/svgmoji/svgmoji/archive/refs/heads/main.zip",
    "blob": "https://github.com/svgmoji/svgmoji/archive/refs/heads/main.zip",
    "lucide": "https://github.com/lucide-icons/lucide/archive/refs/heads/main.zip",
    "iconpark": "https://github.com/bytedance/IconPark/archive/refs/heads/master.zip",
    "simpleicons": "https://github.com/simple-icons/simple-icons/archive/refs/heads/develop.zip",
    "phosphor": "https://github.com/phosphor-icons/core/archive/refs/heads/main.zip",
}

DEFAULT_SOURCES: list[str] = [
    "twemoji",
    "openmoji",
    "noto",
    "blob",
    "lucide",
    "iconpark",
    "simpleicons",
    "phosphor",
]


def _member_to_filename(name: str, member: str) -> str | None:
    """Filter zip members by pack rules and return collision-free output filename, or None."""
    if not member.lower().endswith(".svg") or member.endswith("/"):
        return None
    norm = member.replace("\\", "/")
    base = os.path.basename(norm)
    if not base:
        return None

    if name == "twemoji":
        return base if "/assets/svg/" in norm else None

    if name == "openmoji":
        if "/color/svg/" in norm:
            return f"color_{base}"
        if "/black/svg/" in norm:
            return f"black_{base}"
        return None

    if name == "noto":
        return base if "/packages/svgmoji__noto/svg/" in norm else None

    if name == "blob":
        return base if "/packages/svgmoji__blob/svg/" in norm else None

    if name == "lucide":
        return base if "/icons/" in norm else None

    if name == "iconpark":
        if "/source/" not in norm:
            return None
        parent = os.path.basename(os.path.dirname(norm))
        return f"{parent}_{base}" if parent else base

    if name == "simpleicons":
        return base if "/icons/" in norm else None

    if name == "phosphor":
        if "/assets/duotone/" in norm:
            return f"duotone_{base}"
        if "/assets/fill/" in norm:
            return f"fill_{base}"
        return None

    return base


def _fetch_zip_bytes(url: str, cache: dict[str, bytes]) -> bytes:
    if url in cache:
        return cache[url]
    print(f"[download] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "TraceCraft-DatasetGen/2.0"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = resp.read()
    cache[url] = data
    return data


def download_pack(
    name: str,
    url: str,
    out_dir: str,
    limit: int = 0,
    zip_cache: dict[str, bytes] | None = None,
) -> int:
    dst_dir = os.path.join(out_dir, name)
    os.makedirs(dst_dir, exist_ok=True)
    cache = zip_cache if zip_cache is not None else {}

    try:
        data = _fetch_zip_bytes(url, cache)
    except Exception as exc:
        print(f"[{name}] WARNING: download failed ({exc}); skipping pack.")
        return 0

    count = 0
    seen: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            out_name = _member_to_filename(name, member)
            if out_name is None or out_name in seen:
                continue
            seen.add(out_name)
            out_path = os.path.join(dst_dir, out_name)
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            count += 1
            if limit > 0 and count >= limit:
                break

    print(f"[{name}] Extracted {count} SVGs -> {dst_dir}")
    return count


def main() -> None:
    p = argparse.ArgumentParser(description="Download open-source SVG packs for Phase 2 v2 training")
    p.add_argument("--out-dir", required=True, help="Target root directory for downloaded SVGs")
    p.add_argument(
        "--sources",
        nargs="+",
        default=DEFAULT_SOURCES,
        choices=list(SOURCES.keys()),
        help="SVG packs to download",
    )
    p.add_argument("--limit", type=int, default=0, help="Optional max SVGs per pack (0 = all)")
    args = p.parse_args()

    zip_cache: dict[str, bytes] = {}
    total = 0
    for src in args.sources:
        total += download_pack(src, SOURCES[src], args.out_dir, limit=args.limit, zip_cache=zip_cache)
    print(f"Done. Total extracted SVGs: {total}")


if __name__ == "__main__":
    main()
