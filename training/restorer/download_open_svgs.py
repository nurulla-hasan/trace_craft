"""Download permissive open-source SVG icon packs (Twemoji, OpenMoji, Lucide) for Phase 2 training."""

from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile


SOURCES = {
    "twemoji": "https://github.com/jdecked/twemoji/archive/refs/heads/main.zip",
    "openmoji": "https://github.com/hfg-gmuend/openmoji/archive/refs/heads/master.zip",
    "lucide": "https://github.com/lucide-icons/lucide/archive/refs/heads/main.zip",
}


def download_pack(name: str, url: str, out_dir: str, limit: int = 0) -> int:
    dst_dir = os.path.join(out_dir, name)
    os.makedirs(dst_dir, exist_ok=True)
    print(f"[{name}] Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "TraceCraft-DatasetGen/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()

    count = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            if not member.lower().endswith(".svg") or member.endswith("/"):
                continue
            if name == "twemoji" and "/assets/svg/" not in member:
                continue
            if name == "openmoji" and "/color/svg/" not in member and "/black/svg/" not in member:
                continue
            if name == "lucide" and "/icons/" not in member:
                continue
            base = os.path.basename(member)
            out_path = os.path.join(dst_dir, base)
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            count += 1
            if limit > 0 and count >= limit:
                break
    print(f"[{name}] Extracted {count} SVGs -> {dst_dir}")
    return count


def main() -> None:
    p = argparse.ArgumentParser(description="Download open-source SVG icon packs for training")
    p.add_argument("--out-dir", required=True, help="Target root directory for downloaded SVGs")
    p.add_argument(
        "--sources",
        nargs="+",
        default=["twemoji", "openmoji", "lucide"],
        choices=list(SOURCES.keys()),
        help="SVG packs to download",
    )
    p.add_argument("--limit", type=int, default=0, help="Optional max SVGs per pack (0 = all)")
    args = p.parse_args()

    total = 0
    for src in args.sources:
        total += download_pack(src, SOURCES[src], args.out_dir, limit=args.limit)
    print(f"Done. Total extracted SVGs: {total}")


if __name__ == "__main__":
    main()
