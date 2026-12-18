"""Batch-1 inference with a persistent TensorRT context, bounded PNG pipeline."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, JpegImagePlugin


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path, help="new output directory")
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument(
        "--pair", action="store_true", help="Use the separate paired depthwise engine"
    )
    p.add_argument("--serial", action="store_true", help="no lookahead")
    p.add_argument("--decoder", choices=["auto", "cv", "pinned", "nv"], default="auto")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--modes", default="fmvcg", help="match the engine build flags")
    a = p.parse_args()
    if not a.modes or not set(a.modes) <= set("fmvcg"):
        p.error("Invalid modes")
    files = [f.resolve(strict=True) for f in a.images]
    if a.output.exists() or a.warmup < 1:
        p.error("Use a new output directory and positive warmup count")
    if len({f.stem for f in files}) != len(files) or any(
        "\n" in str(f) or "\r" in str(f) for f in files
    ):
        p.error("Use distinct file stems and no newlines")
    sizes = set()
    compatible = (Path(__file__).resolve().parent / "app_pinned").is_file()
    for f in files:
        with Image.open(f) as im:
            sizes.add(im.size)
            upright = im.getexif().get(274, 1) == 1
            if im.format == "PNG":
                with f.open("rb") as header:
                    ihdr = header.read(29)
                direct = (
                    len(ihdr) == 29
                    and ihdr[24:26] == bytes([8, 2])
                    and ihdr[28] == 0
                    and "transparency" not in im.info
                )
            else:
                direct = (
                    im.format == "JPEG"
                    and im.mode == "RGB"
                    and "jfif" in im.info
                    and not im.info.get("progressive")
                    and JpegImagePlugin.get_sampling(im) == 2
                )
            compatible = compatible and direct and upright
            if a.decoder not in ("auto", "cv") and not upright:
                p.error("Use cv for EXIF rotation")
            if a.decoder == "nv" and (
                im.format != "JPEG"
                or JpegImagePlugin.get_sampling(im) != 2
                or im.info.get("progressive")
                or "jfif" not in im.info
            ):
                p.error("NV requires baseline JFIF 4:2:0")
    if len(sizes) != 1 or not sizes <= {(600, 400), (1224, 1024)}:
        p.error("Use one batch of either 600x400 or 1224x1024 images")
    if a.decoder == "auto":
        a.decoder = "pinned" if compatible else "cv"
    w, h = sizes.pop()
    here = Path(__file__).resolve().parent
    variant = "e12" if a.pair else "e11"
    folder = here.parent / "engines" / f"{variant}_{a.modes}_{h}x{w}"
    engine, lib = (
        folder / "model.engine",
        (here.parent / "e12/pair.so" if a.pair else here / "liblocal.so"),
    )
    receipt = json.loads((folder / "build.json").read_text())
    if (
        receipt["modes"] != a.modes
        or receipt["engine"] != sha(engine)
        or receipt["plugin"] != sha(lib)
    ):
        p.error("Engine or plugin differs from build record")
    a.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    print(
        f"{variant.upper()} {h}x{w} decoder={a.decoder} overlap={not a.serial}",
        flush=True,
    )
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
        f.write("".join(str(v) + "\n" for v in files))
        f.flush()
        subprocess.run(
            [
                here / ("app_" + a.decoder),
                engine,
                str(h),
                str(w),
                f.name,
                a.output.resolve(),
                str(a.warmup),
                str(int(not a.serial)),
                str(int(a.decoder == "nv")),
            ],
            env=dict(os.environ, LD_PRELOAD=str(lib)),
            check=True,
        )


if __name__ == "__main__":
    main()
