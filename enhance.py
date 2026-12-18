"""Run one persistent FRGE session for a batch of same-size images."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("output", type=Path, help="new output directory")
p.add_argument("images", type=Path, nargs="+")
p.add_argument("--warmup", type=int, default=1)
a = p.parse_args()
root = Path(__file__).resolve().parent
files = [v.resolve(strict=True) for v in a.images]
if a.output.exists() or a.warmup < 1:
    p.error("Use a new output directory and positive warmup count")
if any("\n" in str(v) or "\r" in str(v) for v in files) or len(
    {v.stem for v in files}
) != len(files):
    p.error("Input names must have distinct stems and no newline")
sizes = set()
for v in files:
    with Image.open(v) as im:
        sizes.add(im.size)
if len(sizes) != 1 or not sizes <= {(600, 400), (1224, 1024)}:
    p.error(
        "Batch must be all 600x400 or all 1224x1024 (width x height); no resizing is applied"
    )
w, h = sizes.pop()
engine = root / "engines" / (f"fold_{h}x{w}.engine")
env = dict(os.environ, LD_PRELOAD=str(root / "libiat_fsa_half2.so"))
position = root / "libfrge_position_v1.so"
env["LD_PRELOAD"] += ":" + str(position)
a.output.resolve().parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
    f.write("".join(str(v) + "\n" for v in files))
    f.flush()
    subprocess.run(
        [
            root / "frge_app_fastpng",
            engine,
            str(h),
            str(w),
            f.name,
            a.output.resolve(),
            str(a.warmup),
        ],
        env=env,
        check=True,
    )
