"""Build a fixed-shape TensorRT 8 engine from a private FRGE deployment graph."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from precision import LAYERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["400x600", "1024x1224"])
    parser.add_argument("--trtexec", default="/usr/src/tensorrt/bin/trtexec")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    graph = root / "graphs" / f"fold_{args.size}.onnx"
    fsa = root / "libiat_fsa_half2.so"
    position = root / "libfrge_position_v1.so"
    for path in (graph, fsa, position):
        if not path.is_file():
            parser.error(f"Required file missing: {path}")

    engine = root / "engines" / f"{graph.stem}.engine"
    engine.parent.mkdir(exist_ok=True)
    layers = ",".join(LAYERS)
    with tempfile.TemporaryDirectory(dir=engine.parent) as work:
        temp = Path(work) / engine.name
        subprocess.run(
            [
                args.trtexec,
                f"--onnx={graph}",
                f"--saveEngine={temp}",
                "--workspace=1024",
                "--fp16",
                "--noTF32",
                "--buildOnly",
                "--precisionConstraints=obey",
                f"--plugins={fsa}",
                f"--layerPrecisions={layers}",
                f"--layerOutputTypes={layers}",
            ],
            env=dict(os.environ, LD_PRELOAD=str(position)),
            check=True,
        )
        if not temp.stat().st_size:
            raise RuntimeError("Empty TensorRT engine")
        temp.replace(engine)


if __name__ == "__main__":
    main()
