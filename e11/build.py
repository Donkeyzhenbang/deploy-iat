"""Generate E11 from the two audited private E07 ONNX graphs only."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper as H
from onnx import numpy_helper as N

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from precision import LAYERS

graphs = {
    "400x600": "5a9d4012f6274cf1fe51445ae1f7a575c225ff0cf706638a27b3a10c0ba68048",
    "1024x1224": "af076f2db60cce61e4407ca77e82c1b06815406170ff64b6fa732ffe19ac45bc",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def e10(m):
    """Fold channel shifts and use the verified spatial-mean attention path."""
    g = m.graph
    nd = {n.name: n for n in g.node}

    def single(n):
        users = [v for v in g.node if n.output[0] in v.input]
        assert len(users) == 1 and n.output[0] not in [x.name for x in g.output]
        return users[0]

    for br in ("mul_blocks", "add_blocks"):
        for i in range(3):
            pos = nd[f"E07/{br}_{i}"]
            prefix = f"/local_net/{br}/{br}.{i}/"
            shift = nd[prefix + "FoldedSpatialConstant"]
            add1 = single(pos)
            add2 = single(add1)
            assert (
                pos.op_type == "FrgePositionDW3"
                and add1.name == prefix + "Add_1"
                and add2.name == prefix + "Add_2"
            )
            assert (
                add1.input[1] == shift.output[0]
                and add2.input[1] == nd[prefix + "Mul_1"].output[0]
            )
            ins = [pos.input[0], add2.input[1]]
            last = add2
            if i == 2:
                last = single(add2)
                assert (
                    last.op_type == "Add"
                    and last.input[1] == "/local_net/relu/LeakyRelu_output_0"
                )
                ins.append(last.input[1])
            weights = next(list(a.floats) for a in pos.attribute if a.name == "weights")
            offset = N.to_array(shift.attribute[0].t).flatten().tolist()
            # TRT 8.5 clamps nonzero subnormals during Scale parameter conversion.
            import numpy as np

            x = np.array(offset, dtype="f4")
            x = np.where(
                (x != 0) & (np.abs(x) < 2**-24), np.sign(x) * 2**-24, x
            ).astype("f2")
            offset = x.astype("f4").tolist()
            assert len(weights) == 160 and len(offset) == 16
            # Keep the original TensorRT 1x16x1x1 MLP path for the second offset.
            last.CopyFrom(
                H.make_node(
                    "FrgePositionDW3",
                    ins,
                    list(last.output),
                    name=f"E08/{br}_{i}",
                    domain="iat",
                    plugin_version="3",
                    plugin_namespace="",
                    weights=weights + offset + [float(i == 2)],
                )
            )
    a = "/global_net/generator/attn/"
    v = nd[a + "v/MatMul"]
    out = nd[a + "Reshape_4"]
    assert v.input[0] == "/global_net/generator/norm1/LayerNormalization_output_0"
    assert next(o.version for o in m.opset_import if not o.domain) < 18
    g.initializer.append(H.make_tensor("e09_shape", T.INT64, [3], [1, 10, 64]))
    idx = next(i for i, n in enumerate(g.node) if n.name == out.name)
    repl = [
        H.make_node(
            "FrgeSpatialMean64",
            [v.input[0]],
            ["e09_mean"],
            name="E09/Mean",
            domain="iat",
            plugin_version="1",
            plugin_namespace="",
        ),
        H.make_node("MatMul", ["e09_mean", v.input[1]], ["e09_v"], name="E09/V"),
        H.make_node(
            "Expand", ["e09_v", "e09_shape"], list(out.output), name="E09/Expand"
        ),
    ]
    del g.node[idx]
    for node in reversed(repl):
        g.node.insert(idx, node)
    needed = {v.name for v in g.output}
    keep = []
    for n in reversed(g.node):
        if needed.intersection(n.output):
            needed.update(n.input)
            keep.append(n)
    del g.node[:]
    g.node.extend(reversed(keep))
    ini = [x for x in g.initializer if x.name in needed]
    del g.initializer[:]
    g.initializer.extend(ini)
    del g.value_info[:]
    onnx.checker.check_model(m)
    return {n.name for n in g.node}


def rewrite(m, modes):
    assert modes and set(modes) <= set("fmvcg")
    g = m.graph
    nd = {n.name: n for n in g.node}
    added = []

    def replace(name, k, inputs=None):
        n = nd[name]
        w = next((list(a.floats) for a in n.attribute if a.name == "weights"), [])
        assert len(w) == {1: 97, 2: 177, 3: 0, 4: 0, 5: 97, 6: 97}[k]
        n.CopyFrom(
            H.make_node(
                "FrgeLocal11",
                list(n.input) if inputs is None else inputs,
                list(n.output),
                name=name,
                domain="iat",
                plugin_version="1",
                plugin_namespace="",
                values=[float(k)] + w + [0.0] * (177 - len(w)),
            )
        )
        if k in (3, 4):
            added.append(name)

    if "f" in modes or "v" in modes:
        replace(
            "E02/FsaResidual",
            6 if "f" in modes and "v" in modes else 1 if "f" in modes else 5,
        )
    if "m" in modes:
        replace("E08/mul_blocks_2", 2)
    x = nd["E02/FsaResidual"].output[0]
    p = "/local_net/snr_gate/"
    if "c" in modes:
        replace(p + "Abs", 3, [x])
    if "g" in modes:
        replace(p + "Mul_1", 4, [x, nd[p + "estimator/estimator.2/Conv"].output[0]])
    need = {o.name for o in g.output}
    keep = []
    for n in reversed(g.node):
        if need.intersection(n.output):
            need.update(n.input)
            keep.append(n)
    del g.node[:]
    g.node.extend(reversed(keep))
    ini = [a for a in g.initializer if a.name in need]
    del g.initializer[:]
    g.initializer.extend(ini)
    onnx.checker.check_model(m)
    return added


def generate(size, modes):
    src = root / "graphs" / ("fold_" + size + ".onnx")
    if sha(src) != graphs[size]:
        raise ValueError(
            "Unknown E07 graph. Revalidate attention, precision guards and SNR constants first."
        )
    m = onnx.load(str(src))
    names = e10(m)
    add = rewrite(m, modes)
    rules = []
    for item in LAYERS:
        name, precision = item.replace("E07/", "E08/").rsplit(":", 1)
        if name in names:
            rules.append(name + ":" + precision)
        elif "/attn/" not in name:
            raise ValueError(name)
    rules += ["E09/Mean:fp32", "E09/V:fp32"] + [n + ":fp16" for n in add]
    return m, ",".join(rules)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("size", choices=graphs)
    p.add_argument(
        "--modes",
        default="fmvcg",
        help="Ablation flags f m v c g. Custom builds use separate directories.",
    )
    p.add_argument(
        "--pair",
        action="store_true",
        help="Experimental E12 paired depthwise kernel, fmvcg only",
    )
    p.add_argument("--trtexec", default="/usr/src/tensorrt/bin/trtexec")
    p.add_argument(
        "--timing-cache",
        type=Path,
        help="Optional known-compatible timing cache, copied before use",
    )
    a = p.parse_args()
    if not __debug__ or not a.modes or not set(a.modes) <= set("fmvcg"):
        p.error("Use normal Python with valid modes")
    model, rules = generate(a.size, a.modes)
    variant = "e11"
    if a.pair:
        if a.modes != "fmvcg":
            p.error("Pair requires E11 fmvcg")
        from e12.merge import merge

        merge(model)
        rules = rules.replace("E08/mul_blocks_0:fp16", "E12/Twin:fp16").replace(
            "E08/add_blocks_0:fp16,", ""
        )
        variant = "e12"
    folder = root / "engines" / (variant + "_" + a.modes + "_" + a.size)
    folder.parent.mkdir(exist_ok=True)
    if folder.exists():
        p.error("Output exists. Retain it and build into a fresh tree.")
    lib = root / ("e12/pair.so" if a.pair else "e11/liblocal.so")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        d = Path(tmp)
        graph = d / "model.onnx"
        onnx.save(model, str(graph))
        plan = d / "model.engine"
        cmd = [
            a.trtexec,
            "--onnx=" + str(graph),
            "--saveEngine=" + str(plan),
            "--workspace=1024",
            "--fp16",
            "--noTF32",
            "--profilingVerbosity=detailed",
            "--buildOnly",
            "--precisionConstraints=obey",
            "--layerPrecisions=" + rules,
            "--layerOutputTypes=" + rules,
        ]
        if a.timing_cache:
            cache = d / "timing.cache"
            cache.write_bytes(a.timing_cache.read_bytes())
            cmd.append("--timingCacheFile=" + str(cache))
        subprocess.run(cmd, env=dict(os.environ, LD_PRELOAD=str(lib)), check=True)
        if not plan.stat().st_size:
            raise RuntimeError("Empty engine")
        record = {
            "graph": sha(graph),
            "parent": graphs[a.size],
            "plugin": sha(lib),
            "engine": sha(plan),
            "modes": a.modes,
        }
        (d / "build.json").write_text(json.dumps(record, indent=2))
        d.rename(folder)


if __name__ == "__main__":
    main()
