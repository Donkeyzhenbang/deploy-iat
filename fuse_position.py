"""Fuse position convolutions in an FRGE E06 graph with the FSA plugin."""

import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

if len(sys.argv) != 3:
    raise SystemExit("usage: fuse_position.py e06.onnx fold.onnx")
m = onnx.load(sys.argv[1])
nodes = {n.name: n for n in m.graph.node}
ini = {v.name: numpy_helper.to_array(v) for v in m.graph.initializer}
removed = set()
for b in ("mul_blocks", "add_blocks"):
    for i in range(3):
        base = "/local_net/%s/%s.%d/" % (b, b, i)
        conv = nodes[base + "pos_embed/Conv"]
        add = nodes[base + "Add"]
        a = {v.name: helper.get_attribute_value(v) for v in conv.attribute}
        assert (
            a["group"] == 16
            and a["pads"] == [1] * 4
            and a["strides"] == [1, 1]
            and a["dilations"] == [1, 1]
        )
        assert set(add.input) == {conv.input[0], conv.output[0]}
        assert sum(conv.output[0] in n.input for n in m.graph.node) == 1
        w, bias = (ini[k] for k in conv.input[1:])
        assert w.shape == (16, 1, 3, 3) and bias.shape == (16,)
        name = "E07/%s_%d" % (b, i)
        add.CopyFrom(
            helper.make_node(
                "FrgePositionDW3",
                [conv.input[0]],
                list(add.output),
                domain="iat",
                name=name,
                plugin_namespace="",
                plugin_version="1",
                weights=np.r_[w.ravel(), bias].tolist(),
            )
        )
        removed.add(conv.name)
kept = [n for n in m.graph.node if n.name not in removed]
del m.graph.node[:]
m.graph.node.extend(kept)
used = {k for n in kept for k in n.input}
init = [v for v in m.graph.initializer if v.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(init)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
