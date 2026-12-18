"""Combine only the two sibling DW3 nodes of the fixed E11 graph."""

import onnx
from onnx import helper as H


def merge(m):
    g = m.graph
    ns = [
        next(x for x in g.node if x.name == "E08/" + b + "_blocks_0")
        for b in ("mul", "add")
    ]
    assert ns[0].input[0] == ns[1].input[0]
    w = []
    for n in ns:
        assert (
            n.op_type == "FrgePositionDW3" and len(n.input) == 2 and len(n.output) == 1
        )
        a = next(list(f.floats) for f in n.attribute if f.name == "weights")
        assert len(a) == 177 and a[-1] == 0
        w += a
    node = H.make_node(
        "FrgeTwinDW",
        [ns[0].input[0], ns[0].input[1], ns[1].input[1]],
        [n.output[0] for n in ns],
        domain="iat",
        plugin_version="1",
        plugin_namespace="",
        name="E12/Twin",
        weights=w,
    )
    todo = [n for n in g.node if n.name not in {x.name for x in ns}] + [node]
    ready = {x.name for x in list(g.input) + list(g.initializer)} | {""}
    ordered = []
    while todo:
        x = next(x for x in todo if ready.issuperset(x.input))
        ordered.append(x)
        ready.update(x.output)
        todo.remove(x)
    del g.node[:]
    g.node.extend(ordered)
    onnx.checker.check_model(m)
