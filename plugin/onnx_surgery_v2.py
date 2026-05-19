"""
ONNX Graph Surgery v2: Replace attention patterns with FusedLinearProj.
Weights passed as additional initializer inputs (TRT standard way).
"""

import sys, struct
import onnx
import numpy as np
from onnx import helper, numpy_helper, TensorProto


def find_patterns(graph):
    nodes = graph.node
    init_names = {i.name for i in graph.initializer}
    patterns = []
    for i in range(len(nodes) - 6):
        n = nodes[i:i+7]
        if not all([
            n[0].op_type == 'Reshape', n[1].op_type == 'Transpose',
            n[2].op_type == 'MatMul',  n[3].op_type == 'Mul',
            n[4].op_type == 'Add',     n[5].op_type == 'Reshape',
            n[6].op_type == 'Transpose',
        ]): continue
        connected = all(n[j].output[0] == n[j+1].input[0] for j in range(6))
        if not connected: continue
        if n[2].input[1] not in init_names: continue
        patterns.append(i)
    return patterns


def fuse_model(model, output_path):
    graph = model.graph
    init_map = {i.name: i for i in graph.initializer}
    patterns = find_patterns(graph)
    print(f"Found {len(patterns)} patterns")

    nodes_to_remove = set()
    new_nodes = []
    new_inits = []

    for pat_idx in reversed(patterns):
        n = graph.node[pat_idx:pat_idx+7]
        first_input = n[0].input[0]
        last_output = n[6].output[0]

        # Extract weight [C, OC], gamma [OC], bias [OC]
        w = numpy_helper.to_array(init_map[n[2].input[1]])
        inC, outC = w.shape[0], w.shape[1]

        # Gamma
        mul_node = n[3]
        gamma_name = mul_node.input[1] if mul_node.input[0] == n[2].output[0] else mul_node.input[0]
        gamma = numpy_helper.to_array(init_map[gamma_name]) if gamma_name in init_map else np.ones(outC, np.float32)
        gamma = gamma.astype(np.float32).flatten()

        # Bias
        add_node = n[4]
        bias_name = add_node.input[1] if add_node.input[0] == n[3].output[0] else add_node.input[0]
        bias = numpy_helper.to_array(init_map[bias_name]) if bias_name in init_map else np.zeros(outC, np.float32)
        bias = bias.astype(np.float32).flatten()

        base = f"plugin_{pat_idx}"

        # Create FP16 weight/gamma/bias as initializers
        w_init = helper.make_tensor(f"{base}_w", TensorProto.FLOAT16,
                                     w.shape, w.astype(np.float16).tobytes(), raw=True)
        g_init = helper.make_tensor(f"{base}_g", TensorProto.FLOAT16,
                                     [len(gamma)], gamma.astype(np.float16).tobytes(), raw=True)
        b_init = helper.make_tensor(f"{base}_b", TensorProto.FLOAT16,
                                     [len(bias)], bias.astype(np.float16).tobytes(), raw=True)
        new_inits.extend([w_init, g_init, b_init])

        # Plugin node: input + 3 weight inputs → output
        plugin_node = helper.make_node(
            'FusedLinearProj',
            inputs=[first_input, f"{base}_w", f"{base}_g", f"{base}_b"],
            outputs=[last_output],
            name=base,
            domain='',
        )

        # Add required TRT plugin attributes
        plugin_node.attribute.append(helper.make_attribute('plugin_namespace', ''))
        plugin_node.attribute.append(helper.make_attribute('plugin_version', '1'))
        plugin_node.attribute.append(helper.make_attribute('in_channels', inC))
        plugin_node.attribute.append(helper.make_attribute('out_channels', outC))

        for j in range(pat_idx, pat_idx+7):
            nodes_to_remove.add(graph.node[j].name)

        new_nodes.append(plugin_node)
        print(f"  [{pat_idx:3d}] {n[0].name[:30]} -> {n[6].name[:30]}  C={inC}->{outC}")

    # Rebuild
    remaining = [n for n in graph.node if n.name not in nodes_to_remove]
    remaining.extend(new_nodes)
    graph.ClearField('node')
    graph.node.extend(remaining)
    graph.initializer.extend(new_inits)

    # Strip external data refs from new initializers (embed data directly)
    onnx.save(model, output_path)
    print(f"\nSaved: {output_path}")
    print(f"  Removed: {len(nodes_to_remove)}, Added: {len(new_nodes)}")
    return True


if __name__ == '__main__':
    inp = sys.argv[1] if len(sys.argv) > 1 else 'iat_final.onnx'
    out = sys.argv[2] if len(sys.argv) > 2 else 'iat_fused_v2.onnx'
    print(f"Loading: {inp}")
    m = onnx.load(inp, load_external_data=False)
    fuse_model(m, out)
