"""
ONNX Graph Surgery: Replace 7-op attention patterns with FusedLinearProj plugin nodes.

Pattern: Reshape -> Transpose -> MatMul -> Mul -> Add -> Reshape -> Transpose
Replace with: FusedLinearProj (custom TRT plugin)

Usage: python3 onnx_surgery.py [input.onnx] [output.onnx]
"""

import sys
import onnx
import numpy as np
from onnx import helper, numpy_helper


def find_7op_patterns(graph):
    """Find Reshape->Transpose->MatMul->Mul->Add->Reshape->Transpose patterns."""
    nodes = graph.node
    init_names = {i.name for i in graph.initializer}
    patterns = []

    for i in range(len(nodes) - 6):
        n = nodes[i:i+7]
        if not all([
            n[0].op_type == 'Reshape',
            n[1].op_type == 'Transpose',
            n[2].op_type == 'MatMul',
            n[3].op_type == 'Mul',
            n[4].op_type == 'Add',
            n[5].op_type == 'Reshape',
            n[6].op_type == 'Transpose',
        ]):
            continue

        # Verify connectivity
        connected = all(n[j].output[0] == n[j+1].input[0] for j in range(6))
        if not connected:
            continue

        # MatMul's second input must be a weight initializer
        if n[2].input[1] not in init_names:
            continue

        patterns.append(i)

    return patterns


def replace_patterns(model, output_path):
    """Replace found patterns with FusedLinearProj plugin nodes."""
    graph = model.graph
    init_map = {i.name: i for i in graph.initializer}

    patterns = find_7op_patterns(graph)
    print(f"Found {len(patterns)} patterns to fuse")

    if not patterns:
        print("No patterns found. Exiting.")
        return False

    nodes_to_remove = set()
    input_names_to_remove = set()
    plugin_nodes = []

    for pat_idx in reversed(patterns):
        n = graph.node[pat_idx:pat_idx+7]

        first_input = n[0].input[0]       # Input to Reshape
        last_output = n[6].output[0]       # Output from last Transpose

        # Extract weights
        weight_name = n[2].input[1]
        weight = numpy_helper.to_array(init_map[weight_name])
        inC, outC = weight.shape[0], weight.shape[1]

        # Extract gamma (from Mul)
        mul_node = n[3]
        gamma_name = mul_node.input[1] if mul_node.input[0] == n[2].output[0] else mul_node.input[0]
        if gamma_name in init_map:
            gamma = numpy_helper.to_array(init_map[gamma_name])
        else:
            gamma = np.ones(outC, dtype=np.float32)

        # Extract bias (from Add)
        add_node = n[4]
        bias_name = add_node.input[1] if add_node.input[0] == n[3].output[0] else add_node.input[0]
        if bias_name in init_map:
            bias = numpy_helper.to_array(init_map[bias_name])
        else:
            bias = np.zeros(outC, dtype=np.float32)

        # Ensure correct shapes
        if gamma.ndim == 0: gamma = np.full(outC, float(gamma), dtype=np.float32)
        if bias.ndim == 0: bias = np.full(outC, float(bias), dtype=np.float32)
        gamma = gamma.astype(np.float32).flatten()
        bias = bias.astype(np.float32).flatten()

        # Create plugin initializers (external data compatible)
        base = f"plugin_{pat_idx}_FusedLinearProj"

        # Pack weight, gamma, bias into serialized plugin data
        # Format: inC(int) outC(int) winSize(int) weightCount(int) gammaCount(int) biasCount(int)
        #         weight_fp16[...] gamma_fp16[...] bias_fp16[...]
        w_fp16 = weight.astype(np.float16).tobytes()
        g_fp16 = gamma.astype(np.float16).tobytes()
        b_fp16 = bias.astype(np.float16).tobytes()

        import struct
        data = struct.pack('iiiiii', inC, outC, 8,
                          len(w_fp16)//2, len(g_fp16)//2, len(b_fp16)//2)
        data += w_fp16 + g_fp16 + b_fp16

        # Create plugin node
        plugin_node = helper.make_node(
            'FusedLinearProj',
            inputs=[first_input],
            outputs=[last_output],
            name=base,
            domain='',
        )

        # Add serialized weights as plugin attribute
        from onnx import TensorProto
        plugin_node.attribute.append(
            helper.make_attribute('plugin_data', data))

        # Mark 7 original nodes for removal
        for j in range(pat_idx, pat_idx + 7):
            nodes_to_remove.add(graph.node[j].name)
            nodes_to_remove.add(graph.node[j].name + '_reshape')

        plugin_nodes.append(plugin_node)

        print(f"  [{pat_idx:3d}] {n[0].name[:30]:30s} -> {n[6].name[:30]:30s}"
              f"  C={inC:2d}->{outC:2d}  w={list(weight.shape)}")

    # Rebuild graph
    remaining = [n for n in graph.node if n.name not in nodes_to_remove]
    remaining.extend(plugin_nodes)
    graph.ClearField('node')
    graph.node.extend(remaining)

    onnx.save(model, output_path)
    print(f"\nSaved: {output_path}")
    print(f"  Removed: {len(nodes_to_remove)} nodes")
    print(f"  Added:   {len(plugin_nodes)} FusedLinearProj plugin nodes")
    print(f"  Net reduction: {len(nodes_to_remove) - len(plugin_nodes)} layers")
    return True


if __name__ == '__main__':
    inp = sys.argv[1] if len(sys.argv) > 1 else '/home/smy/IAT/build/iat_final.onnx'
    out = sys.argv[2] if len(sys.argv) > 2 else '/home/smy/IAT/plugin/iat_fused.onnx'

    print(f"Loading: {inp}")
    m = onnx.load(inp, load_external_data=False)
    replace_patterns(m, out)
