"""Replace Reshape->Transpose->MatMul->Mul->Add->Reshape->Transpose patterns with FusedWindowAttn plugin nodes."""

import onnx
from onnx import helper, numpy_helper
import numpy as np

def find_patterns(model):
    """Find 7-op sequences matching: Reshape->Transpose->MatMul->Mul->Add->Reshape->Transpose"""
    graph = model.graph
    nodes = graph.node
    init_names = {i.name for i in graph.initializer}

    patterns = []
    for i in range(len(nodes) - 6):
        n0, n1, n2, n3, n4, n5, n6 = nodes[i:i+7]

        if (n0.op_type == 'Reshape' and
            n1.op_type == 'Transpose' and
            n2.op_type == 'MatMul' and
            n3.op_type in ('Mul',) and
            n4.op_type == 'Add' and
            n5.op_type == 'Reshape' and
            n6.op_type == 'Transpose'):

            # Verify: MatMul's second input is a weight initializer
            if n2.input[1] not in init_names:
                continue

            # Verify connectivity
            if (n0.output[0] != n1.input[0] or
                n1.output[0] != n2.input[0] or
                n2.output[0] != n3.input[0] or
                n3.output[0] != n4.input[0] or
                n4.output[0] != n5.input[0] or
                n5.output[0] != n6.input[0]):
                continue

            patterns.append(i)

    return patterns


def get_weight_info(model, node_idx):
    """Extract weight, gamma (Mul operand), bias (Add operand) from the pattern."""
    nodes = model.graph.node
    init_map = {i.name: i for i in model.graph.initializer}

    matmul_node = nodes[node_idx + 2]
    mul_node = nodes[node_idx + 3]
    add_node = nodes[node_idx + 4]

    # MatMul's second input is the weight
    weight_name = matmul_node.input[1]
    weight = numpy_helper.to_array(init_map[weight_name])

    # Mul's second input is gamma (or first if second is the matmul output)
    gamma_name = mul_node.input[1] if mul_node.input[0] == matmul_node.output[0] else mul_node.input[0]
    if gamma_name in init_map:
        gamma = numpy_helper.to_array(init_map[gamma_name])
        gamma_size = gamma.size
    else:
        # Gamma might be a scalar broadcast
        gamma = np.array([1.0], dtype=np.float32)
        gamma_size = 1

    # Add's second input is bias
    bias_name = add_node.input[1] if add_node.input[0] == mul_node.output[0] else add_node.input[0]
    if bias_name in init_map:
        bias = numpy_helper.to_array(init_map[bias_name])
    else:
        bias = np.array([0.0], dtype=np.float32)

    return weight, gamma, bias


def insert_plugin_nodes(model, output_path):
    """Replace patterns with FusedWindowAttn plugin nodes."""
    graph = model.graph

    patterns = find_patterns(model)
    print(f"Found {len(patterns)} patterns to replace")

    if len(patterns) == 0:
        print("No patterns found!")
        return False

    # Process in reverse order to preserve indices
    nodes_to_remove = set()
    new_nodes = []
    init_map = {i.name: i for i in graph.initializer}

    for pat_idx in reversed(patterns):
        nodes = graph.node
        first_node = nodes[pat_idx]
        last_node = nodes[pat_idx + 6]

        # Get weight info
        weight, gamma, bias = get_weight_info(model, pat_idx)
        in_channels = weight.shape[0]
        out_channels = weight.shape[1]

        # Create plugin node
        plugin_name = f"FusedWindowAttn_{pat_idx}"
        plugin_input = first_node.input[0]  # Input comes from before the Reshape

        # Create weight/gamma/bias as new initializers for the plugin
        weight_bytes = weight.astype(np.float32).tobytes()
        gamma_bytes = gamma.astype(np.float32).tobytes()
        bias_bytes = bias.astype(np.float32).tobytes()

        plugin_node = helper.make_node(
            'FusedWindowAttn',
            inputs=[plugin_input],
            outputs=[last_node.output[0]],
            name=plugin_name,
            domain='',
            op_type='FusedWindowAttn'
        )

        # Add attributes
        plugin_node.attribute.append(helper.make_attribute('in_channels', in_channels))
        plugin_node.attribute.append(helper.make_attribute('out_channels', out_channels))
        plugin_node.attribute.append(helper.make_attribute('window_size', 8))

        # Add weight data as node attributes
        plugin_node.attribute.append(
            helper.make_attribute('weight', helper.make_tensor(
                f'{plugin_name}_weight', onnx.TensorProto.FLOAT,
                weight.shape, weight.flatten().tolist())))
        plugin_node.attribute.append(
            helper.make_attribute('gamma', helper.make_tensor(
                f'{plugin_name}_gamma', onnx.TensorProto.FLOAT,
                gamma.shape, gamma.flatten().tolist())))
        plugin_node.attribute.append(
            helper.make_attribute('bias', helper.make_tensor(
                f'{plugin_name}_bias', onnx.TensorProto.FLOAT,
                bias.shape, bias.flatten().tolist())))

        # Mark 7 nodes for removal
        for j in range(pat_idx, pat_idx + 7):
            nodes_to_remove.add(nodes[j].name)

        new_nodes.append(plugin_node)
        print(f"  Pattern at {pat_idx}: {first_node.name} -> {last_node.name}, "
              f"C={in_channels} OC={out_channels}")

    # Rebuild graph
    all_nodes = [n for n in graph.node if n.name not in nodes_to_remove]
    all_nodes.extend(new_nodes)
    graph.ClearField('node')
    graph.node.extend(all_nodes)

    # Save
    onnx.save(model, output_path)
    print(f"Saved modified ONNX to {output_path}")
    print(f"Removed {len(nodes_to_remove)} nodes, added {len(new_nodes)} plugin nodes")
    return True


if __name__ == '__main__':
    import sys
    input_path = sys.argv[1] if len(sys.argv) > 1 else '/home/smy/IAT/build/iat_final.onnx'
    output_path = sys.argv[2] if len(sys.argv) > 2 else '/home/smy/IAT/plugin/iat_with_plugin.onnx'

    print(f"Loading {input_path}...")
    m = onnx.load(input_path, load_external_data=False)

    insert_plugin_nodes(m, output_path)
