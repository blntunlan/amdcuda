"""Rewrite a MotionBricks ONNX model so DirectML can run it.

DirectML's MatMul accepts at most 4-D tensors, but the SOMA model multiplies
5-D rotation stacks such as [N, 8, 30, 3, 3] x [1, 1, 30, 3, 3]. The runtime
always runs one request, so this script:

1. fixes the batch dimension N to 1, and
2. wraps every MatMul of rank 5 or more in Squeeze(axis 0) / Unsqueeze(axis 0).
   With N = 1 both operands start with a 1, so the result is the same.

    python -m mb_amd.dml_fix <in.onnx> <out.onnx>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def _fix_batch(model: onnx.ModelProto) -> None:
    for value in list(model.graph.input) + list(model.graph.output):
        dims = value.type.tensor_type.shape.dim
        if dims and not dims[0].HasField("dim_value"):
            dims[0].Clear()
            dims[0].dim_value = 1


def _ranks(model: onnx.ModelProto) -> dict[str, list[int | None]]:
    inferred = shape_inference.infer_shapes(model, data_prop=True)
    shapes: dict[str, list[int | None]] = {}
    for value in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
        dims = value.type.tensor_type.shape.dim
        shapes[value.name] = [d.dim_value if d.HasField("dim_value") else None for d in dims]
    for init in inferred.graph.initializer:
        shapes[init.name] = list(init.dims)
    for node in inferred.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    shapes[node.output[0]] = list(attr.t.dims)
    return shapes


def _measure(model: onnx.ModelProto, names: list[str]) -> dict[str, list[int]]:
    """Run the model once on CPU with N = 1 and return the real shapes of names."""
    import onnxruntime as ort

    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    inferred = shape_inference.infer_shapes(probe)
    types = {v.name: v.type.tensor_type.elem_type for v in inferred.graph.value_info}
    for name in names:
        probe.graph.output.append(helper.make_tensor_value_info(name, types.get(name, onnx.TensorProto.FLOAT), None))
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {}
    for item in session.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in item.shape]
        dtype = np.int32 if item.type == "tensor(int32)" else np.float32
        feeds[item.name] = np.ones(shape, dtype=dtype)
    values = session.run(names, feeds)
    return {name: list(value.shape) for name, value in zip(names, values)}


def rewrite(src: Path, dst: Path) -> int:
    model = onnx.load(str(src))
    _fix_batch(model)
    shapes = _ranks(model)
    unknown = sorted({
        name for node in model.graph.node if node.op_type == "MatMul"
        for name in node.input[:2]
        if shapes.get(name) is None or None in shapes[name]
    })
    if unknown:
        shapes.update(_measure(model, unknown))

    axes_name = "mb_amd_axis0"
    model.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), axes_name))

    new_nodes = []
    rewritten = 0
    for node in model.graph.node:
        a, b = (shapes.get(name) for name in node.input[:2]) if node.op_type == "MatMul" else (None, None)
        if a is None or b is None or len(a) < 5 or len(b) < 5:
            new_nodes.append(node)
            continue
        if a[0] != 1 or b[0] != 1:
            raise ValueError(f"{node.name}: leading dims {a[0]}, {b[0]} are not 1; cannot squeeze")
        tag = f"{node.name}/mb_amd"
        sa, sb, out = f"{tag}/a", f"{tag}/b", f"{tag}/y"
        new_nodes += [
            helper.make_node("Squeeze", [node.input[0], axes_name], [sa], name=f"{tag}/squeeze_a"),
            helper.make_node("Squeeze", [node.input[1], axes_name], [sb], name=f"{tag}/squeeze_b"),
            helper.make_node("MatMul", [sa, sb], [out], name=f"{tag}/matmul"),
            helper.make_node("Unsqueeze", [out, axes_name], [node.output[0]], name=f"{tag}/unsqueeze"),
        ]
        rewritten += 1

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    return rewritten


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    count = rewrite(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"rewrote {count} MatMul nodes -> {sys.argv[2]}")
