# """
# Shared fixtures for Unbreakable Eye tests.

# All tests that import from src/ need the package to be installed
# (e.g. via `pip install -e .`) or PYTHONPATH to include the repo root.
# """
# import os
# import sys

# # Ensure the repo root is on sys.path so `from src.core.config` etc. work
# _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# if _repo_root not in sys.path:
#     sys.path.insert(0, _repo_root)


import numpy as np
import onnx
import onnxruntime as ort


def describe_input_shape(shape):
    """Pretty-print an ONNX tensor shape, marking dynamic dims."""
    parts = []
    for i, d in enumerate(shape):
        if isinstance(d, str) or d is None or d < 0:
            parts.append(f"'{d}' (dynamic)" if isinstance(d, str) else f"{d} (dynamic)")
        else:
            parts.append(str(d))
    return "[" + ", ".join(parts) + "]"


def inspect_model(model_path):
    print(f"=== Inspecting {model_path} ===")
    model = onnx.load(model_path)
    graph_inputs = model.graph.input

    for inp in graph_inputs:
        dims = [
            d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim
        ]
        print(f"  Input '{inp.name}': shape={describe_input_shape(dims)}")

        # Interpretation
        if not dims:
            print("    -> Scalar / unknown rank")
        else:
            batch_dim = dims[0]
            if isinstance(batch_dim, str):
                print("    -> Batch dim is DYNAMIC (symbolic). Batching likely supported.")
            elif batch_dim == 1:
                print(
                    "    -> Batch dim is FIXED to 1. Batching likely NOT supported "
                    "unless it's an axis you can reinterpret."
                )
            else:
                print(
                    f"    -> Batch dim is FIXED to {batch_dim}. "
                    f"Only that exact batch size is supported."
                )
    print()


def try_batch_inference(model_path, batch_size=4, input_size=(3, 224, 224)):
    print(f"=== Trying batch_size={batch_size} on {model_path} ===")
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    # Build dummy input matching the model's expected dtype & shape
    feeds = {}
    for inp in sess.get_inputs():
        shape = list(inp.shape)
        # Replace dynamic / None dims
        resolved = []
        for i, d in enumerate(shape):
            if isinstance(d, str) or d is None or (isinstance(d, int) and d < 0):
                if i == 0:
                    resolved.append(batch_size)
                else:
                    # Fall back to a sensible default for other dynamic dims
                    resolved.append(input_size[i - 1] if i - 1 < len(input_size) else 1)
            else:
                resolved.append(d)
        if resolved and resolved[0] == 1:
            resolved[0] = batch_size  # force the batch we want to test

        dtype = np.float32 if "float" in inp.type else np.int64
        feeds[inp.name] = np.random.rand(*resolved).astype(dtype)
        print(f"  Feeding '{inp.name}' with shape {resolved}, dtype={inp.type}")

    try:
        outputs = sess.run(None, feeds)
        print("  ✅ Batch inference SUCCEEDED")
        for out, val in zip(sess.get_outputs(), outputs):
            print(f"     Output '{out.name}': shape={list(val.shape)}")
        return True
    except Exception as e:
        print(f"  ❌ Batch inference FAILED: {type(e).__name__}: {e}")
        return False


model_path = "models/osnet/osnet_ain_x1_0.onnx"
inspect_model(model_path)

# Test batch sizes 1, 2, 4
for bs in (1, 2, 4, 8):
    try_batch_inference(model_path, batch_size=bs)
    print()
