"""Validate the published v30 pair on CPU without TinyTrack or training."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from policy import Precision

ROOT = Path(__file__).resolve().parent


def load_best():
    config = json.loads((ROOT / "best_config.json").read_text())
    model = Precision(**config["head"])
    state = torch.load(ROOT / "best_model.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def session(path):
    graph = onnx.load(path, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
        raise ValueError("External model data is not supported")
    onnx.checker.check_model(graph)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    image, = sess.get_inputs()
    steer, = sess.get_outputs()
    if (image.name != "image" or steer.name != "steer" or
            image.type != "tensor(float)" or steer.type != "tensor(float)" or
            image.shape[1:] != [3, 66, 200] or steer.shape[1:] != [1]):
        raise ValueError("Unexpected ONNX interface")
    return sess


def benchmark(sess, x):
    feed = {"image": x}
    for _ in range(20):
        sess.run(None, feed)
    times = []
    for _ in range(300):
        start = time.perf_counter_ns()
        sess.run(None, feed)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return dict(zip(("p50_ms", "p99_ms"), np.percentile(times, [50, 99]).tolist()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Optional v9 ONNX for timing")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_best()
    print("v30 parameters", sum(t.numel() for t in model.parameters()))
    x = np.random.default_rng(300031).random((64, 3, 66, 200), dtype=np.float32)
    x[0], x[1] = 0.0, 1.0
    submitted = ROOT.parent / "week14/my_policy_best.onnx"
    if submitted.read_bytes() != (ROOT / "best_model.onnx").read_bytes():
        raise ValueError("The Week 14 and research copies of v30 differ")
    paths = {"v30": submitted}
    if args.baseline:
        if hashlib.sha256(args.baseline.read_bytes()).hexdigest() != (
            "f81eb8f376ea557eeeb522bbcd1df46a768ed53da9f58bc83d8ed156f2097dc4"
        ):
            parser.error("--baseline must point to the original v9 ONNX from commit a9a64a6")
        paths["v9"] = args.baseline
    for name, path in paths.items():
        sess = session(path)
        print(name, path.stat().st_size, "bytes", sess.get_providers())
        for n in (1, 8):
            blocks = np.split(x, len(x) // n)
            y = np.concatenate([sess.run(["steer"], {"image": b})[0] for b in blocks])
            if y.shape != (len(x), 1) or not np.isfinite(y).all() or np.abs(y).max() > 1:
                raise ValueError("Invalid steering output")
            if name == "v30":
                ref = np.concatenate([model(torch.from_numpy(b)).numpy() for b in blocks])
                np.testing.assert_allclose(y, ref, atol=1e-4, rtol=0, equal_nan=False)
                print("max_abs_error", np.max(np.abs(y-ref)))
            print("batch", n, benchmark(sess, x[:n]))


if __name__ == "__main__":
    main()
