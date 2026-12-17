import sys
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.base_model import load_mobilenet_v3


def get_file_size_mb(filepath: Path) -> float:
    return filepath.stat().st_size / (1024 * 1024)


def benchmark_pytorch(model, input_tensor, num_iterations=100):
    model.eval()
    with torch.no_grad():
        for _ in range(15):
            _ = model(input_tensor)

        start_time = time.perf_counter()
        for _ in range(num_iterations):
            _ = model(input_tensor)
        total_time = time.perf_counter() - start_time

    avg_latency = (total_time / num_iterations) * 1000.0
    fps = num_iterations / total_time
    return avg_latency, fps


def benchmark_onnx(onnx_path: Path, dummy_np_input, num_iterations=100):
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for _ in range(15):
        session.run(None, {input_name: dummy_np_input})

    start_time = time.perf_counter()
    for _ in range(num_iterations):
        session.run(None, {input_name: dummy_np_input})
    total_time = time.perf_counter() - start_time

    avg_latency = (total_time / num_iterations) * 1000.0
    fps = num_iterations / total_time
    return avg_latency, fps


def benchmark_pt2(pt2_path: Path, input_tensor, num_iterations=100):
    if not pt2_path.exists():
        return None, None, None

    exported_program = torch.export.load(str(pt2_path))
    model = exported_program.module().eval()

    with torch.no_grad():
        for _ in range(15):
            _ = model(input_tensor)

        start_time = time.perf_counter()
        for _ in range(num_iterations):
            _ = model(input_tensor)
        total_time = time.perf_counter() - start_time

    avg_latency = (total_time / num_iterations) * 1000.0
    fps = num_iterations / total_time
    size_mb = get_file_size_mb(pt2_path)
    return avg_latency, fps, size_mb


def run_benchmark():
    weights_dir = REPO_ROOT / "weights"
    onnx_path = weights_dir / "mobilenet_v3.onnx"
    pt2_path = weights_dir / "mobilenet_v3_quantized.pt2"

    if not onnx_path.exists():
        print("[!] ONNX model not found. Run `python quantization/export_onnx.py` first.")
        return

    dummy_torch = torch.randn(1, 3, 224, 224)
    py_model = load_mobilenet_v3(pretrained=True)

    weights_dir.mkdir(parents=True, exist_ok=True)
    temp_pt_path = weights_dir / "temp_mobilenet.pt"
    torch.save(py_model.state_dict(), temp_pt_path)
    pt_size = get_file_size_mb(temp_pt_path)
    if temp_pt_path.exists():
        temp_pt_path.unlink()

    onnx_size = get_file_size_mb(onnx_path)

    print("[-] Benchmarking PyTorch FP32 Baseline...")
    py_latency, py_fps = benchmark_pytorch(py_model, dummy_torch)

    print("[-] Benchmarking ONNX Runtime Engine...")
    dummy_np = dummy_torch.numpy().astype(np.float32)
    onnx_latency, onnx_fps = benchmark_onnx(onnx_path, dummy_np)

    speedup = py_latency / onnx_latency if onnx_latency > 0 else 1.0

    print("\n" + "=" * 65)
    print(f"{'Performance Metric':<25} | {'PyTorch FP32':<15} | {'ONNX Runtime':<15}")
    print("=" * 65)
    print(f"{'Model File Size (MB)':<25} | {pt_size:<15.2f} | {onnx_size:<15.2f}")
    print(f"{'Latency per Frame (ms)':<25} | {py_latency:<15.2f} | {onnx_latency:<15.2f}")
    print(f"{'Throughput (FPS)':<25} | {py_fps:<15.2f} | {onnx_fps:<15.2f}")
    print("=" * 65)
    print(f"[+] Execution Speedup via ONNX Runtime: {speedup:.2f}x")

    pt2_latency, pt2_fps, pt2_size = benchmark_pt2(pt2_path, dummy_torch)
    if pt2_latency is not None:
        print(f"[+] Exported .pt2 Artifact -> Size: {pt2_size:.2f} MB | Latency: {pt2_latency:.2f} ms | FPS: {pt2_fps:.2f}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    run_benchmark()