import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.base_model import load_mobilenet_v3


def export_to_onnx():
    print("[-] Loading model for ONNX export...")
    model = load_mobilenet_v3(pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)

    weights_dir = REPO_ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = weights_dir / "mobilenet_v3.onnx"

    print(f"[-] Exporting model to ONNX format at {onnx_path}...")
    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    print(f"[+] ONNX Export successfully completed! Saved to {onnx_path}")


if __name__ == "__main__":
    export_to_onnx()