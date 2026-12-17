import os
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchao.quantization.pt2e import move_exported_model_to_eval
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)
# X86InductorQuantizer is a PyTorch (torchao) helper that tells PyTorch how to shrink a model's math (usually from FP32 to INT8) so it runs fast on x86 CPUs using the TorchInductor compiler.

# Add parent directory to path to import from models
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.base_model import load_mobilenet_v3

def calibrate_model(prepared_model, calibration_loader):
    print("[-] Running calibration over representative dataset...")
    move_exported_model_to_eval(prepared_model) # Changes the exported model to Evaluation Mode (Important because inference should not perform:1)Updating batch-normalization statistics 2)Using dropout randomness)
    with torch.no_grad(): # Disables gradient calculation
        for images, _ in calibration_loader: # _ means labels are ignored, used because tensordataset requires paired values
            prepared_model(images) 
    print("[+] Calibration complete.") # Reports when the loop is complete

# Main functions starts here
def run_static_quantization(): 
    print("[-] Step 1: Loading FP32 MobileNetV3 model...")
    fp32_model = load_mobilenet_v3(pretrained=True).eval()

    # PT2E Workflow: 1. Export, 2. Prepare, 3. Calibrate, 4. Convert
    # 1. Export
    example_inputs = (torch.randn(1, 3, 224, 224),) # Tuple containing example input (NCHW)
    exported_model = torch.export.export(fp32_model, example_inputs).module() # Captues the model's operations into a pytorch export graph, .module() converts that exported program into a runnable graph module suitable for PT2E preparation.

    # Configure the backend quantizer (built into torchao, no executorch needed)
    quantizer = X86InductorQuantizer().set_global( # applies the default quantization configuration globally to supported operations in the graph
        get_default_x86_inductor_quantization_config()
    )

    # 2. Prepare: Fuses Conv+BN and inserts PT2E observers
    print("[-] Step 2: Preparing model for quantization (attaching observers)...")
    prepared_model = prepare_pt2e(exported_model, quantizer)

    # Create dummy calibration data
    calibration_data = torch.randn(32, 3, 224, 224)
    calib_dataset = TensorDataset(calibration_data, torch.zeros(32)) # The labels are zero because the model is not trained and the labels are not used.
    calib_loader = DataLoader(calib_dataset, batch_size=1) # The loader produces one image at a time because it matches the example input shape.

    # 3. Calibrate
    calibrate_model(prepared_model, calib_loader) # in this process, observers collect activation ranges
    # For each observed tensor, the system records values such as: min activation, max activation
    # These ranges are later used to calculate: scale, zero_point

    # 4. Convert: Replaces observers with Quantize/Dequantize (QDQ) nodes
    print("[-] Step 3: Converting model layers from FP32 to INT8 precision...")
    quantized_model = convert_pt2e(prepared_model) # uses the calibration statistics and replaces observers with actual quantization operations

    # Save exported quantized program (anchored to project root so it works from any working directory)
    weights_dir = REPO_ROOT / "weights"
    os.makedirs(weights_dir, exist_ok=True)
    quant_model_path = weights_dir / "mobilenet_v3_quantized.pt2"
    exported_quantized = torch.export.export(quantized_model, example_inputs) # It captures the already-quantized model into a new export graph
    torch.export.save(exported_quantized, str(quant_model_path))
    print(f"[+] Static INT8 Quantization successful! Saved to {quant_model_path}")

    return quantized_model

if __name__ == "__main__":
    run_static_quantization()