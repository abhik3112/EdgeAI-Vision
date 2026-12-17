import os
import sys
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchao.quantization.pt2e import move_exported_model_to_eval
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)

# Add parent directory to path to import from models/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.base_model import load_mobilenet_v3

def calibrate_model(prepared_model, calibration_loader):
    print("[-] Running calibration over representative dataset...")
    move_exported_model_to_eval(prepared_model)
    with torch.no_grad():
        for images, _ in calibration_loader:
            prepared_model(images)
    print("[+] Calibration complete.")

def run_static_quantization():
    print("[-] Step 1: Loading FP32 MobileNetV3 model...")
    fp32_model = load_mobilenet_v3(pretrained=True).eval()

    # 1. Capture the computational graph using torch.export
    example_inputs = (torch.randn(1, 3, 224, 224),)
    exported_model = torch.export.export(fp32_model, example_inputs).module()

    # 2. Configure the backend quantizer (built into torchao, no executorch needed)
    quantizer = X86InductorQuantizer().set_global(
        get_default_x86_inductor_quantization_config()
    )

    # 3. Prepare model: Fuses Conv+BN and inserts PT2E observers
    print("[-] Step 2: Preparing model for quantization (attaching observers)...")
    prepared_model = prepare_pt2e(exported_model, quantizer)

    # 4. Create dummy calibration data (batch_size=1 matches example_inputs)
    calibration_data = torch.randn(32, 3, 224, 224)
    calib_dataset = TensorDataset(calibration_data, torch.zeros(32))
    calib_loader = DataLoader(calib_dataset, batch_size=1)

    # 5. Calibrate
    calibrate_model(prepared_model, calib_loader)

    # 6. Convert: Replaces observers with Quantize/Dequantize (QDQ) nodes
    print("[-] Step 3: Converting model layers from FP32 to INT8 precision...")
    quantized_model = convert_pt2e(prepared_model)

    # 7. Save exported quantized program
    os.makedirs("../weights", exist_ok=True)
    quant_model_path = "../weights/mobilenet_v3_quantized.pt2"
    exported_quantized = torch.export.export(quantized_model, example_inputs)
    torch.export.save(exported_quantized, quant_model_path)
    print(f"[+] Static INT8 Quantization successful! Saved to {quant_model_path}")

    return quantized_model

if __name__ == "__main__":
    run_static_quantization()
