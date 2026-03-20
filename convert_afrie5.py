"""
Download AfriE5-Large-instruct from Hugging Face and convert to ONNX.
Shows download progress with file sizes.

Usage:
    python convert_afrie5.py

Steps:
  1. Downloads the PyTorch model to a local cache folder
  2. Exports it to ONNX format in models/afrie5/ using torch.onnx.export
"""

import subprocess
import sys
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "models", "afrie5")
MODEL_ID = "McGill-NLP/AfriE5-Large-instruct"
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".model_cache")

def ensure_packages():
    """Install required packages if missing."""
    required = ["onnxruntime", "huggingface_hub", "transformers", "torch"]
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg],
                                  stdout=sys.stdout, stderr=sys.stderr)

def download_model():
    """Download the full model repo with progress output."""
    from huggingface_hub import snapshot_download

    print(f"\n{'='*60}")
    print(f"Downloading {MODEL_ID}")
    print(f"Cache dir: {CACHE_DIR}")
    print(f"{'='*60}\n")

    path = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=CACHE_DIR,
        ignore_patterns=["*.bin", "optimizer.pt", "rng_state.pth",
                         "scheduler.pt", "trainer_state.json", "training_args.bin"],
    )
    print(f"\nModel downloaded to: {path}")
    return path

def convert_to_onnx(model_path):
    """Convert the downloaded model to ONNX using torch.onnx.export."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    print(f"\n{'='*60}")
    print(f"Converting to ONNX → {OUT_DIR}")
    print(f"{'='*60}\n")

    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    model.eval()

    # Create dummy inputs
    dummy_text = "Hello world"
    inputs = tokenizer(dummy_text, return_tensors="pt", padding="max_length",
                       truncation=True, max_length=512)

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    onnx_path = os.path.join(OUT_DIR, "model.onnx")
    print(f"Exporting to {onnx_path} ...")

    with torch.no_grad():
        torch.onnx.export(
            model,
            (input_ids, attention_mask),
            onnx_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "last_hidden_state": {0: "batch", 1: "sequence"},
            },
            opset_version=17,
        )

    print(f"\nONNX model saved to: {OUT_DIR}")

    # List output files with sizes
    print(f"\nOutput files:")
    for f in sorted(os.listdir(OUT_DIR)):
        fp = os.path.join(OUT_DIR, f)
        if os.path.isfile(fp):
            size_mb = os.path.getsize(fp) / (1024 * 1024)
            print(f"  {f:40s} {size_mb:>8.1f} MB")

if __name__ == "__main__":
    ensure_packages()
    model_path = download_model()
    convert_to_onnx(model_path)
    print("\nDone! You can now run: dotnet run -- afrie5")
