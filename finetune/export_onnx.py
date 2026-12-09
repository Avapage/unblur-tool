#!/usr/bin/env python3
"""Export a fine-tuned Restormer checkpoint to ONNX FP32 + FP16.

Produces, next to the input checkpoint:
  restormer_finetuned.onnx       FP32, dynamic H/W, input/output
  restormer_finetuned_fp16.onnx  FP16 weights, FP32 IO (the format
                                 the Android app ships)
Prints sizes and sha256 for both so the result can be verified.
"""
import argparse, hashlib, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_restormer import make_model, load_weights


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--restormer-repo', required=True)
    ap.add_argument('--weights', required=True, help='best.pth or last.pth')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = make_model(args.restormer_repo)
    load_weights(model, args.weights)
    model.eval()

    dummy = torch.randn(1, 3, 256, 256)
    fp32_path = os.path.join(args.out_dir, 'restormer_finetuned.onnx')
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, fp32_path,
            input_names=['input'], output_names=['output'],
            dynamic_axes={'input': {2: 'height', 3: 'width'},
                          'output': {2: 'height', 3: 'width'}},
            opset_version=14)
    print('FP32:', fp32_path, os.path.getsize(fp32_path), sha256(fp32_path))

    from onnx import load_model, save_model
    from onnxconverter_common import float16
    m = load_model(fp32_path)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    fp16_path = os.path.join(args.out_dir, 'restormer_finetuned_fp16.onnx')
    save_model(m16, fp16_path)
    print('FP16:', fp16_path, os.path.getsize(fp16_path), sha256(fp16_path))

    # sanity: both must load and run in onnxruntime
    import numpy as np
    import onnxruntime as ort
    for p in (fp32_path, fp16_path):
        s = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
        out = s.run(None, {'input': np.random.rand(1, 3, 64, 64).astype(np.float32)})[0]
        print('runs OK:', os.path.basename(p), out.shape)


if __name__ == '__main__':
    main()
