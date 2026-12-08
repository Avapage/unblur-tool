"""Heavy blur AI lane: local NAFNet inference. No cloud, no downloads.

Chosen model (see RESEARCH.md): NAFNet, GoPro deblurring variant.
  models/nafnet_gopro_width32.onnx   preferred (ONNX Runtime)
  models/nafnet_gopro_width32.pth    PyTorch checkpoint (needs torch)
  models/nafnet_gopro_width64.pth    desktop quality option

Weights are NOT bundled in this repo. Place a legally obtained
checkpoint in models/ (the official repo distributes them under its
MIT licence through the links in its readme; verify the licence
yourself before redistributing them anywhere).

Inference is tiled (256 px tiles, 32 px overlap, raised cosine blend)
so full resolution photos fit in memory and, on a phone, in the
ONNX Runtime Mobile / NNAPI budget. Input and output are RGB float
0..255 numpy arrays, the model itself works in 0..1 NCHW.

The NAFNet module below is a standalone reimplementation of the
official architecture (megvii-research/NAFNet, MIT licence, paper:
Chen et al., Simple Baselines for Image Restoration, ECCV 2022),
written so the engine does not need the BasicSR framework.
"""
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ONNX_NAMES = ["nafnet_gopro_width32.onnx", "restoration.onnx"]
PTH_NAMES = ["nafnet_gopro_width32.pth", "nafnet_gopro_width64.pth",
             "restoration.pth"]

# Official GoPro configurations from the NAFNet repo test options.
GOPRO_CONFIGS = {
    32: dict(width=32, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1,
             dec_blk_nums=[1, 1, 1, 1]),
    64: dict(width=64, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12,
             dec_blk_nums=[2, 2, 2, 2]),
}


class AiLaneError(RuntimeError):
    pass


def find_model(models_dir: Path = MODELS_DIR):
    for name in ONNX_NAMES + PTH_NAMES:
        path = Path(models_dir) / name
        if path.exists() and path.stat().st_size > 0:
            return path
    found = sorted(Path(models_dir).glob("*.onnx")) if Path(models_dir).exists() else []
    found += sorted(Path(models_dir).glob("*.pth")) if Path(models_dir).exists() else []
    return found[0] if found else None


def _tile_positions(length: int, tile: int, overlap: int):
    if length <= tile:
        return [(0, length)]
    step = tile - overlap
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return [(s, s + tile) for s in starts]


def _blend_window(h: int, w: int, overlap: int) -> np.ndarray:
    def ramp(n):
        if overlap <= 0 or n <= overlap:
            return np.ones(n)
        r = np.ones(n)
        t = np.linspace(0, 1, overlap)
        win = 0.5 - 0.5 * np.cos(np.pi * t)
        r[:overlap] = win
        r[-overlap:] = win[::-1]
        return r
    return ramp(h)[:, None] * ramp(w)[None, :]


def run_tiled(forward, img: np.ndarray, tile: int = 256,
              overlap: int = 32) -> np.ndarray:
    """Run a per tile forward(x 0..1, HWC) -> (HWC 0..1) over an image."""
    x = img.astype(np.float64) / 255.0
    h, w = x.shape[:2]
    acc = np.zeros_like(x)
    weight = np.zeros((h, w, 1))
    for y0, y1 in _tile_positions(h, tile, overlap):
        for x0, x1 in _tile_positions(w, tile, overlap):
            patch = x[y0:y1, x0:x1]
            out = forward(patch)
            if out.shape != patch.shape:
                raise AiLaneError(
                    f"model output shape {out.shape} does not match input "
                    f"tile shape {patch.shape}; expected a scale 1 restoration model")
            win = _blend_window(y1 - y0, x1 - x0, overlap)[:, :, None]
            acc[y0:y1, x0:x1] += out * win
            weight[y0:y1, x0:x1] += win
    return np.clip(acc / np.maximum(weight, 1e-12), 0, 1) * 255.0


def _run_onnx(img: np.ndarray, model_path: Path) -> np.ndarray:
    try:
        import onnxruntime as ort
    except ImportError:
        raise AiLaneError(
            "onnxruntime is not installed. Install it with: "
            "pip install onnxruntime (desktop) or use the Android app "
            "with ONNX Runtime Mobile.")
    session = ort.InferenceSession(str(model_path),
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def forward(patch):
        tensor = np.ascontiguousarray(
            patch.transpose(2, 0, 1)[None].astype(np.float32))
        out = session.run(None, {input_name: tensor})[0]
        return out[0].transpose(1, 2, 0).astype(np.float64)

    return run_tiled(forward, img)


def _make_block_class(torch):
    import torch.nn as nn

    class LayerNorm2d(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(c))
            self.bias = nn.Parameter(torch.zeros(c))

        def forward(self, x):
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, keepdim=True, unbiased=False)
            x = (x - mean) / torch.sqrt(var + 1e-5)
            return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]

    class SimpleGate(nn.Module):
        def forward(self, x):
            a, b = x.chunk(2, dim=1)
            return a * b

    class NAFBlock(nn.Module):
        """Official NAFBlock: norm, 1x1 conv, depthwise 3x3 conv,
        SimpleGate, simplified channel attention, 1x1 conv, residual
        scaled by beta; then the same pattern as an FFN with gamma."""
        def __init__(self, c, dw_expand=2, ffn_expand=2):
            super().__init__()
            dw = c * dw_expand
            self.conv1 = nn.Conv2d(c, dw, 1, bias=True)
            self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw, bias=True)
            self.conv3 = nn.Conv2d(dw // 2, c, 1, bias=True)
            self.sca = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1, bias=True))
            self.sg = SimpleGate()
            ffn = c * ffn_expand
            self.conv4 = nn.Conv2d(c, ffn, 1, bias=True)
            self.conv5 = nn.Conv2d(ffn // 2, c, 1, bias=True)
            self.norm1 = LayerNorm2d(c)
            self.norm2 = LayerNorm2d(c)
            self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
            self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

        def forward(self, inp):
            x = self.norm1(inp)
            x = self.conv2(self.conv1(x))
            x = self.sg(x)
            x = x * self.sca(x)
            x = self.conv3(x)
            y = inp + x * self.beta
            x = self.conv5(self.sg(self.conv4(self.norm2(y))))
            return y + x * self.gamma

    return NAFBlock, LayerNorm2d


def _build_net(torch, width: int):
    import torch.nn as nn
    import torch.nn.functional as F

    NAFBlock, _ = _make_block_class(torch)
    cfg = GOPRO_CONFIGS[width]

    class NAFNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = cfg["width"]
            self.intro = nn.Conv2d(3, w, 3, padding=1, bias=True)
            self.ending = nn.Conv2d(w, 3, 3, padding=1, bias=True)
            self.encoders = nn.ModuleList()
            self.decoders = nn.ModuleList()
            self.ups = nn.ModuleList()
            self.downs = nn.ModuleList()
            chan = w
            for num in cfg["enc_blk_nums"]:
                self.encoders.append(nn.Sequential(
                    *[NAFBlock(chan) for _ in range(num)]))
                self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
                chan *= 2
            self.middle_blks = nn.Sequential(
                *[NAFBlock(chan) for _ in range(cfg["middle_blk_num"])])
            for num in cfg["dec_blk_nums"]:
                self.ups.append(nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
                chan //= 2
                self.decoders.append(nn.Sequential(
                    *[NAFBlock(chan) for _ in range(num)]))
            self.padder_size = 2 ** len(cfg["enc_blk_nums"])

        def forward(self, inp):
            _, _, h, w = inp.shape
            ph = (self.padder_size - h % self.padder_size) % self.padder_size
            pw = (self.padder_size - w % self.padder_size) % self.padder_size
            x = F.pad(inp, (0, pw, 0, ph))
            x = self.intro(x)
            encs = []
            for encoder, down in zip(self.encoders, self.downs):
                x = encoder(x)
                encs.append(x)
                x = down(x)
            x = self.middle_blks(x)
            for decoder, up, skip in zip(self.decoders, self.ups, encs[::-1]):
                x = up(x) + skip
                x = decoder(x)
            x = self.ending(x) + F.pad(inp, (0, pw, 0, ph))
            return x[:, :, :h, :w]

    return NAFNet()


def _run_torch(img: np.ndarray, model_path: Path) -> np.ndarray:
    try:
        import torch
    except ImportError:
        raise AiLaneError(
            "torch is not installed, and no ONNX model was found. "
            "Either place nafnet_gopro_width32.onnx in models/ and "
            "install onnxruntime, or install the CPU build of torch: "
            "pip install --index-url https://download.pytorch.org/whl/cpu torch")
    try:
        checkpoint = torch.load(str(model_path), map_location="cpu",
                                weights_only=True)
    except Exception as exc:
        raise AiLaneError(f"could not load checkpoint safely: {exc}")
    state = checkpoint.get("params", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state = {k: v for k, v in state.items()}
    if "intro.weight" not in state:
        raise AiLaneError(
            "checkpoint has no intro.weight key; it is not a plain "
            "NAFNet GoPro checkpoint (NAFNetLocal converted checkpoints "
            "need conversion back first, see models/README.md)")
    width = int(state["intro.weight"].shape[0])
    if width not in GOPRO_CONFIGS:
        raise AiLaneError(f"unsupported NAFNet width {width}")
    net = _build_net(torch, width)
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise AiLaneError(f"checkpoint does not match the NAFNet width{width} "
                          f"GoPro architecture: {exc}")
    net.eval()

    def forward(patch):
        tensor = torch.from_numpy(
            np.ascontiguousarray(patch.transpose(2, 0, 1)[None].astype(np.float32)))
        with torch.no_grad():
            out = net(tensor)
        return out[0].numpy().transpose(1, 2, 0).astype(np.float64)

    return run_tiled(forward, img)


def run_ai(img: np.ndarray, model_path=None) -> np.ndarray:
    """Run the heavy blur lane. Raises AiLaneError with an actionable
    message when the model or its runtime is missing."""
    path = Path(model_path) if model_path else find_model()
    if path is None:
        raise AiLaneError(
            "no AI model found in models/. The heavy blur lane needs "
            "nafnet_gopro_width32.onnx (preferred) or "
            "nafnet_gopro_width32.pth placed in models/. See "
            "models/README.md for the official download link and the "
            "licence check. Nothing was downloaded automatically.")
    if path.suffix == ".onnx":
        return _run_onnx(img, path)
    return _run_torch(img, path)
