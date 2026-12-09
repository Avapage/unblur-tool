#!/usr/bin/env python3
"""Fine-tune the DPDD Restormer defocus model on heavy defocus.

Starts from the published single-image defocus weights and trains
on a mix of:
  * real DPDD pairs (inputC -> target), and
  * synthetic heavy defocus made on the fly from sharp images
    (DPDD targets reused as the sharp corpus): disk radius sampled
    log-uniformly in [4, 24], half the samples with a spatially
    varying radius (smooth gradient blend of three radii, a cheap
    depth-varying approximation), then JPEG quality 60..95
    recompression on half the samples.

The architecture code is loaded from the official Restormer repo
(swz30/Restormer, MIT) with its two basicsr imports stubbed, so the
network definition is byte-identical to the one the published
weights were trained with.

Checkpoints (model + optimizer + iter) go to --out-dir; rerunning
with --resume continues where the last checkpoint left off, which
is how Colab sessions are chained.
"""
import argparse, glob, math, os, random, sys, time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def load_restormer_class(repo_dir):
    path = os.path.join(repo_dir, 'basicsr', 'models', 'archs', 'restormer_arch.py')
    src = open(path).read()
    src = src.replace(
        'from basicsr.models.archs.arch_util import to_3tuple',
        'def to_3tuple(x):\n    return (x, x, x) if not isinstance(x, (list, tuple)) else tuple(x)')
    src = src.replace(
        'from basicsr.utils.registry import ARCH_REGISTRY',
        'class _Reg:\n    def register(self):\n        return lambda cls: cls\nARCH_REGISTRY = _Reg()')
    ns = {}
    exec(compile(src, path, 'exec'), ns)
    return ns['Restormer']


def make_model(repo_dir):
    Restormer = load_restormer_class(repo_dir)
    return Restormer(inp_channels=3, out_channels=3, dim=48,
                     num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                     heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                     bias=False, LayerNorm_type='WithBias',
                     dual_pixel_task=False)


def load_weights(model, pth):
    sd = torch.load(pth, map_location='cpu')
    if isinstance(sd, dict):
        for key in ('params', 'params_ema', 'state_dict'):
            if key in sd:
                sd = sd[key]
                break
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'weights: {pth} missing={len(missing)} unexpected={len(unexpected)}')
    return model


# ---------------- blur synthesis (torch, on device) ----------------

def disk_kernel(radius, device):
    r = int(math.ceil(radius))
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1, device=device),
                            torch.arange(-r, r + 1, device=device), indexing='ij')
    k = (xx.float() ** 2 + yy.float() ** 2 <= radius ** 2).float()
    return k / k.sum()


def fft_blur(x, radius):
    # x: (3, H, W) in [0, 1]; circular FFT convolution with a disk PSF
    H, W = x.shape[-2:]
    k = disk_kernel(radius, x.device)
    kh, kw = k.shape
    P = torch.zeros(H, W, device=x.device, dtype=x.dtype)
    rh, rw = kh // 2, kw // 2
    P[:rh + 1, :rw + 1] = k[rh:, rw:]
    P[:rh + 1, -rw:] = k[rh:, :rw]
    P[-rh:, :rw + 1] = k[:rh, rw:]
    P[-rh:, -rw:] = k[:rh, :rw]
    Hf = torch.fft.fft2(P)
    return torch.fft.ifft2(torch.fft.fft2(x) * Hf).real.clamp(0, 1)


def varying_blur(x, base_radius):
    # blend three radii with a smooth random linear mask: a cheap
    # stand-in for depth-varying defocus
    H, W = x.shape[-2:]
    angle = random.uniform(0, 2 * math.pi)
    gx = torch.linspace(-1, 1, W, device=x.device) * math.cos(angle)
    gy = torch.linspace(-1, 1, H, device=x.device) * math.sin(angle)
    m = (gy[:, None] + gx[None, :]) / 2 * 0.5 + 0.5  # 0..1 smooth field
    lo = fft_blur(x, max(2.0, base_radius * 0.55))
    mid = fft_blur(x, base_radius)
    hi = fft_blur(x, base_radius * 1.5)
    w_lo = (1 - m).clamp(0, 1) ** 2
    w_hi = m.clamp(0, 1) ** 2
    w_mid = (1 - w_lo - w_hi).clamp(0, 1)
    return (lo * w_lo + mid * w_mid + hi * w_hi).clamp(0, 1)


def jpeg_roundtrip(t, quality):
    arr = (t.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    from io import BytesIO
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert('RGB'), np.float32) / 255.0
    return torch.from_numpy(out.transpose(2, 0, 1)).to(t.device)


# ---------------- data ----------------

def list_pairs(dpdd_train):
    # DPDD names the centre view and the target differently
    # (inputC files are even-numbered, targets odd-numbered), so
    # pairing is by sorted order, exactly as the dataset's own
    # metadata generation does it. Basename matching yields zero
    # pairs on the real dataset; that bug bit the first Colab run.
    lq = sorted(glob.glob(os.path.join(dpdd_train, 'inputC', '*.png')) +
                glob.glob(os.path.join(dpdd_train, 'inputC', '*.jpg')))
    gt = sorted(glob.glob(os.path.join(dpdd_train, 'target', '*.png')) +
                glob.glob(os.path.join(dpdd_train, 'target', '*.jpg')))
    if len(lq) == len(gt) and lq:
        return list(zip(lq, gt))
    pairs = []
    for f in lq:
        g = os.path.join(dpdd_train, 'target', os.path.basename(f))
        if os.path.exists(g):
            pairs.append((f, g))
    return pairs


def load_img(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float32) / 255.0


def random_crop_pair(lq, gt, size):
    H, W = gt.shape[:2]
    if H < size or W < size:
        return None, None
    y = random.randint(0, H - size)
    x = random.randint(0, W - size)
    return (lq[y:y + size, x:x + size], gt[y:y + size, x:x + size])


def augment_pair(lq, gt):
    if random.random() < 0.5:
        lq, gt = lq[:, ::-1].copy(), gt[:, ::-1].copy()
    if random.random() < 0.5:
        lq, gt = lq[::-1].copy(), gt[::-1].copy()
    k = random.randint(0, 3)
    if k:
        lq, gt = np.rot90(lq, k).copy(), np.rot90(gt, k).copy()
    return lq, gt


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return 99.0 if mse == 0 else 10 * math.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--restormer-repo', required=True)
    ap.add_argument('--dpdd-train', required=True, help='dir with inputC/ and target/')
    ap.add_argument('--weights', required=True, help='initial .pth (published model)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--iters', type=int, default=60000)
    ap.add_argument('--patch', type=int, default=256)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--val-every', type=int, default=2000)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = list_pairs(args.dpdd_train)
    print(f'DPDD train pairs: {len(pairs)}')
    assert len(pairs) >= 50, 'DPDD pairs not found; check --dpdd-train layout'
    sharps = [gt for _, gt in pairs]
    val_pairs = pairs[:8]
    train_pairs = pairs[8:]

    model = make_model(args.restormer_repo).to(device)
    load_weights(model, args.weights)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4,
                            betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    start_iter = 0
    best = -1.0
    last_path = os.path.join(args.out_dir, 'last.pth')
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start_iter = ck['iter']
        best = ck.get('best', -1.0)
        print(f'resumed at iter {start_iter}, best val PSNR {best:.2f}')

    def save_ckpt(it):
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'iter': it, 'best': best}, last_path)

    it = start_iter
    t0 = time.time()
    loss_acc, loss_n = 0.0, 0
    while it < args.iters:
        lq_batch, gt_batch = [], []
        while len(lq_batch) < args.batch:
            if random.random() < 0.5:
                # real DPDD pair
                lf, gf = random.choice(train_pairs)
                lq, gt = random_crop_pair(load_img(lf), load_img(gf), args.patch)
                if lq is None:
                    continue
            else:
                # synthetic heavy defocus from a sharp image
                gt_full = load_img(random.choice(sharps))
                _, gt = random_crop_pair(gt_full, gt_full, args.patch)
                if gt is None:
                    continue
                lq = None  # made on device below
            gt_t = torch.from_numpy(gt.transpose(2, 0, 1))
            if lq is None:
                lq_aug, gt_aug = augment_pair(gt, gt)
                gt_t = torch.from_numpy(gt_aug.transpose(2, 0, 1))
                lq_batch.append(('synth', gt_t))
            else:
                lq_aug, gt_aug = augment_pair(lq, gt)
                lq_batch.append(('real', torch.from_numpy(lq_aug.transpose(2, 0, 1))))
                gt_t = torch.from_numpy(gt_aug.transpose(2, 0, 1))
            gt_batch.append(gt_t)

        gt_b = torch.stack(gt_batch).to(device)
        lq_list = []
        for kind, t in lq_batch:
            t = t.to(device)
            if kind == 'synth':
                radius = math.exp(random.uniform(math.log(4), math.log(24)))
                if random.random() < 0.5:
                    t = varying_blur(t, radius)
                else:
                    t = fft_blur(t, radius)
                if random.random() < 0.5:
                    t = jpeg_roundtrip(t, random.randint(60, 95))
            lq_list.append(t)
        lq_b = torch.stack(lq_list)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            pred = model(lq_b)
            loss = F.l1_loss(pred, gt_b)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        loss_acc += loss.item(); loss_n += 1

        if it % 200 == 0:
            print(f'iter {it}/{args.iters} loss {loss_acc / max(loss_n, 1):.4f} '
                  f'lr {sched.get_last_lr()[0]:.2e} elapsed {time.time() - t0:.0f}s', flush=True)
            loss_acc, loss_n = 0.0, 0
        if it % 1000 == 0:
            save_ckpt(it)
        if it % args.val_every == 0:
            model.eval()
            vals = []
            with torch.no_grad():
                for lf, gf in val_pairs:
                    gt_full = load_img(gf)
                    lq_full = load_img(lf)
                    H, W = gt_full.shape[:2]
                    cy, cx = H // 2, W // 2
                    s = 512
                    gt_c = gt_full[cy - s // 2:cy + s // 2, cx - s // 2:cx + s // 2]
                    lq_c = lq_full[cy - s // 2:cy + s // 2, cx - s // 2:cx + s // 2]
                    if gt_c.shape[0] != s:
                        continue
                    x = torch.from_numpy(lq_c.transpose(2, 0, 1))[None].to(device)
                    y = torch.from_numpy(gt_c.transpose(2, 0, 1))[None].to(device)
                    vals.append(psnr(model(x).clamp(0, 1), y))
            model.train()
            if vals:
                v = sum(vals) / len(vals)
                print(f'  val PSNR {v:.2f} (best {best:.2f})', flush=True)
                if v > best:
                    best = v
                    torch.save({'model': model.state_dict()},
                               os.path.join(args.out_dir, 'best.pth'))
                    print('  saved best.pth', flush=True)
    save_ckpt(it)
    print('done, best val PSNR', best)


if __name__ == '__main__':
    main()
